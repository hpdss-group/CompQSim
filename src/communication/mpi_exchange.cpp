#include "communication/mpi_exchange.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <mpi.h>

#include "build_config.hpp"
#include "memory/memory_manager.hpp"
#include "communication/mpi_internal.hpp"
#include "communication/wire_format.hpp"
#include "compqsim/execution_session.hpp"
#include "communication/mpi_session.hpp"
#include "spin_backoff.hpp"

namespace compqsim {
namespace communication {
namespace {

[[noreturn]] void throw_exchange(const std::string& what) {
  throw std::runtime_error("compqsim: exchange: " + what);
}

// 数据交换消息 tag:线格式用轮转区间 [7, 10]、描述用 [11, 14],与
// exchange_bytes_sparse 的 [20, 27] 完全不相交;四相轮转避免相邻轮
// 消息串扰,首轮线格式仍用 7(与既有契约一致)。库专用通信域(会话
// dup)进一步与调用者上下文隔离。

// MPI counts are int-sized: packets larger than this are posted as a
// sequence of same-tag segments (MPI non-overtaking matching keeps the
// per-peer segment order), so a single logical block can exceed the
// int32 message limit without a second wire format.
constexpr std::uint64_t kSegmentBytes = std::uint64_t{1} << 28;

// IPC descriptor wire format (carried over existing wire_tag/desc_tag NBX path).
constexpr std::uint32_t kIpcWireMagic = 0x49504331;  // "IPC1" (little-endian)
constexpr std::uint16_t kIpcWireVersion = 1;
// Tag layout: wire [7,10], desc [11,14], ipc_ack [15,18], sparse [20,27].
constexpr std::uint64_t kMinIpcSlabBytes = std::uint64_t{4} << 20;  // 4 MiB
constexpr std::uint64_t kMaxDoublingSlabBytes = std::uint64_t{64} << 20;  // 64 MiB
// 包头尺寸的唯一定义在 wire_format.hpp(kIpcPacketHeaderSize),本文件封包
// 与 ipc_single_block_upper_bound 共用,杜绝两套协议各自计算长度。
constexpr std::size_t kIpcHeaderBytes = kIpcPacketHeaderSize;
constexpr std::uint8_t kIpcKindEmpty = 0;
constexpr std::uint8_t kIpcKindSlab = 1;
constexpr std::uint8_t kIpcKindInlineHost = 2;

inline std::uint64_t ipc_align16(std::uint64_t n) { return (n + 15ull) & ~15ull; }

void ipc_put_u16(std::vector<std::byte>& out, std::uint16_t v) {
  out.push_back(static_cast<std::byte>(v & 0xFF));
  out.push_back(static_cast<std::byte>((v >> 8) & 0xFF));
}
void ipc_put_u32(std::vector<std::byte>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void ipc_put_u64(std::vector<std::byte>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void ipc_put_f64(std::vector<std::byte>& out, double v) {
  std::uint64_t bits;
  std::memcpy(&bits, &v, sizeof(double));
  ipc_put_u64(out, bits);
}

std::uint32_t ipc_read_u32_le(const std::byte* p) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[i])) << (8 * i);
  }
  return v;
}

struct IpcReader {
  const std::byte* data;
  std::size_t len;
  std::size_t pos = 0;
  std::size_t remaining() const { return len - pos; }
  void need(std::size_t n) const {
    if (remaining() < n) {
      throw_exchange("malformed IPC1 packet: truncated at offset " + std::to_string(pos) +
                     ", need " + std::to_string(n) + " bytes, have " +
                     std::to_string(remaining()));
    }
  }
  std::uint8_t u8() {
    need(1);
    return static_cast<std::uint8_t>(data[pos++]);
  }
  std::uint16_t u16() {
    need(2);
    const std::uint16_t v = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(static_cast<std::uint8_t>(data[pos])) |
        (static_cast<std::uint16_t>(static_cast<std::uint8_t>(data[pos + 1])) << 8));
    pos += 2;
    return v;
  }
  std::uint32_t u32() {
    need(4);
    const std::uint32_t v = ipc_read_u32_le(data + pos);
    pos += 4;
    return v;
  }
  std::uint64_t u64() {
    need(8);
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
      v |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(data[pos + i])) << (8 * i);
    }
    pos += 8;
    return v;
  }
  double f64() {
    const std::uint64_t bits = u64();
    double out;
    std::memcpy(&out, &bits, sizeof(double));
    return out;
  }
};

// One outbound block inside an IPC1 packet (block pointer is non-owning and
// only dereferenced during begin()'s synchronous packing).
struct IpcSendEntry {
  const compression::CompressedBlock* block = nullptr;
  std::uint64_t slab_offset = 0;  // valid for kIpcKindSlab
  std::uint8_t storage_kind = kIpcKindEmpty;
};

std::uint64_t ipc_entry_bytes(const IpcSendEntry& entry) {
  std::uint64_t bytes = compression::envelope_header_size(entry.block->meta) + 1;
  if (entry.storage_kind == kIpcKindSlab) bytes += 8;
  if (entry.storage_kind == kIpcKindInlineHost) bytes += entry.block->meta.payload_len;
  return bytes;
}

void ipc_write_envelope_header(std::vector<std::byte>& out,
                               const compression::CompressedBlock& block) {
  compression::validate_block_meta(block.meta);
  ipc_put_u64(out, block.id);
  out.push_back(static_cast<std::byte>(
      compression::representation_to_code(block.meta.representation)));
  ipc_put_u16(out, block.meta.format_version);
  ipc_put_u32(out, block.meta.amplitude_count);
  ipc_put_u32(out, block.meta.payload_len);
  out.push_back(static_cast<std::byte>(block.meta.scalar_type));
  if (std::holds_alternative<compression::RawParams>(block.meta.params) ||
      std::holds_alternative<compression::StructuralParams>(block.meta.params)) {
    // raw/structural have no parameters.
  } else if (const auto* stream = std::get_if<compression::InterleavedParams>(&block.meta.params)) {
    ipc_put_f64(out, stream->error_bound);
  } else if (const auto* real = std::get_if<compression::RealParams>(&block.meta.params)) {
    ipc_put_f64(out, real->error_bound);
  } else if (const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params)) {
    ipc_put_u64(out, alias->owner);
    ipc_put_u64(out, alias->parity);
    ipc_put_u32(out, alias->local_xor);
    out.push_back(static_cast<std::byte>(alias->phase));
  } else if (std::holds_alternative<compression::ZeroParams>(block.meta.params)) {
    // Exact zero marker has no parameters or payload.
  } else {
    throw_exchange("block representation has no IPC1 wire encoding");
  }
}

std::vector<std::byte> encode_ipc_packet(std::uint64_t slab_gen,
                                         const memory::IpcMemHandle& handle,
                                         std::uint64_t total_slab_bytes,
                                         const IpcSendEntry* entries, std::size_t count) {
  std::uint64_t exact_bytes = kIpcHeaderBytes;
  for (std::size_t i = 0; i < count; ++i) exact_bytes += ipc_entry_bytes(entries[i]);
  std::vector<std::byte> out;
  out.reserve(static_cast<std::size_t>(exact_bytes));
  ipc_put_u32(out, kIpcWireMagic);
  ipc_put_u16(out, kIpcWireVersion);
  ipc_put_u64(out, slab_gen);
  out.insert(out.end(), handle.bytes.begin(), handle.bytes.end());
  ipc_put_u64(out, total_slab_bytes);
  ipc_put_u32(out, static_cast<std::uint32_t>(count));
  for (std::size_t i = 0; i < count; ++i) {
    const IpcSendEntry& entry = entries[i];
    ipc_write_envelope_header(out, *entry.block);
    out.push_back(static_cast<std::byte>(entry.storage_kind));
    if (entry.storage_kind == kIpcKindSlab) {
      ipc_put_u64(out, entry.slab_offset);
    } else if (entry.storage_kind == kIpcKindInlineHost) {
      const std::byte* payload = memory::block_payload_read(*entry.block);
      out.insert(out.end(), payload, payload + entry.block->meta.payload_len);
    }
  }
  return out;
}

}  // namespace

struct MpiBlockExchange::State {
  ExchangeConfig cfg;
  int rank = 0;
  int size = 1;
  MPI_Comm comm = MPI_COMM_NULL;  // 会话专用通信域(构造时快照;NULL=未建立)
  bool op_open = false;           // 单槽:存在未完成操作
  bool poisoned = false;          // 曾有操作被放弃 → 拒绝后续 begin
  std::uint64_t round_seq = 0;    // 交换轮序号:四相轮转 wire/desc tag

  struct PeerSendSlab {
    void* ptr = nullptr;
    std::uint64_t capacity = 0;
    std::uint64_t generation = 0;
    memory::IpcMemHandle handle{};
    void* retired_ptr = nullptr;
    std::uint64_t retired_cap = 0;
  };
  struct RemoteIpcMap {
    void* ptr = nullptr;
    std::uint64_t generation = 0;
  };
  std::unordered_set<int> ipc_peers;
  std::uint64_t ipc_packets_sent = 0;
  std::map<int, PeerSendSlab> send_slabs;
  std::map<int, RemoteIpcMap> remote_maps;
  std::string ipc_ledger_key;
  // slab 物理容量(分配/释放/登记)统一经 MemoryManager 的
  // try_allocate_ipc_slab/release_ipc_slab(key = ipc_ledger_key),
  // 本地状态只保留指针/容量/代次,不再自行汇总台账。
  // 工作区预算逐操作显式传递(本交换器 cfg),不经任何全局绑定状态:
  // 多交换器共存时互不污染。
  ScratchBudget scratch_budget() const {
    return {cfg.device_memory_budget_mb, cfg.host_memory_budget_mb};
  }
};

// 单次交换持有发送/接收缓冲及 begin() 贴出的请求。提前取回接收块
// 不结束发送或释放交换槽；全部请求完成后才能 complete() 并复用。
struct MpiBlockExchange::Op : ExchangeOperation::Impl {
  struct Incoming {
    int src = 0;
    std::uint64_t length = 0;
    std::vector<std::byte> buffer;
    bool local = false;  // 自发包本地直达:无 MPI 状态,完成核对时跳过
  };

  MpiBlockExchange::State* ex = nullptr;  // 非拥有;交换器须存活至本操作完成或析构
  // submit 期本地校验失败原因(空 = 通过)。仅契约构建使用:正式构建的
  // 本地失败直接抛出,由 simulate() 执行区统一 Abort(不假设各 rank
  // 同点失败,不做就绪协调)。
  std::string error;
  // submit 产物:按目标端点分组的完整线格式消息(发送缓冲,请求完成
  // 前不得复用/释放 —— 生命周期规则)。
  std::vector<std::pair<int, std::vector<std::byte>>> outbound_packets;
  // 协商得到的期望接收包(源端点,长度)与接收缓冲。
  std::vector<Incoming> incoming;
  // ④:贴出的请求(Irecv/Isend);posted_ 且 !requests_done_ 时在途。
  std::vector<MPI_Request> requests;
  std::vector<MPI_Status> statuses_;  // 仅契约构建填充
  // Posted MPI segments in request order (receives first, then sends);
  // each segment is one MPI call against a slice of a packet buffer.
  struct Segment {
    bool incoming = true;
    std::size_t index = 0;
    std::uint64_t offset = 0;
    int length = 0;
  };
  std::vector<Segment> segments_;
  bool posted_ = false;
  bool requests_done_ = false;
  int ipc_ack_tag = 15;
  std::vector<int> ipc_sent_peers;  // sorted, deduplicated peers sent IPC1 packets this round
  // 本轮扩容的发送 slab 回滚记录:若本轮打包失败或契约构建协同 failed-clean
  // (尚无任何对端进入 unpack 打开新 handle),释放新 slab 并还原旧 slab,
  // 避免 retired_ptr 永久残留导致显存泄漏及对端 IPC 永久禁用。
  struct GrownSlabRollback {
    int dst = -1;
    void* old_ptr = nullptr;
    std::uint64_t old_cap = 0;
    std::uint64_t old_gen = 0;
    memory::IpcMemHandle old_handle{};
    void* new_ptr = nullptr;
    std::uint64_t new_cap = 0;
  };
  std::vector<GrownSlabRollback> grown_slabs;

  void rollback_grown_slabs() noexcept {
    if (grown_slabs.empty() || ex == nullptr || ex->cfg.device_id < 0) {
      grown_slabs.clear();
      return;
    }
    auto& manager = memory::MemoryManager::instance();
    if (auto* alloc = manager.device_allocator(ex->cfg.device_id)) {
      try {
        alloc->sync_copy_stream();
      } catch (...) {
      }
    }
    for (const auto& g : grown_slabs) {
      try {
        if (g.new_ptr != nullptr) {
          manager.release_ipc_slab(ex->cfg.device_id, ex->ipc_ledger_key, g.new_cap,
                                   g.new_ptr);
        }
      } catch (...) {
      }
      auto it = ex->send_slabs.find(g.dst);
      if (it != ex->send_slabs.end()) {
        it->second.ptr = g.old_ptr;
        it->second.capacity = g.old_cap;
        it->second.generation = g.old_gen;
        it->second.handle = g.old_handle;
        it->second.retired_ptr = nullptr;
        it->second.retired_cap = 0;
      }
    }
    grown_slabs.clear();
  }

  bool complete_may_block() const override {
    if constexpr (kContractChecks) return ex != nullptr && ex->size > 1;
    return !ipc_sent_peers.empty();
  }

  std::string ledger_key = "exchange:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
  ~Op() override {
    memory::MemoryManager::instance().note_external_host_usage(ledger_key, 0);
  }
  void report_ledger() {
    std::uint64_t bytes = 0;
    for (const auto& packet : outbound_packets) bytes += packet.second.capacity();
    for (const auto& in : incoming) bytes += in.buffer.capacity();
    bytes += requests.capacity() * sizeof(MPI_Request) + statuses_.capacity() * sizeof(MPI_Status) +
             segments_.capacity() * sizeof(Segment);
    memory::MemoryManager::instance().note_external_host_usage(ledger_key, bytes);
  }

  // 保护区失败 → 作业级失败(先诊断后中止;绝不带在途请求展开)。
  [[noreturn]] void fail_job(const char* what) {
    std::fprintf(stderr, "[rank %d] compqsim: exchange protected region failure: %s\n",
                 ex->rank, what);
    std::fflush(stderr);
    session_abort(42);
  }

  std::vector<compression::CompressedBlock> complete() override {
    if (finished) {
      throw std::invalid_argument("compqsim: exchange: rank " + std::to_string(ex->rank) +
                                  " complete() called twice on the same exchange operation");
    }
    if constexpr (kContractChecks) {
      // ③ 集体确认全体就绪:任一端点失败 → 全体协同抛出(本端带因,
      // 无因报 peer),不留未匹配请求。R==1 的 fast path 也必须先过就绪
      // 确认(submit 期的本地校验失败同样要在此暴露)。正式构建不执行
      // 本确认(诊断通信不进入正式路径;失败一律经执行区 Abort)。
      if (!allreduce_and(error.empty())) {
        const std::string reason =
            error.empty() ? std::string("peer rank failed exchange validation") : error;
        error.clear();
        // ④:请求已由 begin() 贴出(错误在就绪确认才全体可见)。打包失败
        // 端只贴接收、发送描述为零,仍与对端发送对称匹配;全体在同一
        // 就绪点进入本分支排干后方可释放缓冲。
        if (posted_ && !requests.empty()) {
          const int rc =
              MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                          MPI_STATUSES_IGNORE);
          if (rc != MPI_SUCCESS) {
            fail_job("MPI_Waitall failed while draining a failed-clean exchange");
          }
          requests_done_ = true;
        }
        requests.clear();
        posted_ = false;
        outbound_packets.clear();
        incoming.clear();
        rollback_grown_slabs();
        report_ledger();
        finish_clean();  // 协同失败(请求已排干):槽位释放、可复用
        throw_exchange(reason);
      }
    }

    // R == 1 fast path:self 消息直接内存移动(同一实现的内部捷径,非第二
    // 路径;仍走完整线格式解析,保持与多 rank 一致的校验与设备驻留策略)。
    if (ex->size == 1) {
      auto& manager = memory::MemoryManager::instance();
      memory::DeviceAllocator* alloc =
          (ex->cfg.device_id >= 0) ? manager.device_allocator(ex->cfg.device_id) : nullptr;
      std::vector<compression::CompressedBlock> received;
      for (auto& entry : outbound_packets) {
        const auto& packet = entry.second;  // entry.first 恒 0(size == 1 时 dst < size)
        std::vector<compression::CompressedBlock> blocks =
            (ex->cfg.device_id >= 0 && alloc != nullptr)
                ? decode_message_to_tier(packet.data(), packet.size(), ex->cfg.device_id,
                                         ex->cfg.device_memory_budget_mb,
                                         ex->cfg.host_memory_budget_mb)
                : decode_message(packet.data(), packet.size());
        received.insert(received.end(), std::make_move_iterator(blocks.begin()),
                        std::make_move_iterator(blocks.end()));
      }
      outbound_packets.clear();
      incoming.clear();
      report_ledger();
      finish_clean();
      return received;
    }

    // ---- ④:请求已由 begin() 贴出;此处轮询至完成(驱动可在计算推进
    // 循环内穿插 poll() 实现重叠;本方法语义不变)。纯等待循环 → 有界
    // 退避让出核(多 rank 同节点密度下避免与其它 rank 的主机侧工作互
    // 相争抢)。完成前的任何 MPI 错误一律经作业级失败入口中止,不返回、
    // 不释放缓冲。----
    SpinBackoff backoff;
    while (!poll()) {
      backoff.pause();
    }
    return finish_and_unpack();
  }

  // 非阻塞推进:MPI_Testall(全部完成 → true 一次;未完成 → false)。
  // MPI 错误 → 作业级失败(可能仍有 pending 请求)。
  bool poll() override {
    if (!posted_ || requests_done_ || requests.empty()) {
      return true;
    }
    int flag = 0;
    const int rc =
        MPI_Testall(static_cast<int>(requests.size()), requests.data(), &flag,
                    kContractChecks ? statuses_.data() : MPI_STATUSES_IGNORE);
    if (rc != MPI_SUCCESS) {
      fail_job("MPI_Testall failed (requests may still be pending)");
    }
    if (flag == 0) {
      return false;
    }
    requests_done_ = true;
    return true;
  }

  std::vector<compression::CompressedBlock> unpack_received() {
    std::vector<compression::CompressedBlock> received;
    if constexpr (kContractChecks) {
      // 防御:实际到达字节数必须与协商长度一致(不依赖 decode 侧的
      // 间接症状)。大包按分片到达,逐分片核对后按包汇总。
      std::vector<std::uint64_t> arrived(incoming.size(), 0);
      for (std::size_t si = 0; si < segments_.size(); ++si) {
        const auto& segment = segments_[si];
        if (!segment.incoming) continue;
        int actual = 0;
        if (MPI_Get_count(&statuses_[si], MPI_BYTE, &actual) != MPI_SUCCESS ||
            actual != segment.length) {
          throw_exchange("received segment of " + std::to_string(actual) +
                         " bytes from rank " +
                         std::to_string(incoming[segment.index].src) +
                         ", negotiated segment " + std::to_string(segment.length));
        }
        arrived[segment.index] += static_cast<std::uint64_t>(actual);
      }
      for (std::size_t i = 0; i < incoming.size(); ++i) {
        if (incoming[i].local) continue;
        if (arrived[i] != incoming[i].length) {
          throw_exchange("received " + std::to_string(arrived[i]) + " bytes from rank " +
                         std::to_string(incoming[i].src) + ", negotiated " +
                         std::to_string(incoming[i].length));
        }
      }
    }
    // 解包(按源端点升序、源内保持发送序 —— incoming 已按 (src, 序) 排列)。
    auto& manager = memory::MemoryManager::instance();
    memory::DeviceAllocator* alloc =
        (ex->cfg.device_id >= 0) ? manager.device_allocator(ex->cfg.device_id) : nullptr;

    // Post 1-byte ack receives for peers we sent IPC1 packets to this round
    // before doing any local scatter work.
    std::vector<MPI_Request> ack_reqs;
    std::vector<std::byte> ack_rx_buf(ipc_sent_peers.size());
    ack_reqs.reserve(ipc_sent_peers.size() + incoming.size() + ipc_sent_peers.size());
    for (std::size_t i = 0; i < ipc_sent_peers.size(); ++i) {
      MPI_Request req = MPI_REQUEST_NULL;
      if (MPI_Irecv(&ack_rx_buf[i], 1, MPI_BYTE, ipc_sent_peers[i], ipc_ack_tag, ex->comm,
                    &req) != MPI_SUCCESS) {
        fail_job("MPI_Irecv failed while posting IPC ack");
      }
      ack_reqs.push_back(req);
    }

    std::vector<int> ipc_sources_to_ack;
    bool any_ipc_scatter = false;
    bool has_incoming_ipc = false;
    for (const Incoming& in : incoming) {
      if (in.buffer.size() >= 4 && ipc_read_u32_le(in.buffer.data()) == kIpcWireMagic) {
        has_incoming_ipc = true;
        break;
      }
    }
    bool ack_wait_done = false;
    try {
      for (Incoming& in : incoming) {
        if (in.buffer.size() < 4 || ipc_read_u32_le(in.buffer.data()) != kIpcWireMagic) {
          std::vector<compression::CompressedBlock> blocks;
          if (ex->cfg.device_id >= 0 && alloc != nullptr) {
            blocks = decode_message_to_tier(in.buffer.data(), in.buffer.size(),
                                            ex->cfg.device_id,
                                            ex->cfg.device_memory_budget_mb,
                                            ex->cfg.host_memory_budget_mb);
          } else {
            blocks = decode_message(in.buffer.data(), in.buffer.size());
          }
          received.insert(received.end(), std::make_move_iterator(blocks.begin()),
                          std::make_move_iterator(blocks.end()));
          continue;
        }

        IpcReader r{in.buffer.data(), in.buffer.size()};
        const std::uint32_t magic = r.u32();
        const std::uint16_t version = r.u16();
        const std::uint64_t slab_gen = r.u64();
        r.need(64);
        memory::IpcMemHandle handle{};
        std::memcpy(handle.bytes.data(), in.buffer.data() + r.pos, 64);
        r.pos += 64;
        const std::uint64_t total_slab_bytes = r.u64();
        const std::uint32_t block_count = r.u32();
        if (magic != kIpcWireMagic || version != kIpcWireVersion) {
          throw_exchange("malformed IPC1 packet: bad magic or version");
        }
        if (alloc == nullptr || !alloc->supports_ipc()) {
          throw_exchange("received IPC1 packet but local device IPC is unavailable");
        }
        auto& rmap = ex->remote_maps[in.src];
        if (rmap.ptr == nullptr || rmap.generation != slab_gen) {
          if (rmap.ptr != nullptr) {
            alloc->close_ipc_buffer(rmap.ptr);
            rmap.ptr = nullptr;
          }
          rmap.ptr = alloc->open_ipc_buffer(handle);
          rmap.generation = slab_gen;
        }

        std::vector<compression::CompressedBlock> pkt_blocks;
        pkt_blocks.reserve(block_count);
        std::vector<memory::ScatterItem> dev_scatter_items;
        std::vector<memory::ScatterItem> inline_h2d_items;
        struct HostSpill {
          std::size_t block_index;
          std::uint64_t slab_offset;
          std::uint32_t payload_len;
        };
        std::vector<HostSpill> host_spill_items;
        for (std::uint32_t bi = 0; bi < block_count; ++bi) {
          compression::CompressedBlock block;
          block.id = r.u64();
          const std::uint8_t codec_code = r.u8();
          block.meta.representation = compression::representation_from_code(codec_code);
          block.meta.format_version = r.u16();
          if (block.meta.format_version != compression::kFormatVersion) {
            throw_exchange("malformed IPC1 packet: unsupported block format version " +
                           std::to_string(block.meta.format_version));
          }
          block.meta.amplitude_count = r.u32();
          block.meta.payload_len = r.u32();
          block.meta.scalar_type = static_cast<compression::ScalarType>(r.u8());
          if (block.meta.representation == compression::Representation::kRaw) {
            block.meta.params = compression::RawParams{};
          } else if (block.meta.representation == compression::Representation::kStructural) {
            block.meta.params = compression::StructuralParams{};
          } else if (block.meta.representation == compression::Representation::kZero) {
            block.meta.params = compression::ZeroParams{};
          } else if (block.meta.representation == compression::Representation::kQuantized) {
            block.meta.params = compression::InterleavedParams{r.f64()};
          } else if (block.meta.representation == compression::Representation::kReal) {
            block.meta.params = compression::RealParams{r.f64()};
          } else if (block.meta.representation == compression::Representation::kAlias) {
            compression::OrbitAliasParams alias;
            alias.owner = r.u64();
            alias.parity = r.u64();
            alias.local_xor = r.u32();
            alias.phase = r.u8();
            block.meta.params = alias;
          } else {
            throw_exchange("malformed IPC1 packet: unsupported payload layout");
          }
          compression::validate_block_meta(block.meta);
          const std::uint8_t storage_kind = r.u8();
          const std::uint32_t payload_len = block.meta.payload_len;
          if (storage_kind == kIpcKindEmpty) {
            if (payload_len != 0) {
              throw_exchange("malformed IPC1 packet: empty entry with payload");
            }
          } else if (storage_kind == kIpcKindSlab) {
            const std::uint64_t slab_offset = r.u64();
            if (payload_len == 0 || slab_offset % 16 != 0 ||
                slab_offset > total_slab_bytes ||
                payload_len > total_slab_bytes - slab_offset) {
              throw_exchange("malformed IPC1 packet: slab entry out of bounds");
            }
            // 临时接收块不投机分页(remaining=1),避免钉死多槽页挤压后续块。
            auto handle_dev = manager.try_allocate_device(payload_len, ex->cfg.device_id,
                                                          ex->cfg.device_memory_budget_mb, 1);
            if (!handle_dev.null()) {
              block.payload = handle_dev;
              dev_scatter_items.push_back(memory::ScatterItem{
                  manager.device_write(block.payload, payload_len), slab_offset, payload_len});
            } else {
              block.payload = manager.allocate_payload(payload_len);
              host_spill_items.push_back(
                  HostSpill{pkt_blocks.size(), slab_offset, payload_len});
            }
          } else if (storage_kind == kIpcKindInlineHost) {
            if (payload_len == 0 || r.remaining() < payload_len) {
              throw_exchange("malformed IPC1 packet: inline entry out of bounds");
            }
            const std::byte* inline_ptr = in.buffer.data() + r.pos;
            compression::validate_host_block_payload(block.meta, inline_ptr, payload_len);
            auto handle_dev = manager.try_allocate_device(payload_len, ex->cfg.device_id,
                                                          ex->cfg.device_memory_budget_mb, 1);
            if (!handle_dev.null()) {
              block.payload = handle_dev;
              inline_h2d_items.push_back(memory::ScatterItem{
                  manager.device_write(block.payload, payload_len), r.pos, payload_len});
            } else {
              block.payload = manager.allocate_payload(payload_len);
              std::memcpy(manager.host_write(block.payload, payload_len), inline_ptr,
                          payload_len);
            }
            r.pos += payload_len;
          } else {
            throw_exchange("malformed IPC1 packet: unknown storage kind " +
                           std::to_string(storage_kind));
          }
          pkt_blocks.push_back(std::move(block));
        }
        if (r.remaining() != 0) {
          throw_exchange("malformed IPC1 packet: trailing bytes");
        }
        if (!dev_scatter_items.empty()) {
          alloc->scatter_d2d(rmap.ptr, dev_scatter_items.data(),
                             dev_scatter_items.size(), /*remote_slab=*/true,
                             ex->scratch_budget());
          any_ipc_scatter = true;
        }
        for (const HostSpill& spill : host_spill_items) {
          const std::byte* src_ptr =
              static_cast<const std::byte*>(rmap.ptr) + spill.slab_offset;
          std::byte* dst_ptr =
              manager.host_write(pkt_blocks[spill.block_index].payload, spill.payload_len);
          const memory::GatherItem spill_item{src_ptr, 0, spill.payload_len};
          alloc->gather_d2h_batch(dst_ptr, &spill_item, 1, ex->scratch_budget());
          compression::validate_host_block_payload(
              pkt_blocks[spill.block_index].meta,
              manager.host_read(pkt_blocks[spill.block_index].payload, spill.payload_len),
              spill.payload_len);
        }
        if (!inline_h2d_items.empty()) {
          alloc->scatter_h2d_batch(in.buffer.data(), inline_h2d_items.data(),
                                   inline_h2d_items.size(), ex->scratch_budget());
        }
        received.insert(received.end(), std::make_move_iterator(pkt_blocks.begin()),
                        std::make_move_iterator(pkt_blocks.end()));
        // incoming is sorted by src, so same-src packets are consecutive.
        if (ipc_sources_to_ack.empty() || ipc_sources_to_ack.back() != in.src) {
          ipc_sources_to_ack.push_back(in.src);
        }
      }

      // Wait for all peer IPC reads to finish, then exchange 1-byte acks.
      if (any_ipc_scatter && alloc != nullptr) alloc->sync_copy_stream();
      static constexpr std::byte kAckByte{1};
      for (int src : ipc_sources_to_ack) {
        MPI_Request req = MPI_REQUEST_NULL;
        if (MPI_Isend(const_cast<std::byte*>(&kAckByte), 1, MPI_BYTE, src, ipc_ack_tag,
                      ex->comm, &req) != MPI_SUCCESS) {
          fail_job("MPI_Isend failed while sending IPC ack");
        }
        ack_reqs.push_back(req);
      }
      if (!ack_reqs.empty()) {
        if (MPI_Waitall(static_cast<int>(ack_reqs.size()), ack_reqs.data(),
                        MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
          fail_job("MPI_Waitall failed while waiting for IPC acks");
        }
      }
      ack_wait_done = true;

      // Retired slabs are free only now: every peer has acked that its scatter
      // (and sync_copy_stream above) finished reading the previous generation.
      // 释放经 MemoryManager 同步注销登记(物理释放与台账同一出口)。
      for (int dst : ipc_sent_peers) {
        auto it = ex->send_slabs.find(dst);
        if (it != ex->send_slabs.end() && it->second.retired_ptr != nullptr) {
          memory::MemoryManager::instance().release_ipc_slab(
              ex->cfg.device_id, ex->ipc_ledger_key, it->second.retired_cap,
              it->second.retired_ptr);
          it->second.retired_ptr = nullptr;
          it->second.retired_cap = 0;
        }
      }
    } catch (...) {
      // Ack requests may be in flight (or a peer may be waiting for our ack):
      // unwinding with dangling MPI state is unrecoverable, matching the
      // protected-region state machine. Plain wire-only failures (no acks
      // posted, no incoming IPC packet) keep the failed-clean rethrow.
      if (!ack_wait_done && (!ack_reqs.empty() || has_incoming_ipc)) {
        fail_job("exception during IPC unpack with ack requests in flight");
      }
      throw;
    }
    grown_slabs.clear();
    return received;
  }

  // Wait/Test 全部完成后的解包(failed-clean:轮计数关闭、槽位释放)。
  std::vector<compression::CompressedBlock> finish_and_unpack() {
    std::vector<compression::CompressedBlock> received;
    try {
      received = unpack_received();
    } catch (...) {
      finish_clean();
      throw;
    }
    // 发送缓冲请求完成后方可复用/释放(生命周期规则)。
    outbound_packets.clear();
    incoming.clear();
    report_ledger();
    requests.clear();
    posted_ = false;
    finish_clean();
    return received;
  }

  // 干净退出(成功 / 协同失败 / 请求全清后的协议失败):轮计数关闭、
  // 槽位释放、标记完成(析构不再干预)。
  void finish_clean() {
    finished = true;
    ex->op_open = false;
    detail::note_exchange_round_closed();
  }

  void abandon() override {
    // 仅异常展开路径到达(正常控制流不得丢弃 pending 操作)。
    // ④状态机:请求已在 begin() 贴出且未全部完成 → 本地清理不再可能
    //(在途 MPI 请求与接收缓冲不可弃管)—— 诊断后经作业级失败入口
    // 中止,不静默、不带在途请求展开。贴出前(协商/打包阶段失败)保持
    // 原路径:毒化 + 计数兜底 + 契约诊断,允许随后进入作业级失败。
    if (posted_ && !requests_done_ && !requests.empty()) {
      std::fprintf(stderr,
                   "[rank %d] compqsim: exchange operation abandoned with posted "
                   "requests (job-level abort; local cleanup impossible)\n",
                   ex->rank);
      std::fflush(stderr);
      fail_job("abandoned exchange operation with in-flight MPI requests");
    }
    ex->poisoned = true;
    ex->op_open = false;
    detail::note_exchange_round_closed();
    if constexpr (kContractChecks) {
      std::fprintf(stderr,
                   "[rank %d] compqsim: exchange operation abandoned without complete()"
                   " (a job-level failure path must follow)\n",
                   ex->rank);
      std::fflush(stderr);
    }
    finished = true;
    outbound_packets.clear();
    incoming.clear();
    report_ledger();
    requests.clear();
    posted_ = false;
  }
};

MpiBlockExchange::MpiBlockExchange(ExchangeConfig cfg) : st_(new State) {
  st_->cfg = std::move(cfg);
  if (!execution_session_active()) {
    throw_exchange("requires an active execution session");
  }
  const ExecutionSessionInfo info = execution_session_info();
  st_->rank = info.rank;
  st_->size = info.size;
  st_->comm = detail::session_comm();
  st_->ipc_ledger_key =
      "exchange:ipc_slabs:" + std::to_string(reinterpret_cast<std::uintptr_t>(st_.get()));

  // Node-local IPC peer discovery (SHARED comm via local_allgather_u64).
  // Participation must be uniform across node ranks: gate only on global
  // (size > 1 && enable_device_ipc) and pack has_ipc=0 when local device/
  // allocator is absent. Round 1 exchanges physical PCI hashes; Round 2
  // exchanges each receiver's verified P2P read mask (receiver -> sender),
  // eliminating both process-local device_id assumptions and asymmetric-link
  // direction mismatches.
  if (st_->size > 1 && st_->cfg.enable_device_ipc) {
    memory::DeviceAllocator* alloc =
        (st_->cfg.device_id >= 0)
            ? memory::MemoryManager::instance().device_allocator(st_->cfg.device_id)
            : nullptr;
    const bool has_ipc = alloc != nullptr && alloc->supports_ipc();
    const std::uint32_t my_pci = has_ipc ? alloc->physical_id_hash() : 0u;
    const std::uint64_t my_info =
        (has_ipc ? (std::uint64_t{1} << 63) : std::uint64_t{0}) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(st_->rank)) << 32) |
        static_cast<std::uint64_t>(my_pci);
    const std::vector<std::uint64_t> node_info = local_allgather_u64(my_info);
    std::size_t my_local_slot = node_info.size();
    std::uint64_t my_can_read_mask = 0;
    for (std::size_t i = 0; i < node_info.size(); ++i) {
      const bool peer_has_ipc = (node_info[i] >> 63) != 0;
      const int peer_rank =
          static_cast<int>((node_info[i] >> 32) & 0x7FFFFFFFull);
      const std::uint32_t peer_pci = static_cast<std::uint32_t>(node_info[i]);
      if (peer_rank == st_->rank) {
        my_local_slot = i;
        continue;
      }
      if (has_ipc && peer_has_ipc && i < 64 && peer_pci != my_pci &&
          alloc->can_access_peer_pci(peer_pci)) {
        my_can_read_mask |= (std::uint64_t{1} << i);
      }
    }
    const std::vector<std::uint64_t> node_can_read = local_allgather_u64(my_can_read_mask);
    if (has_ipc && my_local_slot < 64) {
      const std::uint64_t my_bit = std::uint64_t{1} << my_local_slot;
      for (std::size_t i = 0; i < node_info.size() && i < node_can_read.size(); ++i) {
        const bool peer_has_ipc = (node_info[i] >> 63) != 0;
        const int peer_rank =
            static_cast<int>((node_info[i] >> 32) & 0x7FFFFFFFull);
        if (peer_has_ipc && peer_rank != st_->rank && (node_can_read[i] & my_bit) != 0) {
          st_->ipc_peers.insert(peer_rank);
        }
      }
    }
  }
}

MpiBlockExchange::~MpiBlockExchange() {
  // Never throw: slab teardown runs during stack unwinding as well.
  try {
    if (st_ && st_->cfg.device_id >= 0) {
      auto* alloc = memory::MemoryManager::instance().device_allocator(st_->cfg.device_id);
      if (alloc != nullptr) {
        try {
          alloc->sync_copy_stream();
        } catch (...) {
        }
        for (auto& [peer, rmap] : st_->remote_maps) {
          (void)peer;
          if (rmap.ptr != nullptr) alloc->close_ipc_buffer(rmap.ptr);
        }
        for (auto& [peer, slab] : st_->send_slabs) {
          (void)peer;
          try {
            if (slab.ptr != nullptr)
              memory::MemoryManager::instance().release_ipc_slab(
                  st_->cfg.device_id, st_->ipc_ledger_key, slab.capacity, slab.ptr);
          } catch (...) {
          }
          try {
            if (slab.retired_ptr != nullptr)
              memory::MemoryManager::instance().release_ipc_slab(
                  st_->cfg.device_id, st_->ipc_ledger_key, slab.retired_cap,
                  slab.retired_ptr);
          } catch (...) {
          }
        }
      }
    }
  } catch (...) {
  }
}

int MpiBlockExchange::rank() const { return st_->rank; }
int MpiBlockExchange::size() const { return st_->size; }
std::size_t MpiBlockExchange::ipc_peer_count() const { return st_->ipc_peers.size(); }
bool MpiBlockExchange::has_ipc_peer(int rank) const {
  return st_->ipc_peers.count(rank) > 0;
}
std::uint64_t MpiBlockExchange::ipc_packets_sent() const { return st_->ipc_packets_sent; }

ExchangeOperation MpiBlockExchange::begin(std::vector<OutboundBlocks> outbound) {
  if (st_->op_open) {
    throw_exchange("rank " + std::to_string(st_->rank) +
                   " began a second exchange while an operation is pending");
  }
  if (st_->poisoned) {
    throw_exchange("rank " + std::to_string(st_->rank) +
                   "'s exchange was poisoned by an abandoned operation"
                   " (a job-level failure path must follow)");
  }
  st_->op_open = true;
  // 交换轮自此开启(含契约构建延迟失败路径);complete/放弃关闭。
  detail::note_exchange_round_open();

  auto op = std::make_unique<Op>();
  op->ex = st_.get();

  // Empty singleton rounds still own the slot until complete() or abandon().
  if (st_->size == 1 && outbound.empty()) {
    return ExchangeOperation::make(std::move(op));
  }

  // 打包(dst 越界守卫两构建都保留,单分支轻量守卫;契约构建的本地失败
  // —— 含打包抛错与超界遍历 —— 延迟到就绪确认协同失败,正式构建直接
  // 抛出链,由执行区统一 Abort)。
  // 稀疏按目标分组(仅本轮实际目标建项;map 序即目标 rank 升序)。
  std::map<int, std::vector<std::vector<std::byte>>> per_dst;
  memory::DeviceAllocator* alloc =
      (st_->cfg.device_id >= 0)
          ? memory::MemoryManager::instance().device_allocator(st_->cfg.device_id)
          : nullptr;
  bool any_ipc_gather = false;
  std::uint64_t staged_host_bytes = 0;
  std::uint64_t round_ipc_packets = 0;
  const auto pack_all = [&]() {
    // Group raw block pointers by dst first, preserving exact send order
    // across duplicate OutboundBlocks entries for the same dst (append,
    // never overwrite — same delivery semantics as before).
    std::map<int, std::vector<const compression::CompressedBlock*>> per_dst_blocks;
    for (OutboundBlocks& out : outbound) {
      if (out.dst < 0 || out.dst >= st_->size) {
        throw_exchange("outbound dst " + std::to_string(out.dst) + " out of range");
      }
      auto& dst_blocks = per_dst_blocks[out.dst];
      dst_blocks.insert(dst_blocks.end(), out.blocks.begin(), out.blocks.end());
    }
    auto& manager = memory::MemoryManager::instance();
    const auto note_staged = [&](const std::vector<std::vector<std::byte>>& pkts) {
      for (const auto& p : pkts) staged_host_bytes += p.capacity();
      manager.note_external_host_usage(op->ledger_key, staged_host_bytes);
    };
    for (auto& [dst, blocks] : per_dst_blocks) {
      if (blocks.empty()) continue;
      bool has_device_block = false;
      for (const auto* block : blocks) {
        if (block->meta.payload_len > 0 && block->payload.tier == MemoryTier::kDevice) {
          has_device_block = true;
          break;
        }
      }
      // BufferHandle carries no device_id, so per-block device identity cannot
      // be checked here; held blocks live on this rank's bound device by the
      // existing allocation invariant, and the gather below uses that device's
      // allocator (cfg.device_id). Eligibility is therefore allocator-level.
      bool use_ipc = has_device_block && alloc != nullptr && alloc->supports_ipc() &&
                     st_->size > 1 && dst != st_->rank && st_->ipc_peers.count(dst) > 0;
      if (use_ipc) {
        const auto slab_it = st_->send_slabs.find(dst);
        if (slab_it != st_->send_slabs.end() && slab_it->second.retired_ptr != nullptr) {
          // A previous round failed clean before its ack freed the retired
          // slab; stay on the wire path rather than overwriting it.
          use_ipc = false;
        }
      }
      if (use_ipc) {
        std::vector<IpcSendEntry> entries;
        entries.reserve(blocks.size());
        std::vector<memory::GatherItem> gather_items;
        std::uint64_t total_slab_bytes = 0;
        for (const auto* block : blocks) {
          if (block->meta.payload_len == 0) {
            entries.push_back(IpcSendEntry{block, 0, kIpcKindEmpty});
          } else if (block->payload.tier == MemoryTier::kDevice) {
            const std::uint64_t slab_offset = total_slab_bytes;
            entries.push_back(IpcSendEntry{block, slab_offset, kIpcKindSlab});
            gather_items.push_back(memory::GatherItem{manager.device_read(block->payload),
                                                      slab_offset, block->meta.payload_len});
            total_slab_bytes += ipc_align16(block->meta.payload_len);
          } else {
            entries.push_back(IpcSendEntry{block, 0, kIpcKindInlineHost});
          }
        }
        auto& slab = st_->send_slabs[dst];
        const std::size_t meta_bytes = gather_items.size() * sizeof(memory::GatherItem);
        if (slab.capacity >= total_slab_bytes &&
            !manager.admit_ipc_scratch(st_->cfg.device_id, st_->scratch_budget(),
                                       meta_bytes)) {
          // slab 复用不等于工作区够用:大条目数轮的 gather meta 可能需
          // 扩容。提交 gather 前预检本轮峰值,不足即回落 wire —— gather
          // 中途不得因 meta 扩容抛错留下半开交换轮。
          use_ipc = false;
        }
        bool grew_this_dst = false;
        if (use_ipc && slab.capacity < total_slab_bytes) {
          const std::uint64_t desired_cap =
              total_slab_bytes > kMaxDoublingSlabBytes
                  ? total_slab_bytes
                  : std::max({total_slab_bytes, slab.capacity * 2, kMinIpcSlabBytes});
          // slab 预算检查、峰值共存与登记统一在 MemoryManager:当前占用
          // 已含旧 slab(扩容后转 retired 至 ACK 返回)与其他 peer 台账,
          // 并预留本轮发送侧 gather meta 扩容峰值。拒绝返回空指针 ——
          // 本轮该目标回落普通 wire 路径,禁止先分配再事后登记超预算。
          std::uint64_t cap_out = 0;
          memory::IpcMemHandle new_handle{};
          void* new_ptr = manager.try_allocate_ipc_slab(
              st_->cfg.device_id, st_->scratch_budget(), st_->ipc_ledger_key,
              total_slab_bytes, desired_cap, meta_bytes, cap_out, new_handle);
          if (new_ptr == nullptr) {
            use_ipc = false;
          } else {
            op->grown_slabs.push_back(Op::GrownSlabRollback{
                dst, slab.ptr, slab.capacity, slab.generation, slab.handle, new_ptr, cap_out});
            grew_this_dst = true;
            if (slab.ptr != nullptr) {
              slab.retired_ptr = slab.ptr;
              slab.retired_cap = slab.capacity;
            }
            slab.ptr = new_ptr;
            slab.capacity = cap_out;
            ++slab.generation;
            slab.handle = new_handle;
          }
        }
        if (use_ipc) {
          try {
            alloc->gather_d2d(slab.ptr, gather_items.data(), gather_items.size(),
                              st_->scratch_budget());
          } catch (const memory::DeviceOOMError&) {
            // Auto-budget 下驱动页对齐可能导致 fresh hipMemGetInfo 余量略低于
            // 预检值:若 gather meta 扩容被拒,回滚本目标刚扩的新 slab 并优雅回落 wire。
            if (grew_this_dst) {
              const auto g = op->grown_slabs.back();
              op->grown_slabs.pop_back();
              manager.release_ipc_slab(st_->cfg.device_id, st_->ipc_ledger_key, g.new_cap,
                                       g.new_ptr);
              slab.ptr = g.old_ptr;
              slab.capacity = g.old_cap;
              slab.generation = g.old_gen;
              slab.handle = g.old_handle;
              slab.retired_ptr = nullptr;
              slab.retired_cap = 0;
            }
            use_ipc = false;
          }
        }
        if (use_ipc) {
          any_ipc_gather = true;
          // Every packet for dst carries the same (generation, handle, total).
          std::vector<std::vector<std::byte>> ipc_packets;
          std::vector<IpcSendEntry> batch;
          std::uint64_t batch_bytes = kIpcHeaderBytes;
          const auto flush_ipc = [&]() {
            if (!batch.empty()) {
              ipc_packets.push_back(encode_ipc_packet(slab.generation, slab.handle,
                                                      total_slab_bytes, batch.data(),
                                                      batch.size()));
              batch.clear();
              batch_bytes = kIpcHeaderBytes;
            }
          };
          for (const IpcSendEntry& entry : entries) {
            const std::uint64_t entry_bytes = ipc_entry_bytes(entry);
            if (entry_bytes + kIpcHeaderBytes > st_->cfg.packing.max_message_bytes) {
              flush_ipc();
              ipc_packets.push_back(encode_ipc_packet(slab.generation, slab.handle,
                                                      total_slab_bytes, &entry, 1));
              continue;
            }
            if (!batch.empty() &&
                (batch.size() >= st_->cfg.packing.max_blocks_per_message ||
                 batch_bytes + entry_bytes > st_->cfg.packing.max_message_bytes)) {
              flush_ipc();
            }
            batch.push_back(entry);
            batch_bytes += entry_bytes;
          }
          flush_ipc();
          round_ipc_packets += ipc_packets.size();
          note_staged(ipc_packets);
          auto& dst_packets = per_dst[dst];
          dst_packets.insert(dst_packets.end(), std::make_move_iterator(ipc_packets.begin()),
                             std::make_move_iterator(ipc_packets.end()));
          op->ipc_sent_peers.push_back(dst);
          continue;
        }
      }
      auto packets = pack_blocks(blocks, st_->cfg.packing, st_->scratch_budget());
      if (packets.empty()) continue;
      note_staged(packets);
      auto& dst_packets = per_dst[dst];
      dst_packets.insert(dst_packets.end(), std::make_move_iterator(packets.begin()),
                         std::make_move_iterator(packets.end()));
    }
    if constexpr (kContractChecks) {
      if (st_->cfg.message_bound != 0) {
        for (const auto& [dst, packets] : per_dst) {
          for (const auto& packet : packets) {
            if (packet.size() > st_->cfg.message_bound) {
              throw_exchange("packet to rank " + std::to_string(dst) + " of " +
                             std::to_string(packet.size()) +
                             " bytes exceeds message bound " +
                             std::to_string(st_->cfg.message_bound));
            }
          }
        }
      }
    }
  };
  bool pack_error = false;
  if constexpr (kContractChecks) {
    try {
      pack_all();
    } catch (const std::exception& e) {
      op->error = e.what();
      pack_error = true;
    }
  } else {
    try {
      pack_all();
    } catch (...) {
      op->rollback_grown_slabs();
      throw;
    }
  }
  // IPC gathers are stream-ordered on the copy stream: receivers must not
  // read a slab before its gather completes, so sync before any MPI post
  // (descriptor or wire) below — also on the contract pack-error path.
  if (any_ipc_gather && alloc != nullptr) {
    if constexpr (kContractChecks) {
      try {
        alloc->sync_copy_stream();
      } catch (const std::exception& e) {
        if (op->error.empty()) op->error = e.what();
        pack_error = true;
      }
    } else {
      alloc->sync_copy_stream();
    }
  }
  if (pack_error) {
    op->ipc_sent_peers.clear();
    op->rollback_grown_slabs();
    memory::MemoryManager::instance().note_external_host_usage(op->ledger_key, 0);
  } else {
    st_->ipc_packets_sent += round_ipc_packets;
  }

  // R==1 fast path 的发送缓冲(单 rank 无描述协商可言,complete()
  // 直接解码 outbound_packets)。
  int wire_tag = 7;
  if (st_->size == 1) {
    if (!pack_error) {
      for (auto& [dst, packets] : per_dst) {
        for (auto& packet : packets) {
          op->outbound_packets.emplace_back(dst, std::move(packet));
        }
      }
    }
  }

  if (st_->size > 1) {
    // 描述协商(稀疏 NBX):只与本轮实际目标点对点交换每包长度,无需
    // O(R) 稠密数组与 Alltoall/Alltoallv;无关 rank 对仅经非阻塞屏障
    // 同步。契约构建下本地失败以零描述参与,保持与对端 NBX 对齐;
    // 正式构建无延迟失败概念,恒为打包产物。
    const int phase = static_cast<int>(st_->round_seq % 4);
    ++st_->round_seq;
    wire_tag = 7 + phase;
    const int desc_tag = 11 + phase;
    op->ipc_ack_tag = 15 + phase;

    // 自发直达:本 rank 的包不走网络,直接进 incoming(本地标记)。
    if (!pack_error) {
      const auto self_it = per_dst.find(st_->rank);
      if (self_it != per_dst.end()) {
        for (auto& pkt : self_it->second) {
          Op::Incoming in;
          in.src = st_->rank;
          in.length = static_cast<std::uint64_t>(pkt.size());
          in.buffer = std::move(pkt);
          in.local = true;
          op->incoming.push_back(std::move(in));
        }
        per_dst.erase(self_it);
      }
    }

    // 全部描述先备齐(reserve 后统一填充)再贴出发送,保证发送缓冲
    // 指针在 MPI_Issend 期间稳定。
    struct PendingDesc {
      int dst;
      std::vector<std::uint64_t> lens;
    };
    std::vector<PendingDesc> pending_descs;
    pending_descs.reserve(per_dst.size());
    if (!pack_error) {
      constexpr std::size_t kMaxDescPackets =
          static_cast<std::size_t>(std::numeric_limits<int>::max()) /
          sizeof(std::uint64_t);
      for (const auto& [dst, packets] : per_dst) {
        if (packets.empty()) continue;
        if (packets.size() > kMaxDescPackets) {
          op->fail_job("outbound packet count exceeds MPI int limit");
        }
        PendingDesc pd;
        pd.dst = dst;
        pd.lens.reserve(packets.size());
        for (const auto& packet : packets) {
          pd.lens.push_back(static_cast<std::uint64_t>(packet.size()));
        }
        pending_descs.push_back(std::move(pd));
      }
    }
    std::vector<detail::NbxSendSegment> desc_sends;
    desc_sends.reserve(pending_descs.size());
    for (const auto& pd : pending_descs) {
      const int desc_bytes =
          static_cast<int>(pd.lens.size() * sizeof(std::uint64_t));
      desc_sends.push_back(
          {pd.dst, pd.lens.empty() ? nullptr : pd.lens.data(), desc_bytes});
    }

    // 统一 Hoefler NBX 推进:异常与 MPI 错统一经 fail_job 中止,不在在途
    // MPI_Issend 期间栈展开。
    std::map<int, std::vector<std::uint64_t>> recvd_descs;
    detail::nbx_exchange_sparse(
        st_->comm, desc_tag, desc_sends,
        [&](int src, int bytes, MPI_Message* msg) {
          if (bytes % static_cast<int>(sizeof(std::uint64_t)) != 0) {
            op->fail_job("descriptor byte count is not a whole number of packet lengths");
          }
          std::vector<std::uint64_t> lens(static_cast<std::size_t>(bytes) /
                                          sizeof(std::uint64_t));
          if (MPI_Mrecv(lens.empty() ? nullptr : lens.data(), bytes, MPI_BYTE, msg,
                        MPI_STATUS_IGNORE) != MPI_SUCCESS) {
            op->fail_job("MPI_Mrecv failed during descriptor negotiation");
          }
          recvd_descs[src] = std::move(lens);
        },
        [&](const char* what) { op->fail_job(what); });

    if constexpr (kContractChecks) {
      // 契约构建:声明长度超界遍历与接收预算检查(本地判定,延迟到
      // 就绪确认协同失败)。
      if (!pack_error) {
        for (const auto& [src, lens] : recvd_descs) {
          for (const std::uint64_t len : lens) {
            if (st_->cfg.message_bound != 0 && len > st_->cfg.message_bound &&
                op->error.empty()) {
              op->error = "declared packet of " + std::to_string(len) +
                          " bytes from rank " + std::to_string(src) +
                          " exceeds message bound " +
                          std::to_string(st_->cfg.message_bound);
            }
          }
        }
      }
    }
    // 落实期望接收(功能骨架:源端点 + 协商长度;本地包已先行直达)。
    for (const auto& [src, lens] : recvd_descs) {
      for (const std::uint64_t len : lens) {
        Op::Incoming in;
        in.src = src;
        in.length = len;
        op->incoming.push_back(std::move(in));
      }
    }
    // 保持“按源端点升序、源内保持发送序”的既有到达次序契约。
    std::stable_sort(op->incoming.begin(), op->incoming.end(),
                     [](const Op::Incoming& a, const Op::Incoming& b) {
                       return a.src < b.src;
                     });
    // 落实发送缓冲:在描述协商读取 per_dst 之后 move(先转移会掏空
    // payload,协商得到零长度)。
    if (!pack_error) {
      for (auto& [dst, packets] : per_dst) {
        for (auto& packet : packets) {
          op->outbound_packets.emplace_back(dst, std::move(packet));
        }
      }
    }
  }
  // ④:贴出(本地直达包除外,已在 incoming 中就绪)—— 分配先行
  // (接收缓冲与请求数组),Irecv/Isend 立即贴出;贴出段任何失败经
  // 作业级失败入口中止,不返回。此后请求由操作对象持有,
  // poll()/complete() 推进;发送缓冲在请求完成前不得复用。
  // 打包失败(pack_error)时发送描述为零(outbound_packets 为空),但仍须
  // 按协商的入站描述贴出接收:对端已贴出发送,跳过接收会使其挂起并把
  // 消息残留到下一轮。就绪确认失败后由 complete() 的排干路径统一收尾。
  if (st_->size > 1) {
    try {
      for (Op::Incoming& in : op->incoming) {
        if (!in.local) in.buffer.resize(static_cast<std::size_t>(in.length));
      }
      // Segment every packet for posting: MPI counts are int-sized, and
      // same-tag messages from one peer match in posting order, so the
      // segment sequence reassembles each packet in place.
      op->segments_.clear();
      for (std::size_t i = 0; i < op->incoming.size(); ++i) {
        if (op->incoming[i].local) continue;
        const auto length = op->incoming[i].length;
        for (std::uint64_t off = 0; off < length; off += kSegmentBytes)
          op->segments_.push_back(
              {true, i, off, static_cast<int>(std::min(kSegmentBytes, length - off))});
      }
      for (std::size_t i = 0; i < op->outbound_packets.size(); ++i) {
        const auto length = op->outbound_packets[i].second.size();
        for (std::size_t off = 0; off < length; off += kSegmentBytes)
          op->segments_.push_back(
              {false, i, off, static_cast<int>(std::min<std::size_t>(kSegmentBytes, length - off))});
      }
      if (op->segments_.size() >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw_exchange("total MPI request count exceeds int limit");
      }
      op->requests.assign(op->segments_.size(), MPI_REQUEST_NULL);
      if constexpr (kContractChecks) {
        op->statuses_.assign(op->requests.size(), MPI_Status{});
      }
      op->report_ledger();  // All potentially allocating bookkeeping precedes MPI posts.
      for (std::size_t si = 0; si < op->segments_.size(); ++si) {
        const auto& segment = op->segments_[si];
        if (segment.incoming) {
          Op::Incoming& in = op->incoming[segment.index];
          if (MPI_Irecv(in.buffer.data() + static_cast<std::size_t>(segment.offset),
                        segment.length, MPI_BYTE, in.src,
                        wire_tag, st_->comm, &op->requests[si]) != MPI_SUCCESS) {
            throw_exchange("MPI_Irecv failed while posting exchange requests");
          }
        } else {
          auto& [dst, packet] = op->outbound_packets[segment.index];
          if (MPI_Isend(const_cast<std::byte*>(packet.data() +
                                               static_cast<std::size_t>(segment.offset)),
                        segment.length, MPI_BYTE, dst, wire_tag, st_->comm,
                        &op->requests[si]) != MPI_SUCCESS) {
            throw_exchange("MPI_Isend failed while posting exchange requests");
          }
        }
      }
      op->posted_ = true;
    } catch (const std::exception& e) {
      op->fail_job(e.what());
    } catch (...) {
      op->fail_job("unknown exception in exchange post region");
    }
  }
  if (!op->posted_) op->report_ledger();
  return ExchangeOperation::make(std::move(op));
}

}  // namespace communication
}  // namespace compqsim
