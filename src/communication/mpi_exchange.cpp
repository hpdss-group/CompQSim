#include "communication/mpi_exchange.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

#include "build_config.hpp"
#include "communication/ipc_slab_manager.hpp"
#include "communication/ipc_wire_format.hpp"
#include "communication/mpi_internal.hpp"
#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "compqsim/execution_session.hpp"
#include "spin_backoff.hpp"

namespace compqsim {
namespace communication {
namespace {

[[noreturn]] void throw_exchange(const std::string& what) {
  throw std::runtime_error("compqsim: exchange: " + what);
}

}  // namespace

struct MpiBlockExchange::State {
  State(PayloadTransferPort& port, int device_id) : port(&port), slabs(port, device_id) {}

  ExchangeConfig cfg;
  int rank = 0;
  int size = 1;
  MPI_Comm comm = MPI_COMM_NULL;  // 会话专用通信域(构造时快照;NULL=未建立)
  bool op_open = false;           // 单槽:存在未完成操作
  bool poisoned = false;          // 曾有操作被放弃 → 拒绝后续 begin
  std::uint64_t round_seq = 0;    // 交换轮序号:四相轮转 wire/desc tag
  PayloadTransferPort* port = nullptr;  // 非拥有;runtime 适配器存活至析构
  IpcSlabManager slabs;
  // slab 物理容量(分配/释放/登记)统一经 PayloadTransferPort →
  // MemoryManager,本状态只保留会话与槽位,不再自行汇总台账。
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
    bool local = false;  // 自发包本地直达(含 R==1):无 MPI 状态,完成核对时跳过
  };

  MpiBlockExchange::State* ex = nullptr;  // 非拥有;交换器须存活至本操作完成或析构
  // submit 期本地校验失败原因(空 = 通过)。仅契约构建使用:正式构建的
  // 本地失败直接抛出,由 simulate() 执行区统一 Abort(不假设各 rank
  // 同点失败,不做就绪协调)。
  std::string error;
  // submit 产物:按目标端点分组的待发包(发送缓冲,请求完成前不得
  // 复用/释放 —— 生命周期规则)。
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
  int ipc_ack_tag = detail::kTagIpcAckBase;
  std::vector<int> ipc_sent_peers;  // sorted, deduplicated peers sent IPC1 packets this round

  // Receive buffers carry valid packet bytes only after the posted requests
  // complete (or when the round posted no MPI requests at all).
  bool receive_buffers_ready() const noexcept {
    return !posted_ || requests_done_ || requests.empty();
  }
  bool incoming_has_ipc() const noexcept {
    if (!receive_buffers_ready()) return false;
    for (const Incoming& in : incoming) {
      if (ipc_packet_magic_at(in.buffer.data(), in.buffer.size())) return true;
    }
    return false;
  }
  bool has_ipc_obligations() const noexcept {
    return !ipc_sent_peers.empty() || incoming_has_ipc();
  }

  // 本轮扩容的发送 slab 回滚(尚无任何对端进入 unpack 打开新 handle
  // 时释放新 slab 并还原旧 slab,避免 retired_ptr 永久残留导致显存
  // 泄漏及对端 IPC 永久禁用)统一经 IpcSlabManager 事务。
  void rollback_grown_slabs() noexcept {
    if (ex != nullptr) ex->slabs.rollback_round();
  }

  bool complete_may_block() const override {
    if constexpr (kContractChecks) return ex != nullptr && ex->size > 1;
    return has_ipc_obligations();
  }

  std::string ledger_key = "exchange:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
  ~Op() override {
    if (ex != nullptr && ex->port != nullptr) {
      ex->port->note_external_host_usage(ledger_key, 0);
    }
  }
  void report_ledger() {
    std::uint64_t bytes = 0;
    for (const auto& packet : outbound_packets) bytes += packet.second.capacity();
    for (const auto& in : incoming) bytes += in.buffer.capacity();
    bytes += requests.capacity() * sizeof(MPI_Request) + statuses_.capacity() * sizeof(MPI_Status) +
             segments_.capacity() * sizeof(Segment);
    ex->port->note_external_host_usage(ledger_key, bytes);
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
      // 无因报 peer),不留未匹配请求。R==1 的本地直达路径也必须先过
      // 就绪确认(submit 期的本地校验失败同样要在此暴露)。正式构建
      // 不执行本确认(诊断通信不进入正式路径;失败一律经执行区 Abort)。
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

    // ---- ④:请求已由 begin() 贴出;此处轮询至完成(驱动可在计算推进
    // 循环内穿插 poll() 实现重叠;本方法语义不变)。R==1 与自发包走
    // incoming(local=true)同一解包路径(无 MPI 状态,poll 立即完成)。
    // 纯等待循环 → 有界退避让出核(多 rank 同节点密度下避免与其它
    // rank 的主机侧工作互相争抢)。完成前的任何 MPI 错误一律经作业
    // 级失败入口中止,不返回、不释放缓冲。----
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
    const bool has_incoming_ipc = incoming_has_ipc();
    const bool ipc_obligation = !ipc_sent_peers.empty() || has_incoming_ipc;
    // Keep the ack receive buffers alive through failure handling: MPI acks
    // may still be in flight until the protected region aborts the job.
    std::vector<MPI_Request> ack_reqs;
    std::vector<std::byte> ack_rx_buf;
    bool ack_wait_done = false;
    try {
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
      PayloadTransferPort& port = *ex->port;
      const bool has_device =
          ex->cfg.device_id >= 0 && port.device_attached(ex->cfg.device_id);

      // Reserve and post 1-byte ack receives only when this round actually
      // has IPC obligations; reservation precedes every MPI request post.
      if (ipc_obligation) {
        ack_reqs.reserve(ipc_sent_peers.size() + incoming.size());
      }
      if (!ipc_sent_peers.empty()) {
        ack_rx_buf.resize(ipc_sent_peers.size());
        for (std::size_t i = 0; i < ipc_sent_peers.size(); ++i) {
          MPI_Request req = MPI_REQUEST_NULL;
          if (MPI_Irecv(&ack_rx_buf[i], 1, MPI_BYTE, ipc_sent_peers[i], ipc_ack_tag, ex->comm,
                        &req) != MPI_SUCCESS) {
            fail_job("MPI_Irecv failed while posting IPC ack");
          }
          ack_reqs.push_back(req);
        }
      }

      std::vector<int> ipc_sources_to_ack;
      bool any_ipc_scatter = false;
      for (Incoming& in : incoming) {
        if (!ipc_packet_magic_at(in.buffer.data(), in.buffer.size())) {
          std::vector<compression::CompressedBlock> blocks;
          if (has_device) {
            blocks = decode_message_to_tier(in.buffer.data(), in.buffer.size(),
                                            ex->cfg.device_id,
                                            ex->cfg.device_memory_budget_mb,
                                            ex->cfg.host_memory_budget_mb, port);
          } else {
            blocks = decode_message(in.buffer.data(), in.buffer.size(), port);
          }
          received.insert(received.end(), std::make_move_iterator(blocks.begin()),
                          std::make_move_iterator(blocks.end()));
          continue;
        }

        IpcParsedPacket parsed = parse_ipc_packet(in.buffer.data(), in.buffer.size());
        if (!has_device || !port.device_supports_ipc(ex->cfg.device_id)) {
          throw_exchange("received IPC1 packet but local device IPC is unavailable");
        }
        void* rmap_ptr =
            ex->slabs.open_remote(in.src, parsed.handle, parsed.slab_gen);

        // Store received blocks directly in `received` (declared outside the
        // protected try) so their payload leases stay alive until failure
        // handling even when an asynchronous scatter is already in flight.
        received.reserve(received.size() + parsed.entries.size());
        std::vector<ScatterItem> dev_scatter_items;
        std::vector<ScatterItem> inline_h2d_items;
        struct HostSpill {
          std::size_t block_index;
          std::uint64_t slab_offset;
          std::uint32_t payload_len;
        };
        std::vector<HostSpill> host_spill_items;
        for (IpcParsedEntry& entry : parsed.entries) {
          compression::CompressedBlock block = std::move(entry.block);
          const std::uint32_t payload_len = block.meta.payload_len;
          const std::size_t block_index = received.size();
          if (entry.storage_kind == kIpcKindEmpty) {
            // 无载荷条目:空壳块直接交付。
          } else if (entry.storage_kind == kIpcKindSlab) {
            // 临时接收块不投机分页(remaining=1),避免钉死多槽页挤压后续块。
            auto handle_dev = port.try_allocate_device_payload(
                payload_len, ex->cfg.device_id, ex->cfg.device_memory_budget_mb);
            if (!handle_dev.null()) {
              block.payload = handle_dev;
              dev_scatter_items.push_back(ScatterItem{
                  port.device_write(block.payload, payload_len), entry.slab_offset, payload_len});
            } else {
              block.payload = port.allocate_host_payload(payload_len);
              host_spill_items.push_back(
                  HostSpill{block_index, entry.slab_offset, payload_len});
            }
          } else {  // kIpcKindInlineHost(解析层已校验界)
            compression::validate_host_block_payload(block.meta, entry.inline_payload, payload_len);
            auto handle_dev = port.try_allocate_device_payload(
                payload_len, ex->cfg.device_id, ex->cfg.device_memory_budget_mb);
            if (!handle_dev.null()) {
              block.payload = handle_dev;
              inline_h2d_items.push_back(ScatterItem{
                  port.device_write(block.payload, payload_len),
                  static_cast<std::uint64_t>(entry.inline_payload - in.buffer.data()),
                  payload_len});
            } else {
              block.payload = port.allocate_host_payload(payload_len);
              std::memcpy(port.host_write(block.payload, payload_len), entry.inline_payload,
                          payload_len);
            }
          }
          received.push_back(std::move(block));
        }
        if (!dev_scatter_items.empty()) {
          port.scatter_d2d(ex->cfg.device_id, rmap_ptr, dev_scatter_items.data(),
                           dev_scatter_items.size(), /*remote_slab=*/true,
                           ex->scratch_budget());
          any_ipc_scatter = true;
        }
        for (const HostSpill& spill : host_spill_items) {
          const std::byte* src_ptr =
              static_cast<const std::byte*>(rmap_ptr) + spill.slab_offset;
          std::byte* dst_ptr =
              port.host_write(received[spill.block_index].payload, spill.payload_len);
          const GatherItem spill_item{src_ptr, 0, spill.payload_len};
          port.gather_d2h_batch(ex->cfg.device_id, dst_ptr, &spill_item, 1,
                                ex->scratch_budget());
          compression::validate_host_block_payload(
              received[spill.block_index].meta,
              port.host_read(received[spill.block_index].payload, spill.payload_len),
              spill.payload_len);
        }
        if (!inline_h2d_items.empty()) {
          port.scatter_h2d_batch(ex->cfg.device_id, in.buffer.data(), inline_h2d_items.data(),
                                 inline_h2d_items.size(), ex->scratch_budget());
        }
        // incoming is sorted by src, so same-src packets are consecutive.
        if (ipc_sources_to_ack.empty() || ipc_sources_to_ack.back() != in.src) {
          ipc_sources_to_ack.push_back(in.src);
        }
      }

      // Wait for all peer IPC reads to finish, then exchange 1-byte acks.
      if (any_ipc_scatter && has_device) port.sync_copy_stream(ex->cfg.device_id);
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
      ex->slabs.release_retired(ipc_sent_peers);
    } catch (...) {
      // A peer may be waiting for our IPC ack (or we still owe/expect acks):
      // unwinding with dangling MPI state is unrecoverable, matching the
      // protected-region state machine. Plain wire-only failures keep the
      // failed-clean rethrow.
      if (ipc_obligation && !ack_wait_done) {
        fail_job("exception during exchange unpack with IPC obligations outstanding");
      }
      throw;
    }
    ex->slabs.commit_round();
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
    if constexpr (kContractChecks) {
      if (ex->size > 1) {
        // Every multi-rank contract round ends in a collective readiness
        // allreduce inside complete(); abandoning before that strands peers,
        // including ranks that exchanged zero packets (no MPI requests).
        std::fprintf(stderr,
                     "[rank %d] compqsim: exchange operation abandoned before "
                     "multi-rank readiness confirmation (job-level abort)\n",
                     ex->rank);
        std::fflush(stderr);
        fail_job("abandoned exchange operation before readiness confirmation");
      }
    }
    if (posted_ && !requests_done_ && !requests.empty()) {
      std::fprintf(stderr,
                   "[rank %d] compqsim: exchange operation abandoned with posted "
                   "requests (job-level abort; local cleanup impossible)\n",
                   ex->rank);
      std::fflush(stderr);
      fail_job("abandoned exchange operation with in-flight MPI requests");
    }
    if (has_ipc_obligations()) {
      // Requests completed locally (or no requests were posted), but peers
      // may still be waiting for our IPC acknowledgement, or we still owe an
      // ack-receive for an IPC slab we sent: local cleanup would strand them.
      std::fprintf(stderr,
                   "[rank %d] compqsim: exchange operation abandoned after MPI "
                   "completion with IPC acknowledgement outstanding "
                   "(job-level abort; local cleanup impossible)\n",
                   ex->rank);
      std::fflush(stderr);
      fail_job("abandoned exchange operation with completed requests but "
               "pending IPC acknowledgement");
    }
    // Nothing outstanding (not posted, or wire-only completion): no peer can
    // be waiting on this round, so reclaim any slabs grown while packing
    // instead of leaking them (and stranding retired_ptr) on this path.
    rollback_grown_slabs();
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

MpiBlockExchange::MpiBlockExchange(ExchangeConfig cfg, PayloadTransferPort& port)
    : st_(new State(port, cfg.device_id)) {
  st_->cfg = std::move(cfg);
  if (!execution_session_active()) {
    throw_exchange("requires an active execution session");
  }
  const ExecutionSessionInfo info = execution_session_info();
  st_->rank = info.rank;
  st_->size = info.size;
  st_->comm = detail::session_comm();

  // Node-local IPC peer discovery (SHARED comm via local_allgather_u64;
  // 见 IpcSlabManager::discover_peers)。
  if (st_->size > 1 && st_->cfg.enable_device_ipc) {
    st_->slabs.discover_peers(st_->rank, true);
  }
}

MpiBlockExchange::~MpiBlockExchange() {
  if (st_) st_->slabs.teardown();
}

int MpiBlockExchange::rank() const { return st_->rank; }
int MpiBlockExchange::size() const { return st_->size; }
std::size_t MpiBlockExchange::ipc_peer_count() const { return st_->slabs.peer_count(); }
bool MpiBlockExchange::has_ipc_peer(int rank) const { return st_->slabs.is_peer(rank); }
std::uint64_t MpiBlockExchange::ipc_packets_sent() const { return st_->slabs.packets_sent(); }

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
  // Allocate the operation object before registering the round/slot so an
  // allocation failure before communication protection cannot leave a
  // half-opened exchange behind.
  auto op = std::make_unique<Op>();
  op->ex = st_.get();
  // 交换轮自此开启(含契约构建延迟失败路径);complete/放弃关闭。
  // Open the round before claiming the slot: if the accounting raises
  // (inactive session), the slot must not be left permanently claimed.
  detail::note_exchange_round_open();
  st_->op_open = true;
  st_->slabs.begin_round();

  // Empty singleton rounds still own the slot until complete() or abandon().
  if (st_->size == 1 && outbound.empty()) {
    return ExchangeOperation::make(std::move(op));
  }

  // 打包(dst 越界守卫两构建都保留,单分支轻量守卫;契约构建的本地失败
  // —— 含打包抛错与超界遍历 —— 延迟到就绪确认协同失败,正式构建直接
  // 抛出链,由执行区统一 Abort)。
  // 稀疏按目标分组(仅本轮实际目标建项;map 序即目标 rank 升序)。
  PayloadTransferPort& port = *st_->port;
  std::map<int, std::vector<std::vector<std::byte>>> per_dst;
  const bool has_device =
      st_->cfg.device_id >= 0 && port.device_attached(st_->cfg.device_id);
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
    const auto note_staged = [&](const std::vector<std::vector<std::byte>>& pkts) {
      for (const auto& p : pkts) staged_host_bytes += p.capacity();
      port.note_external_host_usage(op->ledger_key, staged_host_bytes);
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
      bool use_ipc = has_device_block && has_device &&
                     port.device_supports_ipc(st_->cfg.device_id) && st_->size > 1 &&
                     dst != st_->rank && st_->slabs.is_peer(dst);
      if (use_ipc) {
        std::vector<IpcSendEntry> entries;
        entries.reserve(blocks.size());
        std::vector<GatherItem> gather_items;
        std::uint64_t total_slab_bytes = 0;
        for (const auto* block : blocks) {
          if (block->meta.payload_len == 0) {
            entries.push_back(IpcSendEntry{block, nullptr, 0, kIpcKindEmpty});
          } else if (block->payload.tier == MemoryTier::kDevice) {
            const std::uint64_t slab_offset = total_slab_bytes;
            entries.push_back(IpcSendEntry{block, nullptr, slab_offset, kIpcKindSlab});
            gather_items.push_back(GatherItem{port.device_read(block->payload),
                                                      slab_offset, block->meta.payload_len});
            total_slab_bytes += ipc_align16(block->meta.payload_len);
          } else {
            entries.push_back(IpcSendEntry{block, port.block_payload_read(*block), 0,
                                           kIpcKindInlineHost});
          }
        }
        const std::size_t meta_bytes = gather_items.size() * sizeof(GatherItem);
        IpcSlabManager::SlabView slab;
        bool grew_this_dst = false;
        use_ipc = st_->slabs.prepare_slab(dst, total_slab_bytes, meta_bytes,
                                          st_->scratch_budget(), slab, grew_this_dst);
        if (use_ipc) {
          // Auto-budget 下驱动页对齐可能导致 fresh hipMemGetInfo 余量略低于
          // 预检值:若 gather meta 扩容被拒,回滚本目标刚扩的新 slab 并优雅回落 wire。
          if (!port.try_gather_d2d(st_->cfg.device_id, slab.ptr, gather_items.data(),
                                   gather_items.size(), st_->scratch_budget())) {
            if (grew_this_dst) st_->slabs.rollback_growth_for(dst);
            use_ipc = false;
          }
        }
        if (use_ipc) {
          any_ipc_gather = true;
          // Every packet for dst carries the same (generation, handle, total).
          std::vector<std::vector<std::byte>> ipc_packets;
          std::vector<IpcSendEntry> batch;
          std::uint64_t batch_bytes = kIpcPacketHeaderSize;
          const auto flush_ipc = [&]() {
            if (!batch.empty()) {
              ipc_packets.push_back(encode_ipc_packet(slab.generation, slab.handle,
                                                      total_slab_bytes, batch.data(),
                                                      batch.size()));
              batch.clear();
              batch_bytes = kIpcPacketHeaderSize;
            }
          };
          for (const IpcSendEntry& entry : entries) {
            const std::uint64_t entry_bytes = ipc_entry_bytes(entry);
            if (entry_bytes + kIpcPacketHeaderSize > st_->cfg.packing.max_message_bytes) {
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
      auto packets = pack_blocks(blocks, st_->cfg.packing, st_->scratch_budget(), port);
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
  if (any_ipc_gather && has_device) {
    if constexpr (kContractChecks) {
      try {
        port.sync_copy_stream(st_->cfg.device_id);
      } catch (const std::exception& e) {
        if (op->error.empty()) op->error = e.what();
        pack_error = true;
      }
    } else {
      try {
        port.sync_copy_stream(st_->cfg.device_id);
      } catch (...) {
        op->rollback_grown_slabs();
        throw;
      }
    }
  }
  if (pack_error) {
    op->ipc_sent_peers.clear();
    op->rollback_grown_slabs();
    port.note_external_host_usage(op->ledger_key, 0);
  } else {
    st_->slabs.note_packets_sent(round_ipc_packets);
  }

  // R==1:自发包统一走 incoming(local=true)同一解包路径(与多 rank
  // 自发直达同式;无描述协商、无 MPI 状态)。
  int wire_tag = detail::kTagWireBase;
  if (st_->size == 1) {
    if (!pack_error) {
      for (auto& [dst, packets] : per_dst) {
        (void)dst;  // size == 1 时 dst 恒 0
        for (auto& packet : packets) {
          Op::Incoming in;
          in.src = st_->rank;
          in.length = static_cast<std::uint64_t>(packet.size());
          in.buffer = std::move(packet);
          in.local = true;
          op->incoming.push_back(std::move(in));
        }
      }
    }
  }

  if (st_->size > 1) {
    // 描述协商(稀疏 NBX):只与本轮实际目标点对点交换每包长度,无需
    // O(R) 稠密数组与 Alltoall/Alltoallv;无关 rank 对仅经非阻塞屏障
    // 同步。契约构建下本地失败以零描述参与,保持与对端 NBX 对齐;
    // 正式构建无延迟失败概念,恒为打包产物。
    const int phase = static_cast<int>(st_->round_seq % detail::kTagPhaseCount);
    ++st_->round_seq;
    wire_tag = detail::kTagWireBase + phase;
    const int desc_tag = detail::kTagDescBase + phase;
    op->ipc_ack_tag = detail::kTagIpcAckBase + phase;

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
        for (std::uint64_t off = 0; off < length; off += detail::kSegmentBytes)
          op->segments_.push_back(
              {true, i, off, static_cast<int>(std::min(detail::kSegmentBytes, length - off))});
      }
      for (std::size_t i = 0; i < op->outbound_packets.size(); ++i) {
        const auto length = op->outbound_packets[i].second.size();
        for (std::size_t off = 0; off < length; off += detail::kSegmentBytes)
          op->segments_.push_back(
              {false, i, off, static_cast<int>(std::min<std::size_t>(detail::kSegmentBytes, length - off))});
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
