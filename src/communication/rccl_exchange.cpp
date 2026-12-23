// RcclBlockExchange 实现:Prepare(NBX 目录/落点/租约/预留/W 票)→
// Submit(gather+Group)→ Submitting(poll_submit)→ Scatter(同流排队)→
// Event(hipEventQuery)→ Host commit → Next wave/Done(计划 C4)。
#include "communication/rccl_exchange.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "communication/bulk_wave_plan.hpp"
#include "communication/mpi_internal.hpp"
#include "communication/mpi_session.hpp"
#include "communication/rccl_directory.hpp"
#include "compqsim/execution_session.hpp"
#include "core/errors.hpp"

namespace compqsim {
namespace communication {
namespace {

constexpr std::uint64_t kStagingCapBytes = std::uint64_t{8} << 20;
// W-vote error bit: wave counts are bounded by kMaxWaves (<< 2^63), so the
// top bit of the single MAX allreduce unambiguously signals prepare failure.
constexpr std::uint64_t kVoteErrorBit = std::uint64_t{1} << 63;

[[noreturn]] void throw_rccl(const std::string& what) {
  throw std::runtime_error("compqsim: rccl exchange: " + what);
}

// 准备阶段错误记录:固定容量、首错优先、记录过程不分配内存。任何需要
// 动态字符串拼接的路径都不得出现在 NBX/投票前;致命路径直接 fail_job。
struct PrepareError {
  bool has = false;
  std::array<char, 256> message{};

  void set(const char* what) noexcept {
    if (has || what == nullptr || what[0] == '\0') return;
    has = true;
    std::snprintf(message.data(), message.size(), "%s", what);
  }
  void set(const std::exception& e) noexcept { set(e.what()); }
  const char* text() const noexcept { return message.data(); }
  std::string str() const { return has ? std::string(message.data()) : std::string{}; }
};

// 数据面只传载荷字节(信封唯一存在于 RCL1 目录);边内游标顺序推进,
// 每条目至多访问一次(O(B+W),非每波全量扫描)。
struct OutEntry {
  BlockId id = 0;
  compression::BlockMeta meta;
  BufferHandle payload;
};

struct OutEdge {
  int dst = -1;
  bool self = false;
  std::vector<OutEntry> entries;
  std::vector<std::byte> directory;
  std::uint64_t total = 0;  // 纯载荷总长
  WaveSlicer slicer;
  std::size_t cursor_entry = 0;
  std::uint64_t cursor_off = 0;  // 当前条目内载荷偏移
};

struct InEntry {
  BlockId id = 0;
  compression::BlockMeta meta;
  BufferHandle landing;
};

struct InEdge {
  int src = -1;
  bool self = false;
  std::vector<InEntry> entries;
  std::uint64_t total = 0;
  WaveSlicer slicer;
  std::size_t cursor_entry = 0;
  std::uint64_t cursor_off = 0;
};

// Only group disjoint slices of one gather or one scatter. Keep no pending
// descriptors across a host staging pause, a send, or the completion event.
class WaveCopies {
 public:
  explicit WaveCopies(bulk::DeviceBulkTransport& transport) : transport_(transport) {}

  void add(void* dst, const void* src, std::uint64_t bytes) {
    // Large contiguous transfers keep the native asynchronous copy path.
    if (bytes > (1u << 20)) {
      flush();
      transport_.copy_d2d(dst, src, bytes);
      return;
    }
    batch_.items[count_++] = {static_cast<const unsigned char*>(src),
                              static_cast<unsigned char*>(dst), static_cast<std::uint32_t>(bytes)};
    if (count_ == batch_.capacity) flush();
  }

  void flush() {
    if (!count_) return;
    transport_.copy_d2d_batch(batch_, count_);
    count_ = 0;
  }

 private:
  bulk::DeviceBulkTransport& transport_;
  bulk::DeviceCopyBatch batch_{};
  std::size_t count_ = 0;
};

struct WavePlan {
  std::vector<bulk::WaveIo> sends;
  std::vector<bulk::WaveIo> recvs;
  // 每条非自入边本波 chunk 长度(与迭代同序,含零块),供 scatter 对齐。
  // 发送侧零 chunk 边由 WaveIo 的 peer 序列缺项表达,gather 按 peer 匹配。
  std::vector<std::uint64_t> recv_chunks;
};

}  // namespace

struct RcclBlockExchange::State {
  bulk::DeviceBulkTransport* transport = nullptr;
  PayloadTransferPort* port = nullptr;
  RcclExchangeConfig cfg;
  std::shared_ptr<const ClusterTopology> topology;
  RcclBlockExchange::DirectoryStats directories;
  int rank = 0;
  int size = 1;
  bool op_open = false;
  bool poisoned = false;
  std::uint64_t round_seq = 0;
};

namespace {

struct RcclOp final : ExchangeOperation::Impl {
  RcclBlockExchange::State* owner = nullptr;
  std::optional<bulk::ExclusiveTransportLease> lease_;  // begin 取得,complete/abandon 释放
  ReadLeaseSet leases;
  std::vector<OutEdge> out_edges;  // dst 升序
  std::vector<InEdge> in_edges;    // src 升序
  std::uint64_t waves_total = 0;
  std::uint64_t wave = 0;
  WavePlan plan;
  bool round_open = false;
  // W 成功票通过后置位:此后任何执行故障都直接作业级终止。单 rank 同步
  // 路径不经 W,不使用此标志(其设备入队中途异常由 queue_self_copies_sync
  // 先排干再重抛)。
  bool committed = false;
  std::uint64_t seq = 0;
  enum class Phase { kGather, kSubmitting, kInFlight, kDone };
  Phase phase = Phase::kDone;
  // 自边单一阶段:gather 只推进一次,H2D 暂停从原 entry/偏移恢复;
  // kD2h 表示 gather 已完成且 D2H 只入队一次。
  enum class SelfStage { kNone, kGather, kD2h, kDone };
  SelfStage self_stage = SelfStage::kNone;
  bool self_async_ = false;  // 自边已排队异步拷贝(H2D/D2D),waves==0 时需要事件
  // gather 最小进度(其余信息由 WavePlan 与 OutEdge 游标推导):
  std::size_t gather_out_idx = 0;      // out_edges 绝对下标
  std::size_t gather_send_idx = 0;     // plan.sends 下标(按 peer 与边序对齐)
  std::uint64_t gather_copied = 0;     // 当前 send chunk 已接受字节
  std::vector<compression::CompressedBlock> result_;  // W 前按已知块数预留

  [[noreturn]] void fail_job(const char* what) {
    std::fprintf(stderr,
                 "compqsim: rccl exchange rank %d round %llu wave %llu: %s "
                 "(job abort 42)\n",
                 owner->rank, static_cast<unsigned long long>(seq),
                 static_cast<unsigned long long>(wave), what);
    std::fflush(stderr);
    session_abort(42);
  }

  void cleanup_prepare() {
    leases.release();
    for (auto& edge : in_edges) {
      for (auto& entry : edge.entries) {
        if (!entry.landing.null()) {
          owner->port->release_payload_handle(entry.landing);
          entry.landing = kNullBuffer;
        }
      }
    }
    lease_.reset();
  }

  void close_round() {
    if (round_open) {
      round_open = false;
      detail::note_exchange_round_closed();
      owner->op_open = false;
    }
  }

  // ---- 波次计划与可恢复 gather ----
  // 每波只生成一次计划(slicer 每边每波至多 take 一次);容器 clear 复用,
  // 容量已在 W 前按边数预留。gather 只持久化最小进度:已接受字节才推进
  // OutEdge 的 cursor_entry/cursor_off 与 gather_copied。
  void prepare_wave_plan() {
    plan.sends.clear();
    plan.recvs.clear();
    plan.recv_chunks.clear();
    std::uint64_t recv_slot = 0;
    for (auto& in : in_edges) {
      if (in.self) continue;
      const std::uint64_t chunk = in.slicer.take();
      plan.recv_chunks.push_back(chunk);
      if (chunk > 0) {
        plan.recvs.push_back(bulk::WaveIo{in.src, recv_slot, chunk});
        recv_slot += chunk;
      }
    }
    std::uint64_t send_slot = 0;
    for (auto& out : out_edges) {
      if (out.self) continue;
      const std::uint64_t chunk = out.slicer.take();
      if (chunk > 0) {
        plan.sends.push_back(bulk::WaveIo{out.dst, send_slot, chunk});
        send_slot += chunk;
      }
    }
    gather_out_idx = 0;
    gather_send_idx = 0;
    gather_copied = 0;
  }

  // 推进远端 gather;全部 chunk 已接受返回 true,事件未就绪返回 false
  // (下次 poll 从原 entry/偏移恢复)。Host 段按 copy_h2d 实际接受推进,
  // Device 段是非阻塞入队、一次接受整段。
  bool advance_gather() {
    auto* transport = owner->transport;
    auto* send_base = static_cast<std::byte*>(transport->send_arena());
    WaveCopies copies(*transport);
    while (gather_out_idx < out_edges.size()) {
      auto& out = out_edges[gather_out_idx];
      if (out.self) {
        ++gather_out_idx;
        continue;
      }
      // 边序与 sends 均按 dst 升序、每 dst 至多一条边:peer 不匹配即本边
      // 的 chunk 为零(无 WaveIo),直接跳过。
      if (gather_send_idx >= plan.sends.size() ||
          plan.sends[gather_send_idx].peer != out.dst) {
        ++gather_out_idx;
        continue;
      }
      const auto& io = plan.sends[gather_send_idx];
      const std::uint64_t chunk = io.bytes;
      while (gather_copied < chunk) {
        const auto& entry = out.entries[out.cursor_entry];
        const std::uint64_t avail = entry.meta.payload_len - out.cursor_off;
        if (avail == 0) {
          ++out.cursor_entry;
          out.cursor_off = 0;
          continue;
        }
        const std::uint64_t want = std::min(avail, chunk - gather_copied);
        const bool is_dev = entry.payload.tier == MemoryTier::kDevice &&
                            !entry.payload.null();
        const void* src = is_dev
                              ? owner->port->device_read(entry.payload)
                              : owner->port->host_read(entry.payload,
                                                       entry.meta.payload_len);
        const std::byte* src_ptr = static_cast<const std::byte*>(src) + out.cursor_off;
        std::byte* dst_ptr = send_base + io.arena_offset + gather_copied;
        std::uint64_t accepted = 0;
        if (is_dev) {
          copies.add(dst_ptr, src_ptr, want);
          accepted = want;
        } else {
          copies.flush();
          accepted = transport->copy_h2d(dst_ptr, src_ptr, want);
        }
        if (accepted == 0) return false;
        if (accepted > want) fail_job("copy_h2d accepted more bytes than requested");
        gather_copied += accepted;
        out.cursor_off += accepted;
        if (out.cursor_off == entry.meta.payload_len) {
          ++out.cursor_entry;
          out.cursor_off = 0;
        }
      }
      ++gather_out_idx;
      ++gather_send_idx;
      gather_copied = 0;
    }
    copies.flush();
    return true;
  }

  bool advance_self_gather();
  void queue_self_d2h();
  void queue_self_copies_sync();
  void queue_scatter();

  // gather 全部接受后提交本波。waves==0 不提交空 RCCL 组:自边 D2H 入队后
  // 直接等事件(无异步自边工作则完成)。
  void submit_current_wave() {
    auto* transport = owner->transport;
    if (waves_total == 0) {
      queue_self_d2h();
      if (self_async_) {
        transport->record_event();
        phase = Phase::kInFlight;
      } else {
        phase = Phase::kDone;
      }
      return;
    }
    transport->submit_wave(plan.sends.data(), plan.sends.size(), plan.recvs.data(),
                           plan.recvs.size());
    if (!transport->submit_in_progress()) {
      queue_scatter();
      transport->record_event();
      phase = Phase::kInFlight;
    } else {
      phase = Phase::kSubmitting;
    }
  }

  const InEdge* self_in_edge() const {
    for (const auto& cand : in_edges) {
      if (cand.self) return &cand;
    }
    return nullptr;
  }

  // 本操作实际需要 pinned staging 的字节上界(按搬运方向,纯 Device 为 0):
  //   远端出边 Host 源 → H2D;远端入边 Host 落点 → D2H;
  //   自边仅跨层(Host↔Device)需要中转,Host↔Host / Device↔Device 不需要。
  std::uint64_t host_staging_bytes() const {
    std::uint64_t bytes = 0;
    for (const auto& edge : out_edges) {
      if (edge.self) continue;
      for (const auto& entry : edge.entries) {
        if (entry.meta.payload_len == 0) continue;
        const bool src_dev =
            entry.payload.tier == MemoryTier::kDevice && !entry.payload.null();
        if (!src_dev) bytes += entry.meta.payload_len;
      }
    }
    for (const auto& in : in_edges) {
      if (in.self) continue;
      for (const auto& entry : in.entries) {
        if (entry.landing.tier == MemoryTier::kHost) {
          bytes += entry.meta.payload_len;
        }
      }
    }
    const InEdge* self = self_in_edge();
    if (self != nullptr) {
      for (const auto& out : out_edges) {
        if (!out.self) continue;
        const std::size_t n = std::min(out.entries.size(), self->entries.size());
        for (std::size_t i = 0; i < n; ++i) {
          const auto& oe = out.entries[i];
          if (oe.meta.payload_len == 0) continue;
          const bool src_dev =
              oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
          const bool dst_dev = self->entries[i].landing.tier == MemoryTier::kDevice;
          if (src_dev != dst_dev) bytes += oe.meta.payload_len;
        }
      }
    }
    return bytes;
  }

  bool poll() override {
    if (phase == Phase::kDone) return true;
    auto* transport = owner->transport;
    if (transport == nullptr) {
      phase = Phase::kDone;
      return true;
    }
    try {
      if (phase == Phase::kGather) {
        if (!advance_gather()) return false;
        if (wave == 0 && self_stage == SelfStage::kGather &&
            !advance_self_gather()) {
          return false;
        }
        submit_current_wave();
        return phase == Phase::kDone;
      }
      if (phase == Phase::kSubmitting) {
        if (!transport->poll_submit()) return false;
        queue_scatter();
        transport->record_event();
        phase = Phase::kInFlight;
        return false;
      }
      // kInFlight:事件推进期间持续检查 communicator 异步错误。
      // event_ready 内部排干 D2H tile 队列后才查波次事件。
      transport->check_async_error();
      if (!transport->event_ready()) return false;
      ++wave;
      if (wave < waves_total) {
        prepare_wave_plan();
        phase = Phase::kGather;
        return false;
      }
      phase = Phase::kDone;
      return true;
    } catch (const std::exception& e) {
      fail_job(e.what());
    } catch (...) {
      fail_job("unknown exception during exchange poll");
    }
  }

  std::vector<compression::CompressedBlock> complete() override {
    if (finished) {
      throw std::invalid_argument("compqsim: rccl exchange: complete() called twice");
    }
    while (!poll()) {
      std::this_thread::yield();
    }
    // 结果容器已在 W 前按入边条目数预留:此处只做所有权转移,不分配。
    try {
      for (auto& in : in_edges) {
        for (auto& entry : in.entries) {
          compression::CompressedBlock block;
          block.id = entry.id;
          block.meta = entry.meta;
          block.payload = entry.landing;
          entry.landing = kNullBuffer;  // 所有权转移至结果块
          result_.push_back(std::move(block));
        }
      }
      leases.release();
      lease_.reset();
    } catch (const std::exception& e) {
      if (committed) fail_job(e.what());
      throw;
    }
    finished = true;
    close_round();
    return std::move(result_);
  }

  void abandon() override {
    if (finished) return;
    if (committed) {
      fail_job("exchange operation abandoned after commitment");
    }
    owner->poisoned = true;
    cleanup_prepare();
    finished = true;
    close_round();
  }
};

// 自边 gather(可恢复):out.entries 与对应 in.entries 同目录同序,借用自边
// OutEdge 的 cursor_entry/cursor_off 作进度(自边不走远端 gather)。全部
// entry 消费完成返回 true 并转入 kD2h;Host→Device 部分接受时返回 false。
bool RcclOp::advance_self_gather() {
  if (self_stage == SelfStage::kNone) {
    self_stage = SelfStage::kDone;
    return true;
  }
  if (self_stage != SelfStage::kGather) return true;
  const InEdge* in = self_in_edge();
  if (in == nullptr) throw_rccl("self edge without landing edge");
  auto* transport = owner->transport;
  for (auto& out : out_edges) {
    if (!out.self) continue;
    while (out.cursor_entry < out.entries.size()) {
      const auto& oe = out.entries[out.cursor_entry];
      const auto& ie = in->entries[out.cursor_entry];
      const std::uint64_t len = oe.meta.payload_len;
      if (len == 0 || out.cursor_off >= len) {
        ++out.cursor_entry;
        out.cursor_off = 0;
        continue;
      }
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      const std::uint64_t remaining = len - out.cursor_off;
      if (src_dev && dst_dev) {
        auto* dst = static_cast<std::byte*>(
                        owner->port->device_write(ie.landing, len)) +
                    out.cursor_off;
        const auto* src = static_cast<const std::byte*>(
                              owner->port->device_read(oe.payload)) +
                          out.cursor_off;
        transport->copy_d2d(dst, src, remaining);
        self_async_ = true;
        ++out.cursor_entry;
        out.cursor_off = 0;
      } else if (!src_dev && dst_dev) {
        auto* dst = static_cast<std::byte*>(
                        owner->port->device_write(ie.landing, len)) +
                    out.cursor_off;
        const auto* src = owner->port->host_read(oe.payload, len) + out.cursor_off;
        const std::uint64_t accepted = transport->copy_h2d(dst, src, remaining);
        if (accepted > remaining) fail_job("copy_h2d accepted more bytes than requested");
        self_async_ = true;
        out.cursor_off += accepted;
        if (accepted < remaining) return false;
        ++out.cursor_entry;
        out.cursor_off = 0;
      } else if (!src_dev && !dst_dev) {
        std::memcpy(owner->port->host_write(ie.landing, len) + out.cursor_off,
                    owner->port->host_read(oe.payload, len) + out.cursor_off,
                    static_cast<std::size_t>(remaining));
        ++out.cursor_entry;
        out.cursor_off = 0;
      } else {  // src_dev && !dst_dev:queue_self_d2h 处理
        ++out.cursor_entry;
        out.cursor_off = 0;
      }
    }
  }
  self_stage = SelfStage::kD2h;
  return true;
}

void RcclOp::queue_self_d2h() {
  if (self_stage != SelfStage::kD2h) return;
  self_stage = SelfStage::kDone;
  const InEdge* in = self_in_edge();
  if (in == nullptr) return;
  auto* transport = owner->transport;
  for (const auto& out : out_edges) {
    if (!out.self) continue;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
      const auto& oe = out.entries[i];
      const auto& ie = in->entries[i];
      if (oe.meta.payload_len == 0) continue;
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      if (src_dev && !dst_dev) {
        transport->copy_d2h(owner->port->host_write(ie.landing, ie.meta.payload_len),
                            owner->port->device_read(oe.payload), oe.meta.payload_len);
        self_async_ = true;
      }
    }
  }
}

void RcclOp::queue_scatter() {
  // recv arena → 落点:Device 落点同波批量 D2D 入队;Host 落点仅入队内部 D2H 队列
  // (transport 按 tile 打包/切片,record_event/event_ready 时排干)。
  auto* transport = owner->transport;
  WaveCopies copies(*transport);
  std::uint64_t slot = 0;
  std::size_t range = 0;
  for (auto& in : in_edges) {
    if (in.self) continue;
    const std::uint64_t chunk = plan.recv_chunks[range++];
    std::uint64_t remaining = chunk;
    std::uint64_t chunk_done = 0;
    while (remaining > 0) {
      auto& entry = in.entries[in.cursor_entry];
      const std::uint64_t avail = entry.meta.payload_len - in.cursor_off;
      if (avail == 0) {
        ++in.cursor_entry;
        in.cursor_off = 0;
        continue;
      }
      const std::uint64_t n = std::min(avail, remaining);
      const std::byte* arena_src =
          static_cast<const std::byte*>(transport->recv_arena()) + slot + chunk_done;
      if (entry.landing.tier == MemoryTier::kDevice) {
        void* dst = static_cast<std::byte*>(
                        owner->port->device_write(entry.landing, entry.meta.payload_len)) +
                    in.cursor_off;
        copies.add(dst, arena_src, n);
      } else {
        copies.flush();
        if (transport->staging_in_use() == 0) {
          throw_rccl("host landing without prepared pinned staging");
        }
        std::byte* dst = owner->port->host_write(entry.landing, entry.meta.payload_len) +
                         in.cursor_off;
        transport->copy_d2h(dst, arena_src, n);
      }
      chunk_done += n;
      remaining -= n;
      in.cursor_off += n;
      if (in.cursor_off == entry.meta.payload_len) {
        ++in.cursor_entry;
        in.cursor_off = 0;
      }
    }
    slot += chunk;
  }
  copies.flush();
  if (wave == 0) queue_self_d2h();
}

void RcclOp::queue_self_copies_sync() {
  // R==1 同步路径(port 批量原语;末尾统一同步流)。入队中途异常时必须先
  // 排干拷贝流再允许上层释放源/落点;排干失败则拷贝完成状态不可确认,
  // 直接作业级终止,禁止普通清理后继续执行。
  bool has_self_out = false;
  for (const auto& out : out_edges) has_self_out = has_self_out || out.self;
  if (!has_self_out) return;
  const InEdge* in = self_in_edge();
  if (in == nullptr) throw_rccl("self edge without landing edge");
  const ScratchBudget budget{owner->cfg.device_memory_budget_mb,
                              owner->cfg.host_memory_budget_mb};
  const int device_id = owner->cfg.device_id;
  try {
  for (const auto& out : out_edges) {
    if (!out.self) continue;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
      const auto& oe = out.entries[i];
      const auto& ie = in->entries[i];
      if (oe.meta.payload_len == 0) continue;
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      if (src_dev && dst_dev) {
        const ScatterItem item{owner->port->device_write(ie.landing, ie.meta.payload_len), 0,
                               oe.meta.payload_len};
        owner->port->scatter_d2d(owner->cfg.device_id, owner->port->device_read(oe.payload),
                                 &item, 1, false, budget);
      } else if (!src_dev && dst_dev) {
        const ScatterItem item{owner->port->device_write(ie.landing, ie.meta.payload_len), 0,
                               oe.meta.payload_len};
        owner->port->scatter_h2d_batch(owner->cfg.device_id,
                                       owner->port->host_read(oe.payload, oe.meta.payload_len),
                                       &item, 1, budget);
      } else if (src_dev && !dst_dev) {
        const GatherItem item{owner->port->device_read(oe.payload), 0, oe.meta.payload_len};
        owner->port->gather_d2h_batch(owner->cfg.device_id,
                                      owner->port->host_write(ie.landing, ie.meta.payload_len),
                                      &item, 1, budget);
      } else {
        std::memcpy(owner->port->host_write(ie.landing, ie.meta.payload_len),
                    owner->port->host_read(oe.payload, oe.meta.payload_len),
                    oe.meta.payload_len);
      }
    }
  }
  } catch (...) {
    if (device_id >= 0) {
      try {
        owner->port->sync_copy_stream(device_id);
      } catch (...) {
        fail_job("single-rank copy drain failed after enqueue error");
      }
    }
    throw;
  }
  try {
    if (device_id >= 0) owner->port->sync_copy_stream(device_id);
  } catch (const std::exception& e) {
    fail_job(e.what());
  }
}

}  // namespace

RcclBlockExchange::RcclBlockExchange(bulk::DeviceBulkTransport* transport,
                                     PayloadTransferPort* port,
                                     RcclExchangeConfig config)
    : state_(std::make_unique<State>()) {
  const auto info = execution_session_info();  // 无活跃会话抛错(同 Mpi 契约)
  rank_ = info.rank;
  size_ = info.size;
  if (port == nullptr) throw_rccl("null payload transfer port");
  if (size_ > 1 && transport == nullptr) {
    throw_rccl("size>1 requires an installed session transport (ensure first)");
  }
  state_->transport = transport;
  state_->port = port;
  state_->cfg = std::move(config);
  state_->topology = session_topology();
  state_->rank = rank_;
  state_->size = size_;
}

RcclBlockExchange::~RcclBlockExchange() = default;

const RcclBlockExchange::DirectoryStats& RcclBlockExchange::directory_stats() const noexcept {
  return state_->directories;
}

std::uint64_t RcclBlockExchange::waves_submitted() const {
  return state_->transport != nullptr ? state_->transport->counters().waves : 0;
}

namespace {

// RCL1 flags follow the magic and version. Only ask for the route of
// an implicit directory. The decoder still validates the complete header.
std::uint16_t directory_flags(const std::vector<std::byte>& frame) noexcept {
  if (frame.size() < 8) return 0;
  return std::uint16_t(frame[6]) | (std::uint16_t(frame[7]) << 8);
}

void build_outbound_edges(int rank, int size, std::uint64_t seq,
                          const DirectoryLookup& lookup,
                          std::vector<OutboundBlocks>& outbound,
                          std::vector<OutEdge>& out_edges,
                          PrepareError& prep_error) {
  // 纯本地分组与目录编码:可恢复错误只记录票面,随后仍以空目录参与同一轮 NBX,
  // 失败最终在 W 投票中全体一致拒绝。
  try {
    std::map<int, std::vector<const compression::CompressedBlock*>> per_dst;
    for (auto& out : outbound) {
      if (out.dst < 0 || out.dst >= size) {
        prep_error.set("outbound dst out of range");
        continue;
      }
      auto& blocks = per_dst[out.dst];
      blocks.insert(blocks.end(), out.blocks.begin(), out.blocks.end());
    }
    for (auto& [dst, blocks] : per_dst) {
      bool has_null = false;
      for (const auto* block : blocks) has_null = has_null || block == nullptr;
      if (has_null) {
        prep_error.set("null block for dst");
        blocks.clear();
        continue;
      }
      std::sort(blocks.begin(), blocks.end(),
                [](const compression::CompressedBlock* a,
                   const compression::CompressedBlock* b) { return a->id < b->id; });
      for (std::size_t i = 1; i < blocks.size(); ++i) {
        if (blocks[i - 1]->id == blocks[i]->id) {
          prep_error.set("duplicate block id for dst");
          blocks.clear();
          break;
        }
      }
      if (blocks.empty()) continue;
      OutEdge edge;
      edge.dst = dst;
      edge.self = dst == rank;
      try {
        if (lookup && !edge.self && blocks.size() >= 16) {
          StaticDirectoryRoute route;
          lookup(rank, dst, route);
          edge.directory = encode_directory(rank, dst, seq, blocks, &route);
        } else {
          edge.directory = encode_directory(rank, dst, seq, blocks);
        }
      } catch (const std::exception& e) {
        prep_error.set(e);
        continue;
      }
      std::uint64_t off = 0;
      for (const auto* block : blocks) {
        OutEntry entry;
        entry.id = block->id;
        entry.meta = block->meta;
        entry.payload = block->payload;
        off += entry.meta.payload_len;  // 数据面仅载荷;信封只存在于目录
        edge.entries.push_back(std::move(entry));
      }
      edge.total = off;
      out_edges.push_back(std::move(edge));
    }
  } catch (const std::exception& e) {
    prep_error.set(e);
  }
  if (prep_error.has) {
    out_edges.clear();  // 不发送半套/无效目录;对端经投票统一清理
  }
}

std::vector<std::pair<int, std::vector<std::byte>>> exchange_remote_directories(
    RcclOp& op, int size, PrepareError& prep_error) {
  std::vector<std::pair<int, std::vector<std::byte>>> received;
  if (size <= 1) return received;
  std::vector<std::pair<int, std::vector<std::byte>>> outgoing;
  try {
    for (auto& edge : op.out_edges) {
      if (edge.self) continue;
      auto& st = *op.owner;
      ++st.directories.frames;
      const auto flags = directory_flags(edge.directory);
      st.directories.bitmap_frames += flags == kDirectoryBitmap;
      st.directories.all_zero_frames += flags == kDirectoryAllZero;
      st.directories.bytes += edge.directory.size();
      if (st.topology && st.topology->node_of_rank(st.rank) != st.topology->node_of_rank(edge.dst))
        st.directories.cross_node_bytes += edge.directory.size();
      outgoing.emplace_back(edge.dst, std::move(edge.directory));
    }
  } catch (const std::exception& e) {
    // 发送列表构建失败时仍以空目录参与同一轮 NBX，随后统一报告错误。
    prep_error.set(e);
    outgoing.clear();
  }
  try {
    received = exchange_bytes_sparse(outgoing);
  } catch (const std::exception& e) {
    // 无法安全完成 NBX 的资源错误:跳过该集体会让对端永久等待,只允许作业级终止。
    op.fail_job(e.what() != nullptr ? e.what() : "directory exchange failed");
  }
  return received;
}

void allocate_inbound_landings(RcclOp& op, PrepareError& prep_error) {
  const auto& st = *op.owner;
  DeviceLandingBatch landings(*st.port, st.cfg.device_id, st.cfg.device_memory_budget_mb);
  const bool device = st.cfg.device_id >= 0 && st.port->device_attached(st.cfg.device_id);
  if (device && !st.cfg.device_memory_budget_mb) {
    for (const auto& in : op.in_edges) {
      if (in.self) continue;
      for (const auto& entry : in.entries) landings.count(entry.meta.payload_len);
    }
  }
  for (auto& in : op.in_edges) {
    for (auto& entry : in.entries) {
      try {
        if (entry.meta.payload_len == 0) {
          entry.landing = kNullBuffer;  // Zero/Alias:仅信封,无载荷租约
        } else if (device) {
          entry.landing = landings.allocate(entry.meta.payload_len, in.self);
          if (entry.landing.null()) {
            entry.landing = st.port->allocate_host_payload(entry.meta.payload_len);
          }
        } else {
          entry.landing = st.port->allocate_host_payload(entry.meta.payload_len);
        }
      } catch (const std::exception& e) {
        prep_error.set(e);
        return;
      }
    }
  }
}

void prepare_round_staging(RcclOp& op, PrepareError& prep_error) {
  const auto& st = *op.owner;
  if (st.transport == nullptr) return;
  // 按实际搬运方向计价:纯 Device 交换不需要 pinned staging;自边跨层同样需要。
  // 容量只在此处(投票前)申请或扩容,传输阶段不再分配。共享准备序列见
  // prepare_staging_with_reclaim;账本不变量破坏是致命错误,容量拒绝汇入 W 票。
  const std::uint64_t host_bytes = op.host_staging_bytes();
  const std::uint64_t needed = std::min(kStagingCapBytes, host_bytes);
  const bool registered = st.transport == detail::session_bulk_slot().transport.get();
  bulk::StagingPrepResult prep;
  try {
    prep = bulk::prepare_staging_with_reclaim(
        *st.transport, needed, st.cfg.host_memory_budget_mb << 20,
        [&st] { return st.port->host_occupied_bytes(); },
        [&st] { return st.port->reclaim_host_idle(); }, registered);
  } catch (const std::exception& e) {
    op.fail_job(e.what() != nullptr ? e.what() : "pinned staging preparation failed");
  }
  if (prep == bulk::StagingPrepResult::kInvariantViolated) {
    op.fail_job("pinned staging exceeds host ledger (invariant violated)");
  }
  if (prep == bulk::StagingPrepResult::kUnavailable) {
    prep_error.set("pinned staging unavailable");
  }
}

void prepare_inbound_and_resources(
    RcclOp& op, int rank, int size, std::uint64_t seq,
    const DirectoryLookup& lookup,
    std::vector<std::pair<int, std::vector<std::byte>>>& received,
    PrepareError& prep_error) {
  const auto& st = *op.owner;
  // NBX 之后的任何本地异常仍须汇入 W 票,不得跳过集体投票。
  try {
    if (size > 1) {
      std::sort(received.begin(), received.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      for (auto& [src, frame] : received) {
        InEdge in;
        in.src = src;
        in.self = src == rank;
        try {
          const auto flags = directory_flags(frame);
          StaticDirectoryRoute route;
          const bool implicit = flags == kDirectoryBitmap || flags == kDirectoryAllZero;
          if (implicit && lookup) lookup(src, rank, route);
          auto dir = decode_directory(frame.data(), frame.size(), src, rank, seq,
                                      implicit && lookup ? &route : nullptr);
          in.total = dir.total_bytes;
          for (auto& dir_entry : dir.entries) {
            InEntry entry;
            entry.id = dir_entry.id;
            entry.meta = dir_entry.meta;
            in.entries.push_back(entry);
          }
        } catch (const std::exception& e) {
          prep_error.set(e);
          continue;
        }
        op.in_edges.push_back(std::move(in));
      }
    }
    for (const auto& edge : op.out_edges) {
      if (!edge.self) continue;
      InEdge in;
      in.src = rank;
      in.self = true;
      in.total = edge.total;
      for (const auto& oe : edge.entries) {
        InEntry entry;
        entry.id = oe.id;
        entry.meta = oe.meta;
        in.entries.push_back(entry);
      }
      op.in_edges.push_back(std::move(in));
    }
    std::sort(op.in_edges.begin(), op.in_edges.end(),
              [](const InEdge& a, const InEdge& b) { return a.src < b.src; });
    if (!prep_error.has) allocate_inbound_landings(op, prep_error);
    if (!prep_error.has) {
      std::vector<BufferHandle> handles;
      for (const auto& edge : op.out_edges) {
        for (const auto& entry : edge.entries) {
          if (entry.meta.payload_len > 0) handles.push_back(entry.payload);
        }
      }
      try {
        op.leases = ReadLeaseSet(st.port, std::move(handles));
      } catch (const std::exception& e) {
        prep_error.set(e);
      }
    }
    if (!prep_error.has) prepare_round_staging(op, prep_error);
    if (!prep_error.has) {
      // WavePlan 与结果容器在 W 前按已知上界预留:提交后不再分配。
      std::uint64_t remote_out = 0, remote_in = 0, in_entries = 0;
      for (const auto& edge : op.out_edges) {
        if (!edge.self) ++remote_out;
      }
      for (const auto& edge : op.in_edges) {
        if (!edge.self) ++remote_in;
        in_entries += edge.entries.size();
      }
      op.plan.sends.reserve(static_cast<std::size_t>(remote_out));
      op.plan.recvs.reserve(static_cast<std::size_t>(remote_in));
      op.plan.recv_chunks.reserve(static_cast<std::size_t>(remote_in));
      op.result_.reserve(static_cast<std::size_t>(in_entries));
    }
  } catch (const std::exception& e) {
    // 准备阶段可恢复失败(分配/解码/校验/暂存)统一汇入 W 错误票。
    prep_error.set(e);
  }
}

std::uint64_t negotiate_wave_count(RcclOp& op, int size, PrepareError& prep_error) {
  const auto& st = *op.owner;
  if (size <= 1) {
    if (prep_error.has) {
      op.cleanup_prepare();
      op.finished = true;
      op.close_round();
      throw_rccl(std::string("prepare failed: ") + prep_error.str());    }
    return 0;
  }
  std::uint64_t local_waves = 0;
  if (!prep_error.has) {
    try {
      std::vector<std::uint64_t> out_lens, in_lens;
      for (const auto& edge : op.out_edges) {
        if (!edge.self) out_lens.push_back(edge.total);
      }
      for (const auto& in : op.in_edges) {
        if (!in.self) in_lens.push_back(in.total);
      }
      const auto waves =
          minimum_waves(out_lens.data(), out_lens.size(), in_lens.data(),
                        in_lens.size(), st.transport->arena_capacity());
      if (waves) {
        local_waves = *waves;
      } else {
        prep_error.set("wave count exceeds kMaxWaves for arena capacity");
      }
    } catch (const std::exception& e) {
      // 本地票面准备失败也必须进入同一轮归约。
      prep_error.set(e);
    }
  }
  // Hot path: one MAX allreduce carries either the agreed wave count
  // or the error bit. Only on failure do we pay vote_error_or_throw's
  // second collective to broadcast the first-error rank's root cause.
  const std::uint64_t agreed =
      allreduce_max_u64(prep_error.has ? kVoteErrorBit : local_waves);
  if ((agreed & kVoteErrorBit) != 0) {
    try {
      vote_error_or_throw(prep_error.has ? prep_error.str() : std::string{});
    } catch (const UniformConfigError& e) {
      // Exchange prepare failures are execution failures, not recoverable
      // configuration errors (contrast result queries): convert after
      // the coordinated vote so the simulator takes its abort path.
      op.cleanup_prepare();
      op.finished = true;
      op.close_round();
      throw_rccl(std::string("prepare failed: ") + e.what());
    }
    // Unreachable: a set error bit implies some rank voted an error.
    throw_rccl("prepare failed: peer failure");
  }
  // W 成功即不可本地恢复:此后切片、gather、提交、scatter、event 的任何真实故障都直接作业级终止。
  op.committed = true;
  return agreed;
}

}  // namespace

ExchangeOperation RcclBlockExchange::begin(std::vector<OutboundBlocks> outbound) {
  return begin_routed(std::move(outbound), {});
}

ExchangeOperation RcclBlockExchange::begin_routed(std::vector<OutboundBlocks> outbound,
                                                  const DirectoryLookup& lookup) {
  State& st = *state_;
  if (st.op_open) throw_rccl("second begin while an operation is pending");
  if (st.poisoned) throw_rccl("exchange poisoned by an abandoned operation");
  std::unique_ptr<RcclOp> op;
  try {
    op = std::make_unique<RcclOp>();
  } catch (const std::bad_alloc&) {
    if (size_ > 1) {
      std::fprintf(stderr,
                   "compqsim: rccl exchange rank %d: operation allocation failed "
                   "(job abort 42)\n",
                   rank_);
      std::fflush(stderr);
      session_abort(42);
    }
    throw;
  }
  op->owner = &st;
  // 独占租约先行(轮次登记之前):第二个操作在同一 transport 上 begin 直接失败。
  if (st.transport != nullptr) {
    op->lease_.emplace(*st.transport);
  }
  detail::note_exchange_round_open();
  op->round_open = true;
  op->seq = st.round_seq;
  st.op_open = true;
  const std::uint64_t seq = st.round_seq;
  PrepareError prep_error;
  try {
    build_outbound_edges(rank_, size_, seq, lookup, outbound, op->out_edges, prep_error);
    auto received = exchange_remote_directories(*op, size_, prep_error);
    prepare_inbound_and_resources(*op, rank_, size_, seq, lookup, received, prep_error);
    const std::uint64_t waves = negotiate_wave_count(*op, size_, prep_error);
    op->waves_total = waves;
    for (auto& edge : op->out_edges) {
      edge.slicer = make_wave_slicer(edge.total, waves == 0 ? 1 : waves);
    }
    for (auto& in : op->in_edges) {
      in.slicer = make_wave_slicer(in.total, waves == 0 ? 1 : waves);
    }
    ++st.round_seq;
    if (size_ == 1 || st.transport == nullptr) {
      op->queue_self_copies_sync();  // 同步 port 路径(内部先排干再重抛)
      op->phase = RcclOp::Phase::kDone;
    } else {
      op->prepare_wave_plan();
      bool has_self = false;
      for (const auto& edge : op->out_edges) has_self = has_self || edge.self;
      op->self_stage = has_self ? RcclOp::SelfStage::kGather : RcclOp::SelfStage::kNone;
      op->phase = RcclOp::Phase::kGather;
      (void)op->poll();  // 首波推进尝试;暂停时保持 kGather 等待恢复
    }
  } catch (const std::exception& e) {
    if (op->committed) {
      op->fail_job(e.what() != nullptr ? e.what() : "exchange failed after commitment");
    }
    if (!op->finished) {
      op->cleanup_prepare();
      op->close_round();
      op->finished = true;
    }
    throw;
  } catch (...) {
    if (op->committed) {
      op->fail_job("unknown exception after commitment");
    }
    if (!op->finished) {
      op->cleanup_prepare();
      op->close_round();
      op->finished = true;
    }
    throw;
  }
  return ExchangeOperation::make(std::move(op));
}

}  // namespace communication
}  // namespace compqsim
