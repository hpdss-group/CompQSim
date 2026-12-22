// RcclBlockExchange 实现:Prepare(NBX 目录/落点/租约/预留/W 票)→
// Submit(gather+Group)→ Submitting(poll_submit)→ Scatter(同流排队)→
// Event(hipEventQuery)→ Host commit → Next wave/Done(计划 C4)。
#include "communication/rccl_exchange.hpp"

#include <algorithm>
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

namespace compqsim {
namespace communication {
namespace {

constexpr std::uint64_t kVoteErrorBit = std::uint64_t{1} << 63;
constexpr std::uint64_t kStagingCapBytes = std::uint64_t{8} << 20;

[[noreturn]] void throw_rccl(const std::string& what) {
  throw std::runtime_error("compqsim: rccl exchange: " + what);
}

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

struct WavePlan {
  std::vector<bulk::WaveIo> sends;
  std::vector<bulk::WaveIo> recvs;
  // 每条非自入边本波 chunk 长度(与非自入边迭代同序,含零块)。
  std::vector<std::uint64_t> recv_chunks;
};

}  // namespace

struct RcclBlockExchange::State {
  bulk::DeviceBulkTransport* transport = nullptr;
  PayloadTransferPort* port = nullptr;
  RcclExchangeConfig cfg;
  int rank = 0;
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
  bool submitted_any = false;
  std::uint64_t seq = 0;
  enum class Phase { kSubmitting, kInFlight, kDone };
  bool self_async_ = false;  // 自边已排队异步拷贝(H2D/D2D/D2H)
  Phase phase = Phase::kDone;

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

  // ---- 拷贝分发 ----
  // 源载荷段 → arena 发送偏移。Host 段经 copy_h2d bump 填充 staging tile
  // (多小块共享同一 tile 不等待),Device 段直接 D2D 入队;全部在 submit 前入队。
  void queue_gather_piece(void* arena_base, std::uint64_t arena_off, const void* src,
                          std::uint64_t bytes, bool src_is_device) {
    if (bytes == 0) return;
    auto* transport = owner->transport;
    auto* dst = static_cast<std::byte*>(arena_base) + arena_off;
    if (src_is_device) {
      transport->copy_d2d(dst, src, bytes);
    } else {
      transport->copy_h2d(dst, src, bytes);
    }
  }

  void queue_wave(std::uint64_t w) {
    submitted_any = true;  // 自此失败不可本地清理(在途拷贝可能引用源/落点)
    auto* transport = owner->transport;
    plan = WavePlan{};
    // 接收切片独立推导(src 升序槽累计);recv_chunks 与非自入边迭代同序(含零块)。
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
    // 发送 gather(dst 升序槽累计;边内游标顺序推进)。
    std::uint64_t send_slot = 0;
    for (auto& out : out_edges) {
      if (out.self) continue;
      const std::uint64_t chunk = out.slicer.take();
      if (chunk == 0) continue;
      std::uint64_t remaining = chunk;
      std::uint64_t copied = 0;
      while (remaining > 0) {
        const auto& entry = out.entries[out.cursor_entry];
        const std::uint64_t avail = entry.meta.payload_len - out.cursor_off;
        if (avail == 0) {
          ++out.cursor_entry;
          out.cursor_off = 0;
          continue;
        }
        const std::uint64_t n = std::min(avail, remaining);
        const bool is_dev = entry.payload.tier == MemoryTier::kDevice &&
                            !entry.payload.null();
        const void* src = is_dev
                              ? owner->port->device_read(entry.payload)
                              : owner->port->host_read(entry.payload,
                                                       entry.meta.payload_len);
        queue_gather_piece(transport->send_arena(), send_slot + copied,
                           static_cast<const std::byte*>(src) + out.cursor_off, n, is_dev);
        copied += n;
        remaining -= n;
        out.cursor_off += n;
        if (out.cursor_off == entry.meta.payload_len) {
          ++out.cursor_entry;
          out.cursor_off = 0;
        }
      }
      plan.sends.push_back(bulk::WaveIo{out.dst, send_slot, chunk});
      send_slot += chunk;
    }
    // 自发自收:本地直达拷贝每轮仅首波执行一次(同流,波次事件覆盖)。
    if (w == 0) queue_self_gather();
    transport->submit_wave(plan.sends.data(), plan.sends.size(), plan.recvs.data(),
                           plan.recvs.size());
    // 同步接受(热路径)当场排齐 scatter 并记录事件;仅真 InProgress 才轮询。
    if (!transport->submit_in_progress()) {
      queue_scatter();
      transport->record_event();
      phase = Phase::kInFlight;
    } else {
      phase = Phase::kSubmitting;
    }
  }

  void queue_self_gather();
  void queue_self_d2h();
  void queue_self_copies_sync();
  void queue_scatter();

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
      if (phase == Phase::kSubmitting) {
        if (!transport->poll_submit()) return false;
        queue_scatter();
        transport->record_event();
        phase = Phase::kInFlight;  // 直通下方事件检查,不空转一轮
      }
      // kInFlight:事件推进期间持续检查 communicator 异步错误。
      // event_ready 内部排干 D2H tile 队列后才查波次事件。
      transport->check_async_error();
      if (!transport->event_ready()) return false;
      ++wave;
      if (wave < waves_total) {
        queue_wave(wave);
        return false;
      }
      phase = Phase::kDone;
      return true;
    } catch (const std::exception& e) {
      fail_job(e.what());
    }
  }

  std::vector<compression::CompressedBlock> complete() override {
    if (finished) {
      throw std::invalid_argument("compqsim: rccl exchange: complete() called twice");
    }
    while (!poll()) {
      std::this_thread::yield();
    }
    std::vector<compression::CompressedBlock> result;
    for (auto& in : in_edges) {
      for (auto& entry : in.entries) {
        compression::CompressedBlock block;
        block.id = entry.id;
        block.meta = entry.meta;
        block.payload = entry.landing;
        entry.landing = kNullBuffer;  // 所有权转移至结果块
        result.push_back(std::move(block));
      }
    }
    leases.release();
    lease_.reset();
    finished = true;
    close_round();
    return result;
  }

  void abandon() override {
    if (finished) return;
    if (submitted_any) {
      fail_job("exchange operation abandoned after submission");
    }
    owner->poisoned = true;
    cleanup_prepare();
    finished = true;
    close_round();
  }
};

void RcclOp::queue_self_gather() {
  // 自边 gather:out.entries 与对应 in.entries 同目录同序。
  // Host→Device/Device→Device 入队;Host→Host 立即 memcpy;Device→Host 推迟到首波 scatter。
  bool has_self_out = false;
  for (const auto& out : out_edges) has_self_out = has_self_out || out.self;
  if (!has_self_out) return;
  const InEdge* in = self_in_edge();
  if (in == nullptr) throw_rccl("self edge without landing edge");
  auto* transport = owner->transport;
  for (const auto& out : out_edges) {
    if (!out.self) continue;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
      const auto& oe = out.entries[i];
      const auto& ie = in->entries[i];
      if (oe.meta.payload_len == 0) continue;
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      if (src_dev && dst_dev) {
        transport->copy_d2d(owner->port->device_write(ie.landing, ie.meta.payload_len),
                            owner->port->device_read(oe.payload), oe.meta.payload_len);
        self_async_ = true;
      } else if (!src_dev && dst_dev) {
        transport->copy_h2d(owner->port->device_write(ie.landing, ie.meta.payload_len),
                            owner->port->host_read(oe.payload, oe.meta.payload_len),
                            oe.meta.payload_len);
        self_async_ = true;
      } else if (!src_dev && !dst_dev) {
        std::memcpy(owner->port->host_write(ie.landing, ie.meta.payload_len),
                    owner->port->host_read(oe.payload, oe.meta.payload_len),
                    oe.meta.payload_len);
      }  // src_dev && !dst_dev:queue_self_d2h 处理
    }
  }
}

void RcclOp::queue_self_d2h() {
  bool has_self_out = false;
  for (const auto& out : out_edges) has_self_out = has_self_out || out.self;
  if (!has_self_out) return;
  const InEdge* in = self_in_edge();
  if (in == nullptr) throw_rccl("self edge without landing edge");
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
  // recv arena → 落点:Device 落点立即 D2D 入队;Host 落点仅入队内部 D2H 队列
  // (transport 按 tile 打包/切片,record_event/event_ready 时排干)。
  auto* transport = owner->transport;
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
        transport->copy_d2d(dst, arena_src, n);
      } else {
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
  if (wave == 0) queue_self_d2h();
}

void RcclOp::queue_self_copies_sync() {
  // R==1 同步路径(port 批量原语;末尾统一同步流)。
  bool has_self_out = false;
  for (const auto& out : out_edges) has_self_out = has_self_out || out.self;
  if (!has_self_out) return;
  const InEdge* in = self_in_edge();
  if (in == nullptr) throw_rccl("self edge without landing edge");
  const ScratchBudget budget{owner->cfg.device_memory_budget_mb,
                              owner->cfg.host_memory_budget_mb};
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
  if (owner->cfg.device_id >= 0) owner->port->sync_copy_stream(owner->cfg.device_id);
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
  state_->rank = rank_;
}

RcclBlockExchange::~RcclBlockExchange() = default;

std::uint64_t RcclBlockExchange::waves_submitted() const {
  return state_->transport != nullptr ? state_->transport->counters().waves : 0;
}

ExchangeOperation RcclBlockExchange::begin(std::vector<OutboundBlocks> outbound) {
  State& st = *state_;
  if (st.op_open) throw_rccl("second begin while an operation is pending");
  if (st.poisoned) throw_rccl("exchange poisoned by an abandoned operation");
  auto op = std::make_unique<RcclOp>();
  op->owner = &st;
  // 独占租约先行(轮次登记之前):第二个操作在同一 transport 上 begin
  // 直接失败,不登记轮次、不触碰在途数据。
  if (st.transport != nullptr) {
    op->lease_.emplace(*st.transport);
  }
  detail::note_exchange_round_open();
  op->round_open = true;
  op->seq = st.round_seq;
  st.op_open = true;
  const std::uint64_t seq = st.round_seq;
  std::string local_error;
  const auto set_error = [&local_error](std::string what) {
    if (local_error.empty()) local_error = std::move(what);
  };
  try {
   // ---- 阶段 1:本地分组 + 目录编码(纯本地;失败清空发送目录) ----
   // 本阶段不触碰集体通道:可恢复错误只记录票面,随后仍以空目录参与同一
   // 轮 NBX,失败最终在 W 投票中全体一致拒绝(审阅 P0-2)。
   try {
    std::map<int, std::vector<const compression::CompressedBlock*>> per_dst;
    for (auto& out : outbound) {
      if (out.dst < 0 || out.dst >= size_) {
        set_error("outbound dst " + std::to_string(out.dst) + " out of range");
        continue;
      }
      auto& blocks = per_dst[out.dst];
      blocks.insert(blocks.end(), out.blocks.begin(), out.blocks.end());
    }
    for (auto& [dst, blocks] : per_dst) {
      bool has_null = false;
      for (const auto* block : blocks) has_null = has_null || block == nullptr;
      if (has_null) {
        set_error("null block for dst " + std::to_string(dst));
        blocks.clear();
        continue;
      }
      std::sort(blocks.begin(), blocks.end(),
                [](const compression::CompressedBlock* a,
                   const compression::CompressedBlock* b) { return a->id < b->id; });
      for (std::size_t i = 1; i < blocks.size(); ++i) {
        if (blocks[i - 1]->id == blocks[i]->id) {
          set_error("duplicate block id for dst " + std::to_string(dst));
          blocks.clear();
          break;
        }
      }
      if (blocks.empty()) continue;
      OutEdge edge;
      edge.dst = dst;
      edge.self = dst == rank_;
      try {
        edge.directory = encode_directory(rank_, dst, seq, blocks);
      } catch (const std::exception& e) {
        set_error(e.what());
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
      op->out_edges.push_back(std::move(edge));
    }
   } catch (const std::exception& e) {
     set_error(std::string("directory: ") + e.what());
   }
   if (!local_error.empty()) {
     op->out_edges.clear();  // 不发送半套/无效目录;对端经投票统一清理
   }
   // ---- 阶段 2a:目录发送 → NBX(全体必须进入同一轮集体) ----
   std::vector<std::pair<int, std::vector<std::byte>>> received;
   if (size_ > 1) {
      std::vector<std::pair<int, std::vector<std::byte>>> outgoing;
      try {
        for (const auto& edge : op->out_edges) {
          if (!edge.self) outgoing.emplace_back(edge.dst, edge.directory);
        }
      } catch (const std::exception& e) {
        // 目录副本都构造不出:以空目录参与同一轮 NBX,失败最终走 W 票。
        set_error(std::string("directory send: ") + e.what());
        outgoing.clear();
      }
      try {
        received = exchange_bytes_sparse(outgoing);
      } catch (const std::exception& e) {
        // 无法安全完成 NBX 的资源错误:跳过该集体再执行另一项集体会让
        // 对端永久等待,因此只允许作业级终止(审阅 P0-2)。
        const std::string what = "directory exchange: " + std::string(e.what());
        op->fail_job(what.c_str());
      }
   }
   // ---- 阶段 2b/3:解码 + 自边 + 落点/租约/staging ----
   // NBX 之后的任何本地异常仍须汇入 W 票,不得跳过集体投票。
   try {
      if (size_ > 1) {
        std::sort(received.begin(), received.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& [src, frame] : received) {
          InEdge in;
          in.src = src;
          in.self = src == rank_;
          try {
            auto dir = decode_directory(frame.data(), frame.size(), src, rank_, seq);
            in.total = dir.total_bytes;
            for (auto& dir_entry : dir.entries) {
              InEntry entry;
              entry.id = dir_entry.id;
              entry.meta = dir_entry.meta;
              in.entries.push_back(entry);
            }
          } catch (const std::exception& e) {
            set_error(e.what());
            continue;
          }
          op->in_edges.push_back(std::move(in));
        }
      }
      // 自边入边(本地目录同源)。
      for (const auto& edge : op->out_edges) {
        if (!edge.self) continue;
        InEdge in;
        in.src = rank_;
        in.self = true;
        in.total = edge.total;
        for (const auto& oe : edge.entries) {
          InEntry entry;
          entry.id = oe.id;
          entry.meta = oe.meta;
          in.entries.push_back(entry);
        }
        op->in_edges.push_back(std::move(in));
      }
      std::sort(op->in_edges.begin(), op->in_edges.end(),
                [](const InEdge& a, const InEdge& b) { return a.src < b.src; });
      if (local_error.empty()) {
        for (auto& in : op->in_edges) {
          for (auto& entry : in.entries) {
            try {
              if (entry.meta.payload_len == 0) {
                entry.landing = kNullBuffer;  // Zero/Alias:仅信封,无载荷租约
              } else if (st.cfg.device_id >= 0 && st.port->device_attached(st.cfg.device_id)) {
                entry.landing = st.port->try_allocate_device_payload(
                    entry.meta.payload_len, st.cfg.device_id, st.cfg.device_memory_budget_mb);
                if (entry.landing.null()) {
                  entry.landing = st.port->allocate_host_payload(entry.meta.payload_len);
                }
              } else {
                entry.landing = st.port->allocate_host_payload(entry.meta.payload_len);
              }
            } catch (const std::exception& e) {
              set_error(std::string("landing allocation: ") + e.what());
              break;
            }
          }
          if (!local_error.empty()) break;
        }
      }
      if (local_error.empty()) {
        std::vector<BufferHandle> handles;
        for (const auto& edge : op->out_edges) {
          for (const auto& entry : edge.entries) {
            if (entry.meta.payload_len > 0) handles.push_back(entry.payload);
          }
        }
        try {
          op->leases = ReadLeaseSet(st.port, std::move(handles));
        } catch (const std::exception& e) {
          set_error(std::string("read lease: ") + e.what());
        }
      }
      if (local_error.empty() && st.transport != nullptr) {
        // 按实际搬运方向计价:纯 Device 交换不需要 pinned staging;自边的
        // 跨层(Host↔Device)同样需要。容量只在此处(投票前)申请或扩容,
        // 传输阶段不再分配(审阅 P1-3/P1-4)。
        const std::uint64_t host_bytes = op->host_staging_bytes();
        const std::uint64_t in_use = st.transport->staging_in_use();
        const std::uint64_t needed = std::min(kStagingCapBytes, host_bytes);
        // 防下溢净余量口径(与查询路径共用):occupied 已含现存 staging 登记,
        // 以 occupied-in_use 为非 staging 占用基数,上限 = 预算 - 基数。
        std::uint64_t max_total = std::numeric_limits<std::uint64_t>::max();
        if (st.cfg.host_memory_budget_mb != 0) {
          const std::uint64_t budget = st.cfg.host_memory_budget_mb << 20;
          const std::uint64_t occupied = st.port->host_occupied_bytes();
          const std::uint64_t base = occupied > in_use ? occupied - in_use : 0;
          max_total = budget > base ? budget - base : 0;
        }
        // 本轮无 Host 搬运但存在预算时也要收缩超额闲置 staging(跨 run 恢复)。
        if (needed > 0 || (st.cfg.host_memory_budget_mb != 0 && in_use > max_total)) {
          if (st.transport->prepare_staging(needed, max_total) == 0 && needed > 0) {
            set_error("pinned staging unavailable");
          }
        }
      }
   } catch (const std::exception& e) {
     // 准备阶段可恢复失败(分配/解码/校验/暂存)统一汇入 W 错误票。
     set_error(std::string("prepare: ") + e.what());
   }
   // ---- W 协商票 ----
    std::uint64_t waves = 0;
    if (size_ > 1) {
      std::uint64_t vote = kVoteErrorBit;
      try {
        if (local_error.empty()) {
          std::vector<std::uint64_t> out_lens, in_lens;
          for (const auto& edge : op->out_edges) {
            if (!edge.self) out_lens.push_back(edge.total);
          }
          for (const auto& in : op->in_edges) {
            if (!in.self) in_lens.push_back(in.total);
          }
          const auto local_waves =
              minimum_waves(out_lens.data(), out_lens.size(), in_lens.data(),
                            in_lens.size(), st.transport->arena_capacity());
          if (local_waves) {
            vote = *local_waves;
          } else {
            set_error("wave count exceeds kMaxWaves for arena capacity");
          }
        }
      } catch (const std::exception& e) {
        // 本地票面准备失败也必须进入同一轮归约。
        set_error(std::string("wave vote: ") + e.what());
      }
      const std::uint64_t agreed = allreduce_max_u64(vote);
      if (agreed & kVoteErrorBit) {
        op->cleanup_prepare();
        op->finished = true;
        op->close_round();
        throw_rccl(std::string("prepare failed: ") +
                   (local_error.empty() ? std::string("peer failure") : local_error));
      }
      waves = agreed;
    } else if (!local_error.empty()) {
      op->cleanup_prepare();
      op->finished = true;
      op->close_round();
      throw_rccl("prepare failed: " + local_error);
    }
    // ---- 切片器与首波提交 ----
    op->waves_total = waves;
    for (auto& edge : op->out_edges) {
      edge.slicer = make_wave_slicer(edge.total, waves == 0 ? 1 : waves);
    }
    for (auto& in : op->in_edges) {
      in.slicer = make_wave_slicer(in.total, waves == 0 ? 1 : waves);
    }
    ++st.round_seq;
    if (size_ == 1 || st.transport == nullptr) {
      op->submitted_any = true;
      op->queue_self_copies_sync();  // 同步 port 路径
      if (st.transport != nullptr) st.transport->stream_synchronize();
      op->phase = RcclOp::Phase::kDone;
    } else if (waves == 0) {
      // 无远端流量:自边 gather → 自边 D2H 入队 → 事件等待(无异步工作直接完成)。
      op->submitted_any = true;
      op->queue_self_gather();
      op->queue_self_d2h();
      if (op->self_async_) {
        st.transport->record_event();
        op->phase = RcclOp::Phase::kInFlight;
      } else {
        op->phase = RcclOp::Phase::kDone;
      }
    } else {
      op->queue_wave(0);
    }
  } catch (const std::exception& e) {
    if (op->submitted_any) {
      op->fail_job(e.what());  // 提交后失败:作业级中止(不带在途操作展开)
    }
    if (!op->finished) {
      op->cleanup_prepare();
      op->close_round();
      op->finished = true;
    }
    throw;
  } catch (...) {
    if (op->submitted_any) {
      op->fail_job("unknown exception after submission");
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
