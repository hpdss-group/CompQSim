// RcclBlockExchange 实现:Prepare(NBX 目录/落点/租约/预留/W 票)→
// Submit(gather+Group)→ Submitting(poll_submit)→ Scatter(同流排队)→
// Event(hipEventQuery)→ Host commit → Next wave/Done(计划 C4)。
#include "communication/rccl_exchange.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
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
#include "communication/wire_codec_internal.hpp"
#include "compression/envelope_format.hpp"
#include "compqsim/execution_session.hpp"

namespace compqsim {
namespace communication {
namespace {

constexpr std::uint64_t kVoteErrorBit = std::uint64_t{1} << 63;
constexpr std::uint64_t kStagingCapBytes = std::uint64_t{8} << 20;

[[noreturn]] void throw_rccl(const std::string& what) {
  throw std::runtime_error("compqsim: rccl exchange: " + what);
}

struct OutEntry {
  BlockId id = 0;
  compression::BlockMeta meta;
  BufferHandle payload;
  std::vector<std::byte> envelope;  // Host 信封字节(目录外独立持有)
  std::uint64_t packet_off = 0;     // 在边流中的字节偏移
  std::uint64_t env_bytes() const { return envelope.size(); }
};

struct OutEdge {
  int dst = -1;
  bool self = false;
  std::vector<OutEntry> entries;
  std::vector<std::byte> directory;
  std::uint64_t total = 0;
  WaveSlicer slicer;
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
};

struct WavePlan {
  std::vector<bulk::WaveIo> sends;
  std::vector<bulk::WaveIo> recvs;
  // 每条入边本波 [before, before+chunk)(与 recvs 同序,仅远端边)。
  std::vector<std::pair<std::uint64_t, std::uint64_t>> in_ranges;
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
  std::optional<BulkTransportLease> lease;  // transport 在场时占用令牌
  ReadLeaseSet leases;
  std::vector<OutEdge> out_edges;  // dst 升序
  std::vector<InEdge> in_edges;    // src 升序
  std::uint64_t waves_total = 0;
  std::uint64_t wave = 0;
  WavePlan plan;
  bool round_open = false;
  bool submitted_any = false;
  std::uint64_t seq = 0;
  enum class Phase { kSubmitting, kCommit, kDone };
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
    lease.reset();
  }

  void close_round() {
    if (round_open) {
      round_open = false;
      detail::note_exchange_round_closed();
      owner->op_open = false;
    }
  }

  // ---- 拷贝分发 ----
  // 源载荷段(设备指针或主机指针)+ 长度 → arena 发送/接收偏移。
  void queue_gather_piece(void* arena_base, std::uint64_t arena_off, const void* src,
                          std::uint64_t bytes, bool src_is_device) {
    if (bytes == 0) return;
    auto* transport = owner->transport;
    std::byte* dst = static_cast<std::byte*>(arena_base) + arena_off;
    if (src_is_device) {
      transport->copy_d2d(dst, src, bytes);
    } else {
      transport->copy_h2d(dst, src, bytes);
    }
  }

  void queue_wave(std::uint64_t w) {
    (void)w;
    submitted_any = true;  // 自此失败不可本地清理(在途拷贝可能引用源/落点)
    auto* transport = owner->transport;
    plan = WavePlan{};
    // 接收切片独立推导(src 升序槽累计)。
    std::uint64_t recv_slot = 0;
    for (auto& in : in_edges) {
      if (in.self) continue;
      const std::uint64_t before = in.slicer.cursor;
      const std::uint64_t chunk = in.slicer.take();
      plan.in_ranges.emplace_back(before, chunk);
      if (chunk > 0) {
        plan.recvs.push_back(bulk::WaveIo{in.src, recv_slot, chunk});
        recv_slot += chunk;
      }
    }
    // 发送 gather(dst 升序槽累计)。
    std::uint64_t send_slot = 0;
    for (auto& out : out_edges) {
      if (out.self) continue;
      const std::uint64_t before = out.slicer.cursor;
      const std::uint64_t chunk = out.slicer.take();
      if (chunk == 0) continue;
      const std::uint64_t end = before + chunk;
      std::uint64_t copied = 0;
      for (const auto& entry : out.entries) {
        const std::uint64_t e_lo = entry.packet_off;
        const std::uint64_t e_hi = e_lo + entry.env_bytes() + entry.meta.payload_len;
        if (e_hi <= before || e_lo >= end) continue;
        const std::uint64_t lo = std::max(before, e_lo);
        const std::uint64_t hi = std::min(end, e_hi);
        const std::uint64_t env_hi = e_lo + entry.env_bytes();
        if (lo < env_hi) {
          const std::uint64_t n = std::min(hi, env_hi) - lo;
          queue_gather_piece(transport->send_arena(), send_slot + copied,
                             entry.envelope.data() + (lo - e_lo), n, false);
          copied += n;
        }
        if (hi > std::max(lo, env_hi)) {
          const std::uint64_t p_lo = std::max(lo, env_hi);
          const std::uint64_t n = hi - p_lo;
          const bool is_dev = entry.payload.tier == MemoryTier::kDevice &&
                              !entry.payload.null();
          const void* src = is_dev
                                ? owner->port->device_read(entry.payload)
                                : owner->port->host_read(entry.payload,
                                                         entry.meta.payload_len);
          const std::byte* src_b = static_cast<const std::byte*>(src) +
                                   (p_lo - env_hi);
          queue_gather_piece(transport->send_arena(), send_slot + copied, src_b, n, is_dev);
          copied += n;
        }
      }
      plan.sends.push_back(bulk::WaveIo{out.dst, send_slot, chunk});
      send_slot += chunk;
    }
    // 自发自收:本地直达拷贝(同流,事件覆盖)。
    queue_self_copies();
    transport->submit_wave(plan.sends.data(), plan.sends.size(), plan.recvs.data(),
                           plan.recvs.size());
    phase = Phase::kSubmitting;
  }

  void queue_self_copies();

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
        queue_scatter_impl();
        transport->record_event();
        phase = Phase::kCommit;
        return false;
      }
      // kCommit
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

  void queue_scatter_impl();  // 定义见下方(需完整 InEdge 布局)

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
    lease.reset();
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

// queue_scatter_impl:整体定义在此(见 RcclOp 之后的前置声明衔接)。
void RcclOp::queue_scatter_impl() {
  auto* transport = owner->transport;
  std::uint64_t slot = 0;
  std::size_t range_idx = 0;
  for (auto& in : in_edges) {
    if (in.self) continue;
    const auto [before, chunk] = plan.in_ranges[range_idx++];
    if (chunk == 0) continue;
    const std::uint64_t end = before + chunk;
    std::uint64_t entry_off = 0;
    for (auto& entry : in.entries) {
      const std::uint64_t env = compression::envelope_header_size(entry.meta);
      const std::uint64_t e_lo = entry_off;
      const std::uint64_t e_hi = e_lo + env + entry.meta.payload_len;
      entry_off = e_hi;
      const std::uint64_t p_lo = std::max(before, e_lo + env);
      const std::uint64_t p_hi = std::min(end, e_hi);
      if (p_hi <= p_lo) continue;
      const std::uint64_t n = p_hi - p_lo;
      const std::uint64_t arena_off = slot + (p_lo - before);
      const std::uint64_t dst_off = p_lo - (e_lo + env);
      if (entry.landing.tier == MemoryTier::kDevice) {
        void* dst = static_cast<std::byte*>(
                        owner->port->device_write(entry.landing, entry.meta.payload_len)) +
                    dst_off;
        transport->copy_d2d(dst,
                            static_cast<const std::byte*>(transport->recv_arena()) +
                                arena_off,
                            n);
      } else {
        std::byte* dst = owner->port->host_write(entry.landing, entry.meta.payload_len) +
                         dst_off;
        transport->copy_d2h(dst,
                            static_cast<const std::byte*>(transport->recv_arena()) +
                                arena_off,
                            n);
      }
    }
    slot += chunk;
  }
}

void RcclOp::queue_self_copies() {
  // 自边:out.entries 与对应 in.entries 同目录同序。
  for (auto& out : out_edges) {
    if (!out.self) continue;
    // 找同源 in_edge(self 的 src == 本 rank)。
    InEdge* in = nullptr;
    for (auto& cand : in_edges) {
      if (cand.self) { in = &cand; break; }
    }
    if (in == nullptr) throw_rccl("self edge without landing edge");
    auto* transport = owner->transport;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
      const auto& oe = out.entries[i];
      auto& ie = in->entries[i];
      if (oe.meta.payload_len == 0) continue;
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      if (transport != nullptr) {
        const void* src = src_dev ? owner->port->device_read(oe.payload)
                                  : owner->port->host_read(oe.payload, oe.meta.payload_len);
        if (dst_dev) {
          void* dst = owner->port->device_write(ie.landing, ie.meta.payload_len);
          if (src_dev) {
            transport->copy_d2d(dst, src, oe.meta.payload_len);
          } else {
            transport->copy_h2d(dst, src, oe.meta.payload_len);
          }
        } else {
          std::byte* dst = owner->port->host_write(ie.landing, ie.meta.payload_len);
          if (src_dev) {
            transport->copy_d2h(dst, src, oe.meta.payload_len);
          } else {
            std::memcpy(dst, src, oe.meta.payload_len);
          }
        }
      } else {
        // R==1 同步路径(port 批量原语;末尾统一同步流)。
        const ScratchBudget budget{owner->cfg.device_memory_budget_mb,
                                    owner->cfg.host_memory_budget_mb};
        if (src_dev && dst_dev) {
          const ScatterItem item{owner->port->device_write(ie.landing, ie.meta.payload_len),
                                 0, oe.meta.payload_len};
          owner->port->scatter_d2d(owner->cfg.device_id,
                                   owner->port->device_read(oe.payload), &item, 1, false,
                                   budget);
        } else if (!src_dev && dst_dev) {
          const ScatterItem item{owner->port->device_write(ie.landing, ie.meta.payload_len),
                                 0, oe.meta.payload_len};
          owner->port->scatter_h2d_batch(owner->cfg.device_id,
                                         owner->port->host_read(oe.payload,
                                                              oe.meta.payload_len),
                                         &item, 1, budget);
        } else if (src_dev && !dst_dev) {
          const GatherItem item{owner->port->device_read(oe.payload), 0,
                                oe.meta.payload_len};
          owner->port->gather_d2h_batch(owner->cfg.device_id,
                                        owner->port->host_write(ie.landing,
                                                              ie.meta.payload_len),
                                        &item, 1, budget);
        } else {
          std::memcpy(owner->port->host_write(ie.landing, ie.meta.payload_len),
                      owner->port->host_read(oe.payload, oe.meta.payload_len),
                      oe.meta.payload_len);
        }
      }
    }
    if (owner->transport == nullptr && owner->cfg.device_id >= 0) {
      owner->port->sync_copy_stream(owner->cfg.device_id);
    }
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
  detail::note_exchange_round_open();
  op->round_open = true;
  op->seq = st.round_seq;
  st.op_open = true;
  // 占用令牌仅约束会话 transport 的重建(工厂直建的测试 transport 不取令牌)。
  if (st.transport != nullptr &&
      st.transport == detail::session_bulk_transport()) {
    op->lease.emplace();
  }
  const std::uint64_t seq = st.round_seq;
  std::string local_error;
  const auto set_error = [&local_error](std::string what) {
    if (local_error.empty()) local_error = std::move(what);
  };
  try {
    // ---- 本地分组 + 目录编码 ----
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
        entry.packet_off = off;
        wire_codec::write_envelope_header(entry.envelope, *block,
                                          "compqsim: rccl exchange: no wire encoding");
        off += entry.envelope.size() + entry.meta.payload_len;
        edge.entries.push_back(std::move(entry));
      }
      edge.total = off;
      op->out_edges.push_back(std::move(edge));
    }
    // ---- 目录 NBX + 解码(size>1 集体;错误票在后) ----
    if (size_ > 1) {
      std::vector<std::pair<int, std::vector<std::byte>>> outgoing;
      for (const auto& edge : op->out_edges) {
        if (!edge.self) outgoing.emplace_back(edge.dst, edge.directory);
      }
      auto received = exchange_bytes_sparse(outgoing);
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
    // ---- 落点分配 + 租约 + staging 预留(提交前) ----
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
      std::uint64_t host_bytes = 0;
      for (const auto& edge : op->out_edges) {
        if (!edge.self) host_bytes += edge.total;  // 信封恒 Host;载荷段另计(上界)
      }
      for (const auto& in : op->in_edges) {
        if (in.self) continue;
        for (const auto& entry : in.entries) {
          if (entry.landing.tier == MemoryTier::kHost) host_bytes += entry.meta.payload_len;
        }
      }
      if (host_bytes > 0) {
        const std::uint64_t in_use = st.transport->staging_in_use();
        const std::uint64_t needed = std::min(kStagingCapBytes, host_bytes);
        std::uint64_t limit_total = std::max(in_use, needed);
        if (st.cfg.host_memory_budget_mb != 0) {
          // occupied 已含现存 staging 登记;新增量上限 = 当前余量。
          const std::uint64_t budget = st.cfg.host_memory_budget_mb << 20;
          const std::uint64_t occupied = st.port->host_occupied_bytes();
          const std::uint64_t room = budget > occupied ? budget - occupied : 0;
          const std::uint64_t growth_want = needed > in_use ? needed - in_use : 0;
          if (growth_want > room && room == 0 && in_use == 0) {
            set_error("host budget exhausted for pinned staging");
          }
          limit_total = in_use + std::min(growth_want, room);
        }
        st.transport->set_staging_limit(limit_total);
        if (local_error.empty() && st.transport->staging_in_use() == 0 &&
            st.transport->ensure_staging(limit_total) == 0) {
          set_error("pinned staging unavailable");
        }
      }
    }
    // ---- W 协商票 ----
    std::uint64_t waves = 0;
    if (size_ > 1) {
      std::vector<std::uint64_t> out_lens, in_lens;
      for (const auto& edge : op->out_edges) {
        if (!edge.self) out_lens.push_back(edge.total);
      }
      for (const auto& in : op->in_edges) {
        if (!in.self) in_lens.push_back(in.total);
      }
      std::optional<std::uint64_t> local_waves;
      if (local_error.empty()) {
        local_waves = minimum_waves(out_lens.data(), out_lens.size(), in_lens.data(),
                                    in_lens.size(), st.transport->arena_capacity());
        if (!local_waves) set_error("wave count exceeds kMaxWaves for arena capacity");
      }
      const std::uint64_t vote =
          local_error.empty() ? *local_waves : kVoteErrorBit;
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
      op->queue_self_copies();  // 同步 port 路径
      if (st.transport != nullptr) st.transport->stream_synchronize();
      op->phase = RcclOp::Phase::kDone;
    } else if (waves == 0) {
      op->submitted_any = true;
      op->queue_self_copies();
      op->phase = RcclOp::Phase::kCommit;
      op->wave = 0;
      if (op->out_edges.size() == 0 && op->in_edges.size() == 0) {
        op->phase = RcclOp::Phase::kDone;
      } else {
        st.transport->record_event();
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
