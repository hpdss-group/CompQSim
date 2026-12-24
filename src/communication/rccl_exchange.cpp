// RcclBlockExchange 协议准备与波次协商实现(Task 12):
// 资源准备 / NBX 目录交换 / 落点分配 / 读租约 / 错误协调 / 波次 W 协商与 op.committed 提交边界。
// 异步传输完成状态机 RcclOp 独立位于 rccl_op.cpp。
#include "communication/rccl_exchange_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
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

using rccl_detail::InEdge;
using rccl_detail::InEntry;
using rccl_detail::kStagingCapBytes;
using rccl_detail::kVoteErrorBit;
using rccl_detail::OutEdge;
using rccl_detail::OutEntry;
using rccl_detail::PrepareError;
using rccl_detail::RcclOp;
using rccl_detail::throw_rccl;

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
