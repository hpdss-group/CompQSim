// 窗口流水线(自 window_driver.cpp 抽离,行为与调用顺序逐字保持):
// 期望集合核对、运行时观察点、组计算、发布与单 stage 窗口循环,附
// 本地准入计算与集体准入决策(local_admission/admit_window)。
#include "runtime/window_driver_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include "build_config.hpp"
#include "communication/mpi_session.hpp"
#include "communication/rccl_directory.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "core/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/window_driver.hpp"
#include "runtime/runtime.hpp"
#include "runtime/source_retirement.hpp"
#include "runtime/runtime_trace.hpp"
#include "runtime/transport_setup.hpp"
#include "runtime/window_admission.hpp"

namespace compqsim {
namespace {

using window_detail::StageMode;
using window_detail::StagePacketTotals;

// 契约构建:窗口级期望集合核对 —— 与两构建一致的块数单计数互补,把
// "缺失/重复/意外块"具体化。期望集合来自调度快照 + 当前分布描述。
void verify_expected_block_set(const std::vector<compression::CompressedBlock>& blocks,
                               const std::set<BlockId>& expected, const char* stage) {
  std::set<BlockId> got;
  for (const auto& block : blocks) {
    if (!got.insert(block.id).second) {
      throw_protocol(std::string(stage) + ": duplicate block " + std::to_string(block.id));
    }
    if (expected.find(block.id) == expected.end()) {
      throw_protocol(std::string(stage) + ": unexpected block " + std::to_string(block.id));
    }
  }
  for (const BlockId id : expected) {
    if (got.find(id) == got.end()) {
      throw_protocol(std::string(stage) + ": missing block " + std::to_string(id));
    }
  }
}



// ---- 组计算与本地发布(③:executor 即新持有者)----

// Shared input lookup for the current and prepared successor group.
using WindowInputs = std::unordered_map<BlockId, compression::CompressedBlock>;

std::vector<const compression::CompressedBlock*> group_input_blocks(
    const BlockGroupIterator& it, std::uint64_t group, std::uint64_t bpg,
    const WindowInputs& inputs, const CompressedState& state, ExecutionContext& context,
    std::uint64_t* cache_hits) {
  std::vector<const compression::CompressedBlock*> blocks;
  blocks.reserve(static_cast<std::size_t>(bpg));
  for (std::uint64_t r = 0; r < bpg; ++r) {
    const BlockId id = it.block_id(group, r);
    const auto found = inputs.find(id);
    if (found != inputs.end()) {
      blocks.push_back(&found->second);
    } else if (const auto* cached = context.remote_alias_owner(id)) {
      // 阶段起始已送达副本(登记命中):普通输入复用同一副本,不重复传输。
      if (cache_hits) ++*cache_hits;
      blocks.push_back(cached);
    } else {
      blocks.push_back(&state.read_held(id));
    }
  }
  return blocks;
}

bool all_zero_inputs(const std::vector<const compression::CompressedBlock*>& blocks) {
  return std::all_of(blocks.begin(), blocks.end(), [](const auto* block) {
    return block->meta.representation == compqsim::compression::Representation::kZero;
  });
}

// A window owns at most one group on this rank. Persistence and publication
// remain ordered even when the next admitted window supplies a second bank.
// `executed` is true only when the group actually ran through a
// GroupOperation (local or prepared successor); an all-zero skip preserves
// the Zero packets without device execution, and a rank with no local
// group in this window produces nothing. Cross-card alias certification
// keys off `executed` (it measures against device-side amplitudes).
struct ComputedGroup {
  std::vector<compression::CompressedBlock> outputs;
  bool executed = false;
};

template<class PrepareNext, class PollNext, class StartExchange>
ComputedGroup compute_window_group(
    std::size_t stage_index, const PreparedGateGroup& prep,
    const BlockGroupIterator& it, std::optional<std::uint64_t> group, const Options& options,
    ExecutionContext& context, const WindowInputs& inputs,
    const CompressedState& state, std::uint64_t bpg, int me, RunStats& stats,
    bool allow_zero_skip, std::optional<GroupOperation>& group_op,
    bool prefetched_zero, bool proven_zero, bool publish_bulk, const char* trace_path,
    PrepareNext&& prepare_next, PollNext&& poll_next, StartExchange&& start_exchange,
    std::function<void()> retire = {}) {
  ComputedGroup result;
  auto& outputs = result.outputs;
  if (!group) start_exchange();
  if (group) {
    const auto g = *group;
    const bool prepared = group_op.has_value();
    auto group_inputs = prepared || proven_zero
        ? std::vector<const compression::CompressedBlock*>{}
        : group_input_blocks(it, g, bpg, inputs, state, context,
                             prefetched_zero ? nullptr : &stats.alias_owner_cache_hits);
    const bool all_zero =
        !prepared && allow_zero_skip && (proven_zero || prefetched_zero || all_zero_inputs(group_inputs));
    if (all_zero) {
      ++stats.zero_groups_skipped;
      start_exchange();
      if (!publish_bulk) outputs.reserve(static_cast<std::size_t>(bpg));
      // Linear gates preserve an all-zero group. Keep the same Zero packets and
      // quality order as the lossy encoder; exact trials must retain Raw output.
      for (const auto* src : group_inputs) {
        compression::validate_block_meta(src->meta);
        if (src->meta.amplitude_count != it.layout().block_amplitudes() ||
            !src->payload.null()) {
          throw std::invalid_argument("compqsim: zero group block geometry or payload is invalid");
        }
      }
      context.write_zero_quality(g, bpg);
      if (!publish_bulk) {
        for (std::uint64_t slot = 0; slot < bpg; ++slot) {
          auto& block = outputs.emplace_back();
          if (proven_zero) {
            block.id = it.block_id(g, slot);
            block.meta.representation = compression::Representation::kZero;
            block.meta.amplitude_count = static_cast<std::uint32_t>(it.layout().block_amplitudes());
            block.meta.params = compression::ZeroParams{};
          } else {
            block.id = group_inputs[slot]->id;
            block.meta = group_inputs[slot]->meta;
          }
        }
      }
      poll_next();
      trace_group("ZSKIP", stage_index, g, me, trace_path);
    } else {
      result.executed = true;
      if (!prepared) {
        group_op.emplace(prep, it, g, options, context, std::move(group_inputs), true,
                         state.reconstruction_gain(), 0, &state);
      }
      auto& op = *group_op;
      if (prepared && op.gates_prelaunched()) {
        trace_group("S3_GATE", stage_index, g, me, trace_path);
        // 提前启动计数点:门已真正提交(非仅构造),每组至多计一次。
        if constexpr (kProfiling) stats.successor_prelaunched_groups++;
      }
      op.start_gates();
      start_exchange();
      // C5:后继提供器在编码批次安全点重试(有界 poll;幂等复用已构建组),
      // 不再于此处单次探测后永久放弃重叠。
      GroupOperation::SuccessorProvider successor_provider = [&]() -> GroupOperation* {
        return prepare_next(1u - op.workspace_bank());
      };
      // The retire callback is consumed inside the first advance() call
      // (its local guard clears it after firing); move it exactly once and
      // pass an empty callback on poll retries instead of repeatedly
      // moving from an already-empty std::function.
      bool group_done = op.advance(successor_provider, std::move(retire));
      while (!group_done) {
        poll_next();
        group_done = op.advance(successor_provider, std::function<void()>{});
      }
      outputs = op.take_outputs();
      if constexpr (kProfiling) {
        stats.blocks_materialized += bpg;
        stats.blocks_encoded += bpg;
      }
    }
    trace_group("EXEC", stage_index, g, me, trace_path);
    // attempted_groups is counted at the window completion boundary in
    // run_window_pipeline (see below), not per local group here.
    if constexpr (kProfiling) {
      stats.groups++;
    }
  }
  return result;
}

// executor 发布:容量/raw 长度为保留的轻量本地守卫(单比较);新旧载荷
// 共存峰值仅契约/统计构建维护(正式构建不执行 pending 累计)。
// 采样在安装之前:此时新输出已分配、旧记录(Raw 原位替换时为旧块;
// Native 候选时为候选集中已装块)尚存,pending 尚未入账,不会重复计。
// 目标集即 destination:Raw 时与源同集,Native 时为候选集,两者均在安装
// 前以「集内已发布 + pending」采样(Native 的源集占用由 Host 账本峰值
// 的在用容量覆盖,见 MemoryManager::host_transient_peak)。
void publish_outputs(CompressedState& state, const Options& options,
                     std::vector<compression::CompressedBlock> outputs,
                     std::uint64_t block_bytes, StagePacketTotals* totals) {
  [[maybe_unused]] std::uint64_t pending_bytes = 0;
  for (const auto& block : outputs) {
    switch (payload_bound_violation(block.meta.payload_len, block_bytes,
                                    block.meta.representation == compqsim::compression::Representation::kRaw)) {
      case PayloadBoundViolation::kCapacity:
        throw_protocol("output block " + std::to_string(block.id) +
                       " payload exceeds capacity bound");
      case PayloadBoundViolation::kRawLength:
        throw_protocol("raw output block " + std::to_string(block.id) +
                       " payload length mismatch");
      case PayloadBoundViolation::kNone:
        break;
    }
    if constexpr (kContractChecks || kProfiling) {
      pending_bytes += block.meta.payload_len;
    }
  }
  if constexpr (kContractChecks || kProfiling) {
    state.note_transient(pending_bytes);  // 安装前采样:pending 未入账
  }
  for (auto& block : outputs) {
    if (totals) totals->add(block.meta);
    state.publish(std::move(block));  // 发布:替换或安装当前记录
  }
  // 提交点安全点:先在本地确认真实压力并回收(预取在途时回收内部自动
  // 跳过),再持久量复查(本 rank 持有量判定,失败归执行类 Abort)。
  runtime::reclaim_host_pressure(options);
  check_host_budget(options, 0, 0);
}

}  // namespace

namespace window_detail {

// A received window can belong to a rank with no current work. Its inputs
// have not necessarily been inspected, so only kZero permits a zero skip.
// The next iteration adopts the operation exactly once, whether it is
// still in flight or was completed at the common handoff below.
struct PrefetchController {
  enum class State { kIdle, kExchangeInFlight, kReceived, kZero, kGroupPrepared };
  State state = State::kIdle;
  WindowSchedule window;               // 下一窗口(已缩)
  WindowFlow flow;                     // 其输入流(计数/撤销信息)
  // Transient footprints of the prefetched window, computed at its planning
  // time (before its delivered-owner keys enter the registry).
  std::vector<std::uint64_t> footprints;
  std::optional<communication::ExchangeOperation> op; // 在途交换(空 = 无)
  std::optional<WindowInputs> ready_inputs;
  std::optional<GroupOperation> ready_group;

  bool adopt_inflight(WindowSchedule& out_window, WindowFlow& out_flow,
                      std::optional<communication::ExchangeOperation>& out_op) {
    if (state == State::kIdle) return false;
    // 不变式:已提交状态蕴含交换对象存在;空 op 是驱动内部状态
    // 错误,显式协议错优于解引用空 optional。
    if (!op) throw_protocol("prefetch submitted without in-flight exchange");
    out_window = window;
    out_flow = std::move(flow);
    out_op.emplace(std::move(*op));
    op.reset();
    if (state == State::kExchangeInFlight) state = State::kIdle;
    // Completed windows keep their inputs until take_ready().
    return true;
  }
  bool take_ready(WindowInputs& out_inputs,
                  std::optional<GroupOperation>& out_prepared) {
    if (state == State::kIdle || state == State::kExchangeInFlight) return false;
    // 不变式:就绪状态蕴含输入已物化(全零组无 ready_group 除外)。
    if (!ready_inputs)
      throw_protocol("prefetch ready state without materialized inputs");
    out_inputs = std::move(*ready_inputs);
    if (ready_group) out_prepared.emplace(std::move(*ready_group));
    ready_group.reset();
    ready_inputs.reset();
    state = State::kIdle;
    return true;
  }
};

namespace {

void remove_empty_peers(std::vector<communication::OutboundBlocks>& peers) {
  peers.erase(std::remove_if(peers.begin(), peers.end(),
                             [](const auto& peer) { return peer.blocks.empty(); }),
              peers.end());
}

// Only the last window can post this exchange. Its predecessors have
// completed and published immutable representatives into the candidate.
communication::ExchangeOperation prefetch_stage(const BlockGroupIterator& it, StageRunContext& run) {
  auto& buffer = *run.prefetch;
  const auto& plan = buffer.plan;
  const auto& current = run.decision.schedule;
  auto next = plan.stage_decisions[run.si + 1].schedule;
  next.shift = current.shift;  // Same executor policy as the stage driver.
  const BlockGroupIterator target(plan.layout, plan.stages[run.si + 1].inner);
  const int ranks = run.state.shard_size();
  const int me = run.state.shard_rank();
  std::vector<communication::OutboundBlocks> out(ranks);
  for (int i = 0; i < ranks; ++i) out[i].dst = i;
  run.destination.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
    if (!block.meta.payload_len || current.is_mate(it.locate(id).group)) return;
    const auto group = target.locate(id).group;
    if (next.visit_index(group) >= 2u * ranks) return;
    const int dst = next.executor(group);
    if (dst == me) return;
    out[dst].blocks.push_back(&block);
    if (!buffer.sent.emplace(id, dst).second) throw_protocol("duplicate early send");
  });
  remove_empty_peers(out);
  // Empty senders still participate in the same collective.
  return run.exchange.begin(std::move(out));
}

}  // namespace

// Runs one stage's windows through admission, exchange, optional prefetch,
// ordered publication and source retirement. Each group is re-certified once
// from its saved incoming balance; an owner packet that is itself an alias
// is rejected.
StagePacketTotals run_window_pipeline(const BlockGroupIterator& it, StageRunContext& run) {
  const PreparedGateGroup& prep = run.prep;
  const StageDistribution& current = run.current;
  CompressedState& state = run.state;
  CompressedState& destination = run.destination;
  const Options& options = run.options;
  ExecutionContext& context = run.context;
  communication::BlockExchange& exchange = run.exchange;
  const WindowScheduler& scheduler = run.scheduler;
  const std::size_t si = run.si;
  const StageMode mode = run.mode;
  const pauli_orbit::StageScheduleDecision& decision = run.decision;
  OwnerRegistry delivered_storage;
  const OwnerRegistry* registry = &delivered_storage;
  const StageAliasPlan* alias_plan = run.alias_plan;
  const auto* alias_table = alias_plan ? &alias_plan->retirement_refs : nullptr;
  const char* trace_path = run.trace_path;
  // Derive the attempt facts from the objects already passed: the stage loop
  // must not be able to pair a stale copy with a different iterator/state.
  const int me = state.shard_rank();
  RunStats& stats = context.stats();
  const std::uint64_t bpg = it.blocks_per_group();
  const std::uint64_t group_count = it.group_count();
  const std::uint64_t block_bytes = state.layout().block_bytes();
  const bool controlled = mode != StageMode::kRaw;
  const bool lossy = mode == StageMode::kNativeLossy;
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0 ? 0 : options.window_host_budget_mb << 20;
  // A controlled attempt publishes each block once into a fresh candidate.
  // Raw updates the source in place and counts its fixed wire size at commit.
  StagePacketTotals packet_totals;
  // comm_waves 按模拟差值累计(transport 计数跨模拟累积,不带入上次运行)。
  const std::uint64_t waves_at_entry = exchange.waves_submitted();
  const auto session_topology_value = communication::session_topology();
  const bool no_wire_traffic =
      pauli_orbit::proves_global_residency(
          state.layout(), current.iterator().inner(), current.schedule(), it.inner(),
          decision.schedule, state.shard_size(), session_topology_value.get());
  std::optional<StageLocalIndex> local_index;
  if (!run.route && (state.shard_size() > 1 || controlled)) {
    local_index.emplace(StageLocalIndex::build(
        it, decision.schedule, state, controlled ? alias_table : nullptr));
  }
  const StageLocalIndex* local_ptr = local_index ? &*local_index : nullptr;
    // 窗口按访问序(cursor)推进;窗口描述按值持有 StageSchedule。
    // Only a static route with fixed windows and no alias trial can use
    // this proof. All eligibility inputs are shared plan facts. Bound the
    // extra collective to 8 MiB, amortized over sizeable groups and windows.
    std::optional<ZeroGroupCoverage> coverage;
    const bool static_lossy_route = run.route && lossy && !decision.trial_active &&
        !current.schedule().pair && !decision.schedule.pair;
    if (static_lossy_route && bpg >= 64 &&
        group_count <= (1u << 20) && group_count >= 8ULL * static_cast<unsigned>(state.shard_size()))
      coverage.emplace(it);
    const bool bulk_eligible = coverage && use_zero_directory(options, state.layout());
    std::optional<SourceRetirement> source_retirement;
    if (controlled)
      source_retirement.emplace(state, current, me, alias_table, coverage ? &*coverage : nullptr);
    if (coverage) {
      auto& counts = coverage->counts();
      communication::allreduce_sum_u64_span(counts.data(), counts.size());
    }
    std::uint64_t cursor = 0;
    // ④有界前瞻:当前 Group 与一个已准入的下一窗口输入交换在途。
    PrefetchController prefetch;
    const bool overlap_groups = lossy && context.stage_pipeline_enabled();

    // In unbounded lossy execution, launch gates before negotiating the next
    // exchange. Keep bounded admission and local-only stages in original order.
    const bool gates_first = !no_wire_traffic && lossy &&
        !admission_participates(options.window_host_budget_mb, options.host_memory_budget_mb,
                                kContractChecks);

    // Fixed admission parameters (constant for the whole stage) are kept
    // apart from this window's coexistence demand (per-admission values):
    // a fresh current-window admission carries zero demand and published
    // owners, a prefetch probe carries the current window's coexistence
    // footprint plus pending output charges and unpublished owners.
    struct WindowDemand {
      std::uint64_t coexistence = 0;
      std::uint64_t pending_payload = 0;
      std::uint64_t pending_meta = 0;
    };
    const AdmissionInputs base_admission{current, state, options, bpg, block_bytes,
                                         window_budget, me, 0, controlled, 0, 0,
                                         registry, local_ptr, alias_plan};
    auto admit = [&](std::uint64_t at_cursor, const WindowDemand& demand,
                     bool allow_staging_release) {
      AdmissionInputs inputs = base_admission;
      if (const auto* transport = communication::detail::session_bulk_slot().transport.get()) {
        inputs.current_staging_bytes = transport->staging_in_use();
      }
      inputs.coexistence_bytes = demand.coexistence;
      inputs.pending_payload = demand.pending_payload;
      inputs.pending_meta = demand.pending_meta;
      inputs.allow_staging_release = allow_staging_release;
      return admit_window(it, decision.schedule, at_cursor, scheduler, inputs,
                          si, trace_path);
    };
    auto admit_or_throw = [&](std::uint64_t at_cursor) -> WindowSchedule {
      AdmitResult res = admit(at_cursor, WindowDemand{}, true);
      if (res.window.group_count() == 0) {
        throw UniformConfigError(
            "window admission: a single group is inadmissible (transient/persistent "
            "demand exceeds every completable path)");
      }
      return res.window;
    };

    // Drain the previous handoff into this stage. The shared buffer is
    // reserved for the next one, even when both boundaries are eligible.
    std::unordered_map<BlockId, int> sent_early;
    WindowInputs held_early;
    if (run.prefetch) {
      sent_early.swap(run.prefetch->sent);
      held_early.swap(run.prefetch->received);
    }
    const auto ranks = state.shard_size();
    const bool try_early = run.prefetch && lossy &&
        decision.trial_active && decision.schedule.pair &&
        group_count >= 2u * ranks && group_count <= 4u * ranks &&
        si + 1 < run.prefetch->plan.stages.size() &&
        run.prefetch->plan.stage_decisions[si + 1].schedule.pair;
    std::optional<communication::ExchangeOperation> early_op;
    const auto poll_early = [&] {
      if (!early_op) return;
      early_op->poll();
      if constexpr (kProfiling) stats.async_overlap_polls++;
    };
    auto collect_inputs = [&](std::vector<compression::CompressedBlock> arrived,
                              const WindowFlow& flow) {
      // Rejoin the normal flow before counting arrivals and caching owners.
      if (!held_early.empty()) {
        for (const auto& transfer : flow.transfers) {
          if (transfer.dst != me || transfer.local_synthesis) continue;
          const auto entry = held_early.find(transfer.id);
          if (entry == held_early.end()) continue;
          arrived.push_back(std::move(entry->second));
          held_early.erase(entry);
        }
      }
      if (static_cast<std::uint64_t>(arrived.size()) != flow.expected_arrivals) {
        throw_protocol("input exchange: arrived " + std::to_string(arrived.size()) +
                       " blocks, expected " + std::to_string(flow.expected_arrivals) +
                       " for rank " + std::to_string(me) + "'s groups");
      }
      for (const auto& block : arrived) stats.transfer_payload_bytes += block.meta.payload_len;
      if constexpr (kContractChecks) {
        // Unified (BlockId, dst) plan fixes the exact wire arrival set:
        // ordinary inputs plus first-touch owner-cache packets; local inputs,
        // cache hits and locally synthesized kAlias metadata never touch wire.
        std::set<BlockId> expected_arrival_ids;
        for (const auto& transfer : flow.transfers) {
          if (transfer.dst == me && !transfer.local_synthesis)
            expected_arrival_ids.insert(transfer.id);
        }
        verify_expected_block_set(arrived, expected_arrival_ids, "input exchange");
      }
      std::set<BlockId> owner_arrivals(flow.owner_arrival_ids.begin(),
                                       flow.owner_arrival_ids.end());
      WindowInputs inputs;
      inputs.reserve(arrived.size() + flow.synthesized_alias_ids.size());
      for (auto& block : arrived) {
        const BlockId id = block.id;
        if (owner_arrivals.count(id) != 0) {
          // Cached copy serves both the alias reload and any ordinary input
          // in this or later windows; pointers remain stable in the map.
          context.store_remote_alias_owner(std::move(block));
        } else {
          inputs.emplace(id, std::move(block));
        }
      }
      for (const BlockId id : flow.synthesized_alias_ids) {
        if (!alias_plan) continue;
        const auto found = alias_plan->alias_metadata.find(id);
        if (found == alias_plan->alias_metadata.end())
          throw_protocol("missing routed orbit alias metadata for local synthesis");
        compression::CompressedBlock block;
        block.id = id;
        block.meta.representation = compression::Representation::kAlias;
        block.meta.format_version = compression::kFormatVersion;
        block.meta.scalar_type = compression::ScalarType::kFp32;
        block.meta.amplitude_count =
            static_cast<std::uint32_t>(it.layout().block_amplitudes());
        block.meta.payload_len = 0;
        block.meta.params = compression::OrbitAliasParams{
            found->second.owner, found->second.parity, found->second.local_xor,
            found->second.phase};
        compression::validate_block_meta(block.meta);
        inputs.insert_or_assign(id, std::move(block));
      }
      return inputs;
    };

    auto input_flow = [&](const WindowSchedule& w) {
      if (!run.route)
        return plan_input_flow(it, w, current, state, bpg, me, registry, local_ptr, alias_plan);
      return plan_routed_input_flow(it, w, *run.route, state, me,
                                    coverage ? &*coverage : nullptr, no_wire_traffic);
    };
    // The peer and the window uniquely determine the target group. Alias
    // trials and cross-stage handoffs may change the ordered list of ids.
    const bool routed_directories = static_lossy_route && sent_early.empty() &&
        held_early.empty() && run.route->blocks_per_source() >= 16;
    const auto start_input = [&](WindowFlow& flow, const WindowSchedule& window) {
      if (no_wire_traffic || flow.proven_zero) {
        if constexpr (kContractChecks) {
          if (!flow.outbound.empty() || flow.expected_arrivals != 0)
            throw_protocol("residency-proven window unexpectedly has wire traffic");
        }
        return communication::ExchangeOperation::completed();
      }
      // Only suppress the exact (block, destination) already sent. Other
      // alias readers and the normal retirement bookkeeping still apply.
      if (!sent_early.empty()) {
        for (auto& peer : flow.outbound) {
          auto& blocks = peer.blocks;
          const auto sent = [&](const auto* block) {
            const auto entry = sent_early.find(block->id);
            if (entry == sent_early.end() || entry->second != peer.dst) return false;
            sent_early.erase(entry);
            return true;
          };
          blocks.erase(std::remove_if(blocks.begin(), blocks.end(), sent), blocks.end());
        }
        remove_empty_peers(flow.outbound);
      }
      // Both route callbacks are consumed during begin_routed, before the
      // window can be adopted or moved by the prefetch controller.
      auto lookup = [&](int src, int dst, communication::StaticDirectoryRoute& route) {
        const auto group = window.local_group(dst);
        if (!group || (coverage && coverage->complete(*group)))
          throw_protocol("unexpected directory for absent or zero destination");
        route.group = *group;
        route.amplitudes = static_cast<std::uint32_t>(it.layout().block_amplitudes());
        route.count = run.route->blocks_per_source();
        route.for_ids = [&, src, g = *group](const std::function<void(BlockId)>& visit) {
          run.route->for_ids(it, g, src, visit);
        };
      };
      auto op = routed_directories
          ? exchange.begin_routed(std::move(flow.outbound), lookup)
          : exchange.begin(std::move(flow.outbound));
      if constexpr (kProfiling) stats.comm_rounds++;
      return op;
    };

    const auto footprints_of = [&](const WindowSchedule& w) {
      return transient_footprints(it, w, current, state, bpg, block_bytes, me, registry,
                                  local_ptr, alias_plan);
    };
    struct SubmittedWindow {
      WindowFlow flow;
      std::vector<std::uint64_t> footprints;
      communication::ExchangeOperation op;
    };
    // 锁定普通窗口与预取窗口共用的 4 步输入提交顺序:
    // 1) input_flow(window)
    // 2) 登记前计算 footprints_of(window)(无预算 Release 快路径跳过)
    // 3) 登记 flow.delivered_owner_keys 到 delivered_storage
    // 4) start_input(flow, window)
    const auto submit_window_input = [&](const WindowSchedule& window) -> SubmittedWindow {
      WindowFlow flow = input_flow(window);
      // Price this window's transient footprint against the registry as it
      // was BEFORE this window's first-touch keys are registered;
      // otherwise its own owner transfers would hit the registry and be
      // silently dropped from the coexistence charge.
      std::vector<std::uint64_t> footprints;
      if (window_budget != 0 || kContractChecks)
        footprints = footprints_of(window);
      for (const auto& key : flow.delivered_owner_keys)
        delivered_storage.insert(key);
      auto op = start_input(flow, window);
      return SubmittedWindow{std::move(flow), std::move(footprints), std::move(op)};
    };

    std::size_t cached_released = 0;
    while (cursor < group_count) {
      // ---- 准入 + 输入交换(预取命中或现在提交)----
      WindowSchedule window;
      WindowFlow flow;
      std::vector<std::uint64_t> current_footprints;
      std::optional<communication::ExchangeOperation> input_op;
      if (prefetch.adopt_inflight(window, flow, input_op)) {
        // 上一轮已准入并提交的下一窗口:沿原完成点收尾。其瞬态足迹已在
        // 提交时按登记快照算好(见 prepare_window),直接沿用。
        current_footprints = std::move(prefetch.footprints);
      } else {
        window = admit_or_throw(cursor);
        auto submitted = submit_window_input(window);
        flow = std::move(submitted.flow);
        current_footprints = std::move(submitted.footprints);
        input_op.emplace(std::move(submitted.op));
      }
      WindowInputs inputs;
      std::optional<GroupOperation> group_op;
      const bool prefetched_zero = prefetch.state == PrefetchController::State::kZero;
      if (prefetch.take_ready(inputs, group_op)) {
        // 已物化输入(ready_group 可空,如全零组)直接取走。
      } else {
        inputs = collect_inputs(input_op->complete(), flow);
      }

      const auto local_group = window.local_group(me);
      const auto next_cursor = cursor + window.group_count();
      auto receive_window = [&] {
        prefetch.ready_inputs.emplace(
            collect_inputs(prefetch.op->complete(), prefetch.flow));
        prefetch.state = PrefetchController::State::kReceived;
      };
      auto prepare_window = [&] {
        if (next_cursor >= group_count) return;
        std::uint64_t coexistence = 0, pending_payload = 0, pending_meta = 0;
        if (window_budget != 0 || kContractChecks) {
          coexistence = std::accumulate(current_footprints.begin(),
                                        current_footprints.end(), std::uint64_t{0});
        }
        if (options.host_memory_budget_mb != 0 || kContractChecks) {
          const auto pending_blocks = local_group ? bpg : 0;
          pending_payload = pending_blocks *
              memory::MemoryManager::round_capacity(block_bytes);
          pending_meta = pending_blocks * memory::kBlockMetaOverheadBytes;
        }
        const AdmitResult next_res = admit(
            next_cursor, WindowDemand{coexistence, pending_payload, pending_meta}, false);
        if (next_res.window.group_count() != 0 && next_res.prefetch_ok) {
          // 分支一(可容纳):提交下一窗口输入交换(与当前计算共存)。
          if (prefetch.state != PrefetchController::State::kIdle)
            throw_protocol("prefetch submit while previous prefetch is not idle");
          prefetch.window = next_res.window;
          auto submitted = submit_window_input(prefetch.window);
          prefetch.flow = std::move(submitted.flow);
          prefetch.footprints = std::move(submitted.footprints);
          prefetch.op.emplace(std::move(submitted.op));
          prefetch.state = PrefetchController::State::kExchangeInFlight;
          // C4/C5:不再提前阻塞 receive;后继接管由编码批次安全点的
          // 提供器有界 poll 驱动(poll()==true ⇒ complete() 纯本地)。
        }
        // 分支二(暂不可容纳):不预取,下一循环在窗口完成后重新准入。

      };

      // A deterministic window can have a fully local input group even in
      // a distributed stage. Only peek at that rank's held, resident inputs.
      // The usual exchange, admission and retirement still run in order.
      auto offer_refill = [&](std::uint64_t visit) {
        if (visit >= group_count || decision.trial_active ||
            admission_participates(options.window_host_budget_mb,
                                   options.host_memory_budget_mb, kContractChecks) ||
            !context.can_refill_group(bpg))
          return;
        const auto later = scheduler.schedule(
            decision.schedule, visit, scheduler.candidate_count(decision.schedule, visit));
        const auto group = later.local_group(me);
        // A proven zero group never needs resident inputs for refill.
        if (!group || (coverage && coverage->complete(*group))) return;
        std::vector<const compression::CompressedBlock*> blocks;
        blocks.reserve(bpg);
        for (std::uint64_t r = 0; r < bpg; ++r) {
          const auto id = it.block_id(*group, r);
          if (current.holder(id) != me) return;
          const auto& block = state.read_held(id);
          if (block.meta.representation != compression::Representation::kZero &&
              (block.payload.tier != MemoryTier::kDevice ||
               (block.meta.representation != compression::Representation::kQuantized &&
                !compression::is_native_structure_path(block.meta.representation))))
            return;
          blocks.push_back(&block);
        }
        if (!all_zero_inputs(blocks)) context.offer_refill(std::move(blocks));
      };

      auto prepare_next = [&](unsigned bank) -> GroupOperation* {
        poll_early();
        if (!overlap_groups || prefetch.state == PrefetchController::State::kIdle) return nullptr;
        if (prefetch.state == PrefetchController::State::kGroupPrepared)
          return &*prefetch.ready_group;
        if (prefetch.state == PrefetchController::State::kZero) return nullptr;
        if (prefetch.flow.local_zero) return nullptr;
        const auto& next = prefetch.window;
        const auto group = next.local_group(me);
        if (!group) return nullptr;
        const auto g = *group;

        if (prefetch.state == PrefetchController::State::kExchangeInFlight) {
          // Rank-local speculation must never wait for a peer (C5):
          // 有界 poll 一次;就绪后 complete() 为纯本地组装(计划 C4)。
          if (!prefetch.op->poll()) return nullptr;
          receive_window();
        }
        // Use the shared decoder before the current group starts native
        // compression. Publication stays in the original window order.
        auto blocks = group_input_blocks(it, g, bpg, *prefetch.ready_inputs, state, context,
                                         &stats.alias_owner_cache_hits);
        if (all_zero_inputs(blocks)) {
          prefetch.state = PrefetchController::State::kZero;
          return nullptr;
        }
        prefetch.ready_group.emplace(prep, it, g, options, context,
                                    std::move(blocks), true,
                                    state.reconstruction_gain(), bank, &state);
        prefetch.state = PrefetchController::State::kGroupPrepared;
        offer_refill(next_cursor + next.group_count());
        return &*prefetch.ready_group;
      };
      auto poll_next = [&] {
        poll_early();
        if (prefetch.state == PrefetchController::State::kExchangeInFlight) {
          prefetch.op->poll();
          if constexpr (kProfiling) stats.async_overlap_polls++;
        }
      };

      // Every rank submits exactly once, even on a short window or a zero group.
      // A blocking handoff belongs here, never in a rank-local callback.
      if (!gates_first) prepare_window();
      auto start_exchange = [&] {
        if (gates_first) prepare_window();
        if (try_early && next_cursor == group_count) {
          early_op.emplace(prefetch_stage(it, run));
          if constexpr (kProfiling) stats.comm_rounds++;
        }
      };
      // A prelaunched group has joined its validated reload. The previous
      // producer fence and the completed exchange cover all packet readers.
      // SourceRetirement still holds owners needed by later aliases.
      const bool bulk_zero = flow.local_zero && bulk_eligible;
      const auto retire_inputs = [&] {
        if (run.route) {
          // A zero executor may still have sent inputs to active peers.
          // Every rank also retires its own part of each omitted group.
          if (coverage) source_retirement->retire_zero_groups(window, *run.route, bulk_eligible);
          for (auto id : flow.sent_ids) source_retirement->consume(id);
          if (local_group && !flow.local_zero)
            run.route->for_ids(it, *local_group, me,
                               [&](BlockId id) { source_retirement->consume(id); });
          return;
        }
        if (local_ptr != nullptr) {
          // Retire set = held ∪ retire_extra (disjoint, each id once).
          // Consume is order-independent across the two segments:
          // retire_if_done defers an owner with outstanding alias reads
          // and re-checks when the alias consume lands (either order).
          for (const auto* entries : {&local_ptr->held, &local_ptr->retire_extra}) {
            local_ptr->for_window(*entries, window.visit_begin(), window.visit_end(),
                                  [&](std::uint64_t, BlockId id) { source_retirement->consume(id); });
          }
          return;
        }
        for (std::uint64_t i = 0; i < window.group_count(); ++i) {
          const auto group = window.group_at(i);
          for (std::uint64_t slot = 0; slot < bpg; ++slot)
            source_retirement->consume(it.block_id(group, slot));
        }
      };
      const bool retire_early =
          source_retirement && group_op && group_op->gates_prelaunched();
      std::function<void()> before_output;
      if (retire_early) before_output = retire_inputs;
      ComputedGroup computed = compute_window_group(
          si, prep, it, local_group, options, context, inputs, state, bpg,
          me, stats,
          lossy, group_op, prefetched_zero, flow.local_zero, bulk_zero,
          trace_path, prepare_next, poll_next, start_exchange, std::move(before_output));
      if (early_op) {
        auto arrived = early_op->complete();
        for (auto& block : arrived) {
          const auto id = block.id;
          if (!run.prefetch->received.emplace(id, std::move(block)).second)
            throw_protocol("duplicate early packet");
        }
        early_op.reset();
      }
      auto outputs = std::move(computed.outputs);
      if (decision.trial_active && local_group) {
        // 同卡配对/组内统一 Trial 收尾:Owner 包由流水线解析(配对组取已发布
        // destination、组内取本组输出),上下文解码并实测后整组认证安装。
        // 上下文报告实际安装的 OrbitAlias 数;Zero 替换不计 Alias 提交。
        // 全零跳过组未经 observe:owner_blocks 为空,收尾直接返回并复位状态。
        std::vector<const compression::CompressedBlock*> owner_blocks;
        const bool collect_owners =
            computed.executed &&
            (!decision.schedule.pair || decision.schedule.is_mate(*local_group));
        if (collect_owners) {
          owner_blocks.resize(static_cast<std::size_t>(outputs.size()));
          if (decision.schedule.pair) {
            for (std::uint64_t slot = 0; slot < bpg; ++slot) {
              const BlockId owner_id =
                  it.block_id(*local_group, slot) ^ decision.block_xor;
              if (!destination.is_held(owner_id))
                throw_protocol("alias owner packet is not yet published: " +
                               std::to_string(owner_id));
              owner_blocks[static_cast<std::size_t>(slot)] =
                  &destination.read_held(owner_id);
            }
          } else {
            for (std::uint64_t slot = 0; slot < bpg; ++slot) {
              owner_blocks[static_cast<std::size_t>(slot)] =
                  &outputs[static_cast<std::size_t>(slot ^ decision.slot_xor)];
            }
          }
        }
        stats.aliases_committed += context.finalize_orbit_alias_group(
            *local_group, outputs, owner_blocks.data());
      }
      // 质量绑定由唯一组操作对象收口(begin 在其 advance 内,恰好一次);
      // 全零跳过组从未 begin(group_op 为空),无收口动作。
      if (group_op) group_op->end_group();
      if (bulk_zero && local_group) {
        if (computed.executed || !outputs.empty())
          throw_protocol("unexpected materialization for bulk zero publication");
        destination.publish_zero_group(it, *local_group);
        // One logical envelope per slot, no retained stream and zero error.
        packet_totals.bytes += bpg * compression::kEnvelopePrefixSize;
      }
      publish_outputs(destination, options, std::move(outputs), block_bytes,
                      controlled ? &packet_totals : nullptr);
      // 撤销:我发出的旧记录(发送已完成 = 最后一次使用)。
      if (source_retirement) {
        if (!retire_early) retire_inputs();
      } else {
        for (const BlockId id : flow.sent_ids) state.retract(id);
      }
      // Cached remote owners are erased only after the last window reading
      // (owner, me) has finished its exchange, group/kernel work and publish.
      // cached_owner_last_reads is sorted by last visit and windows advance
      // monotonically, so a single cursor releases each owner exactly once.
      if (alias_plan) {
        while (cached_released < alias_plan->cached_owner_last_reads.size() &&
               alias_plan->cached_owner_last_reads[cached_released].first <
                   window.visit_end()) {
          context.release_remote_alias_owner(
              alias_plan->cached_owner_last_reads[cached_released].second);
          ++cached_released;
        }
      }
      // Window completion boundary (outputs published, sources retired):
      // controlled stages count this rank's single executed group and the
      // lossy reduction in simulate() sums those local counts; rejected
      // trials therefore still count. Raw instead adds the full admitted
      // window width on every rank: windows partition each stage's groups
      // (contiguous cursor advance, WindowScheduler contract) and every
      // rank shares the same completed window descriptors, so each rank
      // accumulates the identical global total and no Raw sum is needed.
      // Each group is computed exactly once -- compute_window_group runs
      // once per window with at most one local group, and a failure
      // propagates to Abort rather than retrying the group.
      if (controlled) {
        if (local_group) ++stats.attempted_groups;
      } else {
        stats.attempted_groups += window.group_count();
      }
      cursor = next_cursor;
    }
    if (!sent_early.empty() || !held_early.empty()) throw_protocol("unmatched early transfer");
  if (source_retirement) source_retirement->finish_stage();
  if constexpr (kProfiling) {
    stats.comm_waves += exchange.waves_submitted() - waves_at_entry;
  }
  return packet_totals;
}

}  // namespace window_detail


// Width and prefetch feasibility are reduced independently. Coexistence includes
// the current window and the prospective next window's retained allocations.
AdmitResult admit_window(const BlockGroupIterator& it, const StageSchedule& schedule,
                         std::uint64_t cursor, const WindowScheduler& scheduler,
                         const AdmissionInputs& in, std::size_t stage_index,
                         const char* trace_path) {
  const Options& options = in.options;
  const int me = in.me;
  const std::uint64_t cand_size = scheduler.candidate_count(schedule, cursor);
  const WindowSchedule candidate = scheduler.schedule(schedule, cursor, cand_size);
  if (!admission_participates(options.window_host_budget_mb,
                                options.host_memory_budget_mb, kContractChecks)) {
    // 正式构建 + 无预算:计划确定性保证候选一致;预取恒可(分支恒一)。
    // 零集体(诊断通信不进正式路径)。
    return AdmitResult{candidate, true};
  }
  AdmissionInputs inputs = in;
  if (options.host_memory_budget_mb != 0 &&
      inputs.current_staging_bytes >
          memory::MemoryManager::instance().host_usage().occupied_bytes()) {
    // 会话 staging 必已登记入账:容量超过总占用是账本不变量破坏。
    std::fprintf(stderr,
                 "compqsim: window admission staging exceeds host ledger\n");
    std::fflush(stderr);
    communication::session_abort(42);
  }
  LocalAdmission local = local_admission(it, candidate, inputs);
  if (local.host_pressure) {
    // 本地回收必须发生在既有集体之前:回收条件只依赖本 rank 状态,回收
    // 完成并完整重算后才进入同一次 MIN/AND,各 rank 集体序列恒一致。
    // 预取时只回收空闲主机块，保留读租约保护的源块和在途 staging。
    auto& manager = memory::MemoryManager::instance();
    if (manager.reclaim_idle(false) > 0) {
      local = local_admission(it, candidate, inputs);
    }
    if (inputs.allow_staging_release && local.host_pressure &&
        inputs.current_staging_bytes > 0) {
      // Staging release is not free (stream sync + host free/realloc on the
      // next exchange) and is often a wash: persistent costs already credit
      // the retained staging via staging_growth(need, current), so releasing
      // S bytes of ledger room while raising the growth charge by up to S
      // nets zero whenever need >= current_staging_bytes. Release only when
      // the width is zero (admission otherwise fails outright) or when a
      // hypothetical-release trial (room += S, current = 0) proves a wider
      // window; the idle-pool reclaim above has no such tradeoff.
      bool release = local.width == 0;
      if (!release) {
        AdmissionInputs relaxed = inputs;
        relaxed.current_staging_bytes = 0;
        relaxed.host_occupied_delta =
            -static_cast<std::int64_t>(inputs.current_staging_bytes);
        release = local_admission(it, candidate, relaxed).width > local.width;
      }
      if (release && runtime::release_idle_staging()) {
        inputs.current_staging_bytes = 0;
        local = local_admission(it, candidate, inputs);
      }
    }
  }
  const auto decided_w = communication::allreduce_min_u64(local.width);
  const bool decided_pf = communication::allreduce_and(local.prefetch_ok);
  if (me == 0) trace_admit(stage_index, cand_size, decided_w, trace_path);
  return AdmitResult{candidate.prefix(decided_w), decided_pf};
}

}  // namespace compqsim
