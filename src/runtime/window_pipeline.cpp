// 窗口流水线(自 window_driver.cpp 抽离,行为与调用顺序逐字保持):
// 期望集合核对、运行时观察点、组计算、发布与单 stage 窗口循环,附
// 本地准入计算与集体准入决策(local_admission/admit_window)。
#include "runtime/window_driver_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <unordered_map>
#include <vector>

#include "build_config.hpp"
#include "communication/mpi_session.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "core/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/window_driver.hpp"
#include "runtime/runtime.hpp"
#include "runtime/source_retirement.hpp"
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


// ---- 运行时观察点(仅测试/诊断消费;不进公开 API) ----
// COMPQSIM_RUNTIME_TRACE=<file>:事件行追加(每次事件独立 open+单次
// append write+close,行级原子;路径在 execute_distributed 入口解析一次
// 并透传,同一进程内的多个用例可各自在 simulate 前启停)。
// 未启用 trace 时(path == nullptr)零开销,且不再在窗口内重复调用 getenv:
//   EXEC stage=<i> group=<g> rank=<r>      —— 本 rank 逻辑完成的组
//   ZSKIP stage=<i> group=<g> rank=<r>     —— 全零组跳过设备执行
//   ADMIT stage=<i> candidate=<c> admitted=<w> —— 窗口准入决策(仅 rank 0)
void trace_line(const char* path, const char* line, std::size_t n) {
  const int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd < 0) {
    return;
  }
  const ssize_t ignored = ::write(fd, line, n);  // 诊断观察点:写失败不影响执行
  (void)ignored;
  (void)::close(fd);
}

void trace_group(const char* event, std::size_t stage_index, std::uint64_t group, int rank,
                 const char* path) {
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[96];
  const int n = std::snprintf(buf, sizeof buf, "%s stage=%zu group=%llu rank=%d\n",
                              event, stage_index, static_cast<unsigned long long>(group), rank);
  if (n > 0) {
    trace_line(path, buf, static_cast<std::size_t>(n));
  }
}

void trace_admit(std::size_t stage_index, std::uint64_t candidate, std::uint64_t admitted,
                 const char* path) {
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[112];
  const int n = std::snprintf(buf, sizeof buf,
                              "ADMIT stage=%zu candidate=%llu admitted=%llu\n", stage_index,
                              static_cast<unsigned long long>(candidate),
                              static_cast<unsigned long long>(admitted));
  if (n > 0) {
    trace_line(path, buf, static_cast<std::size_t>(n));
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

template<class PrepareNext, class PollNext>
ComputedGroup compute_window_group(
    std::size_t stage_index, const PreparedGateGroup& prep,
    const BlockGroupIterator& it, std::optional<std::uint64_t> group, const Options& options,
    ExecutionContext& context, const WindowInputs& inputs,
    const CompressedState& state, std::uint64_t bpg, int me, RunStats& stats,
    bool allow_zero_skip, GroupOperation* prepared,
    const char* trace_path,
    PrepareNext&& prepare_next, PollNext&& poll_next,
    std::function<void()> retire = {}) {
  ComputedGroup result;
  auto& outputs = result.outputs;
  if (group) {
    const auto g = *group;
    auto group_inputs = prepared ? std::vector<const compression::CompressedBlock*>{}
                                 : group_input_blocks(it, g, bpg, inputs, state, context,
                                                      &stats.alias_owner_cache_hits);
    const bool all_zero = !prepared && allow_zero_skip && all_zero_inputs(group_inputs);
    if (all_zero) {
      outputs.reserve(group_inputs.size());
      // Linear gates preserve an all-zero group. Keep the same Zero packets and
      // quality order as the lossy encoder; exact trials must retain Raw output.
      for (const auto* src : group_inputs) {
        compression::validate_block_meta(src->meta);
        if (src->meta.amplitude_count != it.layout().block_amplitudes() ||
            !src->payload.null()) {
          throw std::invalid_argument("compqsim: zero group block geometry or payload is invalid");
        }
      }
      context.write_zero_quality(g, group_inputs.size());
      for (const auto* src : group_inputs) {
        compression::CompressedBlock block;
        block.id = src->id;
        block.meta = src->meta;
        outputs.push_back(std::move(block));
      }
      poll_next();
      trace_group("ZSKIP", stage_index, g, me, trace_path);
    } else {
      result.executed = true;
      std::optional<GroupOperation> local;
      if (!prepared) {
        local.emplace(prep, it, g, options, context, std::move(group_inputs), true,
                      state.reconstruction_gain(), 0, &state);
      }
      auto& op = prepared ? *prepared : *local;
      if (prepared && op.gates_prelaunched())
        trace_group("S3_GATE", stage_index, g, me, trace_path);
      op.start_gates();
      auto* successor = prepare_next(1u - op.workspace_bank());
      while (!op.advance(successor, std::move(retire))) poll_next();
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
  // 提交点安全点:持久量复查(本 rank 持有量判定,失败归执行类 Abort)。
  check_host_budget(options, 0, 0);
}

}  // namespace

namespace window_detail {

// Runs one stage's windows through admission, exchange, optional prefetch,
// ordered publication and source retirement. Each group is re-certified once
// from its saved incoming balance; an owner packet that is itself an alias
// is rejected.
StagePacketTotals run_window_pipeline(const BlockGroupIterator& it, const PreparedGateGroup& prep,
                         const StageDistribution& current,
                         CompressedState& state, CompressedState& destination,
                         const Options& options, ExecutionContext& context,
                         communication::BlockExchange& exchange,
                         const WindowScheduler& scheduler, std::size_t si,
                         StageMode mode,
                         const pauli_orbit::StageScheduleDecision& decision,
                         const OwnerRegistry* registry,
                         const std::vector<std::pair<BlockId, BlockId>>* alias_table,
                          const char* trace_path) {
  // Derive the attempt facts from the objects already passed: the stage loop
  // must not be able to pair a stale copy with a different iterator/state.
  const int me = state.shard_rank();
  RunStats& stats = context.stats();
  const std::uint64_t bpg = it.blocks_per_group();
  const std::uint64_t group_count = it.group_count();
  const std::uint64_t block_bytes = state.layout().block_bytes();
  const bool controlled = mode != StageMode::kRaw;
  const bool proposal_exact = mode == StageMode::kNativeExact;
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0 ? 0 : options.window_host_budget_mb << 20;
  // A controlled attempt publishes each block once into a fresh candidate.
  // Raw updates the source in place and counts its fixed wire size at commit.
  StagePacketTotals packet_totals;
  std::optional<StageLocalIndex> local_index;
  if (state.shard_size() > 1 || controlled) {
    local_index.emplace(StageLocalIndex::build(
        it, decision.schedule, state, controlled ? alias_table : nullptr));
  }
  const StageLocalIndex* local_ptr = local_index ? &*local_index : nullptr;
    // 窗口按访问序(cursor)推进;窗口描述按值持有 StageSchedule。
    std::optional<SourceRetirement> source_retirement;
    if (controlled) source_retirement.emplace(state, current, me, alias_table);
    std::uint64_t cursor = 0;
    // ④有界前瞻:当前 Group 与一个已准入的下一窗口输入交换在途。
    // 有第二工作集时可提前物化后组;发布仍按窗口顺序。可容纳 → 提交预取;
    // 暂不可容纳(当前窗口占用) → 完成当前窗口,下一循环重新准入;
    // 静止点单组仍不可容纳 → 协调拒绝(安全点:当前交换已完成、计算
    // 未开始、无在途请求)。所有 rank 按共同窗口序调用集体(打包 MIN
    // 保证分支一致)。
    // 预取状态机(显式状态,双动作契约):submit(prepare_window)提交下一
    // 窗口交换 → kExchangeInFlight;prepare_next 完成交换并物化输入 →
    // kInputsReady(全零后继组止步于此,无 GroupOperation 合法);
    // 后继组已备 → kGroupPrepared。adopt_inflight 接管窗口/流/交换并沿
    // 原完成点收尾(poll 未就绪也合法,接管后交换归调用方、本对象回
    // kIdle 或仅保留已备数据),take_ready 只在输入已物化时取走已备
    // 输入与组并回 kIdle。其余路径(提交/轮询/预备)仍由驱动按原时序
    // 调用,不新增 poll 循环或同步;交换只 complete 一次(ExchangeOperation
    // 类型本身拒绝重复 complete),组只提交一次。
    struct Prefetch {
      enum class State { kIdle, kExchangeInFlight, kInputsReady, kGroupPrepared };
      State state = State::kIdle;
      WindowSchedule window;               // 下一窗口(已缩)
      WindowFlow flow;                     // 其输入流(计数/撤销信息)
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
        // kInputsReady/kGroupPrepared 保留已备数据,由 take_ready 消费。
        return true;
      }
      bool take_ready(WindowInputs& out_inputs,
                      std::optional<GroupOperation>& out_prepared) {
        if (state != State::kInputsReady && state != State::kGroupPrepared)
          return false;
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
    } prefetch;
    const bool overlap_groups = controlled && !proposal_exact &&
        context.stage_pipeline_enabled();

    // Fixed admission parameters (constant for the whole stage) are kept
    // apart from this window's coexistence demand (per-admission values):
    // a fresh current-window admission carries zero demand and published
    // owners, a prefetch probe carries the current window's coexistence
    // footprint plus pending output charges and unpublished owners.
    struct FixedAdmission {
      const BlockGroupIterator& iterator;
      const WindowScheduler& scheduler;
      const StageDistribution& current;
      CompressedState& state;
      const Options& options;
      std::uint64_t bpg;
      std::uint64_t block_bytes;
      std::uint64_t window_budget;
      int me;
      std::size_t si;
      bool controlled;
      const char* trace_path;
      const OwnerRegistry* registry;
      const StageLocalIndex* local_ptr;
    };
    struct WindowDemand {
      std::uint64_t coexistence = 0;
      std::uint64_t pending_payload = 0;
      std::uint64_t pending_meta = 0;
    };
    const FixedAdmission fixed_admission{it, scheduler, current, state, options,
                                         bpg, block_bytes, window_budget, me, si,
                                         controlled, trace_path, registry, local_ptr};
    auto admit = [&](std::uint64_t at_cursor, const WindowDemand& demand) {
      return admit_window(fixed_admission.iterator, decision.schedule, at_cursor,
                          fixed_admission.scheduler, fixed_admission.current,
                          fixed_admission.state, fixed_admission.options,
                          fixed_admission.bpg, fixed_admission.block_bytes,
                          fixed_admission.window_budget, fixed_admission.me,
                          demand.coexistence, fixed_admission.si,
                          fixed_admission.controlled, demand.pending_payload,
                          demand.pending_meta, fixed_admission.trace_path,
                          fixed_admission.registry, fixed_admission.local_ptr);
    };
    auto admit_or_throw = [&](std::uint64_t at_cursor) -> WindowSchedule {
      const AdmitResult res = admit(at_cursor, WindowDemand{});
      if (res.window.group_count() == 0) {
        throw UniformConfigError(
            "window admission: a single group is inadmissible (transient/persistent "
            "demand exceeds every completable path)");
      }
      return res.window;
    };

    auto collect_inputs = [&](std::vector<compression::CompressedBlock> arrived,
                              const WindowSchedule& window, const WindowFlow& flow) {
      if (static_cast<std::uint64_t>(arrived.size()) != flow.expected_arrivals) {
        throw_protocol("input exchange: arrived " + std::to_string(arrived.size()) +
                       " blocks, expected " + std::to_string(flow.expected_arrivals) +
                       " for rank " + std::to_string(me) + "'s groups");
      }
      for (const auto& block : arrived) stats.transfer_payload_bytes += block.meta.payload_len;
      if constexpr (kContractChecks) {
        // 期望集合:executor==me 的组的块 id 去掉自发输入与登记命中副本。
        std::set<BlockId> expected_arrival_ids;
        for (std::uint64_t i = 0; i < window.group_count(); ++i) {
          const auto g = window.group_at(i);
          if (window.executor_at(i) == me) {
            for (std::uint64_t r = 0; r < bpg; ++r) {
              const BlockId id = it.block_id(g, r);
              const bool hit = registry != nullptr && registry->count({id, me}) != 0;
              if (!hit && flow.local_input_ids.find(id) == flow.local_input_ids.end()) {
                expected_arrival_ids.insert(id);
              }
            }
          }
        }
        verify_expected_block_set(arrived, expected_arrival_ids, "input exchange");
      }
      WindowInputs inputs;
      inputs.reserve(arrived.size());
      for (auto& block : arrived) {
        inputs.emplace(block.id, std::move(block));
      }
      return inputs;
    };

    const bool use_super_window =
        state.shard_size() > 1 && local_ptr != nullptr &&
        !admission_participates(options.window_host_budget_mb,
                                options.host_memory_budget_mb, kContractChecks);
    if (use_super_window) {
      // 1) Stage-level zero-comm shortcut (one cheap allreduce_max_u64 per stage).
      bool my_has_remote = false;
      for (const auto& entry : local_ptr->held) {
        const int executor = decision.schedule.executor(decision.schedule.group_at(entry.visit));
        if (executor != me && (registry == nullptr || registry->count({entry.id, executor}) == 0)) {
          my_has_remote = true;
          break;
        }
      }
      const bool stage_has_remote =
          communication::allreduce_max_u64(my_has_remote ? 1ull : 0ull) != 0;

      // 2) Deterministic super-window stride (identical across all ranks).
      std::uint64_t batch_visits = group_count;
      if (stage_has_remote) {
        const std::uint64_t r_u64 = static_cast<std::uint64_t>(state.shard_size());
        const std::uint64_t raw_cap_bytes =
            (controlled && !proposal_exact) ? (std::uint64_t{256} << 20)
                                            : (std::uint64_t{64} << 20);
        const std::uint64_t raw_cap_blocks = std::max<std::uint64_t>(
            bpg, raw_cap_bytes / std::max<std::uint64_t>(std::uint64_t{1}, block_bytes));
        const std::uint64_t target_blocks_per_rank =
            std::min<std::uint64_t>(std::uint64_t{512}, raw_cap_blocks);
        std::uint64_t groups_per_rank = std::max<std::uint64_t>(
            std::uint64_t{1}, target_blocks_per_rank / std::max<std::uint64_t>(std::uint64_t{1}, bpg));
        if (decision.schedule.pair) {
          if (groups_per_rank == 1) {
            groups_per_rank = 2;
          } else {
            groups_per_rank &= ~std::uint64_t{1};
          }
        }
        batch_visits = groups_per_rank * r_u64;
      }

      while (cursor < group_count) {
        const std::uint64_t batch_end = std::min(cursor + batch_visits, group_count);
        std::vector<std::uint64_t> local_visits;
        local_visits.reserve(static_cast<std::size_t>((batch_end - cursor) /
                                                      static_cast<std::uint64_t>(state.shard_size()) +
                                                      2));
        for (std::uint64_t v = cursor; v < batch_end; ++v) {
          const std::uint64_t g = decision.schedule.group_at(v);
          if (decision.schedule.executor(g) == me) {
            local_visits.push_back(v);
          }
        }

        // Batched exchange across the entire super-window (skipped completely
        // when stage_has_remote == false!).
        WindowInputs inputs;
        if (stage_has_remote) {
          std::map<int, communication::OutboundBlocks> by_dst;
          std::vector<BlockId> sent_ids;
          const auto held_range = StageLocalIndex::range(local_ptr->held, cursor, batch_end);
          for (std::size_t k = held_range.first; k < held_range.second; ++k) {
            const auto& entry = local_ptr->held[k];
            const std::uint64_t g = decision.schedule.group_at(entry.visit);
            const int executor = decision.schedule.executor(g);
            if (executor == me) continue;
            if (registry != nullptr && registry->count({entry.id, executor}) != 0) continue;
            by_dst[executor].blocks.push_back(&state.read_held(entry.id));
            sent_ids.push_back(entry.id);
          }
          std::vector<communication::OutboundBlocks> outbound;
          outbound.reserve(by_dst.size());
          for (auto& [dst, out] : by_dst) {
            out.dst = dst;
            outbound.push_back(std::move(out));
          }
          std::uint64_t expected_arrivals = 0;
          for (const std::uint64_t v : local_visits) {
            const std::uint64_t g = decision.schedule.group_at(v);
            for (std::uint64_t r = 0; r < bpg; ++r) {
              const BlockId id = it.block_id(g, r);
              if (current.holder(id) != me &&
                  (registry == nullptr || registry->count({id, me}) == 0)) {
                ++expected_arrivals;
              }
            }
          }
          auto arrived = exchange.begin(std::move(outbound)).complete();
          if (static_cast<std::uint64_t>(arrived.size()) != expected_arrivals) {
            throw_protocol("super-window exchange: arrived " + std::to_string(arrived.size()) +
                           " blocks, expected " + std::to_string(expected_arrivals) +
                           " for rank " + std::to_string(me));
          }
          for (const auto& block : arrived) {
            stats.transfer_payload_bytes += block.meta.payload_len;
          }
          inputs.reserve(arrived.size());
          for (auto& block : arrived) {
            inputs.emplace(block.id, std::move(block));
          }
          if (!source_retirement) {
            // Raw mode: exchange.begin() already snapshotted all outbound blocks.
            for (const BlockId id : sent_ids) state.retract(id);
          }
        }

        // Local zero-MPI execution loop with full S3 2-bank prepare_next +
        // offer_refill (including IPC-arrived remote kDevice blocks!).
        std::uint64_t retire_cursor = cursor;
        const auto retire_visit_range = [&](std::uint64_t v_begin, std::uint64_t v_end) {
          if (!source_retirement || v_begin >= v_end) return;
          const auto retire_range = StageLocalIndex::range(local_ptr->retire, v_begin, v_end);
          for (std::size_t k = retire_range.first; k < retire_range.second; ++k) {
            source_retirement->consume(local_ptr->retire[k].id);
          }
        };
        const auto offer_super_refill = [&](std::size_t idx) {
          if (idx >= local_visits.size() || decision.trial_active ||
              !context.can_refill_group(bpg))
            return;
          const std::uint64_t g = decision.schedule.group_at(local_visits[idx]);
          std::vector<const compression::CompressedBlock*> blocks;
          blocks.reserve(static_cast<std::size_t>(bpg));
          for (std::uint64_t r = 0; r < bpg; ++r) {
            const BlockId id = it.block_id(g, r);
            const compression::CompressedBlock* blk = nullptr;
            const auto found = inputs.find(id);
            if (found != inputs.end()) {
              blk = &found->second;
            } else if (const auto* cached = context.remote_alias_owner(id)) {
              blk = cached;
            } else {
              blk = &state.read_held(id);
            }
            if (blk->meta.representation != compression::Representation::kZero &&
                (blk->payload.tier != MemoryTier::kDevice ||
                 (blk->meta.representation != compression::Representation::kQuantized &&
                  !compression::is_real_representation(blk->meta.representation))))
              return;
            blocks.push_back(blk);
          }
          if (!all_zero_inputs(blocks)) context.offer_refill(std::move(blocks));
        };

        std::optional<GroupOperation> next_prepared;
        for (std::size_t j = 0; j < local_visits.size(); ++j) {
          const std::uint64_t v = local_visits[j];
          const std::uint64_t g = decision.schedule.group_at(v);
          retire_visit_range(retire_cursor, v);
          retire_cursor = v;

          std::optional<GroupOperation> cur_prepared;
          if (next_prepared) {
            cur_prepared.emplace(std::move(*next_prepared));
            next_prepared.reset();
          }

          auto prepare_next_super = [&](unsigned bank) -> GroupOperation* {
            if (!overlap_groups || j + 1 >= local_visits.size()) return nullptr;
            if (next_prepared) return &*next_prepared;
            const std::uint64_t g_next = decision.schedule.group_at(local_visits[j + 1]);
            auto next_blocks = group_input_blocks(it, g_next, bpg, inputs, state, context,
                                                  &stats.alias_owner_cache_hits);
            if (all_zero_inputs(next_blocks)) return nullptr;
            next_prepared.emplace(prep, it, g_next, options, context, std::move(next_blocks),
                                  true, state.reconstruction_gain(), bank, &state);
            offer_super_refill(j + 2);
            return &*next_prepared;
          };

          const bool retire_early =
              source_retirement && cur_prepared && cur_prepared->gates_prelaunched();
          std::function<void()> before_output;
          if (retire_early) {
            before_output = [&, v]() { retire_visit_range(v, v + 1); };
          }

          ComputedGroup computed = compute_window_group(
              si, prep, it, std::optional<std::uint64_t>(g), options, context, inputs, state,
              bpg, me, stats, controlled && !proposal_exact,
              cur_prepared ? &*cur_prepared : nullptr, trace_path, prepare_next_super,
              [] {}, std::move(before_output));
          auto outputs = std::move(computed.outputs);
          if (decision.trial_active) {
            std::vector<const compression::CompressedBlock*> owner_blocks;
            const bool collect_owners =
                computed.executed &&
                (!decision.schedule.pair || decision.schedule.is_mate(g));
            if (collect_owners) {
              owner_blocks.resize(static_cast<std::size_t>(outputs.size()));
              if (decision.schedule.pair) {
                for (std::uint64_t slot = 0; slot < bpg; ++slot) {
                  const BlockId owner_id = it.block_id(g, slot) ^ decision.block_xor;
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
            stats.aliases_committed +=
                context.finalize_orbit_alias_group(g, outputs, owner_blocks.data());
          }
          context.end_group();
          publish_outputs(destination, options, std::move(outputs), block_bytes,
                          controlled ? &packet_totals : nullptr);
          if (!retire_early) retire_visit_range(v, v + 1);
          retire_cursor = v + 1;

          // Progressive remote-input release: std::unordered_map::erase
          // preserves pointers to all other entries held by j+1 / j+2.
          if (!inputs.empty()) {
            for (std::uint64_t r = 0; r < bpg; ++r) {
              inputs.erase(it.block_id(g, r));
            }
          }
          if (controlled) ++stats.attempted_groups;
        }
        retire_visit_range(retire_cursor, batch_end);
        if (!controlled) stats.attempted_groups += (batch_end - cursor);
        cursor = batch_end;
      }
      if (source_retirement) source_retirement->finish_stage();
      return packet_totals;
    }

    while (cursor < group_count) {
      // ---- 准入 + 输入交换(预取命中或现在提交)----
      WindowSchedule window;
      WindowFlow flow;
      std::optional<communication::ExchangeOperation> input_op;
      if (prefetch.adopt_inflight(window, flow, input_op)) {
        // 上一轮已准入并提交的下一窗口:沿原完成点收尾。
      } else {
        window = admit_or_throw(cursor);
        flow = plan_input_flow(it, window, current, state, bpg, me, registry, local_ptr);
        input_op.emplace(exchange.begin(std::move(flow.outbound)));
      }
      WindowInputs inputs;
      std::optional<GroupOperation> prepared;
      if (prefetch.take_ready(inputs, prepared)) {
        // 已物化输入(ready_group 可空,如全零组)直接取走。
      } else {
        inputs = collect_inputs(input_op->complete(), window, flow);
      }

      const auto local_group = window.local_group(me);
      const auto next_cursor = cursor + window.group_count();
      auto prepare_window = [&] {
        if (next_cursor >= group_count) return;
        std::uint64_t coexistence = 0, pending_payload = 0, pending_meta = 0;
        if (window_budget != 0 || kContractChecks) {
          const auto footprints = transient_footprints(it, window, current, state,
                                                       bpg, block_bytes, me, registry, local_ptr);
          coexistence = std::accumulate(footprints.begin(), footprints.end(),
                                       std::uint64_t{0});
        }
        if (options.host_memory_budget_mb != 0 || kContractChecks) {
          const auto pending_blocks = local_group ? bpg : 0;
          pending_payload = pending_blocks *
              memory::MemoryManager::round_capacity(block_bytes);
          pending_meta = pending_blocks * memory::kBlockMetaOverheadBytes;
        }
        const AdmitResult next_res = admit(
            next_cursor, WindowDemand{coexistence, pending_payload, pending_meta});
        if (next_res.window.group_count() != 0 && next_res.prefetch_ok) {
          // 分支一(可容纳):提交下一窗口输入交换(与当前计算共存)。
          if (prefetch.state != Prefetch::State::kIdle)
            throw_protocol("prefetch submit while previous prefetch is not idle");
          prefetch.window = next_res.window;
          prefetch.flow =
              plan_input_flow(it, prefetch.window, current, state, bpg, me, registry, local_ptr);
          prefetch.op.emplace(exchange.begin(std::move(prefetch.flow.outbound)));
          prefetch.state = Prefetch::State::kExchangeInFlight;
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
        if (!group) return;
        std::vector<const compression::CompressedBlock*> blocks;
        blocks.reserve(bpg);
        for (std::uint64_t r = 0; r < bpg; ++r) {
          const auto id = it.block_id(*group, r);
          if (current.holder(id) != me) return;
          const auto& block = state.read_held(id);
          if (block.meta.representation != compression::Representation::kZero &&
              (block.payload.tier != MemoryTier::kDevice ||
               (block.meta.representation != compression::Representation::kQuantized &&
                !compression::is_real_representation(block.meta.representation))))
            return;
          blocks.push_back(&block);
        }
        if (!all_zero_inputs(blocks)) context.offer_refill(std::move(blocks));
      };

      auto prepare_next = [&](unsigned bank) -> GroupOperation* {
        if (!overlap_groups || prefetch.state == Prefetch::State::kIdle) return nullptr;
        if (prefetch.state == Prefetch::State::kGroupPrepared)
          return &*prefetch.ready_group;
        if (prefetch.state == Prefetch::State::kInputsReady)
          return nullptr;  // 全零后继:输入已就绪且无 GroupOperation
        const auto& next = prefetch.window;
        const auto group = next.local_group(me);
        if (!group) return nullptr;
        const auto g = *group;

        if (!prefetch.op->poll()) return nullptr;

        // Use the shared decoder before the current group starts native
        // compression. Publication stays in the original window order.
        // The exchange completes exactly here (once); the adopted
        // operation object is never completed again by the caller.
        prefetch.ready_inputs.emplace(collect_inputs(prefetch.op->complete(), next, prefetch.flow));
        prefetch.state = Prefetch::State::kInputsReady;
        auto blocks = group_input_blocks(it, g, bpg, *prefetch.ready_inputs, state, context,
                                         &stats.alias_owner_cache_hits);
        if (all_zero_inputs(blocks)) return nullptr;
        prefetch.ready_group.emplace(prep, it, g, options, context,
                                    std::move(blocks), true,
                                    state.reconstruction_gain(), bank, &state);
        prefetch.state = Prefetch::State::kGroupPrepared;
        offer_refill(next_cursor + next.group_count());
        return &*prefetch.ready_group;
      };
      auto poll_next = [&] {
        if (prefetch.state == Prefetch::State::kExchangeInFlight) {
          prefetch.op->poll();
          if constexpr (kProfiling) stats.async_overlap_polls++;
        }
      };

      // Every rank participates in admission before computation, including
      // ranks without a local group in a shortened window.
      prepare_window();
      // A prelaunched group has joined its validated reload. The previous
      // producer fence and the completed exchange cover all packet readers.
      // SourceRetirement still holds owners needed by later aliases.
      const auto retire_inputs = [&] {
        if (local_ptr != nullptr) {
          const auto retire_range = StageLocalIndex::range(
              local_ptr->retire, window.visit_begin(), window.visit_end());
          for (std::size_t k = retire_range.first; k < retire_range.second; ++k)
            source_retirement->consume(local_ptr->retire[k].id);
          return;
        }
        for (std::uint64_t i = 0; i < window.group_count(); ++i) {
          const auto group = window.group_at(i);
          for (std::uint64_t slot = 0; slot < bpg; ++slot)
            source_retirement->consume(it.block_id(group, slot));
        }
      };
      const bool retire_early = source_retirement && prepared && prepared->gates_prelaunched();
      std::function<void()> before_output;
      if (retire_early) before_output = retire_inputs;
      ComputedGroup computed = compute_window_group(
          si, prep, it, local_group, options, context, inputs, state, bpg,
          me, stats,
          controlled && !proposal_exact, prepared ? &*prepared : nullptr,
          trace_path, prepare_next, poll_next, std::move(before_output));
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
      context.end_group();
      publish_outputs(destination, options, std::move(outputs), block_bytes,
                      controlled ? &packet_totals : nullptr);
      // 撤销:我发出的旧记录(发送已完成 = 最后一次使用)。
      if (source_retirement) {
        if (!retire_early) retire_inputs();
      } else {
        for (const BlockId id : flow.sent_ids) state.retract(id);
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
  if (source_retirement) source_retirement->finish_stage();
  return packet_totals;
}

}  // namespace window_detail

LocalAdmission local_admission(const BlockGroupIterator& it, const WindowSchedule& candidate,
                               const StageDistribution& source, CompressedState& state,
                               const Options& options,
                               std::uint64_t bpg, std::uint64_t capacity_bound,
                               std::uint64_t window_budget, int me,
                               std::uint64_t coexistence_bytes, bool transactional,
                               std::uint64_t pending_payload, std::uint64_t pending_meta,
                               const OwnerRegistry* registry,
                               const StageLocalIndex* local_index) {
  const bool check_transient = window_budget != 0 || kContractChecks;
  const bool check_persistent =
      options.host_memory_budget_mb != 0 || kContractChecks;
  std::uint64_t w = candidate.group_count();
  std::vector<std::uint64_t> footprints;
  if (check_transient) {
    footprints = transient_footprints(it, candidate, source, state, bpg,
                                      capacity_bound, me, registry, local_index);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  if (check_persistent) {
    const auto costs = persistent_prefix_costs(it, candidate.prefix(w), source, state,
                                               bpg, capacity_bound, me,
                                               transactional, pending_payload, pending_meta,
                                               registry, local_index);
    while (w > 0 && !persistent_admissible(costs[w - 1], options)) --w;
  }
  // Width uses MIN and prefetch uses AND; packed lexicographic MIN is not
  // a component-wise reduction. Include current and next transient allocations.
  bool pf = true;
  if (window_budget != 0) {
    // Persistent admission may shorten w, but the same prefix retains its
    // executors and per-group footprints.
    const auto next_bytes = std::accumulate(footprints.begin(), footprints.begin() + w,
                                            std::uint64_t{0});
    pf = coexistence_bytes <= window_budget && next_bytes <= window_budget - coexistence_bytes;
  }
  return {w, pf};
}

// Width and prefetch feasibility are reduced independently. Coexistence includes
// the current window and the prospective next window's retained allocations.
AdmitResult admit_window(const BlockGroupIterator& it, const StageSchedule& schedule,
                         std::uint64_t cursor, const WindowScheduler& scheduler,
                         const StageDistribution& source, CompressedState& state,
                         const Options& options, std::uint64_t bpg,
                         std::uint64_t capacity_bound, std::uint64_t window_budget,
                         int me, std::uint64_t coexistence_bytes,
                         std::size_t stage_index, bool transactional,
                         std::uint64_t pending_payload, std::uint64_t pending_meta,
                         const char* trace_path, const OwnerRegistry* registry,
                         const StageLocalIndex* local_index) {
  const std::uint64_t cand_size = scheduler.candidate_count(schedule, cursor);
  const WindowSchedule candidate = scheduler.schedule(schedule, cursor, cand_size);
  if (!admission_participates(options.window_host_budget_mb,
                                options.host_memory_budget_mb, kContractChecks)) {
    // 正式构建 + 无预算:计划确定性保证候选一致;预取恒可(分支恒一)。
    // 零集体(诊断通信不进正式路径)。
    return AdmitResult{candidate, true};
  }
  const LocalAdmission local =
      local_admission(it, candidate, source, state, options, bpg,
                      capacity_bound, window_budget, me, coexistence_bytes, transactional,
                      pending_payload, pending_meta, registry, local_index);
  const auto decided_w = communication::allreduce_min_u64(local.width);
  const bool decided_pf = communication::allreduce_and(local.prefetch_ok);
  if (me == 0) trace_admit(stage_index, cand_size, decided_w, trace_path);
  return AdmitResult{candidate.prefix(decided_w), decided_pf};
}

}  // namespace compqsim
