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
// 未设置环境变量时仅一次 getenv 判断,其余零开销:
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
using WindowInputs = std::map<BlockId, compression::CompressedBlock>;

std::vector<const compression::CompressedBlock*> group_input_blocks(
    const BlockGroupIterator& it, std::uint64_t group, std::uint64_t bpg,
    const WindowInputs& inputs, const CompressedState& state) {
  std::vector<const compression::CompressedBlock*> blocks;
  blocks.reserve(static_cast<std::size_t>(bpg));
  for (std::uint64_t r = 0; r < bpg; ++r) {
    const BlockId id = it.block_id(group, r);
    const auto found = inputs.find(id);
    blocks.push_back(found == inputs.end() ? &state.read_held(id) : &found->second);
  }
  return blocks;
}

bool all_zero_inputs(const std::vector<const compression::CompressedBlock*>& blocks) {
  return std::all_of(blocks.begin(), blocks.end(), [](const auto* block) {
    return block->meta.codec == compression::kCodecZero;
  });
}

// The admitted window is a contiguous prefix of at most one rank cycle.
// Both executor policies rotate by one rank at each subsequent group.
std::optional<std::uint64_t> local_window_group(const WindowSchedule& window, int rank, int ranks) {
  int offset = rank - window.executor(window.first_group());
  if (offset < 0) offset += ranks;
  const auto index = static_cast<std::uint64_t>(offset);
  if (index >= window.group_count()) return std::nullopt;
  return window.first_group() + index;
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
    PrepareNext&& prepare_next, PollNext&& poll_next, std::function<void()> retire) {
  ComputedGroup result;
  auto& outputs = result.outputs;
  if (group) {
    const auto g = *group;
    auto group_inputs = prepared ? std::vector<const compression::CompressedBlock*>{}
                                 : group_input_blocks(it, g, bpg, inputs, state);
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
                                    block.meta.codec == compression::kCodecRaw)) {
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
                         StageMode mode, BlockId peak_block,
                         const pauli_orbit::GroupSchedule* group_order,
                         const CrossCardAliasPlan* cross_card,
                         const std::vector<std::pair<BlockId, BlockId>>* alias_table,
                          const char* trace_path) {
  // Derive the attempt facts from the objects already passed: the stage loop
  // must not be able to pair a stale copy with a different iterator/state.
  const int me = state.shard_rank();
  const int R = state.shard_size();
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
    // The visit order changes neither absolute group IDs nor quality slots.
    std::optional<SourceRetirement> source_retirement;
    if (controlled) source_retirement.emplace(state, current, me, alias_table);
    // Owner publication takes precedence. Energy ordering is only offered
    // without host limits, so the scheduler always admits the full rank window.
    const auto peak = controlled && !proposal_exact && !group_order && !cross_card && peak_block
        ? it.locate(peak_block).group : 0;
    const auto group_at = [&](std::uint64_t visit) {
      return group_order ? group_order->group_at(visit)
                         : scheduler.visit_group(visit, group_count, peak);
    };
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
      const CrossCardAliasPlan* cross_card;
      CompressedState* destination;
    };
    struct WindowDemand {
      std::uint64_t coexistence = 0;
      std::uint64_t pending_payload = 0;
      std::uint64_t pending_meta = 0;
      bool owners_published = true;
    };
    const FixedAdmission fixed_admission{it, scheduler, current, state, options,
                                         bpg, block_bytes, window_budget, me, si,
                                         controlled, trace_path, cross_card, &destination};
    auto admit = [&](std::uint64_t at_cursor, const WindowDemand& demand) {
      const auto group = group_at(at_cursor);
      return admit_window(fixed_admission.iterator, group, fixed_admission.scheduler,
                          fixed_admission.current, fixed_admission.state,
                          fixed_admission.options, fixed_admission.bpg,
                          fixed_admission.block_bytes, fixed_admission.window_budget,
                          fixed_admission.me, demand.coexistence, fixed_admission.si,
                          fixed_admission.controlled, demand.pending_payload,
                          demand.pending_meta, fixed_admission.trace_path,
                          fixed_admission.cross_card, fixed_admission.destination,
                          demand.owners_published);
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
      if constexpr (kContractChecks) {
        // 期望集合:executor==me 的组的块 id 去掉自发输入。
        std::set<BlockId> expected_arrival_ids;
        for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
          if (window.executor(g) == me) {
            for (std::uint64_t r = 0; r < bpg; ++r) {
              const BlockId id = it.block_id(g, r);
              if (flow.local_input_ids.find(id) == flow.local_input_ids.end()) {
                expected_arrival_ids.insert(id);
              }
            }
          }
        }
        verify_expected_block_set(arrived, expected_arrival_ids, "input exchange");
      }
      WindowInputs inputs;
      for (auto& block : arrived) {
        inputs.emplace(block.id, std::move(block));
      }
      return inputs;
    };

    while (cursor < group_count) {
      // ---- 准入 + 输入交换(预取命中或现在提交)----
      WindowSchedule window;
      WindowFlow flow;
      std::optional<communication::ExchangeOperation> input_op;
      if (prefetch.adopt_inflight(window, flow, input_op)) {
        // 上一轮已准入并提交的下一窗口:沿原完成点收尾。
      } else {
        window = admit_or_throw(cursor);
        flow = plan_input_flow(it, window, current, state, bpg, me);
        input_op.emplace(exchange.begin(std::move(flow.outbound)));
      }
      WindowInputs inputs;
      std::optional<GroupOperation> prepared;
      if (prefetch.take_ready(inputs, prepared)) {
        // 已物化输入(ready_group 可空,如全零组)直接取走。
      } else {
        inputs = collect_inputs(input_op->complete(), window, flow);
      }

      const auto local_group = local_window_group(window, me, R);
      const auto next_cursor = cursor + window.group_count();
      std::vector<compression::CompressedBlock> window_owners;
      if (cross_card && cross_card->active && R > 1 && window.first_group() > 0) {
        std::vector<std::pair<BlockId, int>> requests;
        for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
          if (!owner_from_earlier_window(cross_card, g, window.first_group())) continue;
          const int requester = window.executor(g);
          for (std::uint64_t slot = 0; slot < bpg; ++slot)
            requests.emplace_back(it.block_id(g, slot) ^ cross_card->block_xor, requester);
        }
        if (!requests.empty())
          window_owners = fetch_owner_blocks(destination, *cross_card->distribution, me,
                                             exchange, requests);
      }
      auto prepare_window = [&] {
        if (next_cursor >= group_count) return;
        std::uint64_t coexistence = 0, pending_payload = 0, pending_meta = 0;
        if (window_budget != 0 || kContractChecks) {
          const auto footprints = transient_footprints(it, window, current, state, &destination,
                                                       bpg, block_bytes, me, cross_card,
                                                       false);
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
            next_cursor, WindowDemand{coexistence, pending_payload, pending_meta, false});
        // A window whose alias candidate needs a current-stage owner must not
        // overlap its input prefetch with that owner's publication. Owner
        // packets are exchanged at window entry after the owner window has
        // completed.
        bool next_needs_owner = false;
        if (cross_card && cross_card->active && R > 1 &&
            next_res.window.first_group() > 0) {
          for (std::uint64_t g = next_res.window.first_group();
               g < next_res.window.end_group(); ++g) {
            if (owner_from_earlier_window(cross_card, g, next_res.window.first_group())) {
              next_needs_owner = true;
              break;
            }
          }
        }
        if (next_res.window.group_count() != 0 && next_res.prefetch_ok &&
            !next_needs_owner) {
          // 分支一(可容纳):提交下一窗口输入交换(与当前计算共存)。
          if (prefetch.state != Prefetch::State::kIdle)
            throw_protocol("prefetch submit while previous prefetch is not idle");
          prefetch.window = next_res.window;
          prefetch.flow =
              plan_input_flow(it, prefetch.window, current, state, bpg, me);
          prefetch.op.emplace(exchange.begin(std::move(prefetch.flow.outbound)));
          prefetch.state = Prefetch::State::kExchangeInFlight;
        }
        // 分支二(暂不可容纳):不预取,下一循环在窗口完成后重新准入。

      };

      // A deterministic window can have a fully local input group even in
      // a distributed stage. Only peek at that rank's held, resident inputs.
      // The usual exchange, admission and retirement still run in order.
      auto offer_refill = [&](std::uint64_t visit) {
        if (visit >= group_count || group_order || (cross_card && cross_card->active) ||
            admission_participates(options.window_host_budget_mb,
                                   options.host_memory_budget_mb, kContractChecks) ||
            !context.can_refill_group(bpg))
          return;
        const auto start = group_at(visit);
        const auto later = scheduler.schedule(start, scheduler.candidate_count(group_count - start));
        const auto group = local_window_group(later, me, R);
        if (!group) return;
        std::vector<const compression::CompressedBlock*> blocks;
        blocks.reserve(bpg);
        for (std::uint64_t r = 0; r < bpg; ++r) {
          const auto id = it.block_id(*group, r);
          if (current.holder(id) != me) return;
          const auto& block = state.read_held(id);
          if (block.meta.codec != compression::kCodecZero &&
              (block.payload.tier != MemoryTier::kDevice ||
               (block.meta.codec != compression::kCodecNative &&
                !compression::is_real_projection_codec(block.meta.codec))))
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
        // A cross-rank owner comparison decodes into slot zero after
        // encoding. Do not lend its upload scratch to a deferred reload.
        if (local_group &&
            owner_from_earlier_window(cross_card, *local_group, window.first_group()))
          return nullptr;
        const auto& next = prefetch.window;
        const auto group = local_window_group(next, me, R);
        if (!group) return nullptr;
        const auto g = *group;

        if (!prefetch.op->poll()) return nullptr;

        // Use the shared decoder before the current group starts native
        // compression. Publication stays in the original window order.
        // The exchange completes exactly here (once); the adopted
        // operation object is never completed again by the caller.
        prefetch.ready_inputs.emplace(collect_inputs(prefetch.op->complete(), next, prefetch.flow));
        prefetch.state = Prefetch::State::kInputsReady;
        auto blocks = group_input_blocks(it, g, bpg, *prefetch.ready_inputs, state);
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
        for (auto group = window.first_group(); group < window.end_group(); ++group)
          for (std::uint64_t slot = 0; slot < bpg; ++slot)
            source_retirement->consume(it.block_id(group, slot));
      };
      const bool retire_early = source_retirement && prepared && prepared->gates_prelaunched();
      // Release while the first batch runs. The gate fence has covered
      // all input reads and alias owners still have separate read counts.
      std::function<void()> before_output;
      if (retire_early) before_output = retire_inputs;
      ComputedGroup computed = compute_window_group(
          si, prep, it, local_group, options, context, inputs, state, bpg,
          me, stats,
          controlled && !proposal_exact, prepared ? &*prepared : nullptr,
          trace_path, prepare_next, poll_next, std::move(before_output));
      auto outputs = std::move(computed.outputs);
      if (cross_card && cross_card->active && cross_card->distribution && local_group &&
          computed.executed) {
        // Unified alias certification for every rank count and owner locality:
        // decode the owner packet, rotate it in one-block buffers, measure the
        // candidate against the true amplitudes in long double, then let the
        // context re-certify the whole group before replacing any packet.
        // Candidates run in ascending slot order, so a slot-0 candidate is
        // measured before slot 0 is reused as the owner scratch slot.
        const auto group = *local_group;
        const auto proposals = measure_cross_card_candidates(
            outputs, destination, window_owners, *cross_card, it, context, me, bpg,
            group, window.first_group());
        const auto committed =
            context.finalize_cross_card_alias_group(group, outputs, proposals);
        if (committed > 0) {
          stats.aliases_committed += committed;
          for (const auto& proposal : proposals) {
            const auto* alias =
                std::get_if<compression::OrbitAliasParams>(&proposal.replacement);
            if (alias && cross_card->distribution->holder(alias->owner) != me)
              ++stats.aliases_cross_rank_committed;
          }
        }
      }
      if (group_order && local_group) {
        // The context reports installed OrbitAlias replacements; Zero
        // replacements are applied but are not alias commits.
        stats.aliases_committed +=
            context.finalize_orbit_alias_group(*local_group, outputs);
      }
      context.end_group();
      publish_outputs(destination, options, std::move(outputs), block_bytes,
                      controlled ? &packet_totals : nullptr);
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
                               const CompressedState* destination, const Options& options,
                               std::uint64_t bpg, std::uint64_t capacity_bound,
                               std::uint64_t window_budget, int me,
                               std::uint64_t coexistence_bytes, bool transactional,
                               std::uint64_t pending_payload, std::uint64_t pending_meta,
                               const CrossCardAliasPlan* cross_card, bool owners_published) {
  const bool check_transient = window_budget != 0 || kContractChecks;
  const bool check_persistent =
      options.host_memory_budget_mb != 0 || kContractChecks;
  std::uint64_t w = candidate.group_count();
  std::vector<std::uint64_t> footprints;
  if (check_transient) {
    footprints = transient_footprints(it, candidate, source, state, destination, bpg,
                                      capacity_bound, me, cross_card, owners_published);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  if (check_persistent) {
    const auto costs = persistent_prefix_costs(it, candidate.prefix(w), source, state,
                                               destination, bpg, capacity_bound, me,
                                               transactional, pending_payload, pending_meta,
                                               cross_card, owners_published);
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
AdmitResult admit_window(const BlockGroupIterator& it, std::uint64_t cursor,
                         const WindowScheduler& scheduler,
                         const StageDistribution& source, CompressedState& state,
                         const Options& options, std::uint64_t bpg,
                         std::uint64_t capacity_bound, std::uint64_t window_budget,
                         int me, std::uint64_t coexistence_bytes,
                         std::size_t stage_index, bool transactional,
                         std::uint64_t pending_payload, std::uint64_t pending_meta,
                         const char* trace_path, const CrossCardAliasPlan* cross_card,
                         const CompressedState* destination, bool owners_published) {
  const std::uint64_t cand_size =
      scheduler.candidate_count(it.group_count() - cursor);
  const WindowSchedule candidate = scheduler.schedule(cursor, cand_size);
  if (!admission_participates(options.window_host_budget_mb,
                                options.host_memory_budget_mb, kContractChecks)) {
    // 正式构建 + 无预算:计划确定性保证候选一致;预取恒可(分支恒一)。
    // 零集体(诊断通信不进正式路径)。
    return AdmitResult{candidate, true};
  }
  const LocalAdmission local =
      local_admission(it, candidate, source, state, destination, options, bpg,
                      capacity_bound, window_budget, me, coexistence_bytes, transactional,
                      pending_payload, pending_meta, cross_card, owners_published);
  const auto decided_w = communication::allreduce_min_u64(local.width);
  const bool decided_pf = communication::allreduce_and(local.prefetch_ok);
  if (me == 0) trace_admit(stage_index, cand_size, decided_w, trace_path);
  return AdmitResult{candidate.prefix(decided_w), decided_pf};
}

}  // namespace compqsim
