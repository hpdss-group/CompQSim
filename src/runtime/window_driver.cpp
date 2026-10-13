#include "runtime/window_driver.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"
#include "runtime/errors.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_scheduler.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

// 契约构建:窗口级期望集合核对 —— 与两构建一致的块数单计数互补,把
// "缺失/重复/意外块"具体化(例:期望 {A,B} 实收 {A,A} 在计数核对通过
// 时仍必须报错)。期望集合来自调度快照 + placement。Release 维持既定
// 轻量守卫,不扩大其检测承诺。
void verify_expected_block_set(const std::vector<compression::CompressedBlock>& blocks,
                               const std::set<BlockId>& expected, const char* stage) {
  std::set<BlockId> got;
  for (const auto& block : blocks) {
    if (!got.insert(block.id).second) {
      throw_protocol(std::string(stage) + ": duplicate block " +
                     std::to_string(block.id));
    }
    if (expected.find(block.id) == expected.end()) {
      throw_protocol(std::string(stage) + ": unexpected block " +
                     std::to_string(block.id));
    }
  }
  for (const BlockId id : expected) {
    if (got.find(id) == got.end()) {
      throw_protocol(std::string(stage) + ": missing block " + std::to_string(id));
    }
  }
}

// ---- 窗口四阶段的描述构造(Runtime 侧;executor 分配来自调度快照)----

struct WindowFlow {
  std::uint64_t expected_arrivals = 0;  // executor 角色:应到的输入块数
  std::uint64_t expected_back = 0;      // owner 角色:应回收的块数
  std::vector<communication::OutboundBlocks> outbound;  // owner → executor
};

// 候选窗口内本 rank 的完整预约对价(②口径;自发捷径后):
//   owner 角色:发送(实际载荷 + 信封) + 回送接收(capacity_bound 已含
//     Raw 回退,不重复预约);
//   executor 角色(至多一组):输入接收(实际/上界)+ 输出持久
//     (capacity_bound)。
// 线格式成帧字节(消息头摊销按每块最坏计)与信封一并计入。
std::vector<std::uint64_t> window_footprints(const BlockGroupIterator& it,
                                             const WindowSchedule& window,
                                             const CompressedState& state,
                                             std::uint64_t bpg,
                                             std::uint64_t capacity_bound, int me) {
  const std::uint64_t envelope = communication::kMessageHeaderSize +
                                 communication::kEnvelopePrefixSize + 10;
  std::vector<std::uint64_t> footprints;
  footprints.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    std::uint64_t owned_bytes = 0;  // 发送:实际载荷
    std::uint64_t owned_in_group = 0;
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (state.owns(id)) {
        ++owned_in_group;
        owned_bytes += state.read_block(id).meta.payload_len + envelope;
      }
    }
    // 回送接收 + 输出暂存:capacity_bound 单次预约/块(含 Raw 回退路径)。
    std::uint64_t bytes = owned_bytes + owned_in_group * (capacity_bound + envelope);
    if (executor == me) {
      for (std::uint64_t r = 0; r < bpg; ++r) {
        const BlockId id = it.block_id(g, r);
        if (state.owns(id)) {
          bytes += capacity_bound + envelope;    // 自发输入:仅输出暂存
        } else {
          bytes += 2 * (capacity_bound + envelope);  // 远端输入接收(上界)+ 输出
        }
      }
    }
    footprints.push_back(bytes);
  }
  return footprints;
}

// 输入交换的发送意图与窗口流量对价(单计数):
// executor 角色应到的输入块数与 owner 角色应回收的块数 —— 交换后以
// 到达/回送块数核对,缺失、多余与重复均表现为计数不符;缺哪块由
// 随后的按 id 查找指出。发送意图持有指向持久分片的非拥有指针:
// begin() 打包即拷贝,分片在窗口内不被修改(提交发生在回送 complete
// 之后),发送侧因此无载荷拷贝。
// 自发捷径(②):executor==me 且本 rank 持有的输入不经线格式回环 ——
// 组计算直接经 read_block 引用本地块(描述协商的每 rank 自发跳过确定
// 性一致);expected_arrivals 仅计线格式到达。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const CompressedState& state, std::uint64_t bpg, int me,
                           std::set<BlockId>& local_input_ids) {
  WindowFlow flow;
  std::map<int, communication::OutboundBlocks> by_dst;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (!state.owns(id)) {
        continue;
      }
      if (executor == me) {
        local_input_ids.insert(id);  // 自发输入:引用持久分片
      } else {
        // 线格式从 Host 字节打包:Device 驻留块先降级(每块至多一次,
        // 回送落点即 Host)。
        if (state.read_block(id).payload.tier == MemoryTier::kDevice) {
          state.host_materialize(id);
        }
        by_dst[executor].blocks.push_back(&state.read_block(id));
        ++flow.expected_back;  // 回送意图仅计线格式块
      }
    }
    if (executor == me) {
      // 到达计数 = 本 rank 组的全部块 − 自发块。
      std::uint64_t remote = 0;
      for (std::uint64_t r = 0; r < bpg; ++r) {
        if (!state.owns(it.block_id(g, r))) {
          ++remote;
        }
      }
      flow.expected_arrivals += remote;
    }
  }
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    flow.outbound.push_back(std::move(out));
  }
  return flow;
}

// 组计算产物:块本体 + 回送意图(指针)+ 本地输出(自发捷径:executor
// == owner 的块不经线格式回环,提交点直接发布)。
// produced/local 预留精确容量后不再重分配,指针稳定性由此保证;回送
// 存储仅须存活至 begin() 打包完成(调用点与 begin 同迭代,天然满足)。
struct WindowOutput {
  std::vector<compression::CompressedBlock> produced;  // 线格式回送块
  std::vector<communication::OutboundBlocks> returns;
  std::vector<compression::CompressedBlock> local;  // 自发输出(本地发布)
};

// 组计算(executor 角色;MPI 请求不进入组计算)。输出按固定回送
// 路由(原 owner,经 placement)分组;自发输出走本地发布,且首选设备
// 驻留(自身路径:下阶段本 rank 消费,D2D 直达,不经 Host)。
WindowOutput compute_window_groups(
    const Stage& stage, const StagePreparation& prep, const BlockGroupIterator& it,
    const WindowSchedule& window, const Options& options, ExecutionContext& context,
    const std::map<BlockId, compression::CompressedBlock>& inputs,
    const CompressedState& state, std::uint64_t bpg, int me, RunStats& stats) {
  std::uint64_t my_groups = 0;
  std::uint64_t my_local_outputs = 0;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    if (window.executor(g) != me) {
      continue;
    }
    ++my_groups;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      if (state.owns(it.block_id(g, r))) {
        ++my_local_outputs;
      }
    }
  }
  WindowOutput output;
  output.produced.reserve(static_cast<std::size_t>((my_groups * bpg - my_local_outputs) + 1));
  output.local.reserve(static_cast<std::size_t>(my_local_outputs));

  std::map<int, communication::OutboundBlocks> by_owner;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    if (window.executor(g) != me) {
      continue;
    }
    std::vector<const compression::CompressedBlock*> group_inputs(
        static_cast<std::size_t>(bpg));
    std::vector<bool> device_outputs(static_cast<std::size_t>(bpg), false);
    bool any_device = false;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const auto found = inputs.find(id);
      const compression::CompressedBlock* src = nullptr;
      if (found != inputs.end()) {
        src = &found->second;  // 线格式到达的操作输入
      } else {
        src = &state.read_block(id);  // 自发输入:引用持久分片
      }
      group_inputs[static_cast<std::size_t>(r)] = src;
      if (state.owns(id)) {
        device_outputs[static_cast<std::size_t>(r)] = true;  // 自发输出首选设备
        any_device = true;
      }
    }
    std::vector<compression::CompressedBlock> updated = execute_group(
        stage, prep, it, g, options, context, group_inputs,
        any_device ? &device_outputs : nullptr);
    for (auto& block : updated) {
      if (state.owns(block.id)) {
        output.local.push_back(std::move(block));  // 本地发布(容量已预留)
      } else {
        const int owner = state.placement().owner(block.id);
        output.produced.push_back(std::move(block));
        by_owner[owner].blocks.push_back(&output.produced.back());
      }
    }
    if constexpr (kProfiling) {
      stats.groups++;
      stats.blocks_materialized += bpg;
      stats.blocks_encoded += bpg;
    }
  }
  for (auto& [owner, ret] : by_owner) {
    ret.dst = owner;
    output.returns.push_back(std::move(ret));
  }
  return output;
}

// owner 提交:容量/raw 长度为保留的轻量本地守卫(单比较);归属不再在
// 驱动层重复检查 —— CompressedState::replace_block 的
// 容器不变式是唯一拦截点(非 owned id 的 local_index 是合法下标,无守卫
// 将静默覆盖他块槽位,属表示安全而非数据通路验证)。块数核对已在回送
// 处完成。新旧载荷共存峰值仅契约/统计构建维护:正式
// 构建的 pending 累计与 note_transient 均不执行。
void commit_window(CompressedState& state, const Options& options,
                   std::vector<compression::CompressedBlock> back,
                   std::uint64_t block_bytes, std::uint64_t capacity_bound) {
  [[maybe_unused]] std::uint64_t pending_bytes = 0;
  for (auto& block : back) {
    if (block.meta.payload_len > capacity_bound) {
      throw_protocol("output block " + std::to_string(block.id) +
                     " payload exceeds capacity bound");
    }
    if (block.meta.codec == compression::kCodecRaw &&
        block.meta.payload_len != block_bytes) {
      throw_protocol("raw output block " + std::to_string(block.id) +
                     " payload length mismatch");
    }
    if constexpr (kContractChecks || kProfiling) {
      pending_bytes += block.meta.payload_len;
    }
    state.replace_block(std::move(block));  // 提交:校验后原子替换
  }
  if constexpr (kContractChecks || kProfiling) {
    state.note_transient(pending_bytes);
  }
  // 提交点安全点:持久分片量复查(host 预算;本 rank 分片判定,
  // 失败归执行类 → Abort)。
  check_host_budget(state, options, 0, 0);
}

}  // namespace

void execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                         const Options& options, ExecutionContext& context,
                         communication::BlockExchange& exchange,
                         const WindowScheduler& scheduler) {
  validate_plan_for_execute(plan, state.layout(), options);

  [[maybe_unused]] const auto t0 = profile_now();
  const std::uint32_t b = plan.layout.block_qubits;
  const int R = state.shard_size();
  const int me = state.shard_rank();
  // scheduler 的 rank 域必须与状态分片一致(装配层保证;调度与归属是
  // 两个正交概念,此处仅核对域大小)。
  if (scheduler.rank_count() != R) {
    throw std::invalid_argument("compqsim: execute_distributed: scheduler rank count (" +
                                std::to_string(scheduler.rank_count()) +
                                ") != state shard size (" + std::to_string(R) + ")");
  }
  const std::uint64_t block_bytes = plan.layout.block_bytes();
  const std::uint64_t capacity_bound =
      std::max(compression::max_encoded_bytes(options.codec, b), block_bytes);
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0 ? 0
                                         : options.window_host_budget_mb << 20;
  RunStats& stats = context.stats();

  for (const Stage& stage : plan.stages) {
    const StagePreparation prep = prepare_stage(stage, b);
    BlockGroupIterator it(plan.layout, stage.inner);
    const std::uint64_t bpg = it.blocks_per_group();
    const std::uint64_t group_count = it.group_count();
    // 有效工作集范围 = 当前 Stage 的组规模(Gate/Scale/扫描按此作用)。
    context.set_valid_range(bpg << b);

    std::uint64_t cursor = 0;
    while (cursor < group_count) {
      // ---- 集体窗口准入:候选 = 前至多 R 个组(每 executor ≤1 组)----
      const std::uint64_t cand_size = scheduler.candidate_count(group_count - cursor);
      const WindowSchedule candidate = scheduler.schedule(cursor, cand_size);
      // budget==0 且正式构建:不限预算,计划确定性保证候选各 rank 一致,
      // 直接采用候选窗口(跳过 footprint 构造与 MIN 归约)。
      // 有限预算:各 rank 本地可容纳范围不同,MIN 决定共同执行范围
      //(功能本体,不可省)。budget==0 时的 MIN 仅契约构建执行(验证
      //"候选各 rank 一致"的内部契约)。
      std::uint64_t w = cand_size;
      if (window_budget != 0 || kContractChecks) {
        const std::vector<std::uint64_t> footprints = window_footprints(
            it, candidate, state, bpg, capacity_bound, me);
        const std::uint64_t local_w = longest_admissible_prefix(footprints, window_budget);
        w = communication::allreduce_min_u64(local_w);
        if (w == 0) {
          // 安全点(上一窗口交换已全部完成):MIN 之后全体一致 → 一致配置类
          // 失败,普通返回。
          throw UniformConfigError(
              "window admission: a single group exceeds the window host budget (" +
              std::to_string(footprints.front()) + " bytes needed)");
        }
      }
      // 缩窗 = 候选分配的前缀(executor 分配不变;准入内存估算与实际
      // 执行一致 —— 调度契约 2)。
      const WindowSchedule window = candidate.prefix(w);

      // ---- 输入交换(owner → executor;自发输入不经线格式)----
      std::set<BlockId> local_input_ids;
      const WindowFlow flow = plan_input_flow(it, window, state, bpg, me, local_input_ids);
      communication::ExchangeOperation input_op = exchange.begin(std::move(flow.outbound));
      std::vector<compression::CompressedBlock> arrived = input_op.complete();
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
              if (local_input_ids.find(id) == local_input_ids.end()) {
                expected_arrival_ids.insert(id);
              }
            }
          }
        }
        verify_expected_block_set(arrived, expected_arrival_ids, "input exchange");
      }
      std::map<BlockId, compression::CompressedBlock> inputs;
      for (auto& block : arrived) {
        inputs.emplace(block.id, std::move(block));
      }

      // ---- 组计算 → 输出回送(executor → 原 owner)----
      WindowOutput output = compute_window_groups(
          stage, prep, it, window, options, context, inputs, state, bpg, me, stats);
      // produced 与 returns 同迭代存活:begin() 在返回前完成打包,此后
      // 发送缓冲(op 所有)与 produced 无别名。
      communication::ExchangeOperation return_op = exchange.begin(std::move(output.returns));
      std::vector<compression::CompressedBlock> back = return_op.complete();
      if (static_cast<std::uint64_t>(back.size()) != flow.expected_back) {
        throw_protocol("output exchange: received " + std::to_string(back.size()) +
                       " blocks, expected " + std::to_string(flow.expected_back) +
                       " owned blocks of rank " + std::to_string(me));
      }
      if constexpr (kContractChecks) {
        // 期望集合:窗口组中本 rank owns 的块 id,去掉自发输出(本地发布,
        // 不经线格式 —— 与发送意图一致,固定回送原样归位)。
        std::set<BlockId> expected_back_ids;
        for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
          for (std::uint64_t r = 0; r < bpg; ++r) {
            const BlockId id = it.block_id(g, r);
            if (state.owns(id) && local_input_ids.find(id) == local_input_ids.end()) {
              expected_back_ids.insert(id);
            }
          }
        }
        verify_expected_block_set(back, expected_back_ids, "output exchange");
      }

      // ---- owner 提交(线格式回送块 + 本地输出)+ 预算复查 ----
      commit_window(state, options, std::move(back), block_bytes, capacity_bound);
      commit_window(state, options, std::move(output.local), block_bytes, capacity_bound);
      if constexpr (kProfiling) {
        stats.host_peak_transient_bytes = state.storage_statistics().peak_transient_bytes;
      }

      cursor = window.end_group();
    }
    if constexpr (kProfiling) {
      stats.stages++;
    }
    // 每个 Stage 一轮完整重编码的约定误差界(Raw 轮为零);与统计开关
    // 无关,恒记录(D3 数值契约)。
    stats.encode_round_error_bounds.push_back(
        options.codec == compression::kCodecRaw ? 0.0 : options.abs_error_bound);
  }

  if constexpr (kProfiling) {
    stats.execute_wall_ms = ms_since(t0);
    // 池统计(本地值;口径见 RunStats 字段注释):执行尾采集,驱动级
    // 组合与 simulate 装配同源。
    auto& manager = memory::MemoryManager::instance();
    const memory::Accounting set_acc = manager.set_accounting(state.storage_set());
    stats.persistent_payload_bytes = set_acc.payload_bytes;
    stats.persistent_reserved_bytes = set_acc.reserved_in_use;
    const memory::Accounting host_all = manager.global_accounting(MemoryTier::kHost);
    stats.pool_idle_retained_bytes = host_all.reserved_idle_retained;
    const memory::Accounting device_all = manager.global_accounting(MemoryTier::kDevice);
    stats.device_resident_bytes = device_all.reserved_in_use;
    stats.device_spill_count = manager.device_spill_count();
  }
}

}  // namespace compqsim
