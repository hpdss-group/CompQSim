// ExecutionPlan:Planner 的输出、Runtime 的输入。计划拥有局部化数据,
// 执行不依赖原始 Circuit(可追踪性由 orig_index 与布局映射保证)。
//
// 记号(见 core/layout.hpp):Inner = 额外高位集合(升序,每个 ∈ [b, n));
// 工作集局部位 = [0,b) ∪ Inner;工作集位宽 = b + |Inner|。
//
// “一个原始门一个操作模板、≤2 个 select 位、4 槽效果表”是适配现有 17 门
// 集合的当前内部表示限制,不是永久架构契约(未来融合在独立的执行准备
// 步骤产生融合操作,不修改公开 Circuit)。
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <complex>
#include <vector>

#include "compqsim/circuit.hpp"
#include "core/layout.hpp"
#include "core/schedule_math.hpp"

namespace compqsim {

inline constexpr unsigned kDefaultGroupQubits = 22;

// Alias optimization scope. kOff disables both within-group and cross-group
// orbit aliases; kWithinGroupOnly allows only same-group partner aliases;
// kFull additionally admits cross-group pairing when the stage geometry is
// eligible. The resolved mode is part of the plan contract and startup digest.
enum class AliasMode : std::uint8_t { kOff = 0, kWithinGroupOnly = 1, kFull = 2 };

// Per-stage schedule decision: execution geometry (group/pair placement and
// access order) plus the orbit trial parameters. This is the single source of
// truth shared by the planner, cost model, memory reservation, startup digest,
// and execution driver.
struct StageScheduleDecision {
  StageSchedule schedule;
  std::uint64_t slot_xor = 0;
  std::uint64_t local_xor = 0;
  std::uint64_t block_xor = 0;  // flip >> b (block-level XOR locating the owner block)
  bool trial_active = false;
};

// Automatic is for unpriced plans. The native planner resolves this once
// against the common capacity, before ranks create their private contexts.
enum class WorkspaceMode : std::uint8_t { kAuto, kSingle, kPipeline };

// Resolved planning configuration (Options zero values landed here). Stored on
// the plan so execution validation, digest, memory estimates and logging all use
// the same resolved width instead of re-deriving it.
struct PlanConfig {
  std::uint32_t block_qubits = 0;  // persistent block width b
  std::uint32_t group_qubits = 0;  // working-set width cap b+|inner|
  WorkspaceMode workspace = WorkspaceMode::kAuto;
  AliasMode alias_mode = AliasMode::kFull;
  std::uint8_t codec_batch_cap = 0;  // Logical blocks per batch. Zero adds no planner limit.
};

// select_bits 哨兵:该槽不引用任何 Outer 位。
constexpr std::uint32_t kNoSelectBit = 0xFFFFFFFFu;

// 单个操作在某个 Outer 取值组合下的局部效果。
struct OpEffect {
  enum class Kind : std::uint8_t { Skip, Gate, Scale };
  Kind kind = Kind::Skip;
  GateOp gate;                           // kind == Gate:qubits 为工作集局部位号,
                                         // CX 保持 {control,target} 顺序
  std::complex<double> scale{1.0, 0.0};  // kind == Scale:整工作集一致乘子
};

// 一个原始门对应一个操作模板。运行时按组由 select_bits 引用的 Outer 位
// 取值拼出效果索引 idx = (bit1 << 1) | bit0,取 effects[idx] 生效;
// select_bits 全为 kNoSelectBit 时仅 effects[0] 有效。保守计划
// (D1–D3)select_bits 恒为空、effects[0] 为 Gate;D4 起填条件模板。
struct StageOp {
  std::size_t orig_index = 0;  // 原始 ops 下标;Stage 内严格递增,每门恰一个
  std::uint32_t select_bits[2] = {kNoSelectBit, kNoSelectBit};
  OpEffect effects[4];
};

// Stage = 逻辑执行边界(伙伴封闭性:组内任意振幅经本 Stage 全部操作作用
// 所需的伙伴振幅仍在组内)。[first_op, last_op) 覆盖一段原始操作区间,
// 相邻 Stage 区间首尾相接;inner 为额外高位;barrier_ids 引用区间内的
// 原始 barrier(只记录,不触发切分)。barrier 无计算语义:运行时不执行、
// plan_digest 不覆盖(仅 barrier_ids 不同的两份计划执行等价),保留此字段
// 仅作规划形状可观测性与生成期/执行前校验的覆盖核对。
struct Stage {
  std::size_t first_op = 0;
  std::size_t last_op = 0;
  std::vector<std::uint32_t> inner;
  std::vector<std::size_t> barrier_ids;
  std::vector<StageOp> ops;
};

struct ExecutionPlan {
  PlanConfig config;
  StateLayout layout;
  std::vector<Stage> stages;
  // One decision per stage, aligned with `stages` (required; plan() always
  // fills it. Hand-built plans must call build_stage_decisions themselves).
  std::vector<StageScheduleDecision> stage_decisions;
  // Only for reordered plans. Maps a StageOp's execution-circuit index
  // to its position in the simplified circuit before scheduling.
  std::vector<std::size_t> source_indices;
};

// Shared by the first-run cost model and the context allocator. The first
// narrower stage is safe for folding only after the last peak, not the first.
struct WorkspaceShape {
  std::uint32_t qubits;
  std::size_t narrow_begin = 0;
  std::uint64_t max_groups = 0;
};

inline WorkspaceShape workspace_shape(const ExecutionPlan& plan) {
  WorkspaceShape shape{plan.layout.block_qubits};
  const auto blocks = plan.layout.num_blocks();
  for (std::size_t i = 0; i < plan.stages.size(); ++i) {
    const auto inner = plan.stages[i].inner.size();
    const auto width = plan.layout.block_qubits + inner;
    if (width >= shape.qubits) {
      shape.qubits = static_cast<std::uint32_t>(width);
      shape.narrow_begin = i + 1;
    }
    if (inner < 64) shape.max_groups = std::max(shape.max_groups, blocks >> inner);
  }
  return shape;
}

}  // namespace compqsim
