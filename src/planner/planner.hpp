// Planner:Circuit → ExecutionPlan 的入口(电路切分与调度策略的家)。
//
// 规划期完成生成期验证(持原始 Circuit);运行前验证见
// planner/plan_validation.hpp(不依赖 Circuit)。Planner 不分配显存、
// 不查询设备、不调用压缩库;可接收 Runtime/统计提供的成本信息
// (编码大小、编解码耗时、驻留情况)。
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "compqsim/circuit.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

// 解析默认:block 0 ⇒ min(n,16);group 0 ⇒ max(min(n,22), block)。
// 显式 block > n 抛 std::invalid_argument;group 超过 n 时收敛为 n。
PlanConfig resolve_plan_config(const Options& options, std::size_t num_qubits);

// 默认使用贪心切分(mixing 驱动,不是计划合法性定义):
// Stage 的 Inner 只由 mixing 位闭包产生;condition 位未被覆盖时可留作
// Outer 条件位(select),两遍构建——先定最终 Inner,再按它整体局部化
// (后续 mixing 位会使更早的条件模板失效,不得边生成边回补)。
// I 门跳过;单门 mixing 需求超容量抛 std::invalid_argument(先于任何
// 资源分配);barrier 只记录引用,不触发切分(空计划——电路无非 I 门
// ——时 barrier 无执行语义,不引用)。
// 返回前运行 validate_plan_against_circuit。
// ranks is the session rank count. With ranks>1 and an unspecified
// group_qubits, the default is lowered to n-ceil(log2(ranks)) when that still
// fits every gate's mixing width; otherwise the smallest gate-feasible width
// is used. An explicit Options::group_qubits is never modified.
// Callers may supply a rank-invariant cost and a shared automatic width cap.
// An explicit partition uses exclusive end positions and the very same
// capacity, localization, placement and validation as a searched partition.
// Barrier references are assigned only after choosing the final partition.
using PlanCost = std::function<double(const ExecutionPlan&)>;
ExecutionPlan plan(const Circuit& circuit, const Options& options, int ranks,
                   const PlanCost& objective = {}, unsigned automatic_cap = 0,
                   const std::shared_ptr<const ClusterTopology>& topology = nullptr,
                   const std::vector<std::size_t>& explicit_ends = {});

// Single-layer candidate search for callers (such as schedule_cost::select)
// that apply a post-partition mode selection (e.g. alias mode) across the
// top refined candidates before final tie-breaking.
std::vector<ExecutionPlan> plan_candidates(
    const Circuit& circuit, const Options& options, int ranks,
    const PlanCost& objective = {}, unsigned automatic_cap = 0,
    const std::shared_ptr<const ClusterTopology>& topology = nullptr,
    std::size_t max_candidates = 2,
    const std::vector<std::size_t>& explicit_ends = {});

// 生成期验证(持原始 Circuit):全部非 I 门恰被一个 StageOp 覆盖
// (对照 Circuit 与 orig_index)、区间覆盖 [0, ops.size())、门语义与
// 全局→局部映射正确、CX 控制目标角色保持、select 位 ⊆ condition 位、
// Gate 效果覆盖非 select 触位、barrier 引用完整且不重复。
// 违例抛 std::invalid_argument。
void validate_plan_against_circuit(const Circuit& circuit, const ExecutionPlan& plan);

}  // namespace compqsim
