// 执行前验证:仅依赖计划自身、状态布局与 Options,不依赖原始 Circuit。
//
// 与生成期验证(planner.hpp 的 validate_plan_against_circuit)分工:
// 计划只拥有局部化数据时,单靠 orig_index 无法证明覆盖了全部原始非 I 门
// ——覆盖性检查必须在持 Circuit 的生成期完成;本文件只做结构与容量检查。
#pragma once

#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"
#include "planner/planner.hpp"

namespace compqsim {

// 违例抛 std::invalid_argument:
//   - 计划布局与状态布局一致(n、b 相等);
//   - 每个阶段:inner 合法(升序、∈ [b,n))、容量 b+|inner| <= 解析后
//     group_qubits、区间非空且有序不重叠、ops 严格递增且落在区间内;
//   - select 位:∈ [b,n)、非 inner、互异、升序;未用效果槽为 Skip;
//   - Gate 效果:局部位号过 frontend::check_gate_op(对工作集位宽)、
//     类型非 I;Scale 效果:有限。
//   - barrier_ids 阶段内严格递增、跨阶段非递减。
void validate_plan_for_execute(const ExecutionPlan& plan, const StateLayout& state_layout,
                               const Options& options);

}  // namespace compqsim
