// Runtime：执行主线（物化 → 计算 → 编码写回）的组织者。
//
// 依赖：ExecutionPlan（输入）、CompressedState（持久态）、WorkingSet（临时
// 计算数据），由 Codec / Memory / Transport 提供服务。第二阶段实现。
#pragma once

#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

// 第二阶段实现；当前调用即抛 std::logic_error。
void run(const ExecutionPlan& plan, CompressedState& state, const Options& options);

}  // namespace compqsim
