// Planner：Circuit → ExecutionPlan 的入口（电路切分与调度策略的家）。
//
// 第一阶段只声明入口；分段策略（朴素逐门发射起步）在第二阶段实现。
#pragma once

#include "compqsim/circuit.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

// 第二阶段实现；当前调用即抛 std::logic_error。
ExecutionPlan plan(const Circuit& circuit);

}  // namespace compqsim
