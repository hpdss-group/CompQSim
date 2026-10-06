// Executor：WorkingSet 上的门计算入口（CPU/HIP 数值后端的共同边界）。
//
// 第一阶段只声明入口；门在工作集内的局部坐标表示、
// CPU 与 HIP 的具体实现在第二阶段填充。
#pragma once

#include <vector>

#include "compqsim/circuit.hpp"
#include "core/working_set.hpp"

namespace compqsim {

// 第二阶段实现；当前调用即抛 std::logic_error。
void apply_gates(WorkingSet& working_set, const std::vector<GateOp>& gates);

}  // namespace compqsim
