// simulate：主执行入口（Circuit + Options → SimulationResult）。
//
// 第一阶段的执行主线尚未实现，调用即抛 std::logic_error 并明确说明
// “尚未实现”；不返回空结果或伪造的模拟成功。
#pragma once

#include "compqsim/circuit.hpp"
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"

namespace compqsim {

SimulationResult simulate(const Circuit& circuit, const Options& options);

}  // namespace compqsim
