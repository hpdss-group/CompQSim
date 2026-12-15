// simulate：主执行入口（Circuit + Options → SimulationResult）。
//
// 分布式 SPMD 执行:各 rank 以相同电路与选项集体调用,经窗口准入、
// 跨 rank 块交换与分阶段压缩后返回本 rank 的结果视图(SimulationResult,
// 查询时跨 rank 归约)。未编入 HIP/MPI 的构建由 stub 明确报错。
#pragma once

#include "compqsim/circuit.hpp"
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"

namespace compqsim {

SimulationResult simulate(const Circuit& circuit, const Options& options);

}  // namespace compqsim
