// 内部模拟入口(非公共 API):显式携带执行参数,供测试注入非默认
// executor 策略。SPMD 前提:各 rank 必须以相同 policy 调用(与公共
// simulate 的"相同 circuit/options"前提同级;策略不一致的调用属误用)。
#pragma once

#include "compqsim/simulator.hpp"
#include "runtime/window_driver.hpp"
#include "runtime/window_scheduler.hpp"

namespace compqsim {
namespace detail {

// 公共 simulate(circuit, options) = simulate_spmd(..., kRoundRobin) 的委托。
SimulationResult simulate_spmd(const Circuit& circuit, const Options& options,
                               ExecutorPolicy policy,
                               StageCaptureFn stage_capture = nullptr,
                               void* stage_capture_user = nullptr);

}  // namespace detail
}  // namespace compqsim
