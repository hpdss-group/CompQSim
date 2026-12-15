// HIP 稠密门执行入口（HIP 类型只存在于 src/backend/hip/）。
//
// 执行语义（契约见 src/backend/executor.hpp）：
//   - 门按原序提交到调用方提供的同一 stream，无每门同步、无每门分配、
//     无状态搬运；同态前后依赖由 stream 顺序保证；
//   - amps 与 stream 由调用方持有，必须存活到执行完成且属同一设备；
//   - gates 为 Host 数组，系数按值传入 kernel，apply_gates 返回后即可释放；
//   - 启动错误在提交边界抛 std::runtime_error；异步执行错误由调用方同步时报告；
//   - 提交或运行失败后状态可能部分更新，不提供回滚。
#pragma once

#include <cstddef>
#include <complex>

#include <hip/hip_runtime.h>

#include "backend/executor.hpp"
#include "backend/hip/complex_view.hpp"
#include "compqsim/result.hpp"

namespace compqsim::backend::hip {

void apply_gates(float2* amps, std::size_t dim, const PreparedGate* gates,
                 std::size_t count, hipStream_t stream);

// Selected once on Host. Both instantiations share the same FP32 gate formulas;
// the SoA planes must cover dim elements and be disjoint.
void apply_gates(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                 std::size_t count, hipStream_t stream, WorkspaceLayout layout);

void scale_state(ComplexView amps, std::uint64_t dim, std::complex<double> factor,
                 hipStream_t stream, WorkspaceLayout layout);

// Drains the host-side fusion-plan launch counters accumulated since the
// previous call (process-wide; attribution during overlapping contexts is
// by drain time, which is sufficient for plan-usage telemetry).
GatePlanHits take_gate_plan_hits();

}  // namespace compqsim::backend::hip
