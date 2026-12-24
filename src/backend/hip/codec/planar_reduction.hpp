// Fixed-shape reduction kernels for the planar codec. The shared PODs and
// device math live in quality_reduction.hpp (also used by the orbit alias
// trial); this header only adds the planar codec's __global__ launches.
#pragma once

#include <chrono>
#include <cstddef>

#include <hip/hip_runtime.h>

#include "backend/hip/codec/quality_reduction.hpp"

namespace compqsim::backend::hip {

constexpr unsigned kMaxPartials = 512;
using Clock = std::chrono::steady_clock;
// 常驻统计时钟(恒调,不受 profiling 开关):budget counters 的 ms 字段
// 在正式构建同样记录。诊断计时走 profile_clock.hpp,不得混用。
inline double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static __global__ void reduce_final(const Reduction* partial, unsigned count, Reduction* out) {
  __shared__ Reduction shared[kThreads];
  reduce_final_partials(partial, count, out, shared);
}

static __global__ void reduce_quality_moments(const Reduction* partial, unsigned count,
                                       QualityReduction* out) {
  __shared__ Reduction shared[kThreads];
  project_partials(partial, count, out, shared);
}

}  // namespace compqsim::backend::hip
