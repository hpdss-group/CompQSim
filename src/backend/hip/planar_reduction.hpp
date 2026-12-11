// Fixed-shape reductions and quality projections shared by the planar codec
// kernels. Header-only because HIP kernels are launched from the including
// translation unit without relocatable device code.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaxPartials = 512;
using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}


// The first five values and value[7] can carry sums. Packet checks use
// value[6] for the observed grid half-step and read it back without combining it.
// Shared memory and host readback use this fixed POD.
struct Reduction {
  double value[8];
  unsigned long long flags[4];
};
static_assert(sizeof(Reduction) == 96);

// Preserve moments and the projection while the lossy residual pass reuses
// partials. Exact blocks only need the initialized prefix.
struct QualityReduction {
  Reduction sums;
  double projection[2];
  Reduction tail;
};
static_assert(sizeof(QualityReduction) == 208);
constexpr std::size_t kExactQualityBytes = offsetof(QualityReduction, tail);
static_assert(kExactQualityBytes == sizeof(Reduction) + 2 * sizeof(double));
constexpr std::uint64_t reduction_bytes(unsigned blocks) {
  return std::uint64_t(blocks) * sizeof(Reduction) +
      sizeof(QualityReduction);
}

__device__ void combine(Reduction& a, const Reduction& b) {
  for (unsigned j = 0; j < 5; ++j) a.value[j] += b.value[j];
  a.value[7] += b.value[7];
  for (unsigned j = 0; j < 4; ++j) a.flags[j] += b.flags[j];
  return;
}


__device__ void finish_partial(Reduction local, Reduction* shared, Reduction* out) {
  shared[threadIdx.x] = local;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) combine(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = shared[0];
  return;
}

__device__ void reduce_final_partials(const Reduction* partial, unsigned count,
                                      Reduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial(local, shared, out);
  return;
}

__global__ void reduce_final(const Reduction* partial, unsigned count, Reduction* out) {
  __shared__ Reduction shared[kThreads];
  reduce_final_partials(partial, count, out, shared);
}

__device__ void project_partials(const Reduction* partial, unsigned count,
                                 QualityReduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial(local, shared, &out->sums);
  if (threadIdx.x == 0) {
    out->projection[0] = 0.0;
    out->projection[1] = 0.0;
    if (!shared[0].flags[0] && shared[0].value[0] > 0.0) {
      // Match std::complex<double> / double: separate rounded component
      // divisions, not multiplication by an approximate reciprocal.
      out->projection[0] = __ddiv_rn(shared[0].value[2], shared[0].value[0]);
      out->projection[1] = __ddiv_rn(shared[0].value[3], shared[0].value[0]);
    }
  }
}

__global__ void reduce_quality_moments(const Reduction* partial, unsigned count,
                                      QualityReduction* out) {
  __shared__ Reduction shared[kThreads];
  project_partials(partial, count, out, shared);
}

}  // namespace compqsim::backend::hip
