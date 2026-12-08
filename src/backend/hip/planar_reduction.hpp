// Fixed-shape reductions and quality projections shared by the planar codec
// kernels. Header-only because HIP kernels are launched from the including
// translation unit without relocatable device code.
#pragma once

#include <chrono>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaxPartials = 512;
using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}


// The first five values and value[7] are sums; values[5:7] are maxima.
// Flags are counts. Shared memory and host readback use this fixed POD only.
struct Reduction {
  double value[8];
  unsigned long long flags[4];
};
static_assert(sizeof(Reduction) == 96);

// Preserve moments while the second, numerically stable residual pass reuses
// partials. Both reductions and the exact projection used on device return in
// one readback. This adds only 112 bytes to the existing reduction workspace.
struct QualityReduction {
  Reduction sums;
  Reduction tail;
  double projection[2];
};
static_assert(sizeof(QualityReduction) == 208);
constexpr std::uint64_t reduction_bytes(unsigned blocks) {
  return std::uint64_t(blocks) * sizeof(Reduction) +
      sizeof(QualityReduction);
}

__device__ void combine(Reduction& a, const Reduction& b) {
  for (unsigned j = 0; j < 5; ++j) a.value[j] += b.value[j];
  a.value[5] = fmax(a.value[5], b.value[5]);
  a.value[6] = fmax(a.value[6], b.value[6]);
  a.value[7] += b.value[7];
  for (unsigned j = 0; j < 4; ++j) a.flags[j] += b.flags[j];
  return;
}


enum class QualityWave { kNone, kMoments, kResidual };

template <QualityWave Way>
__device__ void finish_quality_wave(Reduction local, Reduction* shared, Reduction* out) {
  static_assert(kThreads == 256);
  shared[threadIdx.x] = local;
  __syncthreads();
  if (threadIdx.x < 128) combine(shared[threadIdx.x], shared[threadIdx.x + 128]);
  __syncthreads();
  if (threadIdx.x >= 64) return;
  local = shared[threadIdx.x];
  combine(local, shared[threadIdx.x + 64]);

  // The old tree uses the same partners in the same order. After the two
  // cross-wave levels, exactly one AMD 64-lane wave participates in the tree.
  // Inactive record fields are zero for these two quality populations.
  constexpr unsigned sums = Way == QualityWave::kMoments ? 5 : 3;
  for (unsigned stride = 32; stride; stride >>= 1) {
    #pragma unroll
    for (unsigned component = 0; component < sums; ++component)
      local.value[component] += __shfl_down(local.value[component], stride, 64);
    if constexpr (Way == QualityWave::kMoments) {
      local.value[5] = fmax(local.value[5], __shfl_down(local.value[5], stride, 64));
      local.value[6] = fmax(local.value[6], __shfl_down(local.value[6], stride, 64));
      local.flags[0] += __shfl_down(local.flags[0], stride, 64);
    }
  }
  if (!threadIdx.x) {
    shared[0] = local;
    out[blockIdx.x] = local;
  }
}

template <QualityWave Way = QualityWave::kNone>
__device__ void finish_partial(Reduction local, Reduction* shared, Reduction* out) {
#if defined(__HIP_PLATFORM_AMD__)
  if constexpr (Way != QualityWave::kNone) {
    if (warpSize == 64) {
      finish_quality_wave<Way>(local, shared, out);
      return;
    }
  }
#endif
  shared[threadIdx.x] = local;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) combine(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = shared[0];
  return;
}

template <QualityWave Way = QualityWave::kNone>
__device__ void reduce_final_partials(const Reduction* partial, unsigned count,
                                      Reduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial<Way>(local, shared, out);
  return;
}

__global__ void reduce_final(const Reduction* partial, unsigned count, Reduction* out) {
  __shared__ Reduction shared[kThreads];
  reduce_final_partials(partial, count, out, shared);
}

template <QualityWave Way = QualityWave::kNone>
__device__ void project_partials(const Reduction* partial, unsigned count,
                                 QualityReduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial<Way>(local, shared, &out->sums);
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
