// Quality reduction device math shared by the planar codec and the orbit
// alias trial: fixed-shape Reduction/QualityReduction PODs and the
// __device__ inline combine/finish/project helpers. No __global__ kernels
// live here, so multiple translation units may include this header without
// duplicate-definition errors; each TU keeps its own kernel launches.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "backend/hip/codec/engine/batch_codec.hpp"
#include "compression/error_control.hpp"

namespace compqsim::backend::hip {

inline constexpr unsigned kThreads = 256;

// Share the 88-byte Reduction POD with the fused native batch encoder:
// values[0..4] carry standard moments; values[5..6] carry centered <x, q-x>.
using native_codec::Reduction;
static_assert(sizeof(Reduction) == 88);

// Preserve moments and the projection while the lossy residual pass reuses
// partials. Exact blocks only need the initialized prefix.
struct QualityReduction {
  Reduction sums;
  double projection[2];
  Reduction tail;
};
static_assert(sizeof(QualityReduction) == 192);
constexpr std::size_t kExactQualityBytes = offsetof(QualityReduction, tail);
static_assert(kExactQualityBytes == sizeof(Reduction) + 2 * sizeof(double));
constexpr std::uint64_t reduction_bytes(unsigned blocks) {
  return std::uint64_t(blocks) * sizeof(Reduction) +
      sizeof(QualityReduction);
}

inline compression::BlockQuality unpack_quality(const QualityReduction& measured) {
  compression::BlockQuality q;
  const auto& sums = measured.sums;
  const auto& tail = measured.tail;
  q.projection = {measured.projection[0], measured.projection[1]};
  q.moments = {sums.value[0], sums.value[1], sums.value[2], sums.value[3],
               sums.value[4], sums.flags[0]};
  if (q.moments.nonfinite) return q;
  q.residual = tail.value[0];
  q.residual_overlap = {tail.value[1], tail.value[2]};
  if (!std::isfinite(q.moments.n) || !std::isfinite(q.moments.o) ||
      !std::isfinite(q.moments.d_re) || !std::isfinite(q.moments.d_im) ||
      !std::isfinite(q.moments.e) || !std::isfinite(q.residual) ||
      !std::isfinite(q.residual_overlap.real()) || !std::isfinite(q.residual_overlap.imag()))
    ++q.moments.nonfinite;
  return q;
}

__device__ inline void combine(Reduction& a, const Reduction& b) {
  for (unsigned j = 0; j < Reduction::kCenteredFields; ++j) a.value[j] += b.value[j];
  for (unsigned j = 0; j < 4; ++j) a.flags[j] += b.flags[j];
  return;
}

__device__ inline void finish_partial(Reduction local, Reduction* shared, Reduction* out) {
  shared[threadIdx.x] = local;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) combine(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = shared[0];
  return;
}

__device__ inline void reduce_final_partials(const Reduction* partial, unsigned count,
                                      Reduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial(local, shared, out);
  return;
}

// Match complex<double> / double with separately rounded divisions.
__device__ inline void set_projection(QualityReduction& result, const Reduction& sums) {
  const bool valid = !sums.flags[0] && sums.value[0] > 0.0;
  result.projection[0] = valid ? __ddiv_rn(sums.value[2], sums.value[0]) : 0.0;
  result.projection[1] = valid ? __ddiv_rn(sums.value[3], sums.value[0]) : 0.0;
}

__device__ inline void project_partials(const Reduction* partial, unsigned count,
                                 QualityReduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial(local, shared, &out->sums);
  if (threadIdx.x == 0) set_projection(*out, shared[0]);
}

}  // namespace compqsim::backend::hip
