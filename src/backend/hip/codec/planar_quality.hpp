// Quality-moment and residual kernels for the planar codec. Included by the
// codec translation unit so kernel launches stay in one device image.
#pragma once

#include <cstddef>

#include <hip/hip_runtime.h>

#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/planar_reduction.hpp"

namespace compqsim::backend::hip {

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && (__AMDGCN_WAVEFRONT_SIZE == 64)
inline constexpr unsigned kQualityWidth = 64;
#else
inline constexpr unsigned kQualityWidth = 32;
#endif

// Preserve the FP64 order of finish_partial. Each field is reduced
// independently. Counts fit in 32 bits even at the maximum planar extent.
template<unsigned Fields, bool CountInvalid>
__device__ inline void finish_quality_partial(Reduction local, Reduction* out) {
  static_assert(kThreads == 256 && (Fields == 5 || Fields == 3));
  __shared__ double sums[Fields][kThreads];
  __shared__ unsigned counts[CountInvalid ? kThreads : 1];
  const unsigned tid = threadIdx.x;
  unsigned bad = unsigned(local.flags[0]);
  #pragma unroll
  for (unsigned d = kThreads / 2; d >= kQualityWidth; d >>= 1) {
    if (tid >= d && tid < 2 * d) {
      for (unsigned j = 0; j < Fields; ++j) sums[j][tid] = local.value[j];
      if constexpr (CountInvalid) counts[tid] = bad;
    }
    __syncthreads();
    if (tid < d) {
      for (unsigned j = 0; j < Fields; ++j) local.value[j] += sums[j][tid + d];
      if constexpr (CountInvalid) bad += counts[tid + d];
    }
  }
  if (tid >= kQualityWidth) return;
  for (int d = kQualityWidth / 2; d; d >>= 1) {
    for (unsigned j = 0; j < Fields; ++j) local.value[j] += __shfl_xor(local.value[j], d, kQualityWidth);
    if constexpr (CountInvalid) bad += __shfl_xor(bad, d, kQualityWidth);
  }
  if (!tid) {
    if constexpr (CountInvalid) local.flags[0] = bad;
    out[blockIdx.x] = local;
  }
}

// Prefetch four pairs for the native 64K block. Visit them in the same
// order as the scalar path, including when measuring an exact input.
template<WorkspaceLayout Layout, bool Exact, class Visit>
__device__ inline void visit_quality_pairs(ConstComplexView input, const float2* reconstructed,
                                           std::size_t n, Visit visit) {
  const unsigned first = blockIdx.x * kThreads + threadIdx.x;
  const unsigned step = gridDim.x * kThreads;
  if (n == 8u * step) {
    for (unsigned t = 0; t < 8; t += 4) {
      float2 u[4], v[4];
      #pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const auto i = first + (t + j) * step;
        u[j] = load<Layout>(input, i);
        v[j] = Exact ? u[j] : reconstructed[i];
      }
      #pragma unroll
      for (unsigned j = 0; j < 4; ++j) visit(u[j], v[j]);
    }
  } else {
    for (std::size_t i = first; i < n; i += step) {
      const float2 u = load<Layout>(input, i);
      visit(u, Exact ? u : reconstructed[i]);
    }
  }
}

template <WorkspaceLayout InputLayout, bool Exact>
__device__ void moments_partial(ConstComplexView input, const float2* reconstructed, std::size_t n,
                                Reduction* partial) {
  Reduction local{};
  visit_quality_pairs<InputLayout, Exact>(input, reconstructed, n, [&](float2 u, float2 v) {
    if (!isfinite(u.x) || !isfinite(u.y) || !isfinite(v.x) || !isfinite(v.y)) {
      ++local.flags[0];
      return;
    }
    const double ar = double(u.x), ai = double(u.y), br = double(v.x), bi = double(v.y);
    const double nn = ar * ar + ai * ai;
    local.value[0] += nn;
    // Explicit exact expressions avoid contraction residue in a*b-b*a.
    local.value[1] += Exact ? nn : br * br + bi * bi;
    local.value[2] += Exact ? nn : ar * br + ai * bi;
    local.value[3] += Exact ? 0.0 : ar * bi - ai * br;
    const double re = br - ar, im = bi - ai;
    local.value[4] += re * re + im * im;
  });
  finish_quality_partial<5, true>(local, partial);
  return;
}

template <WorkspaceLayout InputLayout>
__global__ void exact_moments(ConstComplexView input, std::size_t n, Reduction* partial) {
  moments_partial<InputLayout, true>(input, nullptr, n, partial);
}

template<WorkspaceLayout InputLayout>
__device__ void residuals_partial_value(ConstComplexView input, const float2* reconstructed,
                                        std::size_t n, const QualityReduction& quality,
                                        Reduction* partial) {
  Reduction local{};
  if (quality.sums.flags[0]) {
    if (threadIdx.x == 0) partial[blockIdx.x] = local;
    return;
  }
  const double cr = quality.projection[0];
  const double ci = quality.projection[1];
  // The moments pass already checked both immutable inputs for nonfinite pairs.
  visit_quality_pairs<InputLayout, false>(input, reconstructed, n, [&](float2 u, float2 v) {
    const double ar = double(u.x), ai = double(u.y);
    const double rr = double(v.x) - (cr * ar - ci * ai);
    const double ri = double(v.y) - (cr * ai + ci * ar);
    local.value[0] += rr * rr + ri * ri;
    local.value[1] += ar * rr + ai * ri;
    local.value[2] += ar * ri - ai * rr;
  });
  finish_quality_partial<3, false>(local, partial);
  return;
}

template<WorkspaceLayout InputLayout>
__device__ void residuals_partial(ConstComplexView input, const float2* reconstructed, std::size_t n,
                                  Reduction* partial, const QualityReduction* quality) {
  residuals_partial_value<InputLayout>(input, reconstructed, n, *quality, partial);
  return;
}

}  // namespace compqsim::backend::hip
