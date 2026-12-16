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
  static_assert(kThreads == 256 && (Fields == Reduction::kCenteredFields || Fields == 5 || Fields == 3));
  // One publish barrier for all wave partials. Preserve the original
  // thread-pairing order (0+128)+(64+192) for each FP64 field.
  constexpr unsigned peers = kThreads - kQualityWidth;
  __shared__ double sums[Fields][peers];
  __shared__ unsigned counts[CountInvalid ? peers : 1];
  const unsigned tid = threadIdx.x;
  unsigned bad = unsigned(local.flags[0]);
  if (tid >= kQualityWidth) {
    for (unsigned j = 0; j < Fields; ++j)
      sums[j][tid - kQualityWidth] = local.value[j];
    if constexpr (CountInvalid) counts[tid - kQualityWidth] = bad;
  }
  __syncthreads();
  if (tid >= kQualityWidth) return;
  #pragma unroll
  for (unsigned j = 0; j < Fields; ++j) {
    auto* src = sums[j] + tid;
    if constexpr (kQualityWidth == 64) {
      local.value[j] = (local.value[j] + src[64]) + (src[0] + src[128]);
    } else {
      const auto a = (local.value[j] + src[96]) + (src[32] + src[160]);
      const auto b = (src[0] + src[128]) + (src[64] + src[192]);
      local.value[j] = a + b;
    }
  }
  if constexpr (CountInvalid) {
    for (unsigned j = 0; j < peers; j += kQualityWidth)
      bad += counts[tid + j];
  }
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

template <WorkspaceLayout InputLayout, bool Exact, bool Centered = false>
__device__ void moments_partial(ConstComplexView input, const float2* reconstructed, std::size_t n,
                                Reduction* partial) {
  Reduction local{};
  visit_quality_pairs<InputLayout, Exact>(input, reconstructed, n, [&](float2 u, float2 v) {
    const bool ok = isfinite(u.x) && isfinite(u.y) && isfinite(v.x) && isfinite(v.y);
    local.flags[0] += !ok;
    u.x = ok ? u.x : 0.f;
    u.y = ok ? u.y : 0.f;
    v.x = ok ? v.x : 0.f;
    v.y = ok ? v.y : 0.f;
    const double ar = double(u.x), ai = double(u.y), br = double(v.x), bi = double(v.y);
    const double nn = ar * ar + ai * ai;
    local.value[0] += nn;
    // Explicit exact expressions avoid contraction residue in a*b-b*a.
    local.value[1] += Exact ? nn : br * br + bi * bi;
    local.value[2] += Exact ? nn : ar * br + ai * bi;
    local.value[3] += Exact ? 0.0 : ar * bi - ai * br;
    const double re = br - ar, im = bi - ai;
    local.value[4] += re * re + im * im;
    // Accumulate <x, q-x> directly. Subtracting the two large moments
    // <x,q> and <x,x> loses the small component needed for recentering.
    if constexpr (Centered) {
      local.value[5] += ar * re + ai * im;
      local.value[6] += ar * im - ai * re;
    }
  });
  finish_quality_partial<Centered ? Reduction::kCenteredFields : 5, true>(local, partial);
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

}  // namespace compqsim::backend::hip
