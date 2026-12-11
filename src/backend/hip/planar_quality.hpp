// Quality-moment and residual kernels for the planar codec. Included by the
// codec translation unit so kernel launches stay in one device image.
#pragma once

#include <cstddef>

#include <hip/hip_runtime.h>

#include "backend/hip/planar_codec.hpp"
#include "backend/hip/planar_reduction.hpp"

namespace compqsim::backend::hip {

template <WorkspaceLayout InputLayout, bool Exact>
__device__ void moments_partial(ConstComplexView input, const float2* reconstructed, std::size_t n,
                                Reduction* partial, Reduction* shared) {
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 u = load<InputLayout>(input, i);
    const float2 v = Exact ? u : reconstructed[i];
    if (!isfinite(u.x) || !isfinite(u.y) || !isfinite(v.x) || !isfinite(v.y)) {
      ++local.flags[0];
      continue;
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
  }
  finish_partial(local, shared, partial);
  return;
}

template <WorkspaceLayout InputLayout>
__global__ void exact_moments(ConstComplexView input, std::size_t n, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  moments_partial<InputLayout, true>(input, nullptr, n, partial, shared);
}

template <WorkspaceLayout InputLayout>
__device__ void residuals_partial(ConstComplexView input, const float2* reconstructed, std::size_t n,
                                  Reduction* partial, const QualityReduction* quality,
                                  Reduction* shared) {
  Reduction local{};
  if (quality->sums.flags[0]) {
    if (threadIdx.x == 0) partial[blockIdx.x] = local;
    return;
  }
  const double cr = quality->projection[0];
  const double ci = quality->projection[1];
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 u = load<InputLayout>(input, i);
    const float2 v = reconstructed[i];
    if (!isfinite(u.x) || !isfinite(u.y) || !isfinite(v.x) || !isfinite(v.y)) continue;
    const double ar = double(u.x), ai = double(u.y);
    const double rr = double(v.x) - (cr * ar - ci * ai);
    const double ri = double(v.y) - (cr * ai + ci * ar);
    local.value[0] += rr * rr + ri * ri;
    local.value[1] += ar * rr + ai * ri;
    local.value[2] += ar * ri - ai * rr;
  }
  finish_partial(local, shared, partial);
  return;
}

}  // namespace compqsim::backend::hip
