// Quality-moment and residual kernels for the planar codec. Included by the
// codec translation unit so kernel launches stay in one device image.
#pragma once

#include <cstddef>

#include <hip/hip_runtime.h>

#include "backend/hip/planar_codec.hpp"
#include "backend/hip/planar_reduction.hpp"

namespace compqsim::backend::hip {

template <WorkspaceLayout InputLayout, QualityWave Way = QualityWave::kNone>
__device__ void moments_partial(ConstComplexView input, const float* real, const float* imaginary,
                                std::size_t n, bool exact, bool interleaved,
                                Reduction* partial, Reduction* shared) {
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 u = load<InputLayout>(input, i);
    const float2 v = exact ? u : interleaved ? reinterpret_cast<const float2*>(real)[i]
                                           : make_float2(real[i], imaginary[i]);
    if (!isfinite(u.x) || !isfinite(u.y) || !isfinite(v.x) || !isfinite(v.y)) {
      ++local.flags[0];
      continue;
    }
    const double ar = double(u.x), ai = double(u.y), br = double(v.x), bi = double(v.y);
    const double nn = ar * ar + ai * ai;
    local.value[0] += nn;
    // Explicit exact expressions avoid contraction residue in a*b-b*a.
    local.value[1] += exact ? nn : br * br + bi * bi;
    local.value[2] += exact ? nn : ar * br + ai * bi;
    local.value[3] += exact ? 0.0 : ar * bi - ai * br;
    const double re = br - ar, im = bi - ai;
    local.value[4] += re * re + im * im;
    local.value[5] = fmax(local.value[5], fabs(re));
    local.value[6] = fmax(local.value[6], fabs(im));
  }
  finish_partial<Way>(local, shared, partial);
  return;
}

template <WorkspaceLayout InputLayout>
__global__ void moments(ConstComplexView input, const float* real, const float* imaginary,
                        std::size_t n,
                        bool exact, bool interleaved, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  moments_partial<InputLayout>(input, real, imaginary, n, exact, interleaved, partial, shared);
}

__device__ Reduction plane_error_values(const float* input, const float* decoded, std::size_t n) {
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    if (!isfinite(input[i]) || !isfinite(decoded[i])) {
      ++local.flags[0];
    } else {
      local.value[5] = fmax(local.value[5], fabs(double(decoded[i]) - double(input[i])));
    }
  }
  return local;
}

__global__ void plane_error(const float* input, const float* decoded, std::size_t n,
                            Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  finish_partial(plane_error_values(input, decoded, n), shared, partial);
}

template <WorkspaceLayout InputLayout, QualityWave Way = QualityWave::kNone>
__device__ void residuals_partial(ConstComplexView input, const float* real, const float* imaginary,
                                  std::size_t n, bool exact, bool interleaved,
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
    const float2 v = exact ? u : interleaved ? reinterpret_cast<const float2*>(real)[i]
                                           : make_float2(real[i], imaginary[i]);
    if (!isfinite(u.x) || !isfinite(u.y) || !isfinite(v.x) || !isfinite(v.y)) continue;
    const double ar = double(u.x), ai = double(u.y);
    const double rr = exact ? 0.0 : double(v.x) - (cr * ar - ci * ai);
    const double ri = exact ? 0.0 : double(v.y) - (cr * ai + ci * ar);
    local.value[0] += rr * rr + ri * ri;
    local.value[1] += ar * rr + ai * ri;
    local.value[2] += ar * ri - ai * rr;
  }
  finish_partial<Way>(local, shared, partial);
  return;
}

template <WorkspaceLayout InputLayout>
__global__ void residuals(ConstComplexView input, const float* real, const float* imaginary,
                          std::size_t n,
                          bool exact, bool interleaved,
                          Reduction* partial, const QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  residuals_partial<InputLayout>(input, real, imaginary, n, exact, interleaved, partial, quality, shared);
}



}  // namespace compqsim::backend::hip
