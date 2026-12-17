#pragma once

#include "backend/hip/codec/native_template_sparse.hpp"
#include "backend/hip/codec/engine/rate_probe.hpp"

namespace compq_template {
using ScreenEnergy = compqsim::backend::hip::native_codec::detail::RealRouteInput;

namespace screen_detail {

constexpr unsigned kThreads = 256;

struct Moments {
  double energy, real, imag, peak;
  unsigned nonzero_bits, live, imaginary_bits;
};

// Bound the estimates in both this screen and the existing proposal path.
// At most 512 serial additions and 8 tree levels feed each FP64 sum.
// The guard exceeds the corresponding gamma bound and leaves room for
// computing the projection, proposal moments, and offer comparisons.
constexpr double roundoff = 0x1p-35;

inline __device__ bool may_pass(Moments m, double direction, double norm_lo, double norm_hi,
                                unsigned amplitudes) {
  if (!m.nonzero_bits) return false;
  // Keep tiny nonzero blocks on the original path. At sqrt(N) >= 2^-64,
  // flushing every FP32 subnormal would perturb the block norm by less than
  // sqrt(2 * 65536) * 2^-126 / 2^-64, well within the guard below.
  if (!(m.energy >= 0x1p-128) || !isfinite(m.energy) || !isfinite(m.real) || !isfinite(m.imag) ||
      !(direction > 0. && direction <= 1. && norm_lo > 0. && norm_hi >= norm_lo) || !isfinite(norm_hi))
    return true;

  const double lower_n = m.energy * (1. - roundoff);
  const double upper_n = m.energy * (1. + roundoff);
  // A sparse proposal copies at most kMaxSparse values from the input.
  const double sparse_q_upper = kMaxSparse * m.peak * (1. + roundoff);
  const double allowed_q_lower = norm_lo * lower_n * (1. - roundoff);
  if (!(sparse_q_upper < allowed_q_lower)) return true;

  // Even the unrounded best constant leaves N - |sum(x)|^2 / n.
  // Bound the sum error by Cauchy-Schwarz using the upper input energy.
  const double upper_sum = sqrt(m.real * m.real + m.imag * m.imag) +
                           roundoff * sqrt(double(amplitudes) * upper_n);
  const double upper_projection = (upper_sum * upper_sum / double(amplitudes)) * (1. + roundoff);
  const double lower_residual = lower_n - upper_projection;
  const double allowed_residual = direction * norm_hi * upper_n * (1. + roundoff) + roundoff * upper_n;
  return !(lower_residual > allowed_residual);
}

template<bool ExportEnergy>
static __global__ void screen(const float2* input, double direction, double norm_lo,
                              double norm_hi, unsigned* maybe_viable, ScreenEnergy* totals,
                              unsigned amplitudes) {
  const unsigned thread = threadIdx.x;
  const auto* source = input + std::size_t(blockIdx.x) * amplitudes;
  Moments local{};
  for (unsigned i = thread; i < amplitudes; i += kThreads) {
    const auto value = source[i];
    const double re = value.x, im = value.y;
    const double energy = re * re + im * im;
    const auto imaginary_bits = __float_as_uint(value.y) & 0x7fffffffu;
    local.energy += energy;
    if constexpr (ExportEnergy) {
      local.imaginary_bits|=imaginary_bits;
      local.live+=unsigned(value.x!=0.f)+unsigned(value.y!=0.f);
    }
    local.real += re;
    local.imag += im;
    local.peak = fmax(local.peak, energy);
    local.nonzero_bits |= (__float_as_uint(value.x) & 0x7fffffffu) | imaginary_bits;
  }

  for (unsigned step = warpSize / 2; step; step /= 2) {
    local.energy += __shfl_down(local.energy, step, warpSize);
    if constexpr (ExportEnergy) {
      local.imaginary_bits|=__shfl_down(local.imaginary_bits,step,warpSize);
      local.live+=__shfl_down(local.live,step,warpSize);
    }
    local.real += __shfl_down(local.real, step, warpSize);
    local.imag += __shfl_down(local.imag, step, warpSize);
    local.peak = fmax(local.peak, __shfl_down(local.peak, step, warpSize));
    local.nonzero_bits |= __shfl_down(local.nonzero_bits, step, warpSize);
  }
  __shared__ Moments waves[kThreads / 32];
  if (thread % warpSize == 0) waves[thread / warpSize] = local;
  __syncthreads();
  if (!thread) {
    Moments total = waves[0];
    for (unsigned wave = 1; wave < kThreads / warpSize; ++wave) {
      const auto next = waves[wave];
      total.energy += next.energy;
      if constexpr (ExportEnergy) {
        total.imaginary_bits|=next.imaginary_bits;
        total.live+=next.live;
      }
      total.real += next.real;
      total.imag += next.imag;
      total.peak = fmax(total.peak, next.peak);
      total.nonzero_bits |= next.nonzero_bits;
    }
    const bool viable = may_pass(total, direction, norm_lo, norm_hi, amplitudes);
    // Route probes inspect the imaginary field only for zero/nonzero.
    if constexpr (ExportEnergy)
      totals[blockIdx.x] = {total.energy,double(total.imaginary_bits!=0u),total.live,unsigned(viable)};
    else if (viable) atomicOr(maybe_viable, 1u);
  }
}

}  // namespace screen_detail

// The caller clears the device flag on this stream. A zero flag after the
// launch means no block can pass a nonzero constant/sparse proposal. Use
// this to skip an unhinted window only, since phase proposals use other fits.
inline void launch_rejection_screen(const float2* input, unsigned blocks, double direction,
                                     double norm_lo, double norm_hi, unsigned* maybe_viable,
                                     hipStream_t stream, ScreenEnergy* totals, unsigned amplitudes) {
  if (!blocks) return;
  if (totals) {
    hipLaunchKernelGGL((screen_detail::screen<true>), dim3(blocks), dim3(screen_detail::kThreads), 0, stream,
                       input, direction, norm_lo, norm_hi, maybe_viable, totals, amplitudes);
  } else {
    hipLaunchKernelGGL((screen_detail::screen<false>), dim3(blocks), dim3(screen_detail::kThreads), 0, stream,
                       input, direction, norm_lo, norm_hi, maybe_viable, totals, amplitudes);
  }
}

}  // namespace compq_template
