#pragma once

#include "backend/hip/codec/native_template_sparse.hpp"
#include "backend/hip/codec/native_codec_types.hpp"

namespace compq_template {
using ScreenEnergy = compqsim::backend::hip::NativeInputStats;

namespace screen_detail {

constexpr unsigned kThreads = 256;

struct Moments {
  double energy, real, imag, peak;
  unsigned live, imaginary_bits, support_flags;
};

// Bound the estimates in both this screen and the existing proposal path.
// At most 512 serial additions and 8 tree levels feed each FP64 sum.
// The guard exceeds the corresponding gamma bound and leaves room for
// computing the projection, proposal moments, and offer comparisons.
constexpr double roundoff = 0x1p-35;

inline __device__ bool may_pass(Moments m, double direction, double norm_lo, double norm_hi) {
  if (!m.live) return false;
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
                           roundoff * sqrt(kBlockComplex * upper_n);
  const double upper_projection = (upper_sum * upper_sum / kBlockComplex) * (1. + roundoff);
  const double lower_residual = lower_n - upper_projection;
  const double allowed_residual = direction * norm_hi * upper_n * (1. + roundoff) + roundoff * upper_n;
  return !(lower_residual > allowed_residual);
}

constexpr unsigned kTiles = 32;
static __global__ void screen(const float2* input, Moments* partials) {
  const unsigned thread = threadIdx.x;
  const auto* source = input + std::size_t(blockIdx.x) * kBlockComplex;
  Moments local{};
  source += blockIdx.y * kThreads;
  for (unsigned i = thread; i < kBlockComplex; i += kThreads * kTiles) {
    const auto value = source[i];
    const double re = value.x, im = value.y;
    const double energy = re * re + im * im;
    const auto imaginary_bits = __float_as_uint(value.y) & 0x7fffffffu;
    local.energy += re * re;
    local.energy += im * im;
    local.imaginary_bits |= imaginary_bits;
    local.support_flags |= unsigned((__float_as_uint(value.x) | __float_as_uint(value.y)) != 0) |
                           (value.x == 0.f ? 2u : 8u) | (value.y == 0.f ? 4u : 16u);
    local.live +=
        unsigned((__float_as_uint(value.x) & 0x7fffffffu) != 0) + unsigned(imaginary_bits != 0);
    local.real += re;
    local.imag += im;
    local.peak = fmax(local.peak, energy);
  }

  // Match the generic density reduction exactly, including the lane order.
  __shared__ double sums[kThreads];
#pragma unroll
  for (unsigned d = kThreads / 2; d >= warpSize; d >>= 1) {
    if (thread >= d && thread < 2 * d) sums[thread] = local.energy;
    __syncthreads();
    if (thread < d) local.energy += sums[thread + d];
  }
  if (thread >= warpSize) local.energy = 0.;
  for (unsigned step = warpSize / 2; step; step /= 2) {
    local.energy += __shfl_down(local.energy, step, warpSize);
    local.imaginary_bits |= __shfl_down(local.imaginary_bits, step, warpSize);
    local.live += __shfl_down(local.live, step, warpSize);
    local.support_flags |= __shfl_down(local.support_flags, step, warpSize);
    local.real += __shfl_down(local.real, step, warpSize);
    local.imag += __shfl_down(local.imag, step, warpSize);
    local.peak = fmax(local.peak, __shfl_down(local.peak, step, warpSize));
  }
  __shared__ Moments waves[kThreads / 32];
  if (thread % warpSize == 0) waves[thread / warpSize] = local;
  __syncthreads();
  if (!thread) {
    Moments total = waves[0];
    for (unsigned wave = 1; wave < kThreads / warpSize; ++wave) {
      const auto next = waves[wave];
      total.energy += next.energy;
      total.imaginary_bits |= next.imaginary_bits;
      total.live += next.live;
      total.support_flags |= next.support_flags;
      total.real += next.real;
      total.imag += next.imag;
      total.peak = fmax(total.peak, next.peak);
    }
    partials[blockIdx.x * kTiles + blockIdx.y] = total;
  }
}

static __global__ void finish_screen(const Moments* partials, double direction, double norm_lo,
                                     double norm_hi, ScreenEnergy* totals) {
  const unsigned lane = threadIdx.x;
  Moments m = partials[blockIdx.x * kTiles + lane];
#pragma unroll
  for (int d = kTiles / 2; d; d >>= 1) {
    m.energy += __shfl_xor(m.energy, d, kTiles);
    m.support_flags |= __shfl_down(m.support_flags, d, kTiles);
    m.real += __shfl_down(m.real, d, kTiles);
    m.imag += __shfl_down(m.imag, d, kTiles);
    m.peak = fmax(m.peak, __shfl_down(m.peak, d, kTiles));
    m.imaginary_bits |= __shfl_down(m.imaginary_bits, d, kTiles);
    m.live += __shfl_down(m.live, d, kTiles);
  }
  if (!lane)
    totals[blockIdx.x] = {
        m.energy,
        m.imaginary_bits,
        m.live,
        unsigned(may_pass(m, direction, norm_lo, norm_hi)),
        m.support_flags,
        unsigned(!m.live || (isfinite(m.energy) && m.peak > 0.99 * m.energy))};
}

// Revisit just the peak tile. Accumulate the rest directly instead of
// subtracting near-equal energies, even when the tail is many orders smaller.
static __global__ void single_anchor(const float2* input, const Moments* partials,
                                     BlockProposals* proposals) {
  const unsigned block = blockIdx.x, lane = threadIdx.x;
  const auto* tiles = partials + block * kTiles;
  __shared__ unsigned which;
  __shared__ double peak;
  __shared__ double tail[kThreads];
  __shared__ unsigned index[kThreads];
  if (!lane) {
    unsigned best = 0;
    for (unsigned t = 1; t < kTiles; ++t)
      if (tiles[t].peak > tiles[best].peak) best = t;
    which = best;
    peak = tiles[best].peak;
    proposals[block] = {};
  }
  __syncthreads();
  if (peak == 0.) {
    if (!lane) proposals[block].valid = 1;
    return;
  }
  const auto* data = input + std::size_t(block) * kBlockComplex;
  constexpr unsigned span = kBlockComplex / kTiles;
  double rest = lane < kTiles && lane != which ? tiles[lane].energy : 0.;
  unsigned anchor = 0;
  for (unsigned i = lane; i < span; i += kThreads) {
    const auto at = which * kThreads + lane + (i / kThreads) * kThreads * kTiles;
    const auto v = data[at];
    const double x = v.x, y = v.y;
    const double e = x * x + y * y;
    if (e == peak)
      anchor = at + 1;
    else
      rest += e;
  }
  tail[lane] = rest;
  index[lane] = anchor;
  __syncthreads();
  for (unsigned d = kThreads / 2; d; d /= 2) {
    if (lane < d) {
      tail[lane] += tail[lane + d];
      index[lane] |= index[lane + d];
    }
    __syncthreads();
  }
  if (!lane && index[0]) {
    auto& result = proposals[block];
    result.valid = result.nonzero = 1;
    result.sparse.input_energy = peak + tail[0];
    result.sparse.count = 1;
    result.sparse.anchors[0] = {index[0] - 1, data[index[0] - 1]};
    result.sparse.prefix_energy[0] = peak;
    result.sparse.prefix_residual[0] = tail[0];
  }
}

}  // namespace screen_detail

}  // namespace compq_template
