#pragma once

#include "backend/hip/codec/engine/rate_probe.hpp"

namespace compq_template {
using BlockFeatures = compqsim::backend::hip::native_codec::detail::BlockFeatures;

namespace screen_detail {

constexpr unsigned kThreads = 256;
constexpr unsigned kTiles = 32;

struct Accumulator {
  double energy;
  unsigned active;
  unsigned nonzero;
  unsigned all_equal;
  unsigned all_real;
  unsigned finite;
  unsigned support_flags;
};

__device__ inline Accumulator add(const Accumulator& a, const Accumulator& b) {
  return {a.energy + b.energy, a.active + b.active, a.nonzero + b.nonzero,
          a.all_equal & b.all_equal, a.all_real & b.all_real, a.finite & b.finite,
          a.support_flags | b.support_flags};
}

// One shared scan per block: exact structural features (nonzero count,
// constant, pure-real, finite, first amplitude), the FP64 energy the
// quality ledger and the Real route pitch consume, and the 5-bit support
// flags reused by PlanarCodec to skip scan_encode_batch and scan_dither_tiles.
static __global__ void feature_scan(const float2* input, BlockFeatures* totals,
                                    unsigned amplitudes) {
  const unsigned thread = threadIdx.x;
  const auto* source = input + std::size_t(blockIdx.x) * amplitudes;
  const float2 first = source[0];
  Accumulator local{};
  local.all_equal = 1;
  local.all_real = 1;
  local.finite = 1;
  for (unsigned i = thread; i < amplitudes; i += kThreads) {
    const auto value = source[i];
    if (!isfinite(value.x) || !isfinite(value.y)) {
      local.finite = 0;
      local.support_flags |= 1u;
      continue;
    }
    const double re = value.x, im = value.y;
    local.energy += re * re + im * im;
    local.active += unsigned(value.x != 0.f) + unsigned(value.y != 0.f);
    local.nonzero += unsigned(value.x != 0.f || value.y != 0.f);
    local.all_equal &= unsigned(value.x == first.x && value.y == first.y);
    local.all_real &= unsigned(value.y == 0.f);
    local.support_flags |=
        unsigned((__float_as_uint(value.x) | __float_as_uint(value.y)) != 0u) |
        (unsigned(value.x == 0.f) << 1) | (unsigned(value.y == 0.f) << 2) |
        (unsigned(value.x != 0.f) << 3) | (unsigned(value.y != 0.f) << 4);
  }

  for (unsigned step = warpSize / 2; step; step /= 2) {
    local.energy += __shfl_down(local.energy, step, warpSize);
    local.active += __shfl_down(local.active, step, warpSize);
    local.nonzero += __shfl_down(local.nonzero, step, warpSize);
    local.all_equal &= __shfl_down(local.all_equal, step, warpSize);
    local.all_real &= __shfl_down(local.all_real, step, warpSize);
    local.finite &= __shfl_down(local.finite, step, warpSize);
    local.support_flags |= __shfl_down(local.support_flags, step, warpSize);
  }
  __shared__ Accumulator waves[kThreads / 32];
  if (thread % warpSize == 0) waves[thread / warpSize] = local;
  __syncthreads();
  if (!thread) {
    Accumulator total = waves[0];
    for (unsigned wave = 1; wave < kThreads / warpSize; ++wave)
      total = add(total, waves[wave]);
    totals[blockIdx.x] = {total.energy, total.active, total.nonzero,
                          first.x, first.y, total.all_equal, total.all_real,
                          total.finite, total.support_flags};
  }
}

static __global__ void feature_scan_tiles(const float2* input, Accumulator* partials, unsigned amplitudes, unsigned tiles) {
  const unsigned thread = threadIdx.x;
  const auto* source = input + std::size_t(blockIdx.x) * amplitudes;
  const float2 first = source[0];
  Accumulator local{}; local.all_equal = 1; local.all_real = 1; local.finite = 1;
  for (unsigned i = blockIdx.y * kThreads + thread; i < amplitudes; i += kThreads * tiles) {
    const auto value = source[i];
    if (!isfinite(value.x) || !isfinite(value.y)) {
      local.finite = 0;
      local.support_flags |= 1u;
      continue;
    }
    const double re = value.x, im = value.y;
    local.energy += re * re + im * im;
    local.active += unsigned(value.x != 0.f) + unsigned(value.y != 0.f);
    local.nonzero += unsigned(value.x != 0.f || value.y != 0.f);
    local.all_equal &= unsigned(value.x == first.x && value.y == first.y);
    local.all_real &= unsigned(value.y == 0.f);
    local.support_flags |=
        unsigned((__float_as_uint(value.x) | __float_as_uint(value.y)) != 0u) |
        (unsigned(value.x == 0.f) << 1) | (unsigned(value.y == 0.f) << 2) |
        (unsigned(value.x != 0.f) << 3) | (unsigned(value.y != 0.f) << 4);
  }

  for (unsigned step = warpSize / 2; step; step /= 2) {
    local.energy += __shfl_down(local.energy, step, warpSize);
    local.active += __shfl_down(local.active, step, warpSize);
    local.nonzero += __shfl_down(local.nonzero, step, warpSize);
    local.all_equal &= __shfl_down(local.all_equal, step, warpSize);
    local.all_real &= __shfl_down(local.all_real, step, warpSize);
    local.finite &= __shfl_down(local.finite, step, warpSize);
    local.support_flags |= __shfl_down(local.support_flags, step, warpSize);
  }
  __shared__ Accumulator waves[kThreads / 32];
  if (thread % warpSize == 0) waves[thread / warpSize] = local;
  __syncthreads();
  if (!thread) {
    Accumulator total = waves[0];
    for (unsigned wave = 1; wave < kThreads / warpSize; ++wave)
      total = add(total, waves[wave]);
    partials[std::size_t(blockIdx.x) * tiles + blockIdx.y] = total;
  }
}

static __global__ void finish_feature_scan(const float2* input, const Accumulator* partials, BlockFeatures* totals, unsigned amplitudes, unsigned tiles) {
  const unsigned lane = threadIdx.x;
  Accumulator m = partials[std::size_t(blockIdx.x) * tiles + lane];
  for (unsigned step = tiles / 2; step; step >>= 1) {
    m.energy += __shfl_down(m.energy, step, tiles);
    m.active += __shfl_down(m.active, step, tiles);
    m.nonzero += __shfl_down(m.nonzero, step, tiles);
    m.all_equal &= __shfl_down(m.all_equal, step, tiles);
    m.all_real &= __shfl_down(m.all_real, step, tiles);
    m.finite &= __shfl_down(m.finite, step, tiles);
    m.support_flags |= __shfl_down(m.support_flags, step, tiles);
  }
  if (!lane) {
    const float2 first = input[std::size_t(blockIdx.x) * amplitudes];
    totals[blockIdx.x] = {m.energy, m.active, m.nonzero, first.x, first.y, m.all_equal, m.all_real, m.finite, m.support_flags};
  }
}

}  // namespace screen_detail

// The caller owns the totals buffer on this stream; one kernel launch
// covers the whole window. No quality-direction screening remains:
// exact structural candidates are identified from the features
// themselves, and Phase fits run on demand for the remaining blocks.
inline void launch_feature_scan(const float2* input, unsigned blocks,
                                BlockFeatures* totals, hipStream_t stream,
                                unsigned amplitudes,
                                screen_detail::Accumulator* partials = nullptr) {
  if (!blocks || !totals) return;
  const unsigned max_tiles = amplitudes / screen_detail::kThreads;
  unsigned tiles = 1;
  while (tiles * 2 <= screen_detail::kTiles && tiles * 2 <= max_tiles) tiles *= 2;
  if (partials && tiles >= 2) {
    hipLaunchKernelGGL((screen_detail::feature_scan_tiles), dim3(blocks, tiles),
                       dim3(screen_detail::kThreads), 0, stream, input, partials,
                       amplitudes, tiles);
    hipLaunchKernelGGL((screen_detail::finish_feature_scan), dim3(blocks),
                       dim3(tiles), 0, stream, input, partials, totals,
                       amplitudes, tiles);
    return;
  }
  hipLaunchKernelGGL((screen_detail::feature_scan), dim3(blocks),
                     dim3(screen_detail::kThreads), 0, stream, input, totals,
                     amplitudes);
}

}  // namespace compq_template
