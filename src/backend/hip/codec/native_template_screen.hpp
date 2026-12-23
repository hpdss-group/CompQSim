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

__device__ inline Accumulator warp_reduce(Accumulator local, unsigned width) {
  for (unsigned step = width / 2; step; step >>= 1) {
    local.energy += __shfl_down(local.energy, step, width);
    local.active += __shfl_down(local.active, step, width);
    local.nonzero += __shfl_down(local.nonzero, step, width);
    local.all_equal &= __shfl_down(local.all_equal, step, width);
    local.all_real &= __shfl_down(local.all_real, step, width);
    local.finite &= __shfl_down(local.finite, step, width);
    local.support_flags |= __shfl_down(local.support_flags, step, width);
  }
  return local;
}

__device__ inline Accumulator scan_and_reduce_block(const float2* source, unsigned start,
                                                    unsigned stride, unsigned amplitudes,
                                                    float2 first) {
  const unsigned thread = threadIdx.x;
  Accumulator local{};
  local.all_equal = 1;
  local.all_real = 1;
  local.finite = 1;
  for (unsigned i = start; i < amplitudes; i += stride) {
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
  local = warp_reduce(local, warpSize);
  __shared__ Accumulator waves[kThreads / 32];
  if (thread % warpSize == 0) waves[thread / warpSize] = local;
  __syncthreads();
  Accumulator total{};
  if (!thread) {
    total = waves[0];
    for (unsigned wave = 1; wave < kThreads / warpSize; ++wave)
      total = add(total, waves[wave]);
  }
  return total;
}

// One shared scan per block: exact structural features (nonzero count,
// constant, pure-real, finite, first amplitude), the FP64 energy the
// quality ledger and the Real route pitch consume, and the 5-bit support
// flags reused by PlanarCodec to skip scan_encode_batch and scan_dither_tiles.
static __global__ void feature_scan(const float2* input, BlockFeatures* totals,
                                    unsigned amplitudes) {
  const auto* source = input + std::size_t(blockIdx.x) * amplitudes;
  const float2 first = source[0];
  const Accumulator total =
      scan_and_reduce_block(source, threadIdx.x, kThreads, amplitudes, first);
  if (!threadIdx.x) {
    totals[blockIdx.x] = {total.energy, total.active, total.nonzero,
                          first.x, first.y, total.all_equal, total.all_real,
                          total.finite, total.support_flags};
  }
}

static __global__ void feature_scan_tiles(const float2* input, Accumulator* partials,
                                          unsigned amplitudes, unsigned tiles) {
  const auto* source = input + std::size_t(blockIdx.x) * amplitudes;
  const float2 first = source[0];
  const Accumulator total = scan_and_reduce_block(
      source, blockIdx.y * kThreads + threadIdx.x, kThreads * tiles, amplitudes, first);
  if (!threadIdx.x) {
    partials[std::size_t(blockIdx.x) * tiles + blockIdx.y] = total;
  }
}

static __global__ void finish_feature_scan(const float2* input, const Accumulator* partials,
                                           BlockFeatures* totals, unsigned amplitudes,
                                           unsigned tiles) {
  const unsigned lane = threadIdx.x;
  const Accumulator m = warp_reduce(partials[std::size_t(blockIdx.x) * tiles + lane], tiles);
  if (!lane) {
    const float2 first = input[std::size_t(blockIdx.x) * amplitudes];
    totals[blockIdx.x] = {m.energy, m.active, m.nonzero, first.x, first.y,
                          m.all_equal, m.all_real, m.finite, m.support_flags};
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
