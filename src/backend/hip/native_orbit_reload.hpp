#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/hip/complex_view.hpp"

namespace compqsim::backend::hip::orbit_reload {

struct BatchItem {
  ComplexView destination;
  std::uint64_t owner_base = 0;
  std::uint64_t flip_low = 0;
  std::uint64_t parity = 0;
  std::uint32_t phase = 0;
};

inline bool valid_batch_item(const BatchItem& item, std::size_t amplitudes) noexcept {
  const auto& view = item.destination;
  const bool aos = view.aos && !view.real && !view.imaginary;
  const bool soa = !view.aos && view.real && view.imaginary;
  return (aos || soa) && amplitudes && !(amplitudes & (amplitudes - 1)) &&
      !(item.owner_base & (amplitudes - 1)) && item.flip_low < amplitudes && item.phase <= 3;
}

namespace detail {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaxGrid = 4096;
constexpr unsigned kBatchTiles = 8;

__host__ __device__ inline std::size_t pivot_for(std::uint64_t flip) {
  return flip ? std::size_t{1} << (63 - __builtin_clzll(flip)) : 0;
}

__device__ inline float flip_sign(float value) {
  return __uint_as_float(__float_as_uint(value) ^ 0x80000000u);
}

__device__ inline float2 rotate(float2 value, std::uint64_t source,
                               std::uint64_t parity, unsigned phase) {
  const unsigned turn = (phase + 2u * __builtin_parityll(source & parity)) & 3u;
  switch (turn) {
    case 0: return value;
    case 1: return make_float2(flip_sign(value.y), value.x);
    case 2: return make_float2(flip_sign(value.x), flip_sign(value.y));
    default: return make_float2(value.y, flip_sign(value.x));
  }
}

template<WorkspaceLayout Layout>
__device__ inline void permute_tile(ComplexView destination, std::size_t pair_count,
                                   std::uint64_t owner_base, std::size_t flip,
                                   std::size_t pivot, std::uint64_t parity,
                                   unsigned phase) {
  const auto stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t k = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       k < pair_count; k += stride) {
    if (!pivot) {
      store<Layout>(destination, k, rotate(load<Layout>(destination, k), owner_base | k, parity, phase));
      continue;
    }
    const auto below = pivot - 1;
    const auto first = (k & below) | ((k & ~below) << 1);
    const auto second = first ^ flip;
    const auto a = load<Layout>(destination, first);
    const auto b = load<Layout>(destination, second);
    store<Layout>(destination, second, rotate(a, owner_base | first, parity, phase));
    store<Layout>(destination, first, rotate(b, owner_base | second, parity, phase));
  }
}

template<WorkspaceLayout Layout>
static __global__ void permute_in_place(ComplexView destination, std::size_t pair_count,
                                       std::uint64_t owner_base, std::size_t flip,
                                       std::size_t pivot, std::uint64_t parity,
                                       unsigned phase) {
  permute_tile<Layout>(destination, pair_count, owner_base, flip, pivot, parity, phase);
}

static __global__ void permute_batch(const BatchItem* items, std::size_t item_count,
                                     std::size_t amplitudes) {
  for (std::size_t index = blockIdx.y; index < item_count; index += gridDim.y) {
    const auto item = items[index];
    if (item.flip_low == 0 && item.parity == 0 && item.phase == 0) {
      continue;
    }
    const auto pivot = pivot_for(item.flip_low);
    const auto pairs = pivot ? amplitudes / 2 : amplitudes;
    if (item.destination.aos) {
      permute_tile<WorkspaceLayout::kAoS>(item.destination, pairs, item.owner_base,
          std::size_t(item.flip_low), pivot, item.parity, item.phase);
    } else {
      permute_tile<WorkspaceLayout::kSoA>(item.destination, pairs, item.owner_base,
          std::size_t(item.flip_low), pivot, item.parity, item.phase);
    }
  }
}

}  // namespace detail

// The caller queues the owner's ordinary decode directly into destination.
// Enqueue this transform on the same stream, or after its normal ready event.
// No amplitudes are kept beyond the destination slot. Each thread reads an
// entire XOR orbit before writing it, so disjoint threads cannot race.
inline hipError_t apply_in_place(ComplexView destination, std::size_t count,
                                 std::uint64_t owner_base, std::uint64_t flip_low,
                                 std::uint64_t parity, unsigned phase,
                                 hipStream_t stream) {
  if (!valid_batch_item({destination, owner_base, flip_low, parity, phase}, count)) {
    return hipErrorInvalidValue;
  }
  if (flip_low == 0 && parity == 0 && phase == 0) {
    return hipSuccess;
  }
  const auto pivot = detail::pivot_for(flip_low);
  const auto pairs = pivot ? count / 2 : count;
  const auto grids = (pairs - 1) / detail::kThreads + 1;
  const auto grid = dim3(unsigned(grids < detail::kMaxGrid ? grids : detail::kMaxGrid));
  const auto block = dim3(detail::kThreads);
  if (destination.aos) {
    hipLaunchKernelGGL((detail::permute_in_place<WorkspaceLayout::kAoS>), grid, block, 0,
                       stream, destination, pairs, owner_base, std::size_t(flip_low), pivot, parity, phase);
  } else {
    hipLaunchKernelGGL((detail::permute_in_place<WorkspaceLayout::kSoA>), grid, block, 0,
                       stream, destination, pairs, owner_base, std::size_t(flip_low), pivot, parity, phase);
  }
  return hipGetLastError();
}

// Upload checked descriptors after the ordinary batch decode on this stream,
// or order the stream after its ready event. Destination slots must be
// pairwise disjoint. Reuse the device descriptors and slots only after this
// kernel (subsequent work on this stream is already ordered).
inline hipError_t apply_batch_in_place(const BatchItem* device_items, std::size_t item_count,
                                       std::size_t amplitudes, hipStream_t stream) {
  if (!item_count) {
    return hipSuccess;
  }
  if (!device_items || !amplitudes || (amplitudes & (amplitudes - 1))) {
    return hipErrorInvalidValue;
  }
  const auto available_tiles = (amplitudes - 1) / detail::kThreads + 1;
  const auto tiles = available_tiles < detail::kBatchTiles ? available_tiles : detail::kBatchTiles;
  const auto rows = item_count < detail::kMaxGrid ? item_count : detail::kMaxGrid;
  hipLaunchKernelGGL(detail::permute_batch, dim3(unsigned(tiles), unsigned(rows)),
                     dim3(detail::kThreads), 0, stream, device_items, item_count, amplitudes);
  return hipGetLastError();
}

}  // namespace compqsim::backend::hip::orbit_reload
