#pragma once

#include <algorithm>

#include "backend/hip/gate/mix_program.hpp"

namespace compqsim::backend::hip {

// Relative HIP times, calibrated on BW150. A target removed from the low
// lane bits splits loads. Many simultaneous far-apart streams also stall.
// Only compare equal-size workspaces, so the common time scale cancels.
inline unsigned tile_cost(unsigned width, unsigned low, unsigned high) {
  const auto splits = 1u << low;
  const auto streams = 1u << high;
  return 55 + 4 * (width - 1) + 3 * (width == 4) +
         16 * (std::max(2u, splits) - 2) + 4 * (std::max(4u, streams) - 4);
}

inline std::uint64_t far_stream_mask(std::size_t dim) {
  return (dim - 1) & ~(std::max<std::uint64_t>(1u << 16, dim >> 6) - 1);
}

// A cut is legal only between complete axes, including any repeated
// rotation and local phase. Compare total predicted time, even when a
// narrower first tile needs one more pass. Never reorder the operations.
inline std::size_t choose_tile(const PreparedGate* gates, std::size_t count, std::size_t used,
                               MixProgram& p, unsigned low_mask, std::size_t dim) {
  constexpr auto width = MixProgram::max_width;
  const auto far_mask = far_stream_mask(dim);
  if (p.width < 3 || (__builtin_popcountll(p.targets & low_mask) < 2 &&
                      __builtin_popcountll(p.targets & far_mask) < 3)) return used;

  std::uint64_t low = 0, high = 0, seen = p.targets;
  unsigned n = 0;
  const auto append = [&](std::uint64_t bit) {
    if (bit & low_mask) low |= std::uint64_t{1} << n;
    if (bit & far_mask) high |= std::uint64_t{1} << n;
    ++n;
  };
  for (unsigned i = 0; i < p.width; ++i) append(p.axis[i].mask);
  for (auto i = used; i < count && mix_rotation(gates[i].type);) {
    const auto bit = gates[i++].mask0;
    if (seen & bit) return used;
    append(bit);
    seen |= bit;
    if (i < count && gates[i].mask0 == bit && phase_rotation(gates[i].type) &&
        isolated_phase(gates + i, count - i)) ++i;
  }

  unsigned cost[65];
  cost[n] = 0;
  unsigned cut = p.width;
  for (int i = int(n) - 1; i >= 0; --i) {
    cost[i] = ~0u;
    for (auto take = std::min(width, n - i); take; --take) {
      const auto mask = (1u << take) - 1;
      const auto score = tile_cost(take, __builtin_popcount(unsigned(low >> i) & mask),
                                   __builtin_popcount(unsigned(high >> i) & mask)) + cost[i + take];
      if (score < cost[i]) {
        cost[i] = score;
        if (!i) cut = take;
      }
    }
  }
  if (cut == p.width) return used;
  p.width = cut;
  p.targets = 0;
  std::size_t result = cut;
  for (unsigned i = 0; i < cut; ++i) {
    p.targets |= p.axis[i].mask;
    result += p.axis[i].repeated + (p.axis[i].phase != MixProgram::Phase::None);
  }
  return result;
}

}  // namespace compqsim::backend::hip
