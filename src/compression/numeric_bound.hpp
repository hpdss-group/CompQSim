// Per-stage summation and projection bounds used by the guarded certificate.
// One implementation replaces the former per-geometry constant table.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace compqsim::compression {

struct NumericBound {
  // Relative bound for nonnegative moment sums (n, o, e).
  long double energy_pad = 0x1p-35L;
  // Relative bound on a signed inner product against sqrt(n * o).
  long double signed_pad = 0x1p-44L;
  // Unified pad for projection/spread/cross residual arithmetic.
  long double residual_pad = 0x1p-44L;
};

inline NumericBound numeric_bound(std::uint32_t block_qubits,
                                  std::uint64_t stage_bmax,
                                  int ranks) {
  const long double unit_roundoff = 0x1p-53L;  // binary64 half-epsilon
  const long double block_terms = block_qubits < 62
      ? std::ldexp(1.0L, static_cast<int>(block_qubits) + 1) : 0x1p62L;
  const long double reduction_terms = static_cast<long double>(stage_bmax) +
      (ranks > 1 ? static_cast<long double>(ranks - 1) : 0.0L);
  const long double terms = block_terms + reduction_terms;
  const long double x = terms * unit_roundoff;
  const long double gamma = x < 0.25L ? x / (1.0L - x) : 0.25L;
  NumericBound out;
  // Keep the historically proven floors for small geometries while growing
  // with the actual term count and the unbalanced MPI reduction depth.
  out.energy_pad = std::max(2.0L * gamma, 0x1p-35L);
  out.signed_pad = std::max(4.0L * gamma, 0x1p-44L);
  out.residual_pad = std::max(16.0L * gamma, 0x1p-44L);
  return out;
}

}  // namespace compqsim::compression
