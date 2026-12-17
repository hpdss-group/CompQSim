#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/executor.hpp"

namespace compqsim::backend::hip {

// Disjoint pairs whose endpoints have a common sum can share one
// bit reversal. Over GF(2) each output is a*x[i] ^ b*x[sum-i] ^ c.
struct ReflectedPass {
  std::uint32_t self, other, flip;
  int shift;
};

inline unsigned prepare_reflected(const PreparedGate* gates, std::size_t n,
                                  ReflectedPass (&passes)[2]) {
  if (n < 6) return 0;
  int sum = -1;
  std::uint32_t self = ~0u, other = 0, flip = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& g = gates[i];
    if (g.q0 >= 32) return 0;
    if (g.type == GateType::X) {
      flip ^= g.mask0;
      continue;
    }
    if (g.type != GateType::CX || g.q1 >= 32 || g.q0 == g.q1) return 0;
    const int s = int(g.q0 + g.q1);
    if (sum >= 0 && s != sum) return 0;
    sum = s;
    // The control's own and reflected indices swap roles at the target.
    if (other & g.mask0) self ^= g.mask1;
    if (self & g.mask0) other ^= g.mask1;
    if (flip & g.mask0) flip ^= g.mask1;
  }
  if (__builtin_popcount(other) < 3) return 0;

  // An invertible binary 2x2 map is either an involution or the
  // product of two opposite shears. Peel off the latter's second
  // shear on exactly the rows with a missing diagonal coefficient.
  std::uint32_t second = 0, bias = 0;
  for (auto bits = other; bits; bits &= bits - 1) {
    const auto row = bits & -bits;
    const auto partner = 1u << (sum - __builtin_ctz(row));
    const auto src = (flip & partner) != 0;
    if (!(self & row) && (self & partner)) {
      second |= row;
      if (src) bias |= row;
    } else if (src != (!(self & row) && (flip & row))) {
      return 0;  // The translation must also be fixed by the first linear map.
    }
  }
  passes[0] = {self | second, other ^ second, flip, 31 - sum};
  if (!second) return 1;
  passes[1] = {~0u, second, bias, 31 - sum};
  return 2;
}

// The mirror pairs of one involution are disjoint. Keep both endpoints
// and their translations in the same pass, leaving other rows unchanged.
// Use the number of 2 MiB regions reachable from low bits as a locality
// proxy. At >= 1024 regions (BW150 crossover), peel four outer pairs.
inline unsigned schedule_reflected(ReflectedPass p, ReflectedPass (&parts)[3]) {
  unsigned n = 0;
  constexpr unsigned region_bit = 18;  // 2 MiB of FP32 complex amplitudes
  // Only 14 high bits exist. After two strips at most six remain.
  const int sum = 31 - p.shift;
  for (int lo = 0; p.shift >= 0 && sum - lo >= 3 && lo < 8; lo += 4) {
    if (__builtin_popcount(p.other >> region_bit) < 10) break;
    const auto mask = (15u << lo) | (15u << (sum - lo - 3));
    if (!(p.other & mask)) continue;
    parts[n++] = {p.self | ~mask, p.other & mask, p.flip & mask, p.shift};
    p.self |= mask;
    p.other &= ~mask;
    p.flip &= ~mask;
  }
  parts[n++] = p;
  return n;
}

}  // namespace compqsim::backend::hip
