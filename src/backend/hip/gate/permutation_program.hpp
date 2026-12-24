#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "backend/executor.hpp"

namespace compqsim::backend::hip {

// F(x) XOR x is a sum of at most two target masks selected by affine parities.
// check_apply_args bounds the amplitude buffer in bytes, leaving bit 63 free.
struct PermutationProgram {
  static constexpr std::uint64_t one = std::uint64_t{1} << 63;
  std::uint64_t control[2], target[2], pivot[2];

  bool identity() const { return !target[0]; }
};

inline bool xor_gate(GateType type) {
  return type == GateType::CX || type == GateType::X;
}

// CX/X 共用解码:CX 的 dst 为目标位、src 为控制位;X 的 src 为常数 1 位。
inline std::uint64_t xor_dst(const PreparedGate& g) {
  return g.type == GateType::CX ? g.mask1 : g.mask0;
}

inline std::uint64_t xor_src(const PreparedGate& g) {
  return g.type == GateType::CX ? g.mask0 : PermutationProgram::one;
}

// A wire contains its input XOR the parity of delta[q]. Bit 63 is the
// constant one. Both permutation and phase matching need the same affine map.
struct AffineMap {
  std::uint64_t delta[64];
  std::uint64_t changed = 0;

  std::uint64_t get(std::uint32_t q) const {
    return (changed & (std::uint64_t{1} << q)) ? delta[q] : 0;
  }

  void append(const PreparedGate& g) {
    const bool cx = g.type == GateType::CX;
    const auto dst_q = cx ? g.q1 : g.q0;
    const auto mask = xor_dst(g);
    const auto cur = (changed & mask) ? delta[dst_q] : 0;
    const auto next = cur ^ (cx ? (get(g.q0) ^ g.mask0) : PermutationProgram::one);
    delta[dst_q] = next;
    if (next) changed |= mask;
    else changed &= ~mask;
  }
};

// Factor a consecutive X/CX run over GF(2).
inline bool prepare_permutation(const PreparedGate* gates, std::size_t n,
                                PermutationProgram& program) {
  AffineMap map;
  for (std::size_t i = 0; i < n; ++i) map.append(gates[i]);

  // Eliminate rows over GF(2), keeping the output bits using each basis row.
  PermutationProgram p{};
  for (auto touched = map.changed; touched; touched &= touched - 1) {
    auto row = map.delta[__builtin_ctzll(touched)];
    for (unsigned k = 0; row && k < 2; ++k) {
      if (!p.control[k]) p.control[k] = row;
      if (row & (p.control[k] & -p.control[k])) {
        p.target[k] |= touched & -touched;
        row ^= p.control[k];
      }
    }
    if (row) return false;
  }

  // Every control must be invariant under either translation. Then F is an
  // involution acting by a constant XOR on each two- or four-element coset.
  for (const auto control : p.control)
    for (const auto target : p.target)
      if (__builtin_parityll(control & target)) return false;

  // Pick independent high bits so adjacent lanes keep contiguous low bits.
  if (!p.identity()) {
    p.pivot[0] = PermutationProgram::one >> __builtin_clzll(p.target[0]);
    if (p.target[1]) {
      const auto second = p.target[1] ^ ((p.target[1] & p.pivot[0]) ? p.target[0] : 0);
      p.pivot[1] = PermutationProgram::one >> __builtin_clzll(second);
      if (p.pivot[1] < p.pivot[0]) std::swap(p.pivot[0], p.pivot[1]);
    }
  }
  program = p;
  return true;
}

// An unrepresentable run can still begin with a short involution.
// Bound rescans independently of the number of gates.
constexpr std::size_t min_permutation = 2;
inline std::size_t permutation_prefix(const PreparedGate* gates, std::size_t count,
                                      PermutationProgram& program) {
  if (count < min_permutation) return 0;
  if (prepare_permutation(gates, count, program)) return count;
  for (auto k = std::min<std::size_t>(6, count - 1); k >= min_permutation; --k) {
    if (prepare_permutation(gates, k, program)) return k;
  }
  return 0;
}

struct LadderPass {
  std::uint32_t mask[5], flip;
};

// Write a bit string as f(z) over GF(2), modulo z^width, indexing bits
// along the control-to-target direction. A ladder in reverse edge order
// multiplies f by (1+z); forward order applies its inverse.
//
// B_s(f)=(1+z)^(s-1) f(z/(1+z)) is self-inverse. B_{s+1} B_s = (1+z).
// B_s splits at bit s: reverse-transposed Pascal below s, ordinary Pascal
// above. The mod-2 Pascal coefficients select subsets of the output bit
// number, so each transform needs just five masked shifts for <=32 bits.
inline LadderPass ladder_pass(int first, int step, int width, int split) {
  LadderPass pass{};
  for (int k = 0; k < width; ++k) {
    const bool upper = k >= split;
    const int distance = upper ? k - split : split - 1 - k;
    const auto bit = std::uint32_t{1} << (first + step * k);
    for (int level = 0; level < 5; ++level) {
      const int d = 1 << level;
      if (upper ? (distance & d) != 0 : k >= d && !(distance & d)) pass.mask[level] |= bit;
    }
  }
  return pass;
}

inline std::size_t prepare_cx_ladder(const PreparedGate* gates, std::size_t count,
                                     LadderPass (&passes)[2]) {
  if (count < 4 || gates[0].type != GateType::CX || gates[1].type != GateType::CX) return 0;
  const int step = int(gates[0].q1) - int(gates[0].q0);
  const int order = int(gates[1].q0) - int(gates[0].q0);
  if ((step != 1 && step != -1) || (order != 1 && order != -1)) return 0;
  std::size_t n = 1;
  while (n < count && gates[n].type == GateType::CX &&
         int(gates[n].q0) == int(gates[n - 1].q0) + order &&
         int(gates[n].q1) == int(gates[n].q0) + step) ++n;
  if (n < 4) return 0;
  const bool forward = order == step;
  const int first = int(gates[forward ? 0 : n - 1].q0);
  const int width = int(n) + 1;
  const int last = first + step * int(n);
  if (first >= 32 || last >= 32 || first < 0 || last < 0) return 0;
  // Outer controls can resolve the last CX into X on the ladder's input.
  // B_1 fixes the constant coefficient vector 1, so B_1(x) XOR 1
  // is also self-inverse. It implements that X in the second swap.
  if (!forward && n < count && gates[n].type == GateType::X && int(gates[n].q0) == first) {
    passes[0] = ladder_pass(first, step, width, 0);
    passes[1] = ladder_pass(first, step, width, 1);
    passes[1].flip = std::uint32_t{1} << first;
    return n + 1;
  }
  // Choose adjacent splits close to the wave64 boundary. The high-order
  // partner address then stays uniform across the lanes of a wave.
  const int center = step > 0 ? 6 - first : first - 6;
  const int split = std::max(0, std::min(center, width - 1));
  passes[forward ? 1 : 0] = ladder_pass(first, step, width, split);
  passes[forward ? 0 : 1] = ladder_pass(first, step, width, split + 1);
  return n;
}

}  // namespace compqsim::backend::hip
