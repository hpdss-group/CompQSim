#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

#include "backend/executor.hpp"

namespace compqsim::backend::hip {

// Bounded by-value kernel argument. Longer runs can split at any closed prefix.
struct PhaseProgram {
  struct Term {
    std::uint64_t mask;
    float2 lo, hi;
  };
  static constexpr unsigned capacity = 32;
  static constexpr std::size_t lookahead = 4 * capacity;
  static_assert(capacity <= 32, "one skip bit per term");
  Term terms[capacity];
  // A sparse gate leaves its inactive half untouched, including signed zero.
  std::uint32_t skip_lo, skip_hi;
  unsigned size;
};

inline bool phase_rotation(GateType type) {
  switch (type) {
    case GateType::I:  // Only validated workspace scales survive as I.
    case GateType::Z:
    case GateType::S:
    case GateType::SDG:
    case GateType::T:
    case GateType::TDG:
    case GateType::P:
    case GateType::RZ:
      return true;
    default:
      return false;
  }
}

// Inputs have passed check_apply_args. For wire q, its current value equals
// x[q] XOR parity(delta[q] & x) XOR flip[q]. Only closed prefixes are diagonal.
inline std::size_t prepare_phase_prefix(const PreparedGate* gates, std::size_t count,
                                        PhaseProgram& program) {
  std::uint64_t delta[64]{};
  std::uint64_t changed = 0, flip = 0;
  unsigned used = 0;
  std::size_t end = 0;
  program.size = 0;
  program.skip_lo = program.skip_hi = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& g = gates[i];
    if (g.type == GateType::CX) {
      delta[g.q1] ^= delta[g.q0] ^ g.mask0;
      if (delta[g.q1]) changed |= g.mask1;
      else changed &= ~g.mask1;
      if (flip & g.mask0) flip ^= g.mask1;
    } else if (g.type == GateType::X) {
      flip ^= g.mask0;
    } else if (used < PhaseProgram::capacity && g.workspace_scale) {
      // Parity of the empty set is zero. Other masks are nonzero rows
      // of an invertible X/CX map. The high branch is never taken.
      program.skip_hi |= std::uint32_t{1} << used;
      program.terms[used++] = {0, make_float2(coeff_phase_re(g), coeff_phase_im(g)), {}};
    } else if (used < PhaseProgram::capacity && phase_rotation(g.type)) {
      const bool rz = g.type == GateType::RZ;
      const float2 lo = rz ? make_float2(coeff_phase_lo_re(g), coeff_phase_lo_im(g))
                            : make_float2(1.0f, 0.0f);
      const float2 hi = rz ? make_float2(coeff_phase_hi_re(g), coeff_phase_hi_im(g))
                            : make_float2(coeff_phase_re(g), coeff_phase_im(g));
      const bool inverted = (flip & g.mask0) != 0;
      if (!rz && g.q0 != 0)
        (inverted ? program.skip_hi : program.skip_lo) |= std::uint32_t{1} << used;
      program.terms[used++] = {delta[g.q0] ^ g.mask0, inverted ? hi : lo, inverted ? lo : hi};
    } else {
      break;
    }
    // A scale touches every value, so even a pair with one scale saves a pass.
    // Require a strict reduction in nominal traffic before replacing the run.
    if (!(changed | flip) && used &&
        (i >= 2 || (i == 1 && (g.workspace_scale || gates[0].workspace_scale)))) {
      end = i + 1;
      program.size = used;
    }
  }
  return end;
}

}  // namespace compqsim::backend::hip
