#pragma once

#include "backend/hip/gate/phase_program.hpp"

namespace compqsim::backend::hip {

// One register tile contains every assignment of the selected wires.
// Each axis applies one rotation and optionally an isolated diagonal gate.
struct MixProgram {
  static constexpr unsigned max_width = 4;
  enum class Phase : std::uint8_t { None, High, Both };
  struct Axis {
    std::uint64_t mask;
    GateType type;
    Phase phase;
    bool repeated;
    ComplexF32 a, b, c, d, lo, hi;
  };
  Axis axis[max_width];
  std::uint64_t targets;
  unsigned width;

  bool has_repeat() const {
    for (unsigned i = 0; i < width; ++i)
      if (axis[i].repeated) return true;
    return false;
  }
};

// Keep the simple tile free of device-side flip and repeat checks.
struct ExtendedMix : MixProgram {
  std::uint64_t pre_control;
};

inline bool mix_rotation(GateType type) {
  return type == GateType::H || type == GateType::RX ||
         type == GateType::RY || type == GateType::U3;
}

inline ComplexF32 matrix_entry(const PreparedGate& g, unsigned r, unsigned c) {
  return ComplexF32{coeff_matrix_re(g, r, c), coeff_matrix_im(g, r, c)};
}

inline void set_rotation(MixProgram::Axis& axis, const PreparedGate& g) {
  axis.mask = g.mask0;
  axis.type = g.type;
  axis.phase = MixProgram::Phase::None;
  if (g.type == GateType::U3) {
    axis.a = matrix_entry(g, 0, 0);
    axis.b = matrix_entry(g, 0, 1);
    axis.c = matrix_entry(g, 1, 0);
    axis.d = matrix_entry(g, 1, 1);
  } else {
    axis.a = ComplexF32{coeff_half_c(g), coeff_half_s(g)};
  }
}

// A phase on the last written axis is free of extra loads. Only take it
// if there is no closed phase program to lose at the boundary.
inline bool isolated_phase(const PreparedGate* gates, std::size_t n) {
  if (n == 1 || mix_rotation(gates[1].type)) return true;
  if (!xor_gate(gates[1].type)) return false;
  PhaseProgram suffix{};
  return prepare_phase_prefix(gates, n, suffix) == 0;
}

inline std::size_t prepare_mix_prefix(const PreparedGate* gates, std::size_t count,
                                      MixProgram& program) {
  program.width = 0;
  program.targets = 0;
  std::size_t i = 0;
  while (i < count && program.width < MixProgram::max_width) {
    const auto& g = gates[i];
    if (!mix_rotation(g.type) || (program.targets & g.mask0)) break;
    auto& axis = program.axis[program.width++];
    program.targets |= g.mask0;
    set_rotation(axis, g);
    ++i;
    // H, RX and RY leave the second coefficient pair free. Reuse it
    // for another rotation of the same kind, retaining both roundings.
    axis.repeated = g.type != GateType::U3 && i < count &&
                    gates[i].type == g.type && gates[i].mask0 == g.mask0;
    if (axis.repeated) {
      const auto& next = gates[i++];
      axis.b = ComplexF32{coeff_half_c(next), coeff_half_s(next)};
    }
    // Preserve the entire suffix if it might start a diagonal program.
    if (i < count && gates[i].mask0 == g.mask0 && phase_rotation(gates[i].type) &&
        isolated_phase(gates + i, count - i)) {
      const auto& p = gates[i++];
      const bool rz = p.type == GateType::RZ;
      // Bit-zero phase gates also multiply the low branch by one (signed zeros).
      axis.phase = (rz || p.q0 == 0) ? MixProgram::Phase::Both : MixProgram::Phase::High;
      axis.lo = phase_low(p);
      axis.hi = phase_high(p);
    }
  }
  // An isolated rotation still populates axis[0] for adjacent programs.
  return i >= 2 ? i : 0;
}

}  // namespace compqsim::backend::hip
