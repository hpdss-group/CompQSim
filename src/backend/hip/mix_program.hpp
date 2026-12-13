#pragma once

#include "backend/hip/phase_program.hpp"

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
    float2 a, b, c, d, lo, hi;
  };
  Axis axis[max_width];
  std::uint64_t targets;
  unsigned width;
};

// Keep the simple tile free of device-side flip and repeat checks.
struct ExtendedMix : MixProgram {
  std::uint64_t pre_control;
};

inline bool mix_rotation(GateType type) {
  return type == GateType::H || type == GateType::RX ||
         type == GateType::RY || type == GateType::U3;
}

inline void set_rotation(MixProgram::Axis& axis, const PreparedGate& g) {
  axis.mask = g.mask0;
  axis.type = g.type;
  axis.phase = MixProgram::Phase::None;
  // H/RX/RY use the first coefficient pair. U3 uses all four in row-major order.
  axis.a = make_float2(g.coeff[0], g.coeff[1]);
  if (g.type == GateType::U3) {
    axis.b = make_float2(g.coeff[2], g.coeff[3]);
    axis.c = make_float2(g.coeff[4], g.coeff[5]);
    axis.d = make_float2(g.coeff[6], g.coeff[7]);
  }
}

// A phase on the last written axis is free of extra loads. Only take it
// if there is no closed phase program to lose at the boundary.
inline bool isolated_phase(const PreparedGate* gates, std::size_t n) {
  if (n == 1 || mix_rotation(gates[1].type)) return true;
  if (gates[1].type != GateType::CX && gates[1].type != GateType::X) return false;
  PhaseProgram suffix{};
  return prepare_phase_prefix(gates, n < PhaseProgram::lookahead ? n : PhaseProgram::lookahead, suffix) == 0;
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
      axis.b = make_float2(coeff_half_c(next), coeff_half_s(next));
    }
    // Preserve the entire suffix if it might start a diagonal program.
    if (i < count && gates[i].mask0 == g.mask0 && phase_rotation(gates[i].type) &&
        isolated_phase(gates + i, count - i)) {
      const auto& p = gates[i++];
      const bool rz = p.type == GateType::RZ;
      // Bit-zero phase gates also multiply the low branch by one (signed zeros).
      axis.phase = (rz || p.q0 == 0) ? MixProgram::Phase::Both : MixProgram::Phase::High;
      axis.lo = rz ? make_float2(coeff_phase_lo_re(p), coeff_phase_lo_im(p))
                   : make_float2(1.0f, 0.0f);
      axis.hi = rz ? make_float2(coeff_phase_hi_re(p), coeff_phase_hi_im(p))
                   : make_float2(coeff_phase_re(p), coeff_phase_im(p));
    }
  }
  // An isolated rotation still populates axis[0] for adjacent programs.
  return i >= 2 ? i : 0;
}

}  // namespace compqsim::backend::hip
