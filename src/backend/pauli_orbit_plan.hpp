#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/layout.hpp"
#include "frontend/gate_catalog.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim::pauli_orbit {

// Operator convention: i^phase X^flip Z^parity, with the +1 sector selected.
struct Mask {
  std::uint64_t flip = 0;
  std::uint64_t parity = 0;
  unsigned phase = 0;
  bool known = false;
};

inline bool transport(Mask& mask, const GateOp& gate) {
  const auto bit = std::uint64_t{1} << gate.qubits[0];
  const bool x = (mask.flip & bit) != 0;
  const bool z = (mask.parity & bit) != 0;
  const auto hadamard = [&](std::uint64_t qbit) {
    const bool qx = (mask.flip & qbit) != 0;
    const bool qz = (mask.parity & qbit) != 0;
    if (qx && qz) mask.phase ^= 2;
    if (qx != qz) {
      mask.flip ^= qbit;
      mask.parity ^= qbit;
    }
  };
  switch (gate.type) {
    case GateType::H:
      hadamard(bit);
      return true;
    case GateType::CX: {
      const auto target = std::uint64_t{1} << gate.qubits[1];
      if (x) mask.flip ^= target;
      if (mask.parity & target) mask.parity ^= bit;
      return true;
    }
    case GateType::CZ: {
      // CZ == H(b) CX(a,b) H(b) by definition; composing the three
      // transports gives the closed form (flip unchanged, parity_a ^= x_b,
      // parity_b ^= x_a) plus the H-bracket phase terms, which a direct
      // generator rule would have to reproduce sector by sector.
      const auto target = std::uint64_t{1} << gate.qubits[1];
      hadamard(target);
      if (mask.flip & bit) mask.flip ^= target;
      if (mask.parity & target) mask.parity ^= bit;
      hadamard(target);
      return true;
    }
    case GateType::SWAP: {
      // A permutation: flip/parity bits simply exchange places.
      const auto target = std::uint64_t{1} << gate.qubits[1];
      if (x != ((mask.flip & target) != 0)) mask.flip ^= bit | target;
      if (z != ((mask.parity & target) != 0)) mask.parity ^= bit | target;
      return true;
    }
    case GateType::X:
      if (z) mask.phase ^= 2;
      return true;
    case GateType::Y:
      if (x != z) mask.phase ^= 2;
      return true;
    case GateType::Z:
      if (x) mask.phase ^= 2;
      return true;
    case GateType::I:
      return true;
    case GateType::RX:
      return !z || gate.params[0] == 0.;
    case GateType::RY:
      return x == z || gate.params[0] == 0.;
    case GateType::RZ:
    case GateType::P:
      return !x || gate.params[0] == 0.;
    case GateType::U3: {
      if (gate.params[0] == frontend::kPi / 2 && gate.params[1] == 0. &&
          gate.params[2] == frontend::kPi) {
        hadamard(bit);
        return true;
      }
      return false;
    }
    default:
      return false;
  }
}

inline std::vector<Mask> stage_masks(const Circuit& circuit, const ExecutionPlan& plan) {
  if (!circuit.num_qubits || circuit.num_qubits > 32 || circuit.num_qubits != plan.layout.num_qubits)
    throw std::invalid_argument("Pauli orbit probe requires 1–32 qubits and matching plan geometry");
  Mask mask{0, (std::uint64_t{1} << circuit.num_qubits) - 1, 0, true};
  std::vector<Mask> result;
  result.reserve(plan.stages.size());
  std::size_t gate = 0;
  for (const Stage& stage : plan.stages) {
    if (stage.last_op < gate || stage.last_op > circuit.ops.size())
      throw std::logic_error("Pauli orbit probe received invalid native gate cuts");
    for (; gate < stage.last_op && mask.known; ++gate) mask.known = transport(mask, circuit.ops[gate]);
    result.push_back(mask);
  }
  return result;
}

// Stage-local orbit decomposition (group/slot/in-block XOR plus the highest
// group XOR bit). Shared by execution scheduling and workspace estimation so
// both see exactly the same partner geometry.
struct OrbitXorLocation {
  std::uint64_t group_xor = 0;
  std::uint64_t slot_xor = 0;
  std::uint64_t local_xor = 0;
  std::uint64_t group_pivot = 0;
};

inline OrbitXorLocation locate_orbit_xor(const BlockGroupIterator& groups,
                                         std::uint64_t amplitude_flip) {
  const auto& layout = groups.layout();
  if (amplitude_flip >= (std::uint64_t{1} << layout.num_qubits))
    throw std::invalid_argument("compqsim: orbit flip is outside the stage layout");
  const auto location = groups.locate(amplitude_flip >> layout.block_qubits);
  OrbitXorLocation result;
  result.group_xor = location.group;
  result.slot_xor = location.slot;
  result.local_xor = amplitude_flip & (layout.block_amplitudes() - 1);
  for (auto bits = result.group_xor; bits; bits >>= 1)
    result.group_pivot = result.group_pivot ? result.group_pivot << 1 : 1;
  return result;
}

inline OrbitXorLocation locate_orbit_xor(const StateLayout& layout,
                                         const std::vector<std::uint32_t>& inner,
                                         std::uint64_t amplitude_flip) {
  const BlockGroupIterator groups(layout, inner);
  return locate_orbit_xor(groups, amplitude_flip);
}

struct StageAliasSchedule {
  bool group_order = false;
  bool cross_card = false;
  std::uint64_t group_xor = 0;
  std::uint64_t slot_xor = 0;
  std::uint64_t local_xor = 0;
};

inline StageAliasSchedule stage_alias_schedule(
    const StateLayout& layout, const std::vector<std::uint32_t>& inner,
    const Mask& mask, std::size_t stage_index, std::size_t stage_count,
    int rank_count) {
  StageAliasSchedule result;
  if (!mask.known || !mask.flip) return result;
  const auto location = locate_orbit_xor(layout, inner, mask.flip);
  (void)stage_index;
  (void)stage_count;
  // Single qualification predicate shared by scheduling, workspace
  // reservation and the backend trial: the local group-order trial runs
  // single-rank at any block width/layout, and multi-rank for a
  // within-group partner at every stage; a cross-group partner is
  // measured through the cross-card host path. No width/layout branch.
  // A within-group partner lives in the group the executing rank already
  // holds, so committing it in a non-last stage needs no new transport:
  // later stages resolve exactly like any other alias -- local owners are
  // reload-gated by SourceRetirement's local refs, remote owners are
  // priced, fetched and cached per stage before the window runs, and the
  // final-result reload uses the same paths already exercised by
  // single-rank group-order and cross-card aliases in earlier stages.
  if (rank_count == 1 || (rank_count > 1 && location.group_xor == 0)) {
    result.group_order = true;
  } else if (location.group_xor != 0) {
    result.cross_card = true;
  }
  if (result.group_order || result.cross_card) {
    result.group_xor = location.group_xor;
    result.slot_xor = location.slot_xor;
    result.local_xor = location.local_xor;
  }
  return result;
}

}  // namespace compqsim::pauli_orbit
