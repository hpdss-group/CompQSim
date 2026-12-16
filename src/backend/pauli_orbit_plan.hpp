#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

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
  const auto hadamard = [&] {
    if (x && z) mask.phase ^= 2;
    if (x != z) {
      mask.flip ^= bit;
      mask.parity ^= bit;
    }
  };
  switch (gate.type) {
    case GateType::H:
      hadamard();
      return true;
    case GateType::CX: {
      const auto target = std::uint64_t{1} << gate.qubits[1];
      if (x) mask.flip ^= target;
      if (mask.parity & target) mask.parity ^= bit;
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
        hadamard();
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

}  // namespace compqsim::pauli_orbit
