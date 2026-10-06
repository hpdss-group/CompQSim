#include "compqsim/circuit_builder.hpp"

#include <stdexcept>
#include <string>

namespace compqsim {

CircuitBuilder::CircuitBuilder(std::size_t num_qubits) {
  circuit_.num_qubits = num_qubits;
}

void CircuitBuilder::check_qubit_(std::uint32_t qubit) const {
  if (static_cast<std::size_t>(qubit) >= circuit_.num_qubits) {
    throw std::invalid_argument("compqsim: qubit index " + std::to_string(qubit) +
                                " out of range (circuit has " +
                                std::to_string(circuit_.num_qubits) + " qubits)");
  }
}

CircuitBuilder& CircuitBuilder::h(std::uint32_t qubit) {
  check_qubit_(qubit);
  circuit_.ops.push_back(GateOp{GateType::H, {qubit}, {}});
  return *this;
}

CircuitBuilder& CircuitBuilder::x(std::uint32_t qubit) {
  check_qubit_(qubit);
  circuit_.ops.push_back(GateOp{GateType::X, {qubit}, {}});
  return *this;
}

CircuitBuilder& CircuitBuilder::cnot(std::uint32_t control, std::uint32_t target) {
  check_qubit_(control);
  check_qubit_(target);
  if (control == target) {
    throw std::invalid_argument("compqsim: cnot control and target must differ (both " +
                                std::to_string(control) + ")");
  }
  circuit_.ops.push_back(GateOp{GateType::CX, {control, target}, {}});
  return *this;
}

Circuit CircuitBuilder::build() const { return circuit_; }

}  // namespace compqsim
