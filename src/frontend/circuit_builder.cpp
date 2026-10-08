#include "compqsim/circuit_builder.hpp"

#include "compqsim/circuit_validation.hpp"
#include "frontend/circuit_append.hpp"

namespace compqsim {

CircuitBuilder::CircuitBuilder(std::size_t num_qubits, std::size_t num_clbits) {
  circuit_.num_qubits = num_qubits;
  circuit_.num_clbits = num_clbits;
}

CircuitBuilder& CircuitBuilder::append_single_(GateType type, std::uint32_t qubit) {
  const double params[3] = {0.0, 0.0, 0.0};
  frontend::append_gate(circuit_, type, {qubit}, params);
  return *this;
}

CircuitBuilder& CircuitBuilder::append_rotation_(GateType type, double theta,
                                                  std::uint32_t qubit) {
  const double params[3] = {theta, 0.0, 0.0};
  frontend::append_gate(circuit_, type, {qubit}, params);
  return *this;
}

CircuitBuilder& CircuitBuilder::append_two_(GateType type, std::uint32_t a, std::uint32_t b) {
  const double params[3] = {0.0, 0.0, 0.0};
  frontend::append_gate(circuit_, type, {a, b}, params);
  return *this;
}

CircuitBuilder& CircuitBuilder::id(std::uint32_t qubit) {
  return append_single_(GateType::I, qubit);
}

CircuitBuilder& CircuitBuilder::x(std::uint32_t qubit) {
  return append_single_(GateType::X, qubit);
}

CircuitBuilder& CircuitBuilder::y(std::uint32_t qubit) {
  return append_single_(GateType::Y, qubit);
}

CircuitBuilder& CircuitBuilder::z(std::uint32_t qubit) {
  return append_single_(GateType::Z, qubit);
}

CircuitBuilder& CircuitBuilder::h(std::uint32_t qubit) {
  return append_single_(GateType::H, qubit);
}

CircuitBuilder& CircuitBuilder::s(std::uint32_t qubit) {
  return append_single_(GateType::S, qubit);
}

CircuitBuilder& CircuitBuilder::sdg(std::uint32_t qubit) {
  return append_single_(GateType::SDG, qubit);
}

CircuitBuilder& CircuitBuilder::t(std::uint32_t qubit) {
  return append_single_(GateType::T, qubit);
}

CircuitBuilder& CircuitBuilder::tdg(std::uint32_t qubit) {
  return append_single_(GateType::TDG, qubit);
}

CircuitBuilder& CircuitBuilder::rx(double theta, std::uint32_t qubit) {
  return append_rotation_(GateType::RX, theta, qubit);
}

CircuitBuilder& CircuitBuilder::ry(double theta, std::uint32_t qubit) {
  return append_rotation_(GateType::RY, theta, qubit);
}

CircuitBuilder& CircuitBuilder::rz(double theta, std::uint32_t qubit) {
  return append_rotation_(GateType::RZ, theta, qubit);
}

CircuitBuilder& CircuitBuilder::p(double lambda, std::uint32_t qubit) {
  const double params[3] = {lambda, 0.0, 0.0};
  frontend::append_gate(circuit_, GateType::P, {qubit}, params);
  return *this;
}

CircuitBuilder& CircuitBuilder::u3(double theta, double phi, double lambda,
                                   std::uint32_t qubit) {
  const double params[3] = {theta, phi, lambda};
  frontend::append_gate(circuit_, GateType::U3, {qubit}, params);
  return *this;
}

CircuitBuilder& CircuitBuilder::cnot(std::uint32_t control, std::uint32_t target) {
  return append_two_(GateType::CX, control, target);
}

CircuitBuilder& CircuitBuilder::cz(std::uint32_t control, std::uint32_t target) {
  return append_two_(GateType::CZ, control, target);
}

CircuitBuilder& CircuitBuilder::swap(std::uint32_t a, std::uint32_t b) {
  return append_two_(GateType::SWAP, a, b);
}

CircuitBuilder& CircuitBuilder::barrier(std::vector<std::uint32_t> qubits) {
  frontend::append_barrier(circuit_, std::move(qubits));
  return *this;
}

CircuitBuilder& CircuitBuilder::measure(std::uint32_t qubit, std::uint32_t clbit) {
  frontend::append_readout(circuit_, qubit, clbit);
  return *this;
}

Circuit CircuitBuilder::build() const {
  validate_circuit(circuit_);
  return circuit_;
}

}  // namespace compqsim
