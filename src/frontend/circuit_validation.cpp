#include "compqsim/circuit_validation.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "core/errors.hpp"
#include "frontend/gate_catalog.hpp"

namespace compqsim {

void validate_circuit(const Circuit& circuit) {
  if (circuit.num_qubits > frontend::kMaxBitCount) {
    throw_invalid("circuit declares more than 2^32 qubits");
  }
  if (circuit.num_clbits > frontend::kMaxBitCount) {
    throw_invalid("circuit declares more than 2^32 classical bits");
  }
  if (!std::isfinite(circuit.global_phase)) {
    throw_invalid("global phase must be finite");
  }
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    try {
      frontend::check_gate_op(circuit.ops[i], circuit.num_qubits);
    } catch (const std::invalid_argument& error) {
      throw std::invalid_argument(std::string(error.what()) + " (op " + std::to_string(i) +
                                  ")");
    }
  }
  bool first_barrier = true;
  std::size_t previous_index = 0;
  for (const Barrier& barrier : circuit.barriers) {
    if (barrier.before_op_index > circuit.ops.size()) {
      throw_invalid("barrier before_op_index " +
                                  std::to_string(barrier.before_op_index) +
                                  " beyond ops.size() " + std::to_string(circuit.ops.size()));
    }
    if (!first_barrier && barrier.before_op_index < previous_index) {
      throw_invalid("barriers must be ordered by before_op_index");
    }
    first_barrier = false;
    previous_index = barrier.before_op_index;
    if (barrier.qubits.empty()) {
      throw_invalid("barrier requires at least one qubit");
    }
    for (std::size_t k = 0; k < barrier.qubits.size(); ++k) {
      const std::uint32_t qubit = barrier.qubits[k];
      if (static_cast<std::size_t>(qubit) >= circuit.num_qubits) {
        throw_invalid("barrier qubit index " + std::to_string(qubit) +
                                    " out of range (circuit has " +
                                    std::to_string(circuit.num_qubits) + " qubits)");
      }
      if (k > 0 && qubit <= barrier.qubits[k - 1]) {
        throw_invalid(
            "barrier qubits must be strictly increasing (normalized form)");
      }
    }
  }
  for (const Readout& readout : circuit.readout) {
    if (static_cast<std::size_t>(readout.qubit) >= circuit.num_qubits) {
      throw_invalid("readout qubit index " +
                                  std::to_string(readout.qubit) + " out of range (circuit has " +
                                  std::to_string(circuit.num_qubits) + " qubits)");
    }
    if (static_cast<std::size_t>(readout.clbit) >= circuit.num_clbits) {
      throw_invalid("readout classical bit index " +
                                  std::to_string(readout.clbit) + " out of range (circuit has " +
                                  std::to_string(circuit.num_clbits) + " classical bits)");
    }
  }
}

}  // namespace compqsim
