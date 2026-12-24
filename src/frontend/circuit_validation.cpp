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
  std::size_t previous_index = 0;
  for (const Barrier& barrier : circuit.barriers) {
    if (barrier.before_op_index > circuit.ops.size()) {
      throw_invalid("barrier before_op_index " +
                                  std::to_string(barrier.before_op_index) +
                                  " beyond ops.size() " + std::to_string(circuit.ops.size()));
    }
    if (barrier.before_op_index < previous_index) {
      throw_invalid("barriers must be ordered by before_op_index");
    }
    previous_index = barrier.before_op_index;
    if (barrier.qubits.empty()) {
      throw_invalid("barrier requires at least one qubit");
    }
    for (std::size_t k = 0; k < barrier.qubits.size(); ++k) {
      const std::uint32_t qubit = barrier.qubits[k];
      frontend::check_qubit_in_range(qubit, circuit.num_qubits, "barrier ");
      if (k > 0 && qubit <= barrier.qubits[k - 1]) {
        throw_invalid(
            "barrier qubits must be strictly increasing (normalized form)");
      }
    }
  }
  for (const Readout& readout : circuit.readout) {
    frontend::check_qubit_in_range(readout.qubit, circuit.num_qubits, "readout ");
    frontend::check_clbit_in_range(readout.clbit, circuit.num_clbits, "readout ");
  }
}

}  // namespace compqsim
