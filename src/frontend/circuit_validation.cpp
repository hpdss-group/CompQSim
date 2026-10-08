#include "compqsim/circuit_validation.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "frontend/gate_catalog.hpp"

namespace compqsim {
namespace {

// 位编号是 uint32_t：有效编号 0..2^32-1，因此数量上限是 2^32。
// 数量、寄存器长度与累计偏移一律用 std::size_t 累加，超限即报错，
// 不做截断或兜底转换。
constexpr std::size_t kMaxBitCount = std::size_t{1} << 32;

}  // namespace

void validate_circuit(const Circuit& circuit) {
  if (circuit.num_qubits > kMaxBitCount) {
    throw std::invalid_argument("compqsim: circuit declares more than 2^32 qubits");
  }
  if (circuit.num_clbits > kMaxBitCount) {
    throw std::invalid_argument("compqsim: circuit declares more than 2^32 classical bits");
  }
  if (!std::isfinite(circuit.global_phase)) {
    throw std::invalid_argument("compqsim: global phase must be finite");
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
      throw std::invalid_argument("compqsim: barrier before_op_index " +
                                  std::to_string(barrier.before_op_index) +
                                  " beyond ops.size() " + std::to_string(circuit.ops.size()));
    }
    if (!first_barrier && barrier.before_op_index < previous_index) {
      throw std::invalid_argument("compqsim: barriers must be ordered by before_op_index");
    }
    first_barrier = false;
    previous_index = barrier.before_op_index;
    if (barrier.qubits.empty()) {
      throw std::invalid_argument("compqsim: barrier requires at least one qubit");
    }
    for (std::size_t k = 0; k < barrier.qubits.size(); ++k) {
      const std::uint32_t qubit = barrier.qubits[k];
      if (static_cast<std::size_t>(qubit) >= circuit.num_qubits) {
        throw std::invalid_argument("compqsim: barrier qubit index " + std::to_string(qubit) +
                                    " out of range (circuit has " +
                                    std::to_string(circuit.num_qubits) + " qubits)");
      }
      if (k > 0 && qubit <= barrier.qubits[k - 1]) {
        throw std::invalid_argument(
            "compqsim: barrier qubits must be strictly increasing (normalized form)");
      }
    }
  }
  for (const Readout& readout : circuit.readout) {
    if (static_cast<std::size_t>(readout.qubit) >= circuit.num_qubits) {
      throw std::invalid_argument("compqsim: readout qubit index " +
                                  std::to_string(readout.qubit) + " out of range (circuit has " +
                                  std::to_string(circuit.num_qubits) + " qubits)");
    }
    if (static_cast<std::size_t>(readout.clbit) >= circuit.num_clbits) {
      throw std::invalid_argument("compqsim: readout classical bit index " +
                                  std::to_string(readout.clbit) + " out of range (circuit has " +
                                  std::to_string(circuit.num_clbits) + " classical bits)");
    }
  }
}

}  // namespace compqsim
