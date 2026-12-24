#include "frontend/circuit_dump.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "frontend/gate_catalog.hpp"

namespace compqsim::frontend {
namespace {

std::string format_double(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  return std::string(buffer);
}

std::string format_qubit_list(const std::vector<std::uint32_t>& qubits) {
  std::string out;
  for (std::size_t i = 0; i < qubits.size(); ++i) {
    if (i > 0) {
      out += ",";
    }
    out += "q[" + std::to_string(qubits[i]) + "]";
  }
  return out;
}

}  // namespace

std::string format_circuit_summary(const Circuit& circuit) {
  std::string out;
  out += "qubits: " + std::to_string(circuit.num_qubits) + "\n";
  out += "clbits: " + std::to_string(circuit.num_clbits) + "\n";
  out += "global_phase: " + format_double(circuit.global_phase) + "\n";
  out += "ops: " + std::to_string(circuit.ops.size()) + "\n";
  std::string gates_line;
  std::size_t counts[static_cast<unsigned>(GateType::U3) + 1] = {};
  for (const GateOp& op : circuit.ops) {
    (void)gate_spec(op.type);  // 非法枚举值在此抛错(与 detail 转储一致)
    ++counts[static_cast<unsigned>(op.type)];
  }
  for (unsigned value = 0; value <= static_cast<unsigned>(GateType::U3); ++value) {
    const GateType type = static_cast<GateType>(value);
    const GateSpec& spec = gate_spec(type);
    const std::size_t count = counts[value];
    if (count > 0) {
      gates_line += " ";
      gates_line += spec.name;
      gates_line += "=";
      gates_line += std::to_string(count);
    }
  }
  out += "gates:" + (gates_line.empty() ? " (none)" : gates_line) + "\n";
  out += "barriers: " + std::to_string(circuit.barriers.size()) + "\n";
  out += "readouts: " + std::to_string(circuit.readout.size()) + "\n";
  return out;
}

std::string format_circuit_dump_detail(const Circuit& circuit) {
  std::string out;
  std::size_t next_barrier = 0;
  const auto flush_barriers = [&](std::size_t at_index) {
    while (next_barrier < circuit.barriers.size() &&
           circuit.barriers[next_barrier].before_op_index == at_index) {
      const Barrier& barrier = circuit.barriers[next_barrier++];
      out += "barrier before op[" + std::to_string(at_index) + "] " +
             format_qubit_list(barrier.qubits) + "\n";
    }
  };
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    flush_barriers(i);
    const GateOp& op = circuit.ops[i];
    const GateSpec& spec = gate_spec(op.type);
    out += "op[" + std::to_string(i) + "] " + spec.name + " " + format_qubit_list(op.qubits);
    if (spec.num_params > 0) {
      out += " params=(";
      for (unsigned k = 0; k < spec.num_params; ++k) {
        if (k > 0) {
          out += ", ";
        }
        out += format_double(op.params[k]);
      }
      out += ")";
    }
    out += "\n";
  }
  flush_barriers(circuit.ops.size());
  for (std::size_t i = 0; i < circuit.readout.size(); ++i) {
    out += "readout[" + std::to_string(i) + "] q[" + std::to_string(circuit.readout[i].qubit) +
           "] -> c[" + std::to_string(circuit.readout[i].clbit) + "]\n";
  }
  return out;
}

}  // namespace compqsim::frontend
