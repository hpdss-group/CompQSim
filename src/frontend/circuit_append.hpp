// 共享追加函数（src/frontend/ 内部，不入公开头）：Builder 与 QASM parser
// 的唯一行为路径——门入列、末尾测量限制、barrier 规范化与 readout 追加
// 都只在此实现，两个入口不得各自复制规则。
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "compqsim/circuit.hpp"
#include "frontend/gate_catalog.hpp"

namespace compqsim::frontend {

inline void check_qubit_in_range(std::uint32_t qubit, std::size_t num_qubits) {
  if (static_cast<std::size_t>(qubit) >= num_qubits) {
    throw std::invalid_argument("compqsim: qubit index " + std::to_string(qubit) +
                                " out of range (circuit has " +
                                std::to_string(num_qubits) + " qubits)");
  }
}

inline void check_clbit_in_range(std::uint32_t clbit, std::size_t num_clbits) {
  if (static_cast<std::size_t>(clbit) >= num_clbits) {
    throw std::invalid_argument("compqsim: classical bit index " + std::to_string(clbit) +
                                " out of range (circuit has " +
                                std::to_string(num_clbits) + " classical bits)");
  }
}

// 追加一个量子门：先经单操作检查，成功才入列（失败不污染电路）。
// 末尾测量限制：readout 非空即视为已进入测量阶段，任何量子门都被拒绝——
// 该规则由 Circuit 结构本身判定（readout 是末尾段），无需额外状态。
inline void append_gate(Circuit& circuit, GateType type, std::vector<std::uint32_t> qubits,
                        const double (&params)[3]) {
  GateOp op;
  op.type = type;
  op.qubits = std::move(qubits);
  op.params[0] = params[0];
  op.params[1] = params[1];
  op.params[2] = params[2];
  check_gate_op(op, circuit.num_qubits);
  if (!circuit.readout.empty()) {
    const GateSpec& spec = gate_spec(type);
    throw std::invalid_argument(std::string("compqsim: gate ") + spec.name +
                                " is not allowed after the first measure");
  }
  circuit.ops.push_back(std::move(op));
}

// 追加 barrier：界内检查、去重 + 升序规范化、记录 before_op_index。
// barrier 在测量后仍允许（它只限制重排，不是量子门）。
inline void append_barrier(Circuit& circuit, std::vector<std::uint32_t> qubits) {
  if (qubits.empty()) {
    throw std::invalid_argument("compqsim: barrier requires at least one qubit");
  }
  for (const std::uint32_t qubit : qubits) {
    check_qubit_in_range(qubit, circuit.num_qubits);
  }
  std::sort(qubits.begin(), qubits.end());
  qubits.erase(std::unique(qubits.begin(), qubits.end()), qubits.end());
  Barrier barrier;
  barrier.before_op_index = circuit.ops.size();
  barrier.qubits = std::move(qubits);
  circuit.barriers.push_back(std::move(barrier));
}

// 追加一条末尾读出赋值：按调用顺序保留，不去重、不覆盖。
inline void append_readout(Circuit& circuit, std::uint32_t qubit, std::uint32_t clbit) {
  check_qubit_in_range(qubit, circuit.num_qubits);
  check_clbit_in_range(clbit, circuit.num_clbits);
  circuit.readout.push_back(Readout{qubit, clbit});
}

}  // namespace compqsim::frontend
