// 测试侧电路比较辅助：分层比较 Builder 与 QASM 两个入口的产出——
// 结构（类型/位/顺序/barrier/readout/位数）精确；参数与全局相位小容差
// （正常浮点舍入不算错误）；整体语义经参考解释器比对完整复振幅。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>

#include "compqsim/circuit.hpp"
#include "amplitude_checks.hpp"
#include "reference_sim.hpp"

namespace compqsim::test {

inline bool circuits_identical_structure(const Circuit& a, const Circuit& b) {
  if (a.num_qubits != b.num_qubits || a.num_clbits != b.num_clbits) {
    return false;
  }
  if (a.ops.size() != b.ops.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.ops.size(); ++i) {
    if (a.ops[i].type != b.ops[i].type || a.ops[i].qubits != b.ops[i].qubits) {
      return false;
    }
  }
  if (a.barriers.size() != b.barriers.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.barriers.size(); ++i) {
    if (a.barriers[i].before_op_index != b.barriers[i].before_op_index ||
        a.barriers[i].qubits != b.barriers[i].qubits) {
      return false;
    }
  }
  if (a.readout.size() != b.readout.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.readout.size(); ++i) {
    if (a.readout[i].qubit != b.readout[i].qubit || a.readout[i].clbit != b.readout[i].clbit) {
      return false;
    }
  }
  return true;
}

// 全字段精确相等(结构 + 参数逐位 + global_phase ==):供快照不变性断言。
inline bool circuits_exactly_equal(const Circuit& a, const Circuit& b) {
  if (!circuits_identical_structure(a, b) || a.global_phase != b.global_phase) {
    return false;
  }
  for (std::size_t i = 0; i < a.ops.size(); ++i) {
    for (unsigned k = 0; k < 3; ++k) {
      if (a.ops[i].params[k] != b.ops[i].params[k]) {
        return false;
      }
    }
  }
  return true;
}

inline void require_equivalent_circuits(const Circuit& a, const Circuit& b) {
  REQUIRE(circuits_identical_structure(a, b));
  for (std::size_t i = 0; i < a.ops.size(); ++i) {
    for (unsigned k = 0; k < 3; ++k) {
      CAPTURE(i, k);
      CHECK(std::abs(a.ops[i].params[k] - b.ops[i].params[k]) <=
            1e-12 + 1e-10 * std::abs(b.ops[i].params[k]));
    }
  }
  CAPTURE(a.global_phase, b.global_phase);
  CHECK(std::abs(a.global_phase - b.global_phase) <=
        1e-12 + 1e-10 * std::abs(b.global_phase));
  if (a.num_qubits <= 8) {
    require_amplitudes_close(reference_statevector(a), reference_statevector(b));
  }
}

}  // namespace compqsim::test
