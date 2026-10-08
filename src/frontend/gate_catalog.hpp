// 门目录（src/frontend/ 内部，不入公开头）：每个 GateType 的规范名、
// 操作数数量与参数个数在此集中定义一次；builder、parser、validator、
// dump 共用，不得在别处复制签名规则。QASM 源名与源参数个数属于解析层
// 适配信息，由 qasm_parser 的适配表管理，与本表分开。
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "compqsim/circuit.hpp"

namespace compqsim::frontend {

struct GateSpec {
  const char* name;      // 规范名（与枚举名一致），用于诊断与 dump
  unsigned arity;        // 作用的 qubit 数
  unsigned num_params;   // 有效参数个数（params[0..num_params-1]）
};

// GateType 是否为已知枚举值（防手写 static_cast 越界值）。
inline bool gate_type_is_valid(GateType type) {
  switch (type) {
    case GateType::X:
    case GateType::Y:
    case GateType::Z:
    case GateType::H:
    case GateType::S:
    case GateType::T:
    case GateType::RX:
    case GateType::RY:
    case GateType::RZ:
    case GateType::CX:
    case GateType::CZ:
    case GateType::SWAP:
    case GateType::I:
    case GateType::SDG:
    case GateType::TDG:
    case GateType::P:
    case GateType::U3:
      return true;
  }
  return false;
}

// 返回 GateType 的签名；type 不在已知枚举值内时抛 std::invalid_argument。
inline const GateSpec& gate_spec(GateType type) {
  static constexpr GateSpec kSpecs[] = {
      {"X", 1, 0},   {"Y", 1, 0},    {"Z", 1, 0},   {"H", 1, 0},
      {"S", 1, 0},   {"T", 1, 0},    {"RX", 1, 1},  {"RY", 1, 1},
      {"RZ", 1, 1},  {"CX", 2, 0},   {"CZ", 2, 0},  {"SWAP", 2, 0},
      {"I", 1, 0},   {"SDG", 1, 0},  {"TDG", 1, 0}, {"P", 1, 1},
      {"U3", 1, 3},
  };
  const auto index = static_cast<unsigned>(type);
  if (!gate_type_is_valid(type)) {
    throw std::invalid_argument("compqsim: unknown gate type (enum value " +
                                std::to_string(index) + ")");
  }
  return kSpecs[index];
}

// 单操作检查：枚举合法、arity、参数有限、未用参数槽为 0、qubit 在界内、
// 双位门操作数不同。Builder/parser 追加每个门时调用（配合共享追加函数，
// 避免整条电路重复扫描）；电路级元数据检查由 validate_circuit 在最终边界完成。
inline void check_gate_op(const GateOp& op, std::size_t num_qubits) {
  if (!gate_type_is_valid(op.type)) {
    throw std::invalid_argument("compqsim: unknown gate type (enum value " +
                                std::to_string(static_cast<unsigned>(op.type)) + ")");
  }
  const GateSpec& spec = gate_spec(op.type);
  if (op.qubits.size() != spec.arity) {
    throw std::invalid_argument(std::string("compqsim: gate ") + spec.name +
                                " expects " + std::to_string(spec.arity) +
                                " qubit(s), got " + std::to_string(op.qubits.size()));
  }
  for (unsigned i = 0; i < 3; ++i) {
    if (!std::isfinite(op.params[i])) {
      throw std::invalid_argument(std::string("compqsim: gate ") + spec.name +
                                  " has a non-finite parameter");
    }
    if (i >= spec.num_params && op.params[i] != 0.0) {
      throw std::invalid_argument(std::string("compqsim: gate ") + spec.name +
                                  " must keep unused parameter slots at 0");
    }
  }
  for (const std::uint32_t qubit : op.qubits) {
    if (static_cast<std::size_t>(qubit) >= num_qubits) {
      throw std::invalid_argument("compqsim: qubit index " + std::to_string(qubit) +
                                  " out of range (circuit has " +
                                  std::to_string(num_qubits) + " qubits)");
    }
  }
  if (spec.arity == 2 && op.qubits[0] == op.qubits[1]) {
    throw std::invalid_argument(std::string("compqsim: gate ") + spec.name +
                                " operands must differ (both " +
                                std::to_string(op.qubits[0]) + ")");
  }
}

}  // namespace compqsim::frontend
