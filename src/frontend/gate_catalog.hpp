// 门目录（src/frontend/ 内部，不入公开头）：每个 GateType 的规范名、
// 操作数数量与参数个数在此集中定义一次；builder、parser、validator、
// dump 共用，不得在别处复制签名规则。QASM 源名与源参数个数属于解析层
// 适配信息，由 qasm_parser 的适配表管理，与本表分开。
#pragma once

#include <cmath>
#include <cstdint>
#include <iterator>
#include <string>

#include "compqsim/circuit.hpp"
#include "core/errors.hpp"

namespace compqsim::frontend {

enum class GateMixing { kNone, kFirst, kSecond, kBoth };
enum class GateCondition { kNone, kAll, kFirst };

// -std=c++17 严格模式下 <cmath> 不保证提供 M_PI,全仓统一此定义。
inline constexpr double kPi = 3.14159265358979323846;
// 位编号 uint32_t:数量、长度与累计偏移用 size_t 累加,上限 2^32,超限报错。
inline constexpr std::size_t kMaxBitCount = std::size_t{1} << 32;

struct GateSpec {
  const char* name;      // 规范名（与枚举名一致），用于诊断与 dump
  unsigned arity;        // 作用的 qubit 数
  unsigned num_params;   // 有效参数个数（params[0..num_params-1]）
  GateMixing mixing;     // 需共同访问伙伴振幅的位
  GateCondition condition;
};

// GateType values are consecutive, starting at X = 0.
inline const GateSpec& gate_spec(GateType type) {
  static constexpr GateSpec kSpecs[] = {
      {"X", 1, 0, GateMixing::kFirst, GateCondition::kNone},
      {"Y", 1, 0, GateMixing::kFirst, GateCondition::kNone},
      {"Z", 1, 0, GateMixing::kNone, GateCondition::kAll},
      {"H", 1, 0, GateMixing::kFirst, GateCondition::kNone},
      {"S", 1, 0, GateMixing::kNone, GateCondition::kAll},
      {"T", 1, 0, GateMixing::kNone, GateCondition::kAll},
      {"RX", 1, 1, GateMixing::kFirst, GateCondition::kNone},
      {"RY", 1, 1, GateMixing::kFirst, GateCondition::kNone},
      {"RZ", 1, 1, GateMixing::kNone, GateCondition::kAll},
      {"CX", 2, 0, GateMixing::kSecond, GateCondition::kFirst},
      {"CZ", 2, 0, GateMixing::kNone, GateCondition::kAll},
      {"SWAP", 2, 0, GateMixing::kBoth, GateCondition::kNone},
      {"I", 1, 0, GateMixing::kNone, GateCondition::kNone},
      {"SDG", 1, 0, GateMixing::kNone, GateCondition::kAll},
      {"TDG", 1, 0, GateMixing::kNone, GateCondition::kAll},
      {"P", 1, 1, GateMixing::kNone, GateCondition::kAll},
      {"U3", 1, 3, GateMixing::kFirst, GateCondition::kNone},
  };
  const auto index = static_cast<unsigned>(type);
  static_assert(std::size(kSpecs) == static_cast<unsigned>(GateType::U3) + 1);
  if (index >= std::size(kSpecs)) {
    throw_invalid("unknown gate type (enum value " + std::to_string(index) + ")");
  }
  return kSpecs[index];
}

// arity 单项检查(枚举须先合法):触位个数与签名不符即抛错。
// check_gate_op 与 planner 的防御性重检共用同一实现与文案。
inline void check_gate_arity(const GateOp& op) {
  const GateSpec& spec = gate_spec(op.type);
  if (op.qubits.size() != spec.arity) {
    throw_invalid(std::string("gate ") + spec.name + " expects " +
                  std::to_string(spec.arity) + " qubit(s), got " +
                  std::to_string(op.qubits.size()));
  }
}

// 位号界检查(唯一文案来源):check_gate_op、共享追加函数与 validate_circuit
// 共用;prefix 区分诊断来源(barrier/readout)。
inline void check_qubit_in_range(std::uint32_t qubit, std::size_t num_qubits,
                                 const char* prefix = "") {
  if (static_cast<std::size_t>(qubit) >= num_qubits) {
    throw_invalid(std::string(prefix) + "qubit index " + std::to_string(qubit) +
                  " out of range (circuit has " + std::to_string(num_qubits) + " qubits)");
  }
}

inline void check_clbit_in_range(std::uint32_t clbit, std::size_t num_clbits,
                                 const char* prefix = "") {
  if (static_cast<std::size_t>(clbit) >= num_clbits) {
    throw_invalid(std::string(prefix) + "classical bit index " + std::to_string(clbit) +
                  " out of range (circuit has " + std::to_string(num_clbits) +
                  " classical bits)");
  }
}

// 单操作检查：枚举合法、arity、参数有限、未用参数槽为 0、qubit 在界内、
// 双位门操作数不同。Builder/parser 追加每个门时调用（配合共享追加函数，
// 避免整条电路重复扫描）；电路级元数据检查由 validate_circuit 在最终边界完成。
inline void check_gate_op(const GateOp& op, std::size_t num_qubits) {
  const GateSpec& spec = gate_spec(op.type);
  check_gate_arity(op);
  for (unsigned i = 0; i < 3; ++i) {
    if (!std::isfinite(op.params[i])) {
      throw_invalid(std::string("gate ") + spec.name +
                                  " has a non-finite parameter");
    }
    if (i >= spec.num_params && op.params[i] != 0.0) {
      throw_invalid(std::string("gate ") + spec.name +
                                  " must keep unused parameter slots at 0");
    }
  }
  for (const std::uint32_t qubit : op.qubits) {
    check_qubit_in_range(qubit, num_qubits);
  }
  if (spec.arity == 2 && op.qubits[0] == op.qubits[1]) {
    throw_invalid(std::string("gate ") + spec.name +
                                " operands must differ (both " +
                                std::to_string(op.qubits[0]) + ")");
  }
}

}  // namespace compqsim::frontend
