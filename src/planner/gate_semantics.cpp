#include "planner/gate_semantics.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "frontend/gate_catalog.hpp"

namespace compqsim {
namespace {

// 防御性 arity 检查(触位 vs 电路位数的完整检查由调用方
// frontend::check_gate_op(op, circuit.num_qubits) 完成)。
void check_op(const GateOp& op) {
  const frontend::GateSpec& spec = frontend::gate_spec(op.type);
  if (op.qubits.size() != spec.arity) {
    throw std::invalid_argument(std::string("compqsim: gate ") + spec.name +
                                " expects " + std::to_string(spec.arity) +
                                " qubit(s), got " + std::to_string(op.qubits.size()));
  }
}

bool is_diagonal(GateType type) { return frontend::gate_spec(type).diagonal; }

}  // namespace

std::vector<std::uint32_t> mixing_qubits(const GateOp& op) {
  check_op(op);
  std::vector<std::uint32_t> out;
  switch (frontend::gate_spec(op.type).mixing) {
    case frontend::GateMixing::kFirst:
      out.push_back(op.qubits[0]);
      break;
    case frontend::GateMixing::kSecond:
      out.push_back(op.qubits[1]);  // 目标位
      break;
    case frontend::GateMixing::kBoth:
      out.push_back(op.qubits[0]);
      out.push_back(op.qubits[1]);
      break;
    case frontend::GateMixing::kNone:
      break;
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::uint32_t> condition_qubits(const GateOp& op) {
  check_op(op);
  std::vector<std::uint32_t> out;
  const frontend::GateSpec& spec = frontend::gate_spec(op.type);
  if (spec.condition == frontend::GateCondition::kAll) {
    out = op.qubits;  // 对角门:全部触位都是条件/相位选择位
  } else if (spec.condition == frontend::GateCondition::kFirst) {
    out.push_back(op.qubits[0]);  // 控制位
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::uint32_t> touched_qubits(const GateOp& op) {
  std::vector<std::uint32_t> out = mixing_qubits(op);
  for (const std::uint32_t q : condition_qubits(op)) {
    out.push_back(q);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<std::uint32_t> union_sorted(const std::vector<std::uint32_t>& a,
                                        const std::vector<std::uint32_t>& b) {
  std::vector<std::uint32_t> out;
  out.reserve(a.size() + b.size());
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
  return out;
}

}  // namespace compqsim
