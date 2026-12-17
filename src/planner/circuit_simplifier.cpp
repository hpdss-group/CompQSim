#include "planner/circuit_simplifier.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/layout.hpp"

namespace compqsim {
namespace {

enum class KnownState : std::uint8_t { Zero, One, Unknown };

KnownState flip_state(KnownState state) {
  if (state == KnownState::Zero) return KnownState::One;
  if (state == KnownState::One) return KnownState::Zero;
  return KnownState::Unknown;
}

// 段内某位的计算基值:入口变量的异或掩码 + 常量位。
// mask == 0 时该值是常量(constant),即该位在段内当前时刻可严格证明。
struct Expr {
  std::uint64_t mask = 0;
  std::uint8_t constant = 0;
  bool operator==(const Expr& other) const {
    return mask == other.mask && constant == other.constant;
  }
};

Expr entry_expr(KnownState state, std::uint32_t qubit) {
  if (state == KnownState::Zero) return Expr{0, 0};
  if (state == KnownState::One) return Expr{0, 1};
  return Expr{std::uint64_t{1} << qubit, 0};
}

KnownState state_from_expr(const Expr& expr) {
  if (expr.mask != 0) return KnownState::Unknown;
  return expr.constant != 0 ? KnownState::One : KnownState::Zero;
}

struct PhaseContribution {
  Expr expr;
  double theta = 0.0;
};

// 相位抵消判据:同一表达式下的角度多重集必须能逐对 (θ, -θ) 配平
// (精确取负比较,无容差)。排序后同组序列须与自身取负逆序逐项相等,
// 与计数对称等价。0 角度与恒零表达式的贡献在收集时已剔除
// (它们对任意分支的作用均为零,不参与配平也不阻碍消除)。
bool phases_pair_cancel(std::vector<PhaseContribution>& contributions) {
  std::sort(contributions.begin(), contributions.end(),
            [](const PhaseContribution& a, const PhaseContribution& b) {
              if (a.expr.mask != b.expr.mask) return a.expr.mask < b.expr.mask;
              if (a.expr.constant != b.expr.constant)
                return a.expr.constant < b.expr.constant;
              return a.theta < b.theta;
            });
  const std::size_t total = contributions.size();
  std::size_t group_begin = 0;
  while (group_begin < total) {
    std::size_t group_end = group_begin + 1;
    while (group_end < total &&
           contributions[group_end].expr == contributions[group_begin].expr)
      ++group_end;
    const std::size_t count = group_end - group_begin;
    for (std::size_t k = 0; k < count; ++k) {
      if (contributions[group_begin + k].theta !=
          -contributions[group_end - 1 - k].theta)
        return false;
    }
    group_begin = group_end;
  }
  return true;
}

GateOp identity_op(std::uint32_t qubit) {
  GateOp op;
  op.type = GateType::I;
  op.qubits = {qubit};
  return op;
}

GateOp single_qubit_op(GateType type, std::uint32_t qubit) {
  GateOp op;
  op.type = type;
  op.qubits = {qubit};
  return op;
}

bool same_op(const GateOp& a, const GateOp& b) {
  return a.type == b.type && a.qubits == b.qubits && a.params[0] == b.params[0] &&
         a.params[1] == b.params[1] && a.params[2] == b.params[2];
}

bool is_diagonal_phase_gate(GateType type) {
  switch (type) {
    case GateType::Z:
    case GateType::S:
    case GateType::SDG:
    case GateType::T:
    case GateType::TDG:
      return true;
    default:
      return false;
  }
}

}  // namespace

std::optional<Circuit> simplify_circuit(const Circuit& circuit) {
  const std::size_t num_qubits = circuit.num_qubits;
  const std::size_t num_ops = circuit.ops.size();
  // 位宽前提的廉价守卫(见头文件契约):必须在任何按位宽分配的状态之前。
  // 完整校验(门/相位/barrier/readout)由调用方负责,此处不重复扫描。
  if (num_qubits == 0 || num_qubits > kMaxQubits || num_ops == 0) return std::nullopt;

  std::vector<char> barrier_before(num_ops + 1, 0);
  for (const Barrier& barrier : circuit.barriers) {
    if (barrier.before_op_index <= num_ops) barrier_before[barrier.before_op_index] = 1;
  }

  std::vector<KnownState> known(num_qubits, KnownState::Zero);
  std::optional<Circuit> simplified;
  const auto replace_op = [&simplified, &circuit](std::size_t index,
                                                  const GateOp& replacement) {
    if (same_op(circuit.ops[index], replacement)) return;
    if (!simplified) simplified = circuit;
    simplified->ops[index] = replacement;
  };

  std::vector<Expr> expr(num_qubits);
  std::vector<Expr> entry(num_qubits);
  std::vector<char> touched_flag(num_qubits, 0);
  std::vector<std::uint32_t> touched;
  std::vector<PhaseContribution> contributions;
  std::vector<KnownState> pre_state;

  std::size_t i = 0;
  while (i < num_ops) {
    const GateOp& op = circuit.ops[i];

    // ---- P/CX 连续段:符号传播整体分析 ----
    if (op.type == GateType::P || op.type == GateType::CX) {
      std::size_t seg_end = i + 1;
      while (seg_end < num_ops &&
             (circuit.ops[seg_end].type == GateType::P ||
              circuit.ops[seg_end].type == GateType::CX) &&
             !barrier_before[seg_end])
        ++seg_end;

      touched.clear();
      for (std::size_t k = i; k < seg_end; ++k) {
        for (const std::uint32_t q : circuit.ops[k].qubits) {
          if (!touched_flag[q]) {
            touched_flag[q] = 1;
            touched.push_back(q);
            entry[q] = entry_expr(known[q], q);
            expr[q] = entry[q];
          }
        }
      }

      contributions.clear();
      pre_state.clear();
      pre_state.reserve(seg_end - i);
      for (std::size_t k = i; k < seg_end; ++k) {
        const GateOp& seg_op = circuit.ops[k];
        if (seg_op.type == GateType::P) {
          const std::uint32_t q = seg_op.qubits[0];
          pre_state.push_back(state_from_expr(expr[q]));
          // θ == 0 与恒零表达式的贡献恒为零,不进入配平(见 phases_pair_cancel)。
          if (seg_op.params[0] != 0.0 && !(expr[q].mask == 0 && expr[q].constant == 0))
            contributions.push_back(PhaseContribution{expr[q], seg_op.params[0]});
        } else {  // CX
          const std::uint32_t control = seg_op.qubits[0];
          const std::uint32_t target = seg_op.qubits[1];
          pre_state.push_back(state_from_expr(expr[control]));
          expr[target].mask ^= expr[control].mask;
          expr[target].constant =
              static_cast<std::uint8_t>(expr[target].constant ^ expr[control].constant);
        }
      }

      bool restored = true;
      for (const std::uint32_t q : touched) {
        if (!(expr[q] == entry[q])) restored = false;
      }

      if (restored && phases_pair_cancel(contributions)) {
        // 整段为恒等算符(含常量相位严格抵消):全部原位替换为 I,
        // 已知状态与段入口一致,不更新。
        for (std::size_t k = i; k < seg_end; ++k)
          replace_op(k, identity_op(circuit.ops[k].qubits[0]));
      } else {
        // 无法整体消除:逐门应用确定性规则(判据取段内符号表达式的
        // 逐步已知状态),段后已知状态取出口表达式——表达式恢复到
        // 常量时该位重新可证,与逐步传播相比只更强,不放松。
        for (std::size_t k = i; k < seg_end; ++k) {
          const GateOp& seg_op = circuit.ops[k];
          const KnownState before = pre_state[k - i];
          if (seg_op.type == GateType::P) {
            if (before == KnownState::Zero)
              replace_op(k, identity_op(seg_op.qubits[0]));
          } else if (before == KnownState::Zero) {
            replace_op(k, identity_op(seg_op.qubits[0]));
          } else if (before == KnownState::One) {
            replace_op(k, single_qubit_op(GateType::X, seg_op.qubits[1]));
          }
        }
        for (const std::uint32_t q : touched) known[q] = state_from_expr(expr[q]);
      }

      for (const std::uint32_t q : touched) touched_flag[q] = 0;
      i = seg_end;
      continue;
    }

    // ---- 其余门:已知状态传播 + 确定性消除 ----
    switch (op.type) {
      case GateType::I:
        break;
      case GateType::X:
      case GateType::Y:
        known[op.qubits[0]] = flip_state(known[op.qubits[0]]);
        break;
      case GateType::H:
      case GateType::RX:
      case GateType::RY:
      case GateType::U3:
        known[op.qubits[0]] = KnownState::Unknown;
        break;
      case GateType::RZ:
        break;  // 作用于 |0> 仍有全局相位,首版保留;基态不变
      case GateType::CZ: {
        const std::uint32_t a = op.qubits[0];
        const std::uint32_t b = op.qubits[1];
        if (known[a] == KnownState::Zero || known[b] == KnownState::Zero) {
          replace_op(i, identity_op(a));
        } else if (known[a] == KnownState::One) {
          replace_op(i, single_qubit_op(GateType::Z, b));
        } else if (known[b] == KnownState::One) {
          replace_op(i, single_qubit_op(GateType::Z, a));
        }
        break;
      }
      case GateType::SWAP: {
        const std::uint32_t a = op.qubits[0];
        const std::uint32_t b = op.qubits[1];
        if (known[a] != KnownState::Unknown && known[a] == known[b]) {
          replace_op(i, identity_op(a));
        } else {
          std::swap(known[a], known[b]);
        }
        break;
      }
      default:
        // P/CX 已在上方分流;此处为 Z/S/SDG/T/TDG(在 |0> 上作用为恒等)。
        if (is_diagonal_phase_gate(op.type) && known[op.qubits[0]] == KnownState::Zero)
          replace_op(i, identity_op(op.qubits[0]));
        break;
    }
    ++i;
  }

  return simplified;
}

}  // namespace compqsim
