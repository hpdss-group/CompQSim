// prepare_gates / check_apply_args 实现（契约见 backend/executor.hpp）。
#include "backend/executor.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <string>

#include "core/errors.hpp"
#include "core/types.hpp"
#include "frontend/gate_catalog.hpp"

namespace compqsim {
namespace {

// 公共振幅与独立参考保留 FP64；设备态为 FP32，两者交接必须显式转换。
static_assert(sizeof(Amplitude) == 16, "Amplitude must be 16 bytes (re + im doubles)");

// coeff 布局的唯一写入点（读取一律经由 executor.hpp 的具名访问器）。
// 所有角度与矩阵计算保留 double，仅在写入 float coeff 时舍入一次。
void store_matrix(PreparedGate& g, const std::complex<double>& m00,
                  const std::complex<double>& m01, const std::complex<double>& m10,
                  const std::complex<double>& m11) {
  g.coeff[0] = static_cast<float>(m00.real());
  g.coeff[1] = static_cast<float>(m00.imag());
  g.coeff[2] = static_cast<float>(m01.real());
  g.coeff[3] = static_cast<float>(m01.imag());
  g.coeff[4] = static_cast<float>(m10.real());
  g.coeff[5] = static_cast<float>(m10.imag());
  g.coeff[6] = static_cast<float>(m11.real());
  g.coeff[7] = static_cast<float>(m11.imag());
}

void fill_coefficients(PreparedGate& g, const double (&params)[3]) {
  using C = std::complex<double>;
  switch (g.type) {
    case GateType::I:
    case GateType::X:
    case GateType::Y:
    case GateType::CX:
    case GateType::CZ:
    case GateType::SWAP:
      return;  // 置换类：无系数
    case GateType::U3: {
      // Exact H and X in U3 notation. Keep the gate and its phase, without
      // introducing sin(pi) residues into otherwise sparse states.
      if (params[1] == 0.0 && params[2] == frontend::kPi) {
        if (params[0] == frontend::kPi / 2.0) {
          const double h = 1.0 / std::sqrt(2.0);
          store_matrix(g, C(h), C(h), C(h), C(-h));
          return;
        }
        if (params[0] == frontend::kPi) {
          store_matrix(g, C(0.0), C(1.0), C(1.0), C(0.0));
          return;
        }
      }
      const double c = std::cos(params[0] / 2.0);
      const double s = std::sin(params[0] / 2.0);
      store_matrix(g, C(c, 0.0), -std::polar(1.0, params[2]) * s,
                   std::polar(1.0, params[1]) * s,
                   std::polar(1.0, params[1] + params[2]) * c);
      return;
    }
    case GateType::H:
      g.coeff[0] = static_cast<float>(1.0 / std::sqrt(2.0));  // half_c；half_s 未用保持 0
      return;
    case GateType::RX:
    case GateType::RY:
      g.coeff[0] = static_cast<float>(std::cos(params[0] / 2.0));  // half_c
      g.coeff[1] = static_cast<float>(std::sin(params[0] / 2.0));  // half_s
      return;
    case GateType::RZ: {
      const C lo = std::polar(1.0, -params[0] / 2.0);
      const C hi = std::polar(1.0, params[0] / 2.0);
      g.coeff[0] = static_cast<float>(lo.real());
      g.coeff[1] = static_cast<float>(lo.imag());
      g.coeff[2] = static_cast<float>(hi.real());
      g.coeff[3] = static_cast<float>(hi.imag());
      return;
    }
    case GateType::Z:
      g.coeff[0] = static_cast<float>(-1.0);
      return;
    case GateType::S:
      g.coeff[1] = static_cast<float>(1.0);
      return;
    case GateType::SDG:
      g.coeff[1] = static_cast<float>(-1.0);
      return;
    case GateType::T:
    case GateType::TDG:
    case GateType::P: {
      const double angle = g.type == GateType::P ? params[0] :
                           g.type == GateType::T ? frontend::kPi / 4 : -frontend::kPi / 4;
      const C factor = std::polar(1.0, angle);
      g.coeff[0] = static_cast<float>(factor.real());
      g.coeff[1] = static_cast<float>(factor.imag());
      return;
    }
  }
  throw_invalid("unknown gate type (enum value " +
                              std::to_string(static_cast<unsigned>(g.type)) + ")");
}

void check_operand(std::uint32_t q, std::uint64_t mask, std::size_t dim, const char* which) {
  if (q >= 64) {
    throw_invalid(std::string("prepared gate ") + which +
                                " qubit index must be < 64 (got " + std::to_string(q) + ")");
  }
  if (mask != (std::uint64_t{1} << q)) {
    throw_invalid(std::string("prepared gate ") + which +
                                " mask is inconsistent with its qubit index");
  }
  if (mask >= dim) {
    throw_invalid(std::string("prepared gate ") + which +
                                " qubit index is out of range for dim");
  }
}

}  // namespace

GatePreparer::GatePreparer(std::uint32_t num_local_qubits) : width_(num_local_qubits) {
  if (num_local_qubits >= 64) {
    throw_invalid("prepare_gates requires num_local_qubits < 64 (got " +
                                std::to_string(num_local_qubits) + ")");
  }
}

void GatePreparer::append(std::vector<PreparedGate>& out, const GateOp& op) const {
  frontend::check_gate_op(op, width_);
  if (op.type == GateType::I) return;
  auto& gate = out.emplace_back();
  gate.type = op.type;
  gate.q0 = op.qubits[0];
  gate.mask0 = std::uint64_t{1} << gate.q0;
  if (op.qubits.size() == 2) {
    gate.q1 = op.qubits[1];
    gate.mask1 = std::uint64_t{1} << gate.q1;
  }
  fill_coefficients(gate, op.params);
}

std::vector<PreparedGate> prepare_gates(const std::vector<GateOp>& gates,
                                        std::uint32_t num_local_qubits) {
  const GatePreparer prepare(num_local_qubits);
  std::vector<PreparedGate> prepared;
  prepared.reserve(gates.size());
  for (const auto& op : gates) prepare.append(prepared, op);
  return prepared;
}

void check_apply_args(const void* amps, std::size_t dim, const PreparedGate* gates,
                      std::size_t count) {
  if (count == 0) {
    return;  // 空序列为合法 no-op，不做 dim/指针校验
  }
  if (amps == nullptr) {
    throw_invalid("apply_gates requires a non-null amplitude buffer");
  }
  if (gates == nullptr) {
    throw_invalid("apply_gates requires a non-null gate array");
  }
  if (dim == 0 || (dim & (dim - 1)) != 0) {
    throw_invalid("apply_gates requires dim to be a power of two (got " +
                                std::to_string(dim) + ")");
  }
  if (dim > std::numeric_limits<std::size_t>::max() / (2 * sizeof(float))) {
    throw_invalid("dim overflows addressable amplitude bytes");
  }
  for (std::size_t i = 0; i < count; ++i) {
    const PreparedGate& g = gates[i];
    const unsigned arity = frontend::gate_spec(g.type).arity;
    if (g.workspace_scale) {
      if (g.type != GateType::I || g.mask0 || g.mask1)
        throw_invalid("workspace scale cannot have gate operands");
      continue;
    }
    if (g.type == GateType::I) {
      throw_invalid("prepared gates must not contain I (prepare_gates elides it)");
    }
    check_operand(g.q0, g.mask0, dim, "first");
    if (arity == 2) {
      check_operand(g.q1, g.mask1, dim, "second");
      if (g.q0 == g.q1) {
        throw_invalid("two-qubit gate operands must differ");
      }
    }
  }
}

}  // namespace compqsim
