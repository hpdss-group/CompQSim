// prepare_gates / check_apply_args 实现（契约见 backend/executor.hpp）。
#include "backend/executor.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>

#include "core/types.hpp"
#include "frontend/gate_catalog.hpp"

namespace compqsim {
namespace {

// -std=c++17 严格模式下 <cmath> 不保证提供 M_PI，自带常量（与测试侧参考一致）。
constexpr double kPi = 3.14159265358979323846;

// 公共振幅与独立参考保留 FP64；设备态为 FP32，两者交接必须显式转换。
static_assert(sizeof(Amplitude) == 16, "Amplitude must be 16 bytes (re + im doubles)");
static_assert(sizeof(StateAmplitude) == 8, "StateAmplitude must be 8 bytes (re + im floats)");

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
    case GateType::RZ:
      g.coeff[0] = static_cast<float>(std::polar(1.0, -params[0] / 2.0).real());  // lo re
      g.coeff[1] = static_cast<float>(std::polar(1.0, -params[0] / 2.0).imag());  // lo im
      g.coeff[2] = static_cast<float>(std::polar(1.0, params[0] / 2.0).real());   // hi re
      g.coeff[3] = static_cast<float>(std::polar(1.0, params[0] / 2.0).imag());   // hi im
      return;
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
      g.coeff[0] = static_cast<float>(std::polar(1.0, kPi / 4).real());
      g.coeff[1] = static_cast<float>(std::polar(1.0, kPi / 4).imag());
      return;
    case GateType::TDG:
      g.coeff[0] = static_cast<float>(std::polar(1.0, -kPi / 4).real());
      g.coeff[1] = static_cast<float>(std::polar(1.0, -kPi / 4).imag());
      return;
    case GateType::P:
      g.coeff[0] = static_cast<float>(std::polar(1.0, params[0]).real());
      g.coeff[1] = static_cast<float>(std::polar(1.0, params[0]).imag());
      return;
  }
  throw std::invalid_argument("compqsim: unknown gate type (enum value " +
                              std::to_string(static_cast<unsigned>(g.type)) + ")");
}

void check_operand(std::uint32_t q, std::uint64_t mask, std::size_t dim, const char* which) {
  if (q >= 64) {
    throw std::invalid_argument(std::string("compqsim: prepared gate ") + which +
                                " qubit index must be < 64 (got " + std::to_string(q) + ")");
  }
  if (mask != (std::uint64_t{1} << q)) {
    throw std::invalid_argument(std::string("compqsim: prepared gate ") + which +
                                " mask is inconsistent with its qubit index");
  }
  if (mask >= dim) {
    throw std::invalid_argument(std::string("compqsim: prepared gate ") + which +
                                " qubit index is out of range for dim");
  }
}

}  // namespace

std::vector<PreparedGate> prepare_gates(const std::vector<GateOp>& gates,
                                        std::uint32_t num_local_qubits) {
  if (num_local_qubits >= 64) {
    throw std::invalid_argument("compqsim: prepare_gates requires num_local_qubits < 64 (got " +
                                std::to_string(num_local_qubits) + ")");
  }
  std::vector<PreparedGate> prepared;
  prepared.reserve(gates.size());
  for (const GateOp& op : gates) {
    frontend::check_gate_op(op, num_local_qubits);
    if (op.type == GateType::I) {
      continue;  // 恒等门在预处理阶段剔除，不进入执行序列
    }
    PreparedGate gate;
    gate.type = op.type;
    gate.q0 = op.qubits[0];
    gate.mask0 = std::uint64_t{1} << gate.q0;
    if (op.qubits.size() == 2) {
      gate.q1 = op.qubits[1];
      gate.mask1 = std::uint64_t{1} << gate.q1;
    }
    fill_coefficients(gate, op.params);
    prepared.push_back(gate);
  }
  return prepared;
}

void check_apply_args(const void* amps, std::size_t dim, const PreparedGate* gates,
                      std::size_t count) {
  if (count == 0) {
    return;  // 空序列为合法 no-op，不做 dim/指针校验
  }
  if (amps == nullptr) {
    throw std::invalid_argument("compqsim: apply_gates requires a non-null amplitude buffer");
  }
  if (gates == nullptr) {
    throw std::invalid_argument("compqsim: apply_gates requires a non-null gate array");
  }
  if (dim == 0 || (dim & (dim - 1)) != 0) {
    throw std::invalid_argument("compqsim: apply_gates requires dim to be a power of two (got " +
                                std::to_string(dim) + ")");
  }
  if (dim > std::numeric_limits<std::size_t>::max() / (2 * sizeof(float))) {
    throw std::invalid_argument("compqsim: dim overflows addressable amplitude bytes");
  }
  for (std::size_t i = 0; i < count; ++i) {
    const PreparedGate& g = gates[i];
    if (!frontend::gate_type_is_valid(g.type)) {
      throw std::invalid_argument("compqsim: unknown gate type (enum value " +
                                  std::to_string(static_cast<unsigned>(g.type)) + ")");
    }
    if (g.workspace_scale) {
      if (g.type != GateType::I || g.mask0 || g.mask1)
        throw std::invalid_argument("compqsim: workspace scale cannot have gate operands");
      continue;
    }
    if (g.type == GateType::I) {
      throw std::invalid_argument("compqsim: prepared gates must not contain I (prepare_gates elides it)");
    }
    const unsigned arity = frontend::gate_spec(g.type).arity;
    check_operand(g.q0, g.mask0, dim, "first");
    if (arity == 2) {
      check_operand(g.q1, g.mask1, dim, "second");
      if (g.q0 == g.q1) {
        throw std::invalid_argument("compqsim: two-qubit gate operands must differ");
      }
    }
  }
}

}  // namespace compqsim
