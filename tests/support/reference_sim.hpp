// 测试侧独立 FP64 参考解释器：只依赖 Circuit 公共结构，不调用生产门表、
// 矩阵或位映射辅助函数（自带 switch 与位运算），用于与解析金值、冻结
// 参考态向量做全振幅对照。位序约定 i = Σ(q_k * 2^k)，q0 为最低有效位；
// 返回末尾测量前的态并应用 global_phase；readout 只记录不改变态。
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compqsim/circuit.hpp"

namespace compqsim::test {

// -std=c++17 严格模式下 <cmath> 不保证提供 M_PI，自带常量。
inline constexpr double kRefPi = 3.14159265358979323846;

namespace ref_detail {

inline bool bit_set(std::size_t index, std::uint32_t qubit) {
  return ((index >> qubit) & std::size_t{1}) != 0;
}

// 对单个 qubit 施加 2x2 复矩阵 [[m00, m01], [m10, m11]]。
inline void apply_1q(std::vector<std::complex<double>>& amps, std::uint32_t qubit,
                     std::complex<double> m00, std::complex<double> m01,
                     std::complex<double> m10, std::complex<double> m11) {
  const std::size_t mask = std::size_t{1} << qubit;
  #pragma omp parallel for schedule(static) if(amps.size() >= (std::size_t{1} << 12))
  for (std::size_t i = 0; i < amps.size(); ++i) {
    if ((i & mask) != 0) {
      continue;  // 每对 (i, j=i|mask) 只在低位分支处理一次
    }
    const std::size_t j = i | mask;
    const std::complex<double> a = amps[i];
    const std::complex<double> b = amps[j];
    amps[i] = m00 * a + m01 * b;
    amps[j] = m10 * a + m11 * b;
  }
}

inline void apply_reference_gate(std::vector<std::complex<double>>& amps, const GateOp& op) {
  using C = std::complex<double>;
  const std::uint32_t q0 = op.qubits[0];
  switch (op.type) {
    case GateType::I:
      return;
    case GateType::X:
      apply_1q(amps, q0, C(0, 0), C(1, 0), C(1, 0), C(0, 0));
      return;
    case GateType::Y:
      apply_1q(amps, q0, C(0, 0), C(0, -1), C(0, 1), C(0, 0));
      return;
    case GateType::Z:
      apply_1q(amps, q0, C(1, 0), C(0, 0), C(0, 0), C(-1, 0));
      return;
    case GateType::H: {
      const double s = 1.0 / std::sqrt(2.0);
      apply_1q(amps, q0, C(s, 0), C(s, 0), C(s, 0), C(-s, 0));
      return;
    }
    case GateType::S:
      apply_1q(amps, q0, C(1, 0), C(0, 0), C(0, 0), C(0, 1));
      return;
    case GateType::SDG:
      apply_1q(amps, q0, C(1, 0), C(0, 0), C(0, 0), C(0, -1));
      return;
    case GateType::T:
      apply_1q(amps, q0, C(1, 0), C(0, 0), C(0, 0), std::polar(1.0, kRefPi / 4));
      return;
    case GateType::TDG:
      apply_1q(amps, q0, C(1, 0), C(0, 0), C(0, 0), std::polar(1.0, -kRefPi / 4));
      return;
    case GateType::RX: {
      const double c = std::cos(op.params[0] / 2.0);
      const double s = std::sin(op.params[0] / 2.0);
      apply_1q(amps, q0, C(c, 0), C(0, -s), C(0, -s), C(c, 0));
      return;
    }
    case GateType::RY: {
      const double c = std::cos(op.params[0] / 2.0);
      const double s = std::sin(op.params[0] / 2.0);
      apply_1q(amps, q0, C(c, 0), C(-s, 0), C(s, 0), C(c, 0));
      return;
    }
    case GateType::RZ:
      apply_1q(amps, q0, std::polar(1.0, -op.params[0] / 2.0), C(0, 0), C(0, 0),
               std::polar(1.0, op.params[0] / 2.0));
      return;
    case GateType::P:
      apply_1q(amps, q0, C(1, 0), C(0, 0), C(0, 0), std::polar(1.0, op.params[0]));
      return;
    case GateType::U3: {
      const double c = std::cos(op.params[0] / 2.0);
      const double s = std::sin(op.params[0] / 2.0);
      apply_1q(amps, q0, C(c, 0), -std::polar(1.0, op.params[2]) * s,
               std::polar(1.0, op.params[1]) * s,
               std::polar(1.0, op.params[1] + op.params[2]) * c);
      return;
    }
    case GateType::CX: {
      const std::uint32_t control = op.qubits[0];
      const std::uint32_t target = op.qubits[1];
      const std::size_t target_mask = std::size_t{1} << target;
      #pragma omp parallel for schedule(static) if(amps.size() >= (std::size_t{1} << 12))
      for (std::size_t i = 0; i < amps.size(); ++i) {
        if (bit_set(i, control) && !bit_set(i, target)) {
          std::swap(amps[i], amps[i | target_mask]);
        }
      }
      return;
    }
    case GateType::CZ: {
      const std::uint32_t other = op.qubits[1];
      #pragma omp parallel for schedule(static) if(amps.size() >= (std::size_t{1} << 12))
      for (std::size_t i = 0; i < amps.size(); ++i) {
        if (bit_set(i, q0) && bit_set(i, other)) {
          amps[i] = -amps[i];
        }
      }
      return;
    }
    case GateType::SWAP: {
      const std::uint32_t other = op.qubits[1];
      const std::size_t flip = (std::size_t{1} << q0) | (std::size_t{1} << other);
      #pragma omp parallel for schedule(static) if(amps.size() >= (std::size_t{1} << 12))
      for (std::size_t i = 0; i < amps.size(); ++i) {
        if (bit_set(i, q0) && !bit_set(i, other)) {
          std::swap(amps[i], amps[i ^ flip]);
        }
      }
      return;
    }
  }
  throw std::logic_error("reference_statevector: unhandled gate type");
}

}  // namespace ref_detail

// 尺寸防护常量：单线程测试参考，P1 执行层交叉验证需要到 20 qubit；
// 仍保持硬上限（分配前抛 std::logic_error），超出一律拒绝。
inline constexpr unsigned kRefMaxQubits = 20;

inline void ref_check_qubits(std::size_t num_qubits) {
  if (num_qubits > kRefMaxQubits) {
    throw std::logic_error("reference_statevector: supports at most " +
                           std::to_string(kRefMaxQubits) + " qubits (got " +
                           std::to_string(num_qubits) + ")");
  }
}

// Benchmark-scale extension limits (used via compqsim::large_reference in
// benchmark/circuit/reference_large.hpp, which is now a thin wrapper over
// this implementation). Gate formulas and per-amplitude evaluation order are
// identical at both scales; only the extent/budget policy differs.
inline constexpr unsigned kLargeRefMaxQubits = 32;
inline constexpr std::uint64_t kDefaultMaxStateBytes = std::uint64_t{4} << 30;

inline std::uint64_t checked_state_bytes(std::size_t num_qubits,
                                         unsigned max_qubits = kLargeRefMaxQubits) {
  static_assert(sizeof(std::complex<double>) == 16,
                "large reference requires packed FP64 complex amplitudes");
  if (num_qubits > max_qubits || num_qubits >= std::numeric_limits<std::size_t>::digits)
    throw std::invalid_argument("large reference requires <=" + std::to_string(max_qubits) +
                                " qubits and a wide enough size_t");
  const std::uint64_t amplitudes = std::uint64_t{1} << num_qubits;
  if (amplitudes > std::numeric_limits<std::size_t>::max() / sizeof(std::complex<double>) ||
      amplitudes > std::vector<std::complex<double>>{}.max_size())
    throw std::length_error("large reference state is not addressable on this platform");
  return amplitudes * sizeof(std::complex<double>);
}

namespace ref_detail {

inline void run_reference_gates(std::vector<std::complex<double>>& amps, const Circuit& circuit) {
  for (const GateOp& op : circuit.ops) {
    apply_reference_gate(amps, op);
  }
  if (circuit.global_phase != 0.0) {
    const std::complex<double> factor = std::polar(1.0, circuit.global_phase);
    #pragma omp parallel for schedule(static) if(amps.size() >= (std::size_t{1} << 12))
    for (std::size_t i = 0; i < amps.size(); ++i) {
      amps[i] *= factor;
    }
  }
}

}  // namespace ref_detail

// 返回电路的完整复振幅（末尾测量前、应用 global_phase 后），自 |0...0> 起。
inline std::vector<std::complex<double>> reference_statevector(const Circuit& circuit) {
  ref_check_qubits(circuit.num_qubits);
  const std::size_t dim = std::size_t{1} << circuit.num_qubits;
  std::vector<std::complex<double>> amps(dim, std::complex<double>(0.0, 0.0));
  amps[0] = std::complex<double>(1.0, 0.0);
  ref_detail::run_reference_gates(amps, circuit);
  return amps;
}

// 同上，但以调用方给定的初态出发（executor 测试用随机复初态做交叉验证；
// 初态尺寸必须等于 2^num_qubits）。解释器数学与索引实现保持不变。
inline std::vector<std::complex<double>> reference_statevector(
    const Circuit& circuit, const std::vector<std::complex<double>>& initial) {
  ref_check_qubits(circuit.num_qubits);
  const std::size_t dim = std::size_t{1} << circuit.num_qubits;
  if (initial.size() != dim) {
    throw std::invalid_argument("reference_statevector: initial state size must equal 2^num_qubits");
  }
  std::vector<std::complex<double>> amps = initial;
  ref_detail::run_reference_gates(amps, circuit);
  return amps;
}

// 大规模配置（benchmark 冻结电路导出）：高度上限与字节预算显式参数化，
// 超限在分配前抛错（invalid_argument 超高度、length_error 超预算）。
inline std::vector<std::complex<double>> reference_statevector(
    const Circuit& circuit, std::uint64_t max_state_bytes,
    unsigned max_qubits = kLargeRefMaxQubits) {
  const auto required = checked_state_bytes(circuit.num_qubits, max_qubits);
  if (required > max_state_bytes)
    throw std::length_error("large reference exceeds explicit --max-state-bytes budget");
  const std::size_t dim = std::size_t{1} << circuit.num_qubits;
  std::vector<std::complex<double>> amps(dim, std::complex<double>(0.0, 0.0));
  amps[0] = std::complex<double>(1.0, 0.0);
  ref_detail::run_reference_gates(amps, circuit);
  return amps;
}

}  // namespace compqsim::test
