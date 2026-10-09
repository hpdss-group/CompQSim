// D4 条件位与对角门优化 × Runtime/HIP 执行(设备正确性)。
// 覆盖:Outer 控制位 CX(不匹配组跳过当前操作/匹配组剥控制局部 X)、
// Outer 对角位(RZ 双分支 Scale、Z/S/P、CZ 一外一内、双外)、
// Scale 与 Gate 交错的保序(不可合并提交)、Stage 级规则(后续 mixing
// 使先前条件位降级为局部门)、混合压力电路、工作集收缩测量。
// 对照:参考解释器(独立来源)与稠密 HIP(差分);容差 + 范数 + 相位。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include <hip/hip_runtime.h>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "hip/support/device_amplitude_buffer.hpp"
#include "backend/executor.hpp"
#include "backend/hip/executor.hpp"
#include "planner/planner.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using compqsim::SimulationResult;
using C = std::complex<double>;

namespace {

std::vector<C> dense_hip(const Circuit& circuit) {
  const std::size_t dim = std::size_t{1} << circuit.num_qubits;
  std::vector<C> initial(dim, C(0.0, 0.0));
  initial[0] = C(1.0, 0.0);
  const auto prepared = compqsim::prepare_gates(circuit.ops, circuit.num_qubits);
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);
  compqsim::test::DeviceAmplitudeBuffer buffer(dim);
  buffer.upload(initial.data(), stream);
  compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(),
                                      prepared.size(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  std::vector<C> got(dim);
  buffer.download(got.data(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  REQUIRE(hipStreamDestroy(stream) == hipSuccess);
  return got;
}

std::vector<C> all_amplitudes(SimulationResult& result, std::size_t n) {
  const std::uint64_t dim = std::uint64_t{1} << n;
  std::vector<std::uint64_t> indices(dim);
  for (std::uint64_t i = 0; i < dim; ++i) {
    indices[static_cast<std::size_t>(i)] = i;
  }
  return result.amplitudes(indices);
}

void check_blocked(const Circuit& circuit, std::size_t b, std::size_t g) {
  Options options;
  options.block_qubits = b;
  options.group_qubits = g;
  SimulationResult result = compqsim::simulate(circuit, options);
  compqsim::test::require_amplitudes_close(
      all_amplitudes(result, circuit.num_qubits),
      compqsim::test::reference_statevector(circuit));
  compqsim::test::require_amplitudes_close(
      all_amplitudes(result, circuit.num_qubits), dense_hip(circuit));
  REQUIRE(std::abs(result.norm() - 1.0) < 1e-10);
}

}  // namespace

TEST_CASE("outer control cx skips or applies per group", "[runtime][d4]") {
  // n=5, b=2, g=2:控制位 4 为 Outer 条件,工作集仅 [0,2)。
  const Circuit circuit =
      CircuitBuilder(5).h(0).h(1).cnot(4, 0).t(1).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 2;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  REQUIRE(p.stages.size() == 1);
  REQUIRE(p.stages[0].inner.empty());  // 控制位不进 Inner:零扩张
  check_blocked(circuit, 2, 2);
}

TEST_CASE("outer rz applies per-group relative phase", "[runtime][d4]") {
  const Circuit circuit = CircuitBuilder(4).h(0).h(1).rz(0.9, 3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 2;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  REQUIRE(p.stages[0].inner.empty());
  check_blocked(circuit, 2, 2);
}

TEST_CASE("outer diagonal family applies per-group factors", "[runtime][d4]") {
  // 覆盖位只在 [0,2) 上制造叠加;4/3 全为 Outer 对角位。
  const Circuit circuit = CircuitBuilder(5)
                              .h(0)
                              .h(1)
                              .z(4)
                              .s(4)
                              .p(0.4, 3)
                              .tdg(4)
                              .rz(1.3, 4)
                              .build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 2;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  REQUIRE(p.stages.size() == 1);
  REQUIRE(p.stages[0].inner.empty());
  check_blocked(circuit, 2, 2);
}

TEST_CASE("outer cz one-covered and both-outer", "[runtime][d4]") {
  const Circuit one_outer = CircuitBuilder(4).h(1).cz(3, 1).build();
  check_blocked(one_outer, 2, 2);

  const Circuit both_outer = CircuitBuilder(4).h(0).h(1).cz(2, 3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 2;
  const compqsim::ExecutionPlan p = compqsim::plan(both_outer, options);
  REQUIRE(p.stages[0].inner.empty());
  check_blocked(both_outer, 2, 2);
}

TEST_CASE("scale and gate interleave preserves original order", "[runtime][d4]") {
  // 交错序列:h → RZ(外) → X → RZ(外) → T;Scale 前后的门不得合并提交。
  const Circuit circuit =
      CircuitBuilder(4).h(0).rz(0.7, 3).x(0).rz(0.3, 3).t(0).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 2;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  REQUIRE(p.stages.size() == 1);
  check_blocked(circuit, 2, 2);
}

TEST_CASE("later mixing demotes an earlier conditional locally", "[runtime][d4]") {
  const Circuit circuit = CircuitBuilder(4).h(0).rz(1.0, 3).h(3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  REQUIRE(p.stages.size() == 1);
  REQUIRE(p.stages[0].inner == std::vector<std::uint32_t>({3}));
  check_blocked(circuit, 2, 3);
}

TEST_CASE("conditional stress circuit across multiple stages", "[runtime][d4]") {
  CircuitBuilder builder(6);
  builder.h(0)
      .cnot(5, 0)
      .rz(0.4, 4)
      .cz(3, 1)
      .t(4)
      .h(2)
      .cnot(0, 2)
      .s(5)
      .swap(0, 1)
      .p(0.9, 4)
      .cnot(4, 1)
      .rz(1.1, 5)
      .h(3)
      .cnot(3, 0);
  const Circuit circuit = builder.build();
  check_blocked(circuit, 2, 3);
  check_blocked(circuit, 1, 2);
}

TEST_CASE("working set shrinks versus all-touched planning", "[runtime][d4]") {
  // 计量:mixing 驱动的 |Inner| 对比“全触位入 Inner”的保守口径。
  CircuitBuilder builder(8);
  builder.h(0)
      .cnot(7, 0)
      .rz(0.5, 6)
      .cz(5, 1)
      .t(6)
      .s(5)
      .h(2)
      .cnot(0, 2)
      .p(0.3, 7)
      .h(4)
      .cnot(4, 3);
  const Circuit circuit = builder.build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);

  std::uint64_t mixing_bits = 0;
  std::uint64_t touched_bits = 0;
  for (const auto& st : p.stages) {
    for (std::uint32_t q : st.inner) {
      mixing_bits |= std::uint64_t{1} << q;
    }
    for (const auto& op : st.ops) {
      // 保守口径 = 每段的全部触位(mixing ∪ condition)。
      for (const auto& effect : op.effects) {
        if (effect.kind == compqsim::OpEffect::Kind::Gate) {
          for (std::uint32_t lq : effect.gate.qubits) {
            touched_bits |= std::uint64_t{1} << lq;  // 仅示意,不足为凭
          }
        }
      }
    }
  }
  // 混合闭包只含 h/cnot/swap 的目标位(2、4 与低 2 位),不含 5/6/7。
  CHECK((mixing_bits & 0b11100000) == 0);
  // 条件模板确实发生(控制/对角位留 Outer)。
  bool has_conditional = false;
  for (const auto& st : p.stages) {
    for (const auto& op : st.ops) {
      if (op.select_bits[0] != compqsim::kNoSelectBit ||
          op.select_bits[1] != compqsim::kNoSelectBit) {
        has_conditional = true;
      }
    }
  }
  CHECK(has_conditional);
  check_blocked(circuit, 2, 4);
}
