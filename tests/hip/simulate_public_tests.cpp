// 公共头 simulate() 端到端验收(仅公共头文件,正常链接 compqsim_hip)。
// 目的:证明工厂在正常链接下确实接通——直接调用 kernel 的测试无法发现
// “库已列出但符号未解析/仍是报错实现”这类链接问题。
// 覆盖:振幅(含 global_phase 恰乘一次)、概率、二范数、Z 期望、
// 批量振幅按块合并、查询统计与生命周期(结果在模拟后独立存活)。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/result.hpp>
#include <compqsim/simulator.hpp>

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using C = std::complex<double>;

TEST_CASE("public simulate runs bell end to end", "[simulate][public]") {
  const Circuit circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();
  const Options options;  // 默认:raw、b=min(n,16)、g=min(n,22)
  auto result = compqsim::simulate(circuit, options);

  const double inv_sqrt2 = std::sqrt(0.5);
  REQUIRE(result.num_qubits() == 2);
  CHECK(std::abs(result.amplitude(0) - C(inv_sqrt2, 0.0)) < 1e-12);
  CHECK(std::abs(result.amplitude(3) - C(inv_sqrt2, 0.0)) < 1e-12);
  CHECK(std::abs(result.amplitude(1)) < 1e-12);
  CHECK(std::abs(result.amplitude(2)) < 1e-12);

  // 概率与范数不受 global_phase 影响。
  CHECK(std::abs(result.probability(0) - 0.5) < 1e-12);
  CHECK(std::abs(result.probability(3) - 0.5) < 1e-12);
  CHECK(std::abs(result.norm() - 1.0) < 1e-12);

  // Bell 态上 ⟨Z_q⟩ = 0。
  CHECK(std::abs(result.z_expectation({0})) < 1e-12);
  CHECK(std::abs(result.z_expectation({0, 1}) - 1.0) < 1e-12);  // |00> 与 |11> 的 ZZ 均为 +1

  // 批量振幅:返回顺序与输入一致。
  const std::vector<C> batch =
      result.amplitudes({3, 0, 1});
  REQUIRE(batch.size() == 3);
  CHECK(std::abs(batch[0] - C(inv_sqrt2, 0.0)) < 1e-12);
  CHECK(std::abs(batch[1] - C(inv_sqrt2, 0.0)) < 1e-12);
  CHECK(std::abs(batch[2]) < 1e-12);

#if COMPQSIM_PROFILING
  CHECK(result.stats().stages >= 1);
#endif
}

TEST_CASE("public simulate runs identity-only circuits with barriers", "[simulate][public]") {
  // 全 I 门 + barrier 是合法输入:空计划 + barrier 无执行语义,
  // 端到端保持 |0..0> 而非报错(自 unit/simulate_tests 迁入 —— 该用例
  // 调用真实 simulate,属 E2E 而非 unit;CPU-only 构建的 stub 负例留在原处)。
  const Circuit circuit = CircuitBuilder(2).id(0).barrier({0, 1}).id(1).build();
  const Options options;
  auto result = compqsim::simulate(circuit, options);

  REQUIRE(result.num_qubits() == 2);
  CHECK(std::abs(result.amplitude(0) - C(1.0, 0.0)) < 1e-12);
  CHECK(std::abs(result.amplitude(3)) < 1e-12);
  CHECK(std::abs(result.norm() - 1.0) < 1e-12);
}

TEST_CASE("public simulate applies global phase exactly once", "[simulate][public]") {
  Circuit circuit = CircuitBuilder(2).h(0).build();
  circuit.global_phase = 0.5;  // 程序化设置;QASM 无法表达
  const Options options;
  auto result = compqsim::simulate(circuit, options);

  const C phase = std::polar(1.0, 0.5);
  const double inv_sqrt2 = std::sqrt(0.5);
  CHECK(std::abs(result.amplitude(0) - inv_sqrt2 * phase) < 1e-12);
  CHECK(std::abs(result.amplitude(1) - inv_sqrt2 * phase) < 1e-12);
  // 概率不走相位路径。
  CHECK(std::abs(result.probability(0) - 0.5) < 1e-12);
}

TEST_CASE("public simulate z expectation on a product state", "[simulate][public]") {
  const Circuit circuit = CircuitBuilder(3).x(0).x(2).build();
  const Options options;
  auto result = compqsim::simulate(circuit, options);
  CHECK(std::abs(result.z_expectation({0}) + 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({1}) - 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({0, 2}) - 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({0, 1}) + 1.0) < 1e-12);
}

TEST_CASE("result outlives the simulate call (lazy query resources)", "[simulate][public]") {
  auto result = compqsim::simulate(CircuitBuilder(2).h(0).cnot(0, 1).build(), Options{});
  // 查询发生在模拟返回之后;结果拥有最终编码状态与自有解码资源。
  CHECK(std::abs(result.norm() - 1.0) < 1e-12);
  CHECK(std::abs(result.amplitude(3).real() - std::sqrt(0.5)) < 1e-12);
}

TEST_CASE("blocked options produce identical raw results across splits", "[simulate][public]") {
  const Circuit circuit = CircuitBuilder(6)
                              .h(0)
                              .cnot(0, 4)
                              .t(2)
                              .swap(1, 5)
                              .rz(0.9, 3)
                              .build();

  Options dense;
  dense.block_qubits = 6;
  dense.group_qubits = 6;
  Options blocked;
  blocked.block_qubits = 2;
  blocked.group_qubits = 4;

  auto r_dense = compqsim::simulate(circuit, dense);
  auto r_blocked = compqsim::simulate(circuit, blocked);
  const std::vector<std::uint64_t> all = {0, 1, 5, 17, 40, 63};
  const std::vector<C> a = r_dense.amplitudes(all);
  const std::vector<C> b = r_blocked.amplitudes(all);
  for (std::size_t i = 0; i < all.size(); ++i) {
    CHECK(std::abs(a[i] - b[i]) < 1e-12);
  }
}
