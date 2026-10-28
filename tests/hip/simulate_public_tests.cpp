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
#include <stdexcept>
#include <utility>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/result.hpp>
#include <compqsim/simulator.hpp>

#include "support/amplitude_checks.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using C = std::complex<double>;

TEST_CASE("public simulate runs bell end to end", "[simulate][public]") {
  const Circuit circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();
  Options options;  // 显式 Raw；默认 b=min(n,16)、g=min(n,22)
  options.codec = "raw";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  auto result = compqsim::simulate(circuit, options);

  const double inv_sqrt2 = std::sqrt(0.5);
  REQUIRE(result.num_qubits() == 2);
  CHECK(std::abs(result.amplitude(0) - C(inv_sqrt2, 0.0)) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.amplitude(3) - C(inv_sqrt2, 0.0)) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.amplitude(1)) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.amplitude(2)) <= compqsim::test::kFp32Short.atol);

  compqsim::test::require_fp32_amplitudes_close(
      result.amplitudes({0, 1, 2, 3}),
      {C(inv_sqrt2, 0.0), C(0.0, 0.0), C(0.0, 0.0), C(inv_sqrt2, 0.0)});

  // 概率与范数不受 global_phase 影响。
  CHECK(std::abs(result.probability(0) - 0.5) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.probability(3) - 0.5) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.atol);

  // Bell 态上 ⟨Z_q⟩ = 0。
  CHECK(std::abs(result.z_expectation({0})) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.z_expectation({0, 1}) - 1.0) <= compqsim::test::kFp32Short.atol);  // |00> 与 |11> 的 ZZ 均为 +1

  // 批量振幅:返回顺序与输入一致。
  const std::vector<C> batch =
      result.amplitudes({3, 0, 1});
  REQUIRE(batch.size() == 3);
  CHECK(std::abs(batch[0] - C(inv_sqrt2, 0.0)) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(batch[1] - C(inv_sqrt2, 0.0)) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(batch[2]) <= compqsim::test::kFp32Short.atol);

#if COMPQSIM_PROFILING
  CHECK(result.stats().stages >= 1);
#endif
}

TEST_CASE("public simulate runs identity-only circuits with barriers", "[simulate][public]") {
  // 全 I 门 + barrier 是合法输入:空计划 + barrier 无执行语义,
  // 端到端保持 |0..0> 而非报错(自 unit/simulate_tests 迁入 —— 该用例
  // 调用真实 simulate,属 E2E 而非 unit;CPU-only 构建的 stub 负例留在原处)。
  const Circuit circuit = CircuitBuilder(2).id(0).barrier({0, 1}).id(1).build();
  Options options;
  options.codec = "raw";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  auto result = compqsim::simulate(circuit, options);

  REQUIRE(result.num_qubits() == 2);
  CHECK(std::abs(result.amplitude(0) - C(1.0, 0.0)) < 1e-12);
  CHECK(std::abs(result.amplitude(3)) < 1e-12);
  CHECK(std::abs(result.norm() - 1.0) < 1e-12);
}

TEST_CASE("public simulate applies global phase exactly once", "[simulate][public]") {
  Circuit circuit = CircuitBuilder(2).h(0).build();
  circuit.global_phase = 0.5;  // 程序化设置;QASM 无法表达
  Options options;
  options.codec = "raw";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  auto result = compqsim::simulate(circuit, options);

  const C phase = std::polar(1.0, 0.5);
  const double inv_sqrt2 = std::sqrt(0.5);
  CHECK(std::abs(result.amplitude(0) - inv_sqrt2 * phase) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.amplitude(1) - inv_sqrt2 * phase) <= compqsim::test::kFp32Short.atol);
  compqsim::test::require_fp32_amplitudes_close(
      result.amplitudes({0, 1, 2, 3}),
      {inv_sqrt2 * phase, inv_sqrt2 * phase, C(0.0, 0.0), C(0.0, 0.0)});
  // 概率不走相位路径。
  CHECK(std::abs(result.probability(0) - 0.5) <= compqsim::test::kFp32Short.atol);
}

TEST_CASE("public simulate z expectation on a product state", "[simulate][public]") {
  const Circuit circuit = CircuitBuilder(3).x(0).x(2).build();
  Options options;
  options.codec = "raw";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  auto result = compqsim::simulate(circuit, options);
  CHECK(std::abs(result.z_expectation({0}) + 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({1}) - 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({0, 2}) - 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({0, 1}) + 1.0) < 1e-12);
}

TEST_CASE("result outlives the simulate call (lazy query resources)", "[simulate][public]") {
  Options raw;
  raw.codec = "raw";
  raw.error_control = compqsim::ErrorControl::kAbsolute;
  auto result = compqsim::simulate(CircuitBuilder(2).h(0).cnot(0, 1).build(), raw);
  // 查询发生在模拟返回之后;结果拥有最终编码状态与自有解码资源。
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.amplitude(3).real() - std::sqrt(0.5)) <= compqsim::test::kFp32Short.atol);
}

TEST_CASE("final storage summary includes Raw block headers without changing results",
          "[simulate][public][storage-summary]") {
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 3;
  auto result = compqsim::simulate(CircuitBuilder(4).h(0).rx(.37, 3).build(), options);
  const auto before = result.storage_summary();
  // Four FP32 blocks, each with its 21-byte v2 block envelope. No MPI batch
  // framing, allocator capacity or decoder buffers belong in this number.
  CHECK(before.raw_state_bytes == 16 * 8);
  CHECK(before.payload_bytes == 16 * 8);
  CHECK(before.serialized_state_bytes == 16 * 8 + 4 * 21);
  CHECK(before.block_count == 4);
  CHECK(before.raw_blocks == 4);
  CHECK(before.zero_blocks == 0);
  CHECK(before.planar_blocks == 0);
  CHECK(before.native_planes == 0);
  CHECK(before.raw_planes == 0);
  CHECK(before.zero_planes == 0);
  const auto values = result.amplitudes({0, 1, 8, 9});
  const auto after = result.storage_summary();
  CHECK(after.serialized_state_bytes == before.serialized_state_bytes);
  CHECK(after.payload_bytes == before.payload_bytes);
  CHECK(result.amplitudes({0, 1, 8, 9}) == values);
  auto moved = std::move(result);
  CHECK_THROWS_AS(result.storage_summary(), std::invalid_argument);
  CHECK(moved.storage_summary().serialized_state_bytes == before.serialized_state_bytes);
}

#if COMPQSIM_TESTS_WITH_HIPSZ
TEST_CASE("final storage summary counts retained native planes and zero blocks",
          "[simulate][public][storage-summary]") {
  CircuitBuilder builder(13);
  for (unsigned q = 0; q < 12; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "hipsz";
  options.hipsz_layout = compqsim::HipSZLayout::kPlanar;
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.abs_error_bound = 1e-6;
  options.block_qubits = 12;
  options.group_qubits = 12;
  Options raw_options = options;
  raw_options.codec = "raw";
  raw_options.abs_error_bound = 0;
  auto raw = compqsim::simulate(circuit, raw_options);
  auto result = compqsim::simulate(circuit, options);
  // The exact initialization and one actual encode stage are recorded. The
  // local ABS contract compares with that stage's FP32 input, including its
  // gate rounding; the ideal FP64 amplitude 1/64 is not that input.
  REQUIRE(raw.stats().encode_round_error_bounds.size() == 2);
  REQUIRE(result.stats().encode_round_error_bounds.size() == 2);
  const std::vector<std::uint64_t> indices{0, 4095, 4096, 8191};
  const auto before = result.amplitudes(indices);
  const auto summary = result.storage_summary();
  // Lower half: uniform real plane plus exact-zero imaginary plane. Upper
  // half: an exact whole-block zero marker, which still needs its envelope.
  CHECK(summary.raw_state_bytes == 8192 * 8);
  CHECK(summary.block_count == 2);
  CHECK(summary.raw_blocks == 0);
  CHECK(summary.zero_blocks == 1);
  CHECK(summary.planar_blocks == 1);
  CHECK(summary.interleaved_blocks == 0);
  CHECK(summary.native_planes == 1);
  CHECK(summary.raw_planes == 0);
  CHECK(summary.zero_planes == 1);
  CHECK(summary.payload_bytes > 0);
  CHECK(summary.serialized_state_bytes == summary.payload_bytes + 47 + 21);
  CHECK(summary.serialized_state_bytes < summary.raw_state_bytes);
  CHECK(result.amplitudes(indices) == before);
  const auto raw_values = raw.amplitudes(indices);
  REQUIRE(raw_values.size() == before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    CHECK(std::abs(before[i].real() - raw_values[i].real()) <= options.abs_error_bound);
    CHECK(std::abs(before[i].imag() - raw_values[i].imag()) <= options.abs_error_bound);
  }
  CHECK(before[2] == C(0, 0));
  CHECK(before[3] == C(0, 0));
}
#endif
