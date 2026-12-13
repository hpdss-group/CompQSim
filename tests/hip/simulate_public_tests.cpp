// 公共头 simulate() 端到端验收(仅公共头文件,正常链接 compqsim_hip)。
// 目的:证明工厂在正常链接下确实接通——直接调用 kernel 的测试无法发现
// “库已列出但符号未解析/仍是报错实现”这类链接问题。
// 覆盖:振幅(含 global_phase 恰乘一次)、概率、二范数、Z 期望、
// 批量振幅按块合并、查询统计与生命周期(结果在模拟后独立存活)。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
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

TEST_CASE("local RZ preserves absolute phase across multiple outer groups", "[simulate][public]") {
  // q4 is local. H on q5 and q6 forces more than one stage at this group size.
  // RZ(2*pi) contributes -1 even though P(2*pi) is the identity.
  auto circuit = CircuitBuilder(7).h(4).h(6).rz(0.8, 4).h(5).rz(2 * std::acos(-1.), 4)
                     .rz(-0.6, 6).u3(0., 0.5, -0.2, 4).rx(0., 4).p(0., 6).h(5).build();
  circuit.global_phase = 0.17;
  Options options;
  options.codec = "raw";
  options.block_qubits = 5;
  options.group_qubits = 6;
  auto result = compqsim::simulate(circuit, options);

  const std::vector<std::uint64_t> indices{0, 16, 64, 80};
  std::vector<C> expected;
  for (const auto i : indices) {
    const double angle = 0.17 + ((i & 16) ? 0.4 + 0.3 : -0.4) + ((i & 64) ? -0.3 : 0.3);
    expected.push_back(-std::polar(0.5, angle));
    CHECK(std::abs(result.amplitude(i) - expected.back()) <= compqsim::test::kFp32Short.atol);
  }
  compqsim::test::require_fp32_amplitudes_close(result.amplitudes(indices), expected);
}

TEST_CASE("public simulate z expectation on a product state", "[simulate][public]") {
  const Circuit circuit = CircuitBuilder(3).x(0).x(2).build();
  Options options;
  options.codec = "raw";
  auto result = compqsim::simulate(circuit, options);
  CHECK(std::abs(result.z_expectation({0}) + 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({1}) - 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({0, 2}) - 1.0) < 1e-12);
  CHECK(std::abs(result.z_expectation({0, 1}) + 1.0) < 1e-12);
}

TEST_CASE("result outlives the simulate call (lazy query resources)", "[simulate][public]") {
  Options raw;
  raw.codec = "raw";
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

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("native storage summary reflects certified compression and exact fallback",
          "[simulate][public][storage-summary]") {
  // Only a 16-bit interleaved block can enter the certified single-rank path.
  // Keep the expected route independent of the returned storage summary.
  const auto enabled = [](const char* name) {
    const auto* value = std::getenv(name);
    return value && std::string_view(value) == "1";
  };
  const bool certified = enabled("COMPQSIM_UNIFIED_CERTIFIED_COMMIT");
  // A batch needs at least four slots. Exercise four active blocks and four zeros.
  constexpr std::size_t half = 1u << 18;
  CircuitBuilder builder(19);
  for (unsigned q = 0; q < 18; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  std::vector<std::uint64_t> indices(2 * half);
  for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
  for (const auto strategy : {compqsim::FidelityStrategy::kTriangle, compqsim::FidelityStrategy::kRss}) {
    for (const auto layout : {compqsim::FidelityLayout::kInterleaved, compqsim::FidelityLayout::kPlanar}) {
      Options options;
      options.codec = "native";
      options.fidelity_strategy = strategy;
      options.fidelity_layout = layout;
      options.block_qubits = 16;
      options.group_qubits = 19;
      auto result = compqsim::simulate(circuit, options);
      const auto values = result.amplitudes(indices);
      REQUIRE(values.size() == indices.size());
      const auto summary = result.storage_summary();
      CHECK(summary.raw_state_bytes == indices.size() * 8);
      CHECK(summary.block_count == 8);
      CHECK(summary.planar_blocks == 0);
      CHECK(summary.native_planes + summary.raw_planes + summary.zero_planes == 0);
      const auto framed = summary.payload_bytes + 8 * 21 + summary.state_metadata_bytes;
      if (certified && layout == compqsim::FidelityLayout::kInterleaved) {
        CHECK(summary.raw_blocks == 0);
        CHECK(summary.zero_blocks == 4);
        CHECK(summary.interleaved_blocks == 4);
        CHECK(summary.serialized_state_bytes < summary.raw_state_bytes);
        if (enabled("COMPQSIM_INDEX_TEMPLATE")) {
          // Constant templates have no parameter bytes. Exact symmetry can replace
          // two of them with owner references (owner, parity, local XOR, phase).
          const auto aliases = enabled("COMPQSIM_ORBIT_ALIAS") ? 2 : 0;
          CHECK(summary.serialized_state_bytes == framed + aliases * (8 + 8 + 4 + 1));
        }
      } else {
        CHECK(summary.raw_blocks == 8);
        CHECK(summary.zero_blocks + summary.interleaved_blocks == 0);
        CHECK(summary.payload_bytes == summary.raw_state_bytes);
        CHECK(summary.reconstruction_gain == 1.f);
        CHECK(summary.serialized_state_bytes == framed);
      }
      CHECK(summary.state_metadata_bytes == (summary.reconstruction_gain == 1.0f ? 0 : sizeof(float)));
      // Independent analytic reference: lower half amplitude 1/512, upper half zero.
      std::complex<long double> overlap{};
      for (std::size_t i = 0; i < half; ++i)
        overlap += std::complex<long double>(values[i].real(), values[i].imag()) / 512.0L;
      CHECK(1.0L - std::abs(1.0L - std::norm(overlap)) >= options.fidelity_target());
      CHECK(std::all_of(values.begin() + half, values.end(), [](C x) { return x == C{}; }));
      CHECK(result.amplitudes(indices) == values);
      CHECK(result.storage_summary().serialized_state_bytes == summary.serialized_state_bytes);
    }
  }
}
#endif
