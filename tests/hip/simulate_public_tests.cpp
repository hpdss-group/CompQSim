// 公共头 simulate() 端到端验收(仅公共头文件,正常链接 compqsim_hip)。
// 目的:证明工厂在正常链接下确实接通——直接调用 kernel 的测试无法发现
// “库已列出但符号未解析/仍是报错实现”这类链接问题。
// 覆盖:振幅(含 global_phase 恰乘一次)、概率、二范数、Z 期望、
// 批量振幅按块合并、查询统计与生命周期(结果在模拟后独立存活)。
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

TEST_CASE("empty and moved-from results reject stats()", "[simulate][public]") {
  // stats() 须与其它查询同守卫:空/已移动结果无 Impl,不得解引用空指针。
  const compqsim::SimulationResult empty;
  CHECK_THROWS_AS(empty.stats(), std::invalid_argument);
  CHECK_THROWS_WITH(empty.stats(), "compqsim: stats: result has no complete state");

  compqsim::SimulationResult moved_from;
  compqsim::SimulationResult sink = std::move(moved_from);
  CHECK_THROWS_AS(moved_from.stats(), std::invalid_argument);
  CHECK_THROWS_AS(sink.stats(), std::invalid_argument);
}

TEST_CASE("moved-from result rejects stats() while the target stays usable",
          "[simulate][public]") {
  const Circuit circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();
  Options options;
  options.codec = "raw";
  compqsim::SimulationResult result = compqsim::simulate(circuit, options);

  compqsim::SimulationResult target = std::move(result);
  // 源对象已无 Impl:stats() 须与其它查询一致地拒绝,不得解引用空指针。
  CHECK_THROWS_AS(result.stats(), std::invalid_argument);
  // 目标对象完整可用:统计可读、查询结果不变。
  CHECK_NOTHROW(static_cast<void>(target.stats()));
  REQUIRE(target.num_qubits() == 2);
  CHECK(std::abs(target.norm() - 1.0) <= compqsim::test::kFp32Short.atol);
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

TEST_CASE("Amplitude ranges preserve order, duplicates and cache offsets", "[simulate][public]") {
  CircuitBuilder builder(8);
  for (unsigned q = 0; q < 8; ++q) builder.ry(.2 + .1 * q, q).rz(.3, q);
  Options options;
  options.codec = "raw";
  options.block_qubits = 4;
  options.group_qubits = 6;
  auto result = compqsim::simulate(builder.build(), options);
  const auto a = result.amplitude(3), b = result.amplitude(8);
  const auto c = result.amplitude(14), d = result.amplitude(255);
  CHECK(result.amplitudes({3, 14, 8}) == std::vector<C>{a, c, b});
  CHECK(result.amplitudes({8, 8}) == std::vector<C>{b, b});
  CHECK(result.amplitude(3) == a);
  CHECK(result.amplitudes({255, 14, 255, 8}) == std::vector<C>{d, c, d, b});
  std::vector<std::uint64_t> indices{255, 3, 14, 8};
  indices.resize(17, 3);
  std::vector<C> expected{d, a, c, b};
  expected.resize(indices.size(), a);
  CHECK(result.amplitudes(indices) == expected);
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
  // Four FP32 blocks, each with its 20-byte v3 block envelope. No MPI batch
  // framing, allocator capacity or decoder buffers belong in this number.
  CHECK(before.raw_state_bytes == 16 * 8);
  CHECK(before.payload_bytes == 16 * 8);
  CHECK(before.serialized_state_bytes == 16 * 8 + 4 * 20);
  CHECK(before.block_count == 4);
  CHECK(before.raw_blocks == 4);
  CHECK(before.zero_blocks == 0);
  CHECK(before.generic_blocks == 0);
  CHECK(before.template_blocks == 0);
  CHECK(before.real_blocks == 0);
  CHECK(before.alias_blocks == 0);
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
  // The production switches are compiled in: the interleaved 16-bit path is
  // certified without loading any environment file.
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
      CHECK(summary.raw_blocks + summary.zero_blocks + summary.generic_blocks +
            summary.template_blocks + summary.real_blocks + summary.alias_blocks ==
            summary.block_count);
      const auto framed = summary.payload_bytes + summary.block_count * 20 +
                          summary.state_metadata_bytes;
      const auto exact_serialized = framed +
          8 * (summary.generic_blocks + summary.real_blocks) + 21 * summary.alias_blocks;
      CHECK(summary.serialized_state_bytes == exact_serialized);
      if (layout == compqsim::FidelityLayout::kInterleaved) {
        CHECK(summary.raw_blocks == 0);
        CHECK(summary.zero_blocks == 4);
        CHECK(summary.generic_blocks + summary.template_blocks + summary.real_blocks +
              summary.alias_blocks == 4);
        CHECK(summary.serialized_state_bytes < summary.raw_state_bytes);
      } else {
        // The SoA compute layout packs the same AoS payload and also
        // compresses instead of falling back to Raw; orbit aliases now
        // fire on the SoA view as well, so they are part of the 8 blocks.
        CHECK(summary.generic_blocks + summary.template_blocks + summary.real_blocks +
              summary.zero_blocks + summary.alias_blocks == 8);
        CHECK(summary.serialized_state_bytes <= summary.raw_state_bytes);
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

TEST_CASE("raw norm audit switch leaves results bit-identical",
          "[simulate][public][norm-audit]") {
  CircuitBuilder builder(5);
  for (unsigned q = 0; q < 5; ++q) builder.h(q).t(q);
  builder.cnot(0, 4).rz(0.31, 2).cnot(1, 3);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 3;
  std::vector<std::uint64_t> indices(32);
  for (std::uint64_t i = 0; i < indices.size(); ++i) indices[i] = i;

  auto baseline = compqsim::simulate(circuit, options);
  const auto baseline_values = baseline.amplitudes(indices);
  const auto baseline_norm = baseline.norm();
  const auto baseline_serialized = baseline.storage_summary().serialized_state_bytes;
  CHECK(baseline.stats().compression_trials.empty());

  struct AuditGuard {
    ~AuditGuard() { ::unsetenv("COMPQSIM_NORM_AUDIT"); }
  };
  AuditGuard guard;
  ::setenv("COMPQSIM_NORM_AUDIT", "1", 1);
  auto audited = compqsim::simulate(circuit, options);
  CHECK(audited.amplitudes(indices) == baseline_values);
  CHECK(audited.norm() == baseline_norm);
  CHECK(audited.storage_summary().serialized_state_bytes == baseline_serialized);
  // Raw stages never publish compression trials, so the diagnostic has no
  // consumer and must not add audit work.
  CHECK(audited.stats().compression_trials.empty());
}

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("norm audit decomposes the final norm into gate and codec ratios",
          "[simulate][public][norm-audit]") {
  CircuitBuilder builder(8);
  for (unsigned q = 0; q < 8; ++q) builder.h(q).t(q);
  for (unsigned q = 0; q + 1 < 8; q += 2) builder.cnot(q, q + 1);
  builder.rz(0.37, 3).cnot(0, 7).rz(-0.21, 5);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "native";
  options.block_qubits = 4;
  options.group_qubits = 6;
  struct AuditGuard {
    ~AuditGuard() { ::unsetenv("COMPQSIM_NORM_AUDIT"); }
  };
  auto result = [&] {
    AuditGuard guard;
    ::setenv("COMPQSIM_NORM_AUDIT", "1", 1);
    return compqsim::simulate(circuit, options);
  }();
  const auto& trials = result.stats().compression_trials;
  REQUIRE_FALSE(trials.empty());
  double total = 0.0;
  for (const auto& trial : trials) {
    CHECK(std::isfinite(trial.gate_log_norm_ratio));
    CHECK(std::isfinite(trial.codec_log_norm_ratio));
    CHECK(trial.codec_log_norm_ratio == trial.log_norm);
    total += trial.gate_log_norm_ratio + trial.codec_log_norm_ratio;
  }
  const double norm = result.norm();
  CHECK(std::abs(total - std::log(norm * norm)) <= 1e-6);
}
#endif

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("native b=15 keeps the certified uniform state", "[simulate][public][geometry]") {
  // b=15 shares the single-chunk encode path with b=16 (covered by the
  // storage-summary case) while b=17 takes the b>16 multichunk path. Half the
  // blocks are exactly zero, so this also covers the Zero fast path.
  constexpr std::size_t half = 1u << 18;
  CircuitBuilder builder(19);
  for (unsigned q = 0; q < 18; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  std::vector<std::uint64_t> indices(half);
  for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
  for (const auto layout : {compqsim::FidelityLayout::kInterleaved,
                            compqsim::FidelityLayout::kPlanar}) {
    Options options;
    options.codec = "native";
    options.fidelity_layout = layout;
    options.block_qubits = 15;
    options.group_qubits = 19;
    auto result = compqsim::simulate(circuit, options);
    const auto values = result.amplitudes(indices);
    REQUIRE(values.size() == indices.size());
    // Independent analytic reference: lower half amplitude 1/512, upper half zero.
    std::complex<long double> overlap{};
    for (const auto& value : values)
      overlap += std::complex<long double>(value.real(), value.imag()) / 512.0L;
    CHECK(1.0L - std::abs(1.0L - std::norm(overlap)) >= options.fidelity_target());
    CHECK(std::abs(result.amplitude(half)) <= options.fidelity_error_budget);
    CHECK(std::abs(result.amplitude(2 * half - 1)) <= options.fidelity_error_budget);
    const auto storage = result.storage_summary();
    CHECK(storage.block_count == 16);
    CHECK(storage.zero_blocks == 8);
    CHECK(storage.raw_blocks == 0);
  }
}
#endif

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("native b>16 multichunk GHZ matches the analytic state",
          "[simulate][public][geometry][multichunk]") {
  CircuitBuilder builder(18);
  builder.h(0);
  for (unsigned q = 0; q + 1 < 18; ++q) builder.cnot(q, q + 1);
  const Circuit circuit = builder.build();
  const double inv = std::sqrt(0.5);
  for (const auto layout : {compqsim::FidelityLayout::kInterleaved,
                            compqsim::FidelityLayout::kPlanar}) {
    Options options;
    options.codec = "native";
    options.fidelity_layout = layout;
    options.block_qubits = 17;
    options.group_qubits = 18;
    auto result = compqsim::simulate(circuit, options);
    CHECK(result.stats().group_qubit_limit == options.group_qubits);
    const double tolerance = options.fidelity_error_budget;
    CHECK(std::abs(result.norm() - 1.0) <= tolerance);
    CHECK(std::abs(result.amplitude(0) - C(inv, 0.0)) <= tolerance);
    CHECK(std::abs(result.amplitude((std::uint64_t{1} << 18) - 1) - C(inv, 0.0)) <=
          tolerance);
    CHECK(std::abs(result.amplitude(1)) <= tolerance);
    CHECK(std::abs(result.amplitude((std::uint64_t{1} << 17) + 3)) <= tolerance);
    const auto storage = result.storage_summary();
    CHECK(storage.block_count == 2);
    CHECK(storage.raw_blocks == 0);
    CHECK(storage.generic_blocks + storage.template_blocks + storage.real_blocks +
          storage.zero_blocks + storage.alias_blocks == 2);
    // The mate block is an exact orbit alias of the owner at the actual
    // b=17 geometry (both layouts); the amplitude checks above pin reload.
    CHECK(storage.alias_blocks == 1);
  }
}
#endif

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("tiny budgets fall back to exact stages; retained streams follow final packets",
          "[simulate][public][tiny-budget][streams]") {
  CircuitBuilder builder(19);
  for (unsigned q = 0; q < 19; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  const auto make_options = [](double budget, std::size_t b) {
    Options options;
    options.codec = "native";
    options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
    options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
    options.fidelity_error_budget = budget;
    options.block_qubits = b;
    options.group_qubits = 19;
    return options;
  };

  // 1e-14 is below the certifiable padding floor at b=16: every stage must
  // run exact (fallback flag set, zero encode error, zero native calls)
  // instead of failing the reservation. A wrong implementation that throws
  // here, or that quotes a fabricated envelope, fails these checks.
  {
    auto result = compqsim::simulate(circuit, make_options(1e-14, 16));
    const auto& trials = result.stats().compression_trials;
    REQUIRE_FALSE(trials.empty());
    for (const auto& trial : trials) {
      CHECK(trial.exact);
      CHECK(trial.exact_fallback);
      CHECK(trial.tau == 0.0);
      CHECK(trial.relative_l2 == 0.0);
      CHECK(trial.native_compress_calls == 0);
      CHECK(trial.native_encode_streams == 0);
      CHECK(trial.native_planes == 0);
    }
    CHECK(std::abs(result.norm() - 1.0) <= 1e-6);
  }

  // Normal budget on the same non-trivial input must really take the lossy
  // path: 8 blocks encoded, 4 replaced by orbit aliases at publication, so
  // retained streams (4) differ from encode-point streams (8). Counting at
  // the encode point would report 8 retained and fail.
  {
    auto result = compqsim::simulate(circuit, make_options(1e-3, 16));
    const auto& trials = result.stats().compression_trials;
    REQUIRE_FALSE(trials.empty());
    const auto& trial = trials.back();
    REQUIRE_FALSE(trial.exact);
    CHECK_FALSE(trial.exact_fallback);
    CHECK(trial.native_compress_calls > 0);
    CHECK(trial.native_encode_streams == 8);
    CHECK(trial.native_planes == 4);
    const auto storage = result.storage_summary();
    CHECK(storage.alias_blocks == 4);
    CHECK(storage.template_blocks + storage.generic_blocks + storage.real_blocks == 4);
  }

  // At b=17 the uniform blocks are exact template constants (one stream
  // each) and the exact orbit trial replaces some mates with aliases, so
  // retained streams follow the final packets (2 per generic block, 1 per
  // template/real block, 0 per alias), not the encode-point count.
  {
    auto result = compqsim::simulate(circuit, make_options(1e-3, 17));
    const auto storage = result.storage_summary();
    REQUIRE(storage.block_count == 4);
    CHECK(storage.generic_blocks + storage.template_blocks + storage.real_blocks +
          storage.alias_blocks == 4);
    CHECK(storage.alias_blocks > 0);
    const auto& trial = result.stats().compression_trials.back();
    CHECK(trial.native_compress_calls == 4);
    CHECK(trial.native_encode_streams == 4);
    CHECK(trial.native_planes == 2 * storage.generic_blocks +
                                     storage.template_blocks + storage.real_blocks);
  }
}
#endif

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("orbit alias fires at every accepted block width and layout",
          "[simulate][public][geometry][alias]") {
  // H^19 uniform state: every block is an exact orbit mate of its
  // slot-xor partner at the actual block geometry. Before the geometry
  // generalization only b=16+AoS committed aliases; a regression to a
  // fixed width/layout fails the hit assertion, and a wrong owner shift
  // or shard bound fails the analytic reload amplitudes.
  CircuitBuilder builder(19);
  for (unsigned q = 0; q < 19; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 19));
  const std::uint64_t last = (std::uint64_t{1} << 19) - 1;
  for (std::uint32_t b = 12; b <= 18; ++b) {
    for (const auto layout : {compqsim::FidelityLayout::kInterleaved,
                              compqsim::FidelityLayout::kPlanar}) {
      CAPTURE(b, int(layout));
      Options options;
      options.codec = "native";
      options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
      options.fidelity_layout = layout;
      options.fidelity_error_budget = 1e-3;
      options.block_qubits = b;
      options.group_qubits = 19;
      auto result = compqsim::simulate(circuit, options);
      const auto storage = result.storage_summary();
      CHECK(storage.alias_blocks > 0);
      CHECK(result.stats().aliases_committed >= storage.alias_blocks);
      for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last / 3, last}) {
        CAPTURE(index);
        CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <= 1e-3);
      }
      CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
    }
  }
}

TEST_CASE("orbit alias does not depend on SWAP/CZ spelling at b=12",
          "[simulate][public][geometry][alias]") {
  // SWAP == CX CX CX and CZ == H CX H as operators, so the native
  // spellings must commit aliases exactly like the decompositions at the
  // smallest generalized width. Amplitudes pin the reload: uniform
  // magnitude, with the CZ sign (-1)^{bit0&bit1} on the CZ spellings.
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 19));
  const std::uint64_t last = (std::uint64_t{1} << 19) - 1;
  const auto run = [&](const auto& append, bool cz_sign, const char* spelling) {
    INFO(spelling);
    CircuitBuilder builder(19);
    for (unsigned q = 0; q < 19; ++q) builder.h(q);
    append(builder);
    const Circuit circuit = builder.build();
    Options options;
    options.codec = "native";
    options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
    options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
    options.fidelity_error_budget = 1e-3;
    options.block_qubits = 12;
    options.group_qubits = 19;
    auto result = compqsim::simulate(circuit, options);
    CHECK(result.storage_summary().alias_blocks > 0);
    for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last / 3, last}) {
      double sign = 1.0;
      if (cz_sign && (index & 1u) && (index & 2u)) sign = -1.0;
      CHECK(std::abs(result.amplitude(index) - C(sign * magnitude, 0.0)) <= 1e-3);
    }
    CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
  };
  run([](CircuitBuilder& b) { b.swap(0, 1); }, false, "SWAP");
  run([](CircuitBuilder& b) { b.cnot(0, 1).cnot(1, 0).cnot(0, 1); }, false, "CXx3");
  run([](CircuitBuilder& b) { b.cz(0, 1); }, true, "CZ");
  run([](CircuitBuilder& b) { b.h(1).cnot(0, 1).h(1); }, true, "H-CX-H");
}
#endif

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("real projection fires at every accepted block width and layout",
          "[simulate][public][geometry][real]") {
  // RY product state on 20 qubits plus a closing CZ(0,1): dense, purely
  // real amplitudes that are neither constant nor sparse. The free-bit
  // CZ dependency revokes the stage Product prior (without it the
  // separable RY state would legitimately publish Product packets),
  // so the structure route must commit Real packets at the actual
  // block geometry. Before generalization only b=16+AoS produced them.
  const double pi = std::acos(-1.0);
  std::vector<double> angles(20);
  CircuitBuilder builder(20);
  for (std::uint32_t q = 0; q < 20; ++q) {
    angles[q] = pi * (0.37 + 0.017 * double(q));
    builder.ry(angles[q], q);
  }
  builder.cz(0, 1);
  const Circuit circuit = builder.build();
  const auto expected = [&](std::uint64_t index) {
    double value = 1.0;
    for (std::uint32_t q = 0; q < 20; ++q)
      value *= ((index >> q) & 1u) ? std::sin(angles[q] / 2) : std::cos(angles[q] / 2);
    if ((index & 1u) && (index & 2u)) value = -value;  // closing CZ(0,1)
    return value;
  };
  for (std::uint32_t b = 12; b <= 18; ++b) {
    for (const auto layout : {compqsim::FidelityLayout::kInterleaved,
                              compqsim::FidelityLayout::kPlanar}) {
      CAPTURE(b, int(layout));
      Options options;
      options.codec = "native";
      options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
      options.fidelity_layout = layout;
      options.fidelity_error_budget = 1e-3;
      options.block_qubits = b;
      options.group_qubits = 20;
      auto result = compqsim::simulate(circuit, options);
      const auto storage = result.storage_summary();
      CHECK(storage.real_blocks > 0);
      const std::uint64_t last = (std::uint64_t{1} << 20) - 1;
      for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last / 3, last}) {
        CAPTURE(index);
        CHECK(std::abs(result.amplitude(index) - C(expected(index), 0.0)) <= 3e-3);
      }
      CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
    }
  }
}

TEST_CASE("generic large blocks batch by subpacket at b=22 end to end",
          "[simulate][public][geometry][batched]") {
  // 23 qubits at b=22: one group of two blocks, each block carrying 64
  // generic subpackets. Planning must select logical width one and run
  // the split-stream windows (the serial path submitted one stream per
  // block), and the lossy result must stay within budget of the exact
  // Raw run of the same circuit.
  const double pi = std::acos(-1.0);
  CircuitBuilder builder(23);
  for (std::uint32_t q = 0; q < 23; ++q) {
    builder.ry(pi * (0.31 + 0.013 * double(q)), q);
    builder.rz(pi * (0.17 - 0.007 * double(q)), q);
  }
  for (std::uint32_t q = 0; q + 1 < 23; ++q) builder.cnot(q, q + 1);
  for (std::uint32_t q = 0; q < 23; ++q) builder.ry(pi * (0.23 + 0.011 * double(q)), q);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "native";
  options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
  options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  options.fidelity_error_budget = 1e-3;
  options.block_qubits = 22;
  options.group_qubits = 23;
  auto result = compqsim::simulate(circuit, options);
  const auto storage = result.storage_summary();
  REQUIRE(storage.block_count == 2);
  CHECK(storage.generic_blocks > 0);
  CHECK(result.stats().native_batched_encode_streams >= 64);
  Options raw_options = options;
  raw_options.codec = "raw";
  raw_options.fidelity_error_budget = 0.0;
  auto reference = compqsim::simulate(circuit, raw_options);
  const std::uint64_t last = (std::uint64_t{1} << 23) - 1;
  for (const std::uint64_t index :
       {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{12345},
        (std::uint64_t{1} << 22) + 7, last / 3, last}) {
    CAPTURE(index);
    CHECK(std::abs(result.amplitude(index) - reference.amplitude(index)) <= 3e-3);
  }
  CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
}

TEST_CASE("generic b=22 keeps a dense pure imaginary state end to end",
          "[simulate][public][geometry][batched]") {
  // Per qubit RY then H then Y is i times a real matrix; with 23 qubits
  // the product state is pure imaginary with every amplitude nonzero.
  // At b=22 the batched encode scan wrapped its packed imaginary
  // counter to zero and committed a Zero packet, failing fidelity
  // acceptance. Analytic oracle: local factors i*r0 / i*r1.
  const double pi = std::acos(-1.0);
  constexpr std::uint32_t qubits = 23;
  std::vector<double> r0(qubits), r1(qubits);
  CircuitBuilder builder(qubits);
  for (std::uint32_t q = 0; q < qubits; ++q) {
    const double theta = pi * (0.31 + 0.013 * double(q));
    builder.ry(theta, q).h(q).y(q);
    const double c = std::cos(theta / 2), s = std::sin(theta / 2);
    const double inv_sqrt2 = std::sqrt(0.5);
    r0[q] = -(c - s) * inv_sqrt2;
    r1[q] = (c + s) * inv_sqrt2;
  }
  const Circuit circuit = builder.build();
  const auto expected = [&](std::uint64_t index) {
    const std::uint64_t k = index;
    double real_product = 1.0;
    for (std::uint32_t q = 0; q < qubits; ++q)
      real_product *= ((k >> q) & 1u) ? r1[q] : r0[q];
    // i^23 = -i times the real product.
    return C(0.0, -real_product);
  };
  Options options;
  options.codec = "native";
  options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
  options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  options.fidelity_error_budget = 1e-3;
  options.block_qubits = 22;
  options.group_qubits = 23;
  auto result = compqsim::simulate(circuit, options);
  const auto storage = result.storage_summary();
  REQUIRE(storage.block_count == 2);
  CHECK(storage.zero_blocks == 0);
  const std::uint64_t last = (std::uint64_t{1} << 23) - 1;
  for (const std::uint64_t index :
       {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{12345},
        (std::uint64_t{1} << 22) + 7, last / 3, last}) {
    CAPTURE(index);
    CHECK(std::abs(result.amplitude(index) - expected(index)) <= 3e-3);
  }
  CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
}

TEST_CASE("mixed window keeps the template block at b=12 end to end",
          "[simulate][public][geometry][batched]") {
  // H^13 then RY(q12) then CZ(q12,q0): block 0 (q12=0) is an exact
  // constant, block 1 carries the CZ sign pattern as a single-bit
  // product factor. Per-block nomination must keep block 0 on the
  // template route and publish block 1 through the circuit-derived
  // Product prior (its cross-boundary CZ sign specializes per block),
  // instead of losing the template candidate for the whole window.
  // Amplitudes pin both reloads analytically.
  const double theta = 0.7;
  CircuitBuilder builder(13);
  for (unsigned q = 0; q < 13; ++q) builder.h(q);
  builder.ry(theta, 12).cz(12, 0);
  const Circuit circuit = builder.build();
  const double scale = std::pow(2.0, -13.0 / 2.0);
  const auto expected = [&](std::uint64_t index) {
    // H^13 puts q12 in |+>; RY(q12) then scales the q12=0/1 sectors by
    // (cos(theta/2)-sin(theta/2)) / (cos(theta/2)+sin(theta/2)), and CZ
    // flips the q12=1 sector where bit 0 is set.
    const double c = std::cos(theta / 2), s = std::sin(theta / 2);
    double value = ((index >> 12) & 1u) ? (c + s) : (c - s);
    value *= scale;
    if ((index & 1u) && ((index >> 12) & 1u)) value = -value;
    return C(value, 0.0);
  };
  for (const auto layout : {compqsim::FidelityLayout::kInterleaved,
                            compqsim::FidelityLayout::kPlanar}) {
    CAPTURE(int(layout));
    Options options;
    options.codec = "native";
    options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
    options.fidelity_layout = layout;
    options.fidelity_error_budget = 1e-3;
    options.block_qubits = 12;
    options.group_qubits = 13;
    auto result = compqsim::simulate(circuit, options);
    const auto storage = result.storage_summary();
    REQUIRE(storage.block_count == 2);
    CHECK(storage.template_blocks == 2);
    CHECK(storage.alias_blocks == 0);
    CHECK(storage.zero_blocks == 0);
    const std::uint64_t last = (std::uint64_t{1} << 13) - 1;
    for (const std::uint64_t index :
         {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{123}, last / 3, last}) {
      CAPTURE(index);
      CHECK(std::abs(result.amplitude(index) - expected(index)) <= 3e-3);
    }
    CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
  }
}
#endif

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC && !COMPQSIM_CONTRACT_CHECKS
// The 2^28-amplitude end-to-end cases are release-only: in the contract
// (debug) build their host-side chunk loops exceed the MPI runner budget.
// The same widths remain covered there by the direct codec tests.
TEST_CASE("native codec runs at the widest native block width",
          "[simulate][public][geometry]") {
  // One 2^28-amplitude block end to end on the AoS view: gates, encode,
  // segmented query broadcast and fidelity at the widest geometry. (The
  // Real carrier itself is proven at this width by the direct codec test;
  // for this RY pattern the route quote legitimately selects Generic.)
  const double pi = std::acos(-1.0);
  std::vector<double> angles(28);
  CircuitBuilder builder(28);
  for (std::uint32_t q = 0; q < 28; ++q) {
    angles[q] = pi * (0.37 + 0.017 * double(q));
    builder.ry(angles[q], q);
  }
  const Circuit circuit = builder.build();
  const auto expected = [&](std::uint64_t index) {
    double value = 1.0;
    for (std::uint32_t q = 0; q < 28; ++q)
      value *= ((index >> q) & 1u) ? std::sin(angles[q] / 2) : std::cos(angles[q] / 2);
    return value;
  };
  Options options;
  options.codec = "native";
  options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
  options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  options.fidelity_error_budget = 1e-3;
  options.block_qubits = 28;
  options.group_qubits = 28;
  auto result = compqsim::simulate(circuit, options);
  const auto storage = result.storage_summary();
  REQUIRE(storage.block_count == 1);
  CHECK(storage.generic_blocks + storage.template_blocks + storage.real_blocks == 1);
  const std::uint64_t last = (std::uint64_t{1} << 28) - 1;
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last / 3, last}) {
    CAPTURE(index);
    CHECK(std::abs(result.amplitude(index) - C(expected(index), 0.0)) <= 3e-3);
  }
  CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
}

TEST_CASE("orbit alias runs at the widest native block width",
          "[simulate][public][geometry][alias]") {
  // H^29 at b=28: two blocks in one group are exact orbit mates at the
  // widest geometry; the mate must commit as an alias and reload exactly.
  CircuitBuilder builder(29);
  for (unsigned q = 0; q < 29; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "native";
  options.fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
  options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  options.fidelity_error_budget = 1e-3;
  options.block_qubits = 28;
  options.group_qubits = 29;
  // Pin the fixed widest geometry: a nonzero host budget disables the
  // adaptive planner, which would otherwise legitimately choose a
  // narrower width where both blocks are constant templates.
  options.host_memory_budget_mb = 65536;
  auto result = compqsim::simulate(circuit, options);
  const auto storage = result.storage_summary();
  REQUIRE(storage.block_count == 2);
  CHECK(storage.alias_blocks == 1);
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 29));
  const std::uint64_t last = (std::uint64_t{1} << 29) - 1;
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last}) {
    CAPTURE(index);
    CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <= 1e-3);
  }
  CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
}
#endif
