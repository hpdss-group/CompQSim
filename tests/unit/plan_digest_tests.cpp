// plan_fingerprint 纯函数契约(头注释自述"纯函数,可单测"——补齐)。
// 只断言语义:哪些输入变化必须改变指纹、哪些 rank 本地/性能参数必须
// 不改变;不钉任何哈希常量,不把无碰撞写成保证(仅在同输入下要求稳定)。
#include <catch2/catch_test_macros.hpp>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/simulator.hpp>
#include "planner/planner.hpp"
#include "runtime/plan_digest.hpp"

using compqsim::CircuitBuilder;
using compqsim::Options;

namespace {

std::uint64_t fingerprint_of(const compqsim::Circuit& circuit, const Options& options) {
  return compqsim::plan_fingerprint(circuit, compqsim::plan(circuit, options), options);
}

}  // namespace

TEST_CASE("plan fingerprint is stable for identical inputs", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).rz(0.4, 3).build();
  Options options;
  options.codec = "raw";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.block_qubits = 2;
  options.group_qubits = 4;
  CHECK(fingerprint_of(circuit, options) == fingerprint_of(circuit, options));
  // 不同 Options 对象、相同语义 → 相同指纹(逐字段拷贝)。
  Options copy = options;
  copy.device_id = 12345;
  CHECK(fingerprint_of(circuit, copy) == fingerprint_of(circuit, options));
}

TEST_CASE("plan fingerprint tracks result-affecting semantics", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.codec = "raw";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.block_qubits = 2;
  options.group_qubits = 4;
  const std::uint64_t base = fingerprint_of(circuit, options);

  SECTION("circuit content") {
    const auto other = CircuitBuilder(6).h(0).cnot(0, 5).t(1).build();  // 改一个门
    CHECK(fingerprint_of(other, options) != base);
  }
  SECTION("global phase") {
    auto phased = circuit;
    phased.global_phase = 0.5;
    CHECK(fingerprint_of(phased, options) != base);
  }
  SECTION("codec with its error bound") {
    Options hip = options;
    hip.codec = "hipsz";
    hip.abs_error_bound = 1e-6;  // hipSZ 要求 eb>0(Options 校验)
    CHECK(fingerprint_of(circuit, hip) != base);
    // 同 codec、不同 eb → 指纹仍须不同(误差预算影响数值)。
    Options eb2 = hip;
    eb2.abs_error_bound = 1e-9;
    CHECK(fingerprint_of(circuit, eb2) != fingerprint_of(circuit, hip));
  }
  SECTION("compression control and its target") {
    Options fidelity = options;
    fidelity.codec = "pfpl_raw";
    fidelity.error_control = compqsim::ErrorControl::kFidelity;
    const auto h = fingerprint_of(circuit, fidelity);
    CHECK(h != base);
    Options tighter = fidelity;
    tighter.fidelity_target = 0.9999;
    CHECK(fingerprint_of(circuit, tighter) != h);
    for (const auto policy : {compqsim::FidelitySearch::kGentle,
                              compqsim::FidelitySearch::kFinalSearch,
                              compqsim::FidelitySearch::kCombined}) {
      Options searched = fidelity;
      searched.fidelity_search = policy;
      CHECK(fingerprint_of(circuit, searched) != h);
    }
    Options absolute = fidelity;
    absolute.fidelity_proposal = compqsim::FidelityProposal::kAbsolute;
    absolute.fidelity_abs_error_bound = 1e-6;
    const auto abs_h = fingerprint_of(circuit, absolute);
    CHECK(abs_h != h);
    absolute.fidelity_abs_error_bound = 5e-7;
    CHECK(fingerprint_of(circuit, absolute) != abs_h);
    Options interleaved = fidelity;
    interleaved.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
    CHECK(fingerprint_of(circuit, interleaved) != h);
    Options predictive = fidelity;
    predictive.fidelity_predictor = compqsim::FidelityPredictor::kFeedback;
    CHECK(fingerprint_of(circuit, predictive) != h);
    Options calibrated = absolute;
    calibrated.fidelity_predictor = compqsim::FidelityPredictor::kCalibrated;
    CHECK(fingerprint_of(circuit, calibrated) != fingerprint_of(circuit, absolute));
    absolute.fidelity_predictor = compqsim::FidelityPredictor::kFeedback;
    CHECK(fingerprint_of(circuit, calibrated) != fingerprint_of(circuit, absolute));
    Options rms = fidelity;
    rms.error_control = compqsim::ErrorControl::kRms;
    const auto r = fingerprint_of(circuit, rms);
    CHECK(r != h);
    rms.rms_tolerance = 1e-4;
    CHECK(fingerprint_of(circuit, rms) != r);
  }
  SECTION("layout via block/group qubits") {
    Options wider = options;
    wider.block_qubits = 3;
    CHECK(fingerprint_of(circuit, wider) != base);
    Options grouped = options;
    grouped.group_qubits = 5;
    CHECK(fingerprint_of(circuit, grouped) != base);
  }
}

TEST_CASE("plan fingerprint excludes rank-local and performance knobs", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.codec = "raw";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.block_qubits = 2;
  options.group_qubits = 4;
  const std::uint64_t base = fingerprint_of(circuit, options);

  Options tuned = options;
  tuned.device_id = 7;                 // rank 本地属性
  tuned.aggregate_blocks = 64;         // 纯性能参数
  tuned.aggregate_bytes = 1 << 20;
  tuned.window_host_budget_mb = 8;
  tuned.host_memory_budget_mb = 4;
  CHECK(fingerprint_of(circuit, tuned) == base);
}

TEST_CASE("plan fingerprint distinguishes hipSZ ABS layouts", "[plan][digest][hipsz-layout]") {
  const auto circuit = CircuitBuilder(3).h(0).cnot(0, 2).build();
  Options options;
  options.codec = "hipsz";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.abs_error_bound = 1e-6;
  const auto interleaved = fingerprint_of(circuit, options);
  options.hipsz_layout = compqsim::HipSZLayout::kPlanar;
  CHECK(fingerprint_of(circuit, options) != interleaved);
}

TEST_CASE("dither fingerprint includes seed only when experiment is enabled", "[plan][digest][dither]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).build();
  Options options;
  options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  const auto base = fingerprint_of(circuit, options);
  options.pfpl_dither_seed = UINT64_MAX;
  CHECK(fingerprint_of(circuit, options) == base);
  options.pfpl_dither = true;
  const auto enabled = fingerprint_of(circuit, options);
  CHECK(enabled != base);
  options.pfpl_dither_preserve_zero = true;
  CHECK(fingerprint_of(circuit, options) != enabled);
  options.pfpl_dither_preserve_zero = false;
  options.pfpl_dither_zero_threshold = .01;
  const auto ratio = fingerprint_of(circuit, options);
  CHECK(ratio != enabled);
  options.pfpl_dither_zero_threshold = .1;
  CHECK(fingerprint_of(circuit, options) != ratio);
  options.pfpl_dither_zero_threshold = -1.0;
  CHECK(fingerprint_of(circuit, options) == enabled);
  --options.pfpl_dither_seed;
  CHECK(fingerprint_of(circuit, options) != enabled);
}
