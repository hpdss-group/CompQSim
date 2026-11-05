#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "planner/planner.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;

Circuit workload() {
  CircuitBuilder b(14);
  for (unsigned q = 0; q < 14; ++q)
    b.ry(.13 + .021 * q, q).rz(.07 - .019 * q, q);
  for (unsigned layer = 0; layer < 3; ++layer)
    b.cnot(0, 12).rx(.27 + .031 * layer, 13)
        .cnot(3, 12).ry(.19 + .017 * layer, 13)
        .rz(.11 + .023 * layer, 12).cnot(5, 13).rx(-.31 + .037 * layer, 12);
  return b.build();
}

std::vector<std::uint64_t> indices(std::size_t n) {
  std::vector<std::uint64_t> result(n);
  std::iota(result.begin(), result.end(), std::uint64_t{0});
  return result;
}

double check_h(const std::vector<std::complex<double>>& values,
               const std::vector<std::complex<double>>& reference) {
  REQUIRE(values.size() == reference.size());
  std::complex<double> overlap{};
  for (std::size_t i = 0; i < values.size(); ++i) {
    REQUIRE(std::isfinite(values[i].real()));
    REQUIRE(std::isfinite(values[i].imag()));
    overlap += std::conj(reference[i]) * values[i];
  }
  return 1.0 - std::abs(1.0 - std::norm(overlap));
}

void check_ledger_and_work(const SimulationResult& result, const ExecutionPlan& plan,
                           double h_target) {
  const auto& stats = result.stats();
  REQUIRE_FALSE(stats.compression_trials.empty());
  std::size_t stage = 0;
  unsigned attempt = 0;
  std::uint64_t calls = 0, groups = 0;
  double angle = 0.0, lower_norm = 0.0, upper_norm = 0.0;
  for (const auto& trial : stats.compression_trials) {
    CAPTURE(trial.stage, trial.attempt);
    REQUIRE(trial.stage < plan.stages.size());
    CHECK(trial.stage == stage);
    CHECK(trial.attempt == attempt);
    CHECK(trial.search_probe == 0);  // Prediction is not an extra candidate search.
    CHECK(trial.attempt <= 6);
    calls += trial.native_compress_calls;
    const auto group_width = plan.layout.block_qubits + plan.stages[trial.stage].inner.size();
    groups += (std::uint64_t{1} << (14 - group_width));
    if (trial.accepted) {
      REQUIRE(trial.feasible);
      angle += trial.angle;
      lower_norm += trial.norm_gain_active ? trial.norm_gain_log_norm_lower : trial.log_norm;
      upper_norm += trial.norm_gain_active ? trial.norm_gain_log_norm_upper : trial.log_norm;
      ++stage;
      attempt = 0;
      const double delta = .99 * (1.0 - h_target) * double(stage) / double(plan.stages.size());
      CHECK(std::exp(lower_norm) * std::pow(std::cos(angle / .98), 2) >= 1.0 - delta);
      CHECK(std::exp(upper_norm) <= 1.0 + delta);
    } else {
      CHECK_FALSE(trial.feasible);
      ++attempt;
    }
    CHECK(std::abs(trial.certificate_lower - std::exp(lower_norm) * std::pow(std::cos(angle / .98), 2)) < 1e-14);
    CHECK(std::abs(trial.certificate_upper - std::exp(upper_norm)) < 1e-14);
  }
  CHECK(stage == plan.stages.size());
  CHECK(calls == stats.native_compress_calls);  // Exact init contributes no native calls.
  CHECK(groups == stats.attempted_groups);
  CHECK(stats.compression_trials.back().accepted);
  CHECK(result.storage_summary().serialized_state_bytes == stats.compression_trials.back().stored_bytes);
  CHECK(stats.encode_round_error_bounds.front() == 0.0);
}
}  // namespace

TEST_CASE("calibrated ABS predicts only the next first H proposal and preserves multistage acceptance",
          "[integration][fidelity-prediction]") {
  using namespace compqsim;
  const auto circuit = workload();
  const auto reference = test::reference_statevector(circuit);
  const auto all = indices(reference.size());
  for (const auto* codec : {"pfpl_raw", "hipsz"}) {
    for (const auto proposal : {FidelityProposal::kPlaneRms, FidelityProposal::kAbsolute}) {
      INFO("codec=" << codec << " proposal=" << int(proposal));
      Options options;
      options.device_id = 0;
      options.codec = codec;
      options.block_qubits = 12; options.group_qubits = 13;
      options.fidelity_layout = FidelityLayout::kInterleaved;
      options.fidelity_proposal = proposal;
      if (proposal == FidelityProposal::kAbsolute) options.fidelity_abs_error_bound = 1e-6;
      const auto planned = plan(circuit, options);
      REQUIRE(planned.stages.size() > 2);
      auto baseline = simulate(circuit, options);
      check_ledger_and_work(baseline, planned, options.fidelity_target);
      CHECK(check_h(baseline.amplitudes(all), reference) >= options.fidelity_target);
      // Bare plane-RMS remains covered above. The retained dynamic forecast is
      // calibrated ABS; the old RMS/feedback proposal experiments are retired.
      if (proposal != FidelityProposal::kAbsolute) continue;
      for (const auto predictor : {FidelityPredictor::kCalibrated}) {
        options.fidelity_predictor = predictor;
        CAPTURE(predictor);
        auto predicted = simulate(circuit, options);
        check_ledger_and_work(predicted, planned, options.fidelity_target);
        const auto& trials = predicted.stats().compression_trials;
        REQUIRE(trials.front().factor == 1.5);
        CHECK(trials.front().factor == baseline.stats().compression_trials.front().factor);
        unsigned changes = 0;
        double preceding_factor = 1.5;
        for (const auto& trial : trials) {
          if (trial.attempt == 0 && trial.stage > 0)
            changes += std::abs(trial.factor - preceding_factor) >
                       1e-12 * std::max(1.0, std::abs(preceding_factor));
          if (trial.accepted) preceding_factor = trial.exact ? 1.5 : trial.factor;
        }
        CHECK(changes > 0);  // A silently ignored opt-in cannot pass.
        REQUIRE(predicted.stats().native_compress_calls > 0);
        const auto values = predicted.amplitudes(all);
        const double h = check_h(values, reference);
        CHECK(h >= options.fidelity_target);
        CHECK(check_h(baseline.amplitudes(all), reference) >= options.fidelity_target);
        const std::vector<std::complex<double>> retained{values[37], values[4096], values[16383]};
        CHECK(predicted.amplitudes({37, 4096, 16383}) == retained);
        if (execution_session_info().rank == 0)
          std::cout << "PREDICTION codec=" << codec << " proposal=" << int(proposal)
                    << " predictor=" << int(predictor)
                    << " stages=" << planned.stages.size() << " changes=" << changes
                    << " trials=" << trials.size() << " H=" << h << '\n';
      }
    }
  }
}

TEST_CASE("calibrated ABS preserves six retries and exact fallback without extra GPU candidates",
          "[integration][fidelity-prediction][boundary]") {
  using namespace compqsim;
  const auto circuit = workload();
  const auto all = indices(std::size_t{1} << 14);
  Options raw_options;
  raw_options.device_id = 0;
  raw_options.codec = "raw";
  raw_options.block_qubits = 12; raw_options.group_qubits = 13;
  auto raw = simulate(circuit, raw_options);
  const auto expected = raw.amplitudes(all);
  for (const double target : {.999, 1.0}) {
    CAPTURE(target);
    Options options = raw_options;
    options.codec = "pfpl_raw";
    options.fidelity_layout = FidelityLayout::kInterleaved;
    options.fidelity_proposal = FidelityProposal::kAbsolute;
    options.fidelity_abs_error_bound = 1e6;
    options.fidelity_target = target;
    const auto planned = plan(circuit, options);
    auto baseline = simulate(circuit, options);
    for (const auto predictor : {FidelityPredictor::kCalibrated}) {
      options.fidelity_predictor = predictor;
      CAPTURE(predictor);
      auto predicted = simulate(circuit, options);
      const auto& before = baseline.stats().compression_trials;
      const auto& after = predicted.stats().compression_trials;
      REQUIRE(after.size() == planned.stages.size() * (target == 1.0 ? 1 : 7));
      REQUIRE(after.size() == before.size());
      for (std::size_t i = 0; i < after.size(); ++i) {
        CHECK(after[i].factor == before[i].factor);
        CHECK(after[i].attempt == before[i].attempt);
        CHECK(after[i].accepted == before[i].accepted);
        CHECK(after[i].exact == before[i].exact);
        CHECK(after[i].native_compress_calls == before[i].native_compress_calls);
        CHECK(after[i].stored_bytes == before[i].stored_bytes);
        CHECK(after[i].certificate_lower == before[i].certificate_lower);
        CHECK(after[i].certificate_upper == before[i].certificate_upper);
      }
      check_ledger_and_work(predicted, planned, target);
      CHECK(predicted.amplitudes(all) == expected);
      CHECK(baseline.amplitudes(all) == expected);
    }
  }
}
