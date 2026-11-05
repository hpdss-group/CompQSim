// Four fixed profiles: actual multistage/wire/query paths and independent raw H.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "planner/planner.hpp"
#include "runtime/distribution.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;
Circuit complex_workload() {
  CircuitBuilder b(14);
  for (unsigned q = 0; q < 14; ++q)
    b.ry(.13 + .021 * q, q).rz(-.07 + .019 * q, q);
  for (unsigned layer = 0; layer < 2; ++layer) {
    for (unsigned q = 0; q < 13; ++q)
      b.cnot(q, q + 1).rz(.27 + .017 * q + .03 * layer, q + 1).cnot(q, q + 1);
    for (unsigned q = 0; q < 14; ++q) b.rx(.19 + .023 * q, q);
  }
  return b.ry(.317, 12).rx(-.293, 13).cnot(0, 12).rz(.173, 3)
      .ry(-.127, 13).cnot(2, 12).rx(.251, 13).build();
}
std::vector<std::uint64_t> all_indices(std::size_t n) {
  std::vector<std::uint64_t> out(n);
  std::iota(out.begin(), out.end(), std::uint64_t{0});
  return out;
}
double external_h(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& reference) {
  REQUIRE(actual.size() == reference.size());
  std::complex<double> overlap{};
  for (std::size_t i = 0; i < actual.size(); ++i) {
    REQUIRE(std::isfinite(actual[i].real()));
    REQUIRE(std::isfinite(actual[i].imag()));
    overlap += std::conj(reference[i]) * actual[i];
  }
  return 1.0 - std::abs(1.0 - std::norm(overlap));
}
void check_storage(const StorageSummary& st, FidelityLayout layout) {
  CHECK(st.block_count == st.raw_blocks + st.zero_blocks + st.interleaved_blocks + st.planar_blocks);
  CHECK(st.serialized_state_bytes == st.payload_bytes + 21 * (st.raw_blocks + st.zero_blocks) +
        29 * st.interleaved_blocks + 47 * st.planar_blocks + st.state_metadata_bytes);
  if (layout == FidelityLayout::kInterleaved) {
    CHECK(st.planar_blocks == 0);
    CHECK(st.native_planes == 0);
    CHECK(st.raw_planes == 0);
    CHECK(st.zero_planes == 0);
  } else CHECK(st.interleaved_blocks == 0);
}
}  // namespace

TEST_CASE("four H profiles preserve complex quality and multistage certification",
          "[integration][fidelity-aos]") {
  const auto circuit = complex_workload();
  const auto reference = test::reference_statevector(circuit);
  const auto indices = all_indices(reference.size());
  const auto session = execution_session_info();
  Options options;
  options.codec = "pfpl_raw";
  options.fidelity_strategy = GENERATE(FidelityStrategy::kTriangle, FidelityStrategy::kRss);
  options.fidelity_layout = GENERATE(FidelityLayout::kInterleaved, FidelityLayout::kPlanar);
  options.block_qubits = 12; options.group_qubits = 13;
  options.aggregate_blocks = 1; options.aggregate_bytes = 4096;
  CAPTURE(int(options.fidelity_strategy), int(options.fidelity_layout), session.size);
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  std::size_t remote_after_compression = 0;
  for (std::size_t s = 1; s < planned.stages.size(); ++s) {
    const StageDistribution before(planned.layout, planned.stages[s - 1].inner,
                                   session.size, ExecutorPolicy::kRoundRobin);
    const StageDistribution after(planned.layout, planned.stages[s].inner,
                                  session.size, ExecutorPolicy::kRoundRobin);
    for (BlockId id = 0; id < planned.layout.num_blocks(); ++id)
      remote_after_compression += before.holder(id) != after.holder(id);
  }
  if (session.size == 2) REQUIRE(remote_after_compression > 0);
  auto result = simulate(circuit, options);
  const auto storage = result.storage_summary();
  check_storage(storage, options.fidelity_layout);
  CHECK(storage.raw_state_bytes == (std::uint64_t{8} << 14));
  const auto values = result.amplitudes(indices);
  CHECK(external_h(values, reference) >= options.fidelity_target());
  const auto& trials = result.stats().compression_trials;
  REQUIRE_FALSE(trials.empty());
  const double initial_bound = options.fidelity_error_budget * std::exp2(-.5 * 14.0);
  double angle = 0.0, lower = 0.0, upper = 0.0;
  std::size_t committed = 0;
  std::uint64_t selected_native = 0;
  for (const auto& trial : trials) {
    CAPTURE(trial.stage, trial.attempt);
    CHECK(trial.stage == committed);
    CHECK(trial.attempt <= 6);
    CHECK(trial.absolute_bound == (trial.exact ? 0.0 : initial_bound * (trial.factor / 1.5)));
    if (trial.accepted) {
      REQUIRE(trial.feasible);
      angle = options.fidelity_strategy == FidelityStrategy::kRss
          ? std::hypot(angle, trial.angle) : angle + trial.angle;
      lower += trial.norm_gain_active ? trial.norm_gain_log_norm_lower : trial.log_norm;
      upper += trial.norm_gain_active ? trial.norm_gain_log_norm_upper : trial.log_norm;
      ++committed;
      selected_native += trial.native_planes;
      const double delta = .99 * (1.0 - options.fidelity_target()) *
          double(committed) / double(planned.stages.size());
      CHECK(std::exp(lower) * std::pow(std::cos(std::min(std::acos(0.0), angle / .98)), 2) >= 1.0 - delta);
      CHECK(std::exp(upper) <= 1.0 + delta);
    } else CHECK_FALSE(trial.feasible);
    CHECK(std::abs(trial.certificate_lower - std::exp(lower) *
        std::pow(std::cos(std::min(std::acos(0.0), angle / .98)), 2)) < 1e-14);
    CHECK(std::abs(trial.certificate_upper - std::exp(upper)) < 1e-14);
  }
  CHECK(committed == planned.stages.size());
  CHECK(selected_native > 0);
  REQUIRE(trials.back().accepted);
  CHECK(trials.back().stored_bytes == storage.serialized_state_bytes);
  CHECK(trials.back().native_planes == (options.fidelity_layout == FidelityLayout::kInterleaved
      ? storage.interleaved_blocks : storage.native_planes));
  CHECK(result.amplitudes({0, 37, 4096, 16383}) ==
      std::vector<std::complex<double>>{values[0], values[37], values[4096], values[16383]});
}

TEST_CASE("four profiles preserve single-stage ABS seed and exact budget behavior",
          "[integration][fidelity-aos][boundary]") {
  CircuitBuilder builder(12);
  for (unsigned q = 0; q < 12; ++q) builder.ry(.13 + .021 * q, q);
  const auto circuit = builder.cnot(0, 11).ry(.317, 3).build();
  const auto indices = all_indices(std::size_t{1} << 12);
  Options exact;
  exact.codec = "raw"; exact.block_qubits = 12; exact.group_qubits = 12;
  auto raw = simulate(circuit, exact);
  const auto raw_values = raw.amplitudes(indices);
  Options options;
  options.codec = "pfpl_raw";
  options.block_qubits = 12; options.group_qubits = 12;
  options.fidelity_strategy = GENERATE(FidelityStrategy::kTriangle, FidelityStrategy::kRss);
  options.fidelity_layout = GENERATE(FidelityLayout::kInterleaved, FidelityLayout::kPlanar);
  options.fidelity_error_budget = GENERATE(.001, 0.0);
  CAPTURE(int(options.fidelity_strategy), int(options.fidelity_layout), options.fidelity_error_budget);
  auto result = simulate(circuit, options);
  const auto& trials = result.stats().compression_trials;
  REQUIRE(trials.size() == 1);
  const auto& selected = trials.front();
  CHECK(selected.accepted);
  CHECK(selected.feasible);
  const auto storage = result.storage_summary();
  check_storage(storage, options.fidelity_layout);
  CHECK(selected.stored_bytes == storage.serialized_state_bytes);
  if (options.fidelity_error_budget == 0.0) {
    CHECK(selected.exact);
    CHECK(selected.absolute_bound == 0.0);
    CHECK(selected.native_planes == 0);
    CHECK(result.amplitudes(indices) == raw_values);
  } else {
    const double seed = .99 * std::sin(.98 * std::asin(std::sqrt(.99 *
        (1.0 - options.fidelity_target())))) / std::sqrt(2.0 * double(indices.size()));
    CHECK_FALSE(selected.exact);
    CHECK(std::abs(selected.absolute_bound - seed) < 1e-18);
    CHECK(selected.native_planes > 0);
    CHECK(external_h(result.amplitudes(indices), test::reference_statevector(circuit)) >= options.fidelity_target());
  }
  CHECK(raw.amplitudes(indices) == raw_values);
}
