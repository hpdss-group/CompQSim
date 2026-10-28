// End-to-end production stages against an independent FP64 gate interpreter.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
#include "compqsim/circuit_builder.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "planner/planner.hpp"
#include "memory/memory_manager.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;
Circuit workload(unsigned family) {
  CircuitBuilder b(14);
  if (family == 2) {  // BV phase oracle and interference.
    b.x(13).h(13);
    for (unsigned q = 0; q < 13; ++q) b.h(q);
    for (unsigned q : {0u, 2u, 5u, 9u, 12u}) b.cnot(q, 13);
    for (unsigned q = 0; q < 13; ++q) b.h(q);
  } else if (family == 1) {  // QFT-shaped phase interactions on asymmetric input.
    b.x(0).x(4).ry(.31, 12).rz(.19, 13);
    for (unsigned q = 0; q < 14; ++q) {
      b.h(q);
      for (unsigned j = q + 1; j < 14; ++j) {
        const double angle = std::ldexp(compqsim::test::kRefPi, -int(j - q));
        b.p(angle/2, j).cnot(j, q).p(-angle/2, q).cnot(j, q).p(angle/2, q);
      }
    }
  } else {
    for (unsigned q = 0; q < 14; ++q) {
      if (family == 0) b.h(q);  // QAOA cost/mixer layers.
      else b.ry(.13 + .021*q, q).rz(-.07 + .019*q, q);  // VQE ansatz.
    }
    for (unsigned layer = 0; layer < 2; ++layer) {
      for (unsigned q = 0; q < 13; ++q)
        b.cnot(q, q+1).rz(.27 + .017*q + .03*layer, q+1).cnot(q, q+1);
      for (unsigned q = 0; q < 14; ++q) b.rx(.19 + .023*q, q);
    }
  }
  // Alternate mixing on both high bits to exercise real planner stages and
  // redistribution. The non-Clifford phase avoids symmetric rank-local states.
  b.ry(.317, 12).rx(-.293, 13).cnot(0, 12).rz(.173, 3)
   .ry(-.127, 13).cnot(2, 12).rx(.251, 13);
  return b.build();
}

struct Metrics { double l2 = 0, h = 0, norm2 = 0; };
Metrics quality(const std::vector<std::complex<double>>& got,
                const std::vector<std::complex<double>>& ref) {
  REQUIRE(got.size() == ref.size());
  double error = 0;
  std::complex<double> overlap{};
  Metrics m;
  for (std::size_t i = 0; i < got.size(); ++i) {
    REQUIRE(std::isfinite(got[i].real()));
    REQUIRE(std::isfinite(got[i].imag()));
    error += std::norm(got[i] - ref[i]);
    m.norm2 += std::norm(got[i]);
    overlap += std::conj(ref[i]) * got[i];
  }
  m.l2 = std::sqrt(error);
  m.h = 1.0 - std::abs(1.0 - std::norm(overlap));  // Deliberately unnormalized.
  return m;
}

void run_matrix(const std::string& codec, ErrorControl control, unsigned family) {
  const auto info = execution_session_info();
  const Circuit circuit = workload(family);
  Options options;
  options.codec = codec; options.error_control = control;
  options.block_qubits = 12; options.group_qubits = 13;
  if (control == ErrorControl::kAbsolute) options.abs_error_bound = 1e-6;
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  const auto reference = compqsim::test::reference_statevector(circuit);
  auto result = simulate(circuit, options);
  const auto meters_before = memory::MemoryManager::instance().device_meters(-1);
  const auto storage = result.storage_summary();
  const auto meters_after = memory::MemoryManager::instance().device_meters(-1);
  // The final snapshot is available for ABS too, without creating a decoder
  // context or using allocator capacity as the compressed-state size.
  CHECK(meters_after.device_pool_allocs == meters_before.device_pool_allocs);
  CHECK(meters_after.device_reuse_hits == meters_before.device_reuse_hits);
  CHECK(storage.raw_state_bytes == (std::uint64_t{8} << circuit.num_qubits));
  CHECK(storage.block_count == 4);
  CHECK(storage.raw_blocks + storage.zero_blocks + storage.planar_blocks == 4);
  CHECK(storage.native_planes + storage.raw_planes + storage.zero_planes ==
        2 * storage.planar_blocks);
  CHECK(storage.serialized_state_bytes == storage.payload_bytes +
        21 * (storage.raw_blocks + storage.zero_blocks) + 47 * storage.planar_blocks);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  const auto values = result.amplitudes(indices);
  const auto m = quality(values, reference);
  const auto& stats = result.stats();
  INFO("codec=" << codec << " control=" << int(control) << " family=" << family
       << " stages=" << planned.stages.size() << " H=" << m.h << " L2=" << m.l2);
  REQUIRE(stats.native_compress_calls > 0);
  REQUIRE(stats.native_planes > 0);
  if (control == ErrorControl::kFidelity) CHECK(m.h >= options.fidelity_target);
  else if (control == ErrorControl::kRms)
    CHECK(m.l2 <= planned.stages.size() * options.rms_tolerance + 1e-4);
  else CHECK(m.l2 <= planned.stages.size() * options.abs_error_bound *
                      std::sqrt(2.0 * reference.size()) + 1e-4);
  if (control != ErrorControl::kAbsolute) {
    std::size_t accepted = 0;
    std::uint64_t selected_native = 0;
    for (const auto& trial : stats.compression_trials) {
      CHECK(trial.attempt <= 6);
      if (!trial.accepted) continue;
      CHECK(trial.stage == accepted++);
      selected_native += trial.native_planes;
      if (control == ErrorControl::kRms) CHECK(trial.relative_l2 <= options.rms_tolerance);
      else {
        CHECK(trial.certificate_lower >= options.fidelity_target);
        CHECK(trial.certificate_upper <= 2.0 - options.fidelity_target);
      }
    }
    CHECK(accepted == planned.stages.size());
    CHECK(selected_native > 0);
    REQUIRE_FALSE(stats.compression_trials.empty());
    REQUIRE(stats.compression_trials.back().accepted);
    CHECK(storage.serialized_state_bytes == stats.compression_trials.back().stored_bytes);
  }
  // Query cache and scalar statistics preserve the same decoded state.
  CHECK(std::abs(result.probability(37) - std::norm(values[37])) <= 1e-14);
  CHECK(std::abs(result.norm() * result.norm() - m.norm2) <= 1e-11);
  if (info.rank == 0)
    std::cout << "MATRIX codec=" << codec << " control=" << int(control)
              << " family=" << family << " ranks=" << info.size
              << " stages=" << planned.stages.size() << " attempts="
              << stats.compression_trials.size() << " native_planes=" << stats.native_planes
              << " H=" << m.h << " L2=" << m.l2 << '\n';
}
}  // namespace

TEST_CASE("four hipPFPL algorithms use native packets in complete circuits", "[integration][matrix]") {
  const auto ranks = compqsim::execution_session_info().size;
  for (const std::string codec : {"pfpl", "pfpl_raw", "pfpl_xor", "pcodec"}) {
    for (const auto control : {compqsim::ErrorControl::kAbsolute,
                              compqsim::ErrorControl::kRms,
                              compqsim::ErrorControl::kFidelity}) {
      // 48 singleton cases; distributed 4*(1 ABS + 2 RMS + 2 fidelity)=20.
      const unsigned families = ranks == 1 ? 4 :
          (control == compqsim::ErrorControl::kAbsolute ? 1 : 2);
      for (unsigned family = 0; family < families; ++family)
        run_matrix(codec, control, family);
    }
  }
}

TEST_CASE("hipSZ shares whole-stage RMS and fidelity validation", "[integration][hipsz-control]") {
  for (const auto control : {compqsim::ErrorControl::kRms, compqsim::ErrorControl::kFidelity})
    run_matrix("hipsz", control, 3);
}

TEST_CASE("zero and one-stage fidelity runs have exact seeds and valid empty ranks", "[integration][boundary]") {
  using namespace compqsim;
  for (unsigned gates : {0u, 1u}) {
    CircuitBuilder builder(1);
    if (gates) builder.h(0);
    const auto circuit = builder.build();
    Options options;
    options.block_qubits = 1; options.group_qubits = 1;
    auto result = simulate(circuit, options);
    const auto values = result.amplitudes({0, 1});
    const auto m = quality(values, compqsim::test::reference_statevector(circuit));
    CHECK(m.h >= .999);
    CHECK(result.stats().compression_trials.size() == gates);
    CHECK(result.stats().encode_round_error_bounds.front() == 0.0);
  }
}

TEST_CASE("repeated controlled runs and retained query results own separate sets", "[integration][lifetime]") {
  using namespace compqsim;
  const auto circuit = CircuitBuilder(4).h(0).ry(.31, 3).rx(.72, 2).cnot(2, 3).build();
  Options options;
  options.block_qubits = 2; options.group_qubits = 3;
  auto first = simulate(circuit, options);
  const auto old_values = first.amplitudes({0, 1, 8, 15});
  for (int i = 0; i < 4; ++i) {
    auto next = simulate(circuit, options);
    CHECK(next.amplitudes({0, 1, 8, 15}) == old_values);
    CHECK(first.amplitudes({0, 1, 8, 15}) == old_values);
  }
}

TEST_CASE("final fidelity search preserves earlier stages and publishes the smallest feasible packet",
          "[integration][fidelity-search]") {
  using namespace compqsim;
  const auto circuit = workload(3);
  const auto reference = test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  Options options;
  options.block_qubits = 12; options.group_qubits = 13;
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  auto baseline = simulate(circuit, options);
  const auto baseline_storage = baseline.storage_summary();
  const auto baseline_values = baseline.amplitudes(indices);
  CHECK(quality(baseline_values, reference).h >= options.fidelity_target);

  options.fidelity_search = FidelitySearch::kFinalSearch;
  auto searched = simulate(circuit, options);
  const auto storage = searched.storage_summary();
  CHECK(quality(searched.amplitudes(indices), reference).h >= options.fidelity_target);
  CHECK(storage.serialized_state_bytes <= baseline_storage.serialized_state_bytes);
  const auto& ordinary = baseline.stats().compression_trials;
  const auto& trials = searched.stats().compression_trials;
  REQUIRE_FALSE(ordinary.empty());
  REQUIRE_FALSE(trials.empty());
  const auto last_stage = planned.stages.size() - 1;
  std::vector<unsigned> selected(planned.stages.size(), 0);
  std::uint64_t smallest = std::numeric_limits<std::uint64_t>::max();
  unsigned probes = 0;
  std::size_t selected_final = trials.size();
  for (std::size_t i = 0; i < trials.size(); ++i) {
    const auto& trial = trials[i];
    INFO("trial=" << i << " stage=" << trial.stage << " probe=" << trial.search_probe
         << " feasible=" << trial.feasible << " selected=" << trial.accepted
         << " bytes=" << trial.stored_bytes);
    REQUIRE(trial.stage < selected.size());
    if (trial.accepted) {
      CHECK(trial.feasible);
      ++selected[trial.stage];
      CHECK(trial.certificate_lower >= options.fidelity_target);
      CHECK(trial.certificate_upper <= 2.0 - options.fidelity_target);
      if (trial.stage == last_stage) selected_final = i;
    }
    if (trial.search_probe != 0) {
      CHECK(trial.stage == last_stage);
      ++probes;
    }
    if (trial.stage == last_stage && trial.feasible)
      smallest = std::min(smallest, trial.stored_bytes);
    if (trial.stage < last_stage) {
      REQUIRE(i < ordinary.size());
      const auto& old = ordinary[i];
      CHECK(trial.stage == old.stage);
      CHECK(trial.attempt == old.attempt);
      CHECK(trial.accepted == old.accepted);
      CHECK(trial.factor == old.factor);
      CHECK(trial.tau == old.tau);
      CHECK(trial.stored_bytes == old.stored_bytes);
      CHECK(trial.angle == old.angle);
      CHECK(trial.log_norm == old.log_norm);
    }
  }
  for (const auto count : selected) CHECK(count == 1);
  REQUIRE(probes > 0);  // A no-op policy must not satisfy this regression.
  CHECK(probes <= 2);
  REQUIRE(selected_final < trials.size());
  CHECK(storage.serialized_state_bytes == smallest);
  CHECK(storage.serialized_state_bytes == trials[selected_final].stored_bytes);
  // This fixture must exercise retaining an earlier candidate after a later
  // rejected or larger probe, rather than merely committing the last trial.
  REQUIRE(selected_final + 1 < trials.size());
  CHECK_FALSE(trials.back().accepted);
  CHECK((!trials.back().feasible || trials.back().stored_bytes >= smallest));
  CHECK(searched.stats().encode_round_error_bounds.size() == planned.stages.size() + 1);
  CHECK(baseline.amplitudes(indices) == baseline_values);
}

TEST_CASE("an explicit window budget skips optional final fidelity probes",
          "[integration][fidelity-search]") {
  using namespace compqsim;
  const auto circuit = workload(3);
  Options options;
  options.block_qubits = 12; options.group_qubits = 13;
  options.window_host_budget_mb = 64;  // Ample for this 128 KiB state.
  auto baseline = simulate(circuit, options);
  options.fidelity_search = FidelitySearch::kFinalSearch;
  auto searched = simulate(circuit, options);
  const auto& original = baseline.stats().compression_trials;
  const auto& trials = searched.stats().compression_trials;
  REQUIRE(trials.size() == original.size());
  for (std::size_t i = 0; i < trials.size(); ++i) {
    CHECK(trials[i].search_probe == 0);
    CHECK(trials[i].accepted == original[i].accepted);
    CHECK(trials[i].factor == original[i].factor);
    CHECK(trials[i].stored_bytes == original[i].stored_bytes);
  }
  CHECK(searched.storage_summary().serialized_state_bytes ==
        baseline.storage_summary().serialized_state_bytes);
  const auto reference = test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  const auto values = searched.amplitudes(indices);
  CHECK(values == baseline.amplitudes(indices));
  CHECK(quality(values, reference).h >= options.fidelity_target);
}

TEST_CASE("absolute H proposals reproduce direct ABS before feedback and preserve zero planes",
          "[integration][fidelity-absolute]") {
  using namespace compqsim;
  CircuitBuilder builder(12);
  for (unsigned q = 0; q < 12; ++q) builder.ry(.13 + .021 * q, q);
  const auto circuit = builder.cnot(0, 11).ry(.317, 3).build();
  const auto reference = test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  Options direct;
  direct.block_qubits = 12; direct.group_qubits = 12;
  direct.error_control = ErrorControl::kAbsolute;
  direct.abs_error_bound = 1e-6;
  REQUIRE(plan(circuit, direct).stages.size() == 1);
  auto absolute = simulate(circuit, direct);
  const auto absolute_values = absolute.amplitudes(indices);
  const auto absolute_storage = absolute.storage_summary();
  REQUIRE(absolute_storage.native_planes > 0);
  REQUIRE(absolute_storage.zero_planes == 1);

  Options controlled = direct;
  controlled.error_control = ErrorControl::kFidelity;
  controlled.abs_error_bound = 0.0;
  controlled.fidelity_proposal = FidelityProposal::kAbsolute;
  controlled.fidelity_abs_error_bound = direct.abs_error_bound;
  auto result = simulate(circuit, controlled);
  const auto& trials = result.stats().compression_trials;
  REQUIRE(trials.size() == 1);
  CHECK(trials.front().accepted);
  CHECK(trials.front().feasible);
  CHECK_FALSE(trials.front().exact);
  CHECK(trials.front().absolute_bound == direct.abs_error_bound);
  CHECK(trials.front().native_planes > 0);
  CHECK(result.storage_summary().serialized_state_bytes == absolute_storage.serialized_state_bytes);
  const auto values = result.amplitudes(indices);
  CHECK(values == absolute_values);  // Fails if RMS or the .99 margin scales this ABS proposal.
  CHECK(quality(values, reference).h >= controlled.fidelity_target);
  for (const auto value : values) CHECK(value.imag() == 0.0);

  Options defaults;
  defaults.block_qubits = 12; defaults.group_qubits = 12;
  auto default_result = simulate(circuit, defaults);
  defaults.fidelity_proposal = FidelityProposal::kPlaneRms;
  auto explicit_rms = simulate(circuit, defaults);
  CHECK(default_result.amplitudes(indices) == explicit_rms.amplitudes(indices));
  CHECK(default_result.storage_summary().serialized_state_bytes ==
        explicit_rms.storage_summary().serialized_state_bytes);
  for (const auto& trial : default_result.stats().compression_trials)
    CHECK(trial.absolute_bound == 0.0);
}

TEST_CASE("absolute H proposals retain whole-stage feedback and cumulative fidelity certification",
          "[integration][fidelity-absolute]") {
  using namespace compqsim;
  const auto circuit = workload(3);
  const auto reference = test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  Options options;
  options.block_qubits = 12; options.group_qubits = 13;
  options.fidelity_proposal = FidelityProposal::kAbsolute;
  options.fidelity_abs_error_bound = .001 / std::sqrt(double(reference.size()));
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  auto result = simulate(circuit, options);
  CHECK(quality(result.amplitudes(indices), reference).h >= options.fidelity_target);
  REQUIRE(result.stats().native_compress_calls > 0);
  const auto& trials = result.stats().compression_trials;
  REQUIRE_FALSE(trials.empty());
  std::size_t committed = 0;
  double previous_factor = 1.5;
  bool previous_exact = false;
  for (const auto& trial : trials) {
    INFO("stage=" << trial.stage << " attempt=" << trial.attempt
         << " bound=" << trial.absolute_bound << " factor=" << trial.factor);
    CHECK(trial.stage == committed);
    CHECK(trial.attempt <= 6);
    if (trial.attempt == 0)
      CHECK(trial.factor == (previous_exact ? 1.5 : previous_factor));
    if (trial.exact) CHECK(trial.absolute_bound == 0.0);
    else CHECK(trial.absolute_bound == options.fidelity_abs_error_bound * (trial.factor / 1.5));
    if (!trial.accepted) {
      CHECK_FALSE(trial.feasible);
      continue;
    }
    CHECK(trial.feasible);
    CHECK(trial.certificate_lower >= options.fidelity_target);
    CHECK(trial.certificate_upper <= 2.0 - options.fidelity_target);
    previous_factor = trial.factor;
    previous_exact = trial.exact;
    ++committed;
  }
  CHECK(committed == planned.stages.size());
  REQUIRE(trials.back().accepted);
  CHECK(result.storage_summary().serialized_state_bytes == trials.back().stored_bytes);
}

TEST_CASE("absolute H proposals retain rejection exact fallback and finite search boundaries",
          "[integration][fidelity-absolute]") {
  using namespace compqsim;
  SECTION("large bounds tighten six times and H target one starts exact") {
    CircuitBuilder builder(12);
    for (unsigned q = 0; q < 12; ++q) builder.ry(.13 + .021 * q, q);
    const auto circuit = builder.cnot(0, 11).ry(.317, 3).build();
    const auto reference = test::reference_statevector(circuit);
    std::vector<std::uint64_t> indices(reference.size());
    std::iota(indices.begin(), indices.end(), std::uint64_t{0});
    Options raw;
    raw.codec = "raw"; raw.block_qubits = 12; raw.group_qubits = 12;
    auto exact_reference = simulate(circuit, raw);
    const auto exact_values = exact_reference.amplitudes(indices);
    for (const double target : {.999, 1.0}) {
      Options options;
      options.block_qubits = 12; options.group_qubits = 12;
      options.fidelity_proposal = FidelityProposal::kAbsolute;
      options.fidelity_abs_error_bound = 1e6;
      options.fidelity_target = target;
      auto result = simulate(circuit, options);
      const auto& trials = result.stats().compression_trials;
      REQUIRE(trials.size() == (target == 1.0 ? 1 : 7));
      for (std::size_t i = 0; i + 1 < trials.size(); ++i) {
        CHECK_FALSE(trials[i].accepted);
        CHECK_FALSE(trials[i].feasible);
        CHECK_FALSE(trials[i].exact);
        CHECK(trials[i].attempt == i);
        CHECK(trials[i].native_planes > 0);
        CHECK(trials[i + 1].absolute_bound < trials[i].absolute_bound);
      }
      CHECK(trials.back().accepted);
      CHECK(trials.back().feasible);
      CHECK(trials.back().exact);
      CHECK(trials.back().absolute_bound == 0.0);
      CHECK(result.amplitudes(indices) == exact_values);
      // The compression certificate excludes FP32 gate rounding, so H=1 is
      // checked against the exact FP32 execution, not asserted against FP64.
      if (target < 1.0) CHECK(quality(exact_values, reference).h >= target);
    }
  }
  SECTION("an overflowing optional ABS probe preserves its finite accepted candidate") {
    const auto circuit = CircuitBuilder(4).h(0).ry(.31, 3).cnot(0, 3).build();
    Options options;
    options.block_qubits = 4; options.group_qubits = 4;
    options.fidelity_proposal = FidelityProposal::kAbsolute;
    options.fidelity_abs_error_bound = std::numeric_limits<double>::max();
    auto baseline = simulate(circuit, options);
    options.fidelity_search = FidelitySearch::kFinalSearch;
    auto searched = simulate(circuit, options);
    const auto& trials = searched.stats().compression_trials;
    REQUIRE(trials.size() == 1);
    CHECK(trials.front().accepted);
    CHECK(trials.front().feasible);
    CHECK(trials.front().search_probe == 0);
    CHECK(std::isfinite(trials.front().absolute_bound));
    CHECK(searched.storage_summary().serialized_state_bytes ==
          baseline.storage_summary().serialized_state_bytes);
    std::vector<std::uint64_t> indices(16);
    std::iota(indices.begin(), indices.end(), std::uint64_t{0});
    CHECK(searched.amplitudes(indices) == baseline.amplitudes(indices));
  }
}
