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
#include "runtime/distribution.hpp"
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

void run_matrix(FidelityStrategy strategy, FidelityLayout layout, unsigned family) {
  const auto info = execution_session_info();
  const Circuit circuit = workload(family);
  Options options;
  options.fidelity_strategy = strategy; options.fidelity_layout = layout;
  options.block_qubits = 12; options.group_qubits = 13;
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  const auto reference = compqsim::test::reference_statevector(circuit);
  auto result = simulate(circuit, options);
  const auto meters_before = memory::MemoryManager::instance().device_meters(-1);
  const auto storage = result.storage_summary();
  const auto meters_after = memory::MemoryManager::instance().device_meters(-1);
  // Storage queries must not allocate a decoder or report allocator capacity.
  CHECK(meters_after.device_pool_allocs == meters_before.device_pool_allocs);
  CHECK(meters_after.device_reuse_hits == meters_before.device_reuse_hits);
  CHECK(storage.raw_state_bytes == (std::uint64_t{8} << circuit.num_qubits));
  CHECK(storage.block_count == 4);
  CHECK(storage.raw_blocks + storage.zero_blocks + storage.planar_blocks + storage.interleaved_blocks == 4);
  CHECK(storage.native_planes + storage.raw_planes + storage.zero_planes ==
        2 * storage.planar_blocks);
  check_storage(storage, layout);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  const auto values = result.amplitudes(indices);
  const auto m = quality(values, reference);
  const auto& stats = result.stats();
  INFO("strategy=" << int(strategy) << " layout=" << int(layout) << " family=" << family
       << " stages=" << planned.stages.size() << " H=" << m.h << " L2=" << m.l2);
  REQUIRE(stats.native_compress_calls > 0);
  REQUIRE(storage.native_planes + storage.interleaved_blocks > 0);
  CHECK(m.h >= options.fidelity_target());
  std::size_t accepted = 0;
  for (const auto& trial : stats.compression_trials) {
    CHECK(trial.attempt <= 6);
    if (!trial.accepted) continue;
    CHECK(trial.stage == accepted++);
    CHECK(trial.certificate_lower >= options.fidelity_target());
    CHECK(trial.certificate_upper <= 2.0 - options.fidelity_target());
  }
  CHECK(accepted == planned.stages.size());
  REQUIRE_FALSE(stats.compression_trials.empty());
  REQUIRE(stats.compression_trials.back().accepted);
  CHECK(storage.serialized_state_bytes == stats.compression_trials.back().stored_bytes);
  // Query cache and scalar statistics preserve the same decoded state.
  CHECK(std::abs(result.probability(37) - std::norm(values[37])) <= 1e-14);
  CHECK(std::abs(result.norm() * result.norm() - m.norm2) <= 1e-11);
  if (info.rank == 0)
    std::cout << "MATRIX strategy=" << int(strategy) << " layout=" << int(layout)
              << " family=" << family << " ranks=" << info.size
              << " stages=" << planned.stages.size() << " attempts="
              << stats.compression_trials.size() << " native_planes=" << stats.native_planes
              << " H=" << m.h << " L2=" << m.l2 << '\n';
}
}  // namespace

TEST_CASE("four profiles retain native packets and H in four circuit families", "[integration][matrix]") {
  for (const auto strategy : {compqsim::FidelityStrategy::kTriangle, compqsim::FidelityStrategy::kRss})
    for (const auto layout : {compqsim::FidelityLayout::kInterleaved, compqsim::FidelityLayout::kPlanar})
      for (unsigned family = 0; family < 4; ++family) run_matrix(strategy, layout, family);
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
    CHECK(m.h >= options.fidelity_target());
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

TEST_CASE("single-stage profiles preserve the budget seed and H1 exact boundary",
          "[integration][fidelity]") {
  using namespace compqsim;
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
  for (const auto strategy : {FidelityStrategy::kTriangle, FidelityStrategy::kRss}) {
    for (const auto layout : {FidelityLayout::kInterleaved, FidelityLayout::kPlanar}) {
      for (const double budget : {.001, 0.0}) {
        Options options;
        options.block_qubits = 12; options.group_qubits = 12;
        options.fidelity_strategy = strategy; options.fidelity_layout = layout;
        options.fidelity_error_budget = budget;
        REQUIRE(plan(circuit, options).stages.size() == 1);
        auto result = simulate(circuit, options);
        const auto& trials = result.stats().compression_trials;
        REQUIRE(trials.size() == 1);
        CHECK(trials.front().stage == 0);
        CHECK(trials.front().attempt == 0);
        REQUIRE(trials.back().accepted);
        CHECK(trials.front().feasible);
        const auto storage = result.storage_summary();
        check_storage(storage, layout);
        CHECK(storage.serialized_state_bytes == trials.back().stored_bytes);
        const auto values = result.amplitudes(indices);
        if (budget == 0.0) {
          CHECK(trials.size() == 1);
          CHECK(trials.front().exact);
          CHECK(trials.front().absolute_bound == 0.0);
          CHECK(trials.front().native_planes == 0);
          CHECK(result.stats().native_compress_calls == 0);
          CHECK(values == exact_values);
        } else {
          // Frozen first-stage formula, independent of the runtime helper.
          const double seed = .99 * std::sin(.98 * std::asin(
              std::sqrt(.99 * (1.0 - options.fidelity_target())))) /
              std::sqrt(2.0 * double(reference.size()));
          const double initial = budget * std::exp2(-.5 * double(circuit.num_qubits));
          const double expected = initial * ((1.5 * (seed / initial)) / 1.5);
          CHECK_FALSE(trials.front().exact);
          CHECK(trials.front().absolute_bound == expected);
          CHECK(std::abs(trials.front().absolute_bound - seed) < 1e-18);
          CHECK(trials.front().native_planes > 0);
          CHECK(quality(values, reference).h >= options.fidelity_target());
          REQUIRE(result.stats().native_compress_calls > 0);
          if (layout == FidelityLayout::kPlanar) CHECK(result.storage_summary().zero_planes == 1);
        }
        for (const auto value : values) CHECK(value.imag() == 0.0);
        CHECK(exact_reference.amplitudes(indices) == exact_values);
      }
    }
  }
}

TEST_CASE("multi-stage profiles retain ABS scaling and complete accepted ledgers",
          "[integration][fidelity]") {
  using namespace compqsim;
  const auto circuit = workload(3);
  const auto reference = test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  const auto session = execution_session_info();
  for (const auto strategy : {FidelityStrategy::kTriangle, FidelityStrategy::kRss}) {
    for (const auto layout : {FidelityLayout::kInterleaved, FidelityLayout::kPlanar}) {
      Options options;
      options.block_qubits = 12; options.group_qubits = 13;
      options.aggregate_blocks = 1; options.aggregate_bytes = 4096;
      options.fidelity_strategy = strategy; options.fidelity_layout = layout;
      CAPTURE(int(strategy), int(layout), session.size);
      const double initial = options.fidelity_error_budget * std::exp2(-.5 * double(circuit.num_qubits));
      const auto planned = plan(circuit, options);
      REQUIRE(planned.stages.size() >= 2);
      std::size_t remote_after_compression = 0;
      for (std::size_t stage = 1; stage < planned.stages.size(); ++stage) {
        const StageDistribution before(planned.layout, planned.stages[stage - 1].inner,
                                       session.size, ExecutorPolicy::kRoundRobin);
        const StageDistribution after(planned.layout, planned.stages[stage].inner,
                                      session.size, ExecutorPolicy::kRoundRobin);
        for (BlockId id = 0; id < planned.layout.num_blocks(); ++id)
          remote_after_compression += before.holder(id) != after.holder(id);
      }
      if (session.size == 2) REQUIRE(remote_after_compression > 0);
      auto result = simulate(circuit, options);
      const auto values = result.amplitudes(indices);
      // Keep the frozen RSS complex-fixture failure visible during refactoring.
      CHECK(quality(values, reference).h >= options.fidelity_target());
      const auto storage = result.storage_summary();
      check_storage(storage, layout);
      CHECK(storage.raw_state_bytes == (std::uint64_t{8} << circuit.num_qubits));
      const auto& trials = result.stats().compression_trials;
      REQUIRE_FALSE(trials.empty());
      CHECK(trials.front().factor == 1.5);
      double angle = 0.0, lower = 0.0, upper = 0.0;
      std::size_t committed = 0;
      std::uint64_t selected_native = 0;
      for (const auto& trial : trials) {
        CAPTURE(trial.stage, trial.attempt);
        CHECK(trial.stage == committed);
        CHECK(trial.attempt <= 6);
        if (trial.exact) CHECK(trial.absolute_bound == 0.0);
        else CHECK(trial.absolute_bound == initial * (trial.factor / 1.5));
        if (trial.accepted) {
          REQUIRE(trial.feasible);
          CHECK(trial.certificate_lower >= options.fidelity_target());
          CHECK(trial.certificate_upper <= 2.0 - options.fidelity_target());
          angle = strategy == FidelityStrategy::kRss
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
      CHECK(storage.serialized_state_bytes == trials.back().stored_bytes);
      CHECK(trials.back().native_planes == (layout == FidelityLayout::kInterleaved
          ? storage.interleaved_blocks : storage.native_planes));
      CHECK(result.amplitudes({0, 37, 4096, 16383}) ==
          std::vector<std::complex<double>>{values[0], values[37], values[4096], values[16383]});
    }
  }
}
