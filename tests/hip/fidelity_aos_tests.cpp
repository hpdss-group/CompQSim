// H certification is representation-independent: real 2N-scalar native packets
// pass through production stages, wire exchange and retained-result decoding.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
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
  std::vector<std::uint64_t> indices(n);
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  return indices;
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

void check_single_stream_storage(const StorageSummary& storage, const std::string& codec) {
  CHECK(storage.planar_blocks == 0);
  CHECK(storage.native_planes == 0);
  CHECK(storage.raw_planes == 0);
  CHECK(storage.zero_planes == 0);
  CHECK(storage.block_count == storage.raw_blocks + storage.zero_blocks + storage.interleaved_blocks);
  const auto native_header = codec == "hipsz" ? 31u : 29u;
  CHECK(storage.serialized_state_bytes == storage.payload_bytes +
        21 * (storage.raw_blocks + storage.zero_blocks) + native_header * storage.interleaved_blocks);
}
}  // namespace

TEST_CASE("interleaved H proposals preserve complex quality and multistage certification",
          "[integration][fidelity-aos]") {
  using namespace compqsim;
  const auto circuit = complex_workload();
  const auto reference = test::reference_statevector(circuit);
  const auto indices = all_indices(reference.size());
  const auto session = execution_session_info();
  for (const auto* codec : {"pfpl_raw", "hipsz"}) {
    for (const auto proposal : {FidelityProposal::kPlaneRms, FidelityProposal::kAbsolute}) {
      INFO("codec=" << codec << " proposal=" << int(proposal) << " ranks=" << session.size);
      Options options;
      options.codec = codec;
      options.block_qubits = 12; options.group_qubits = 13;
      options.fidelity_layout = FidelityLayout::kInterleaved;
      options.fidelity_proposal = proposal;
      if (proposal == FidelityProposal::kAbsolute) options.fidelity_abs_error_bound = 1e-6;
      // Small aggregation batches exercise the actual mixed-format wire path.
      options.aggregate_blocks = 1; options.aggregate_bytes = 4096;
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
      check_single_stream_storage(storage, codec);
      REQUIRE(storage.interleaved_blocks > 0);
      CHECK(storage.raw_state_bytes == (std::uint64_t{8} << 14));
      const auto values = result.amplitudes(indices);
      const double h = external_h(values, reference);
      CHECK(h >= options.fidelity_target);
      const auto& trials = result.stats().compression_trials;
      REQUIRE_FALSE(trials.empty());
      REQUIRE_FALSE(result.stats().encode_round_error_bounds.empty());
      CHECK(result.stats().encode_round_error_bounds.front() == 0.0);
      double a = 0.0, lower_log = 0.0, upper_log = 0.0;
      std::size_t committed = 0;
      std::uint64_t selected_native = 0;
      for (const auto& trial : trials) {
        CAPTURE(trial.stage, trial.attempt);
        CHECK(trial.stage == committed);
        CHECK(trial.attempt <= 6);
        if (proposal == FidelityProposal::kAbsolute)
          CHECK(trial.absolute_bound == (trial.exact ? 0.0 :
                options.fidelity_abs_error_bound * (trial.factor / 1.5)));
        else CHECK(trial.absolute_bound == 0.0);
        if (trial.accepted) {
          REQUIRE(trial.feasible);
          a += trial.angle;
          lower_log += trial.norm_gain_active ? trial.norm_gain_log_norm_lower : trial.log_norm;
          upper_log += trial.norm_gain_active ? trial.norm_gain_log_norm_upper : trial.log_norm;
          ++committed;
          selected_native += trial.native_planes;
          const double delta = .99 * (1.0 - options.fidelity_target) *
                               double(committed) / double(planned.stages.size());
          CHECK(std::exp(lower_log) * std::pow(std::cos(std::min(std::acos(0.0), a / .98)), 2) >= 1.0 - delta);
          CHECK(std::exp(upper_log) <= 1.0 + delta);
        } else CHECK_FALSE(trial.feasible);
        // Rejected trials must leave exactly the preceding committed ledger.
        CHECK(std::abs(trial.certificate_lower - std::exp(lower_log) * std::pow(std::cos(std::min(std::acos(0.0), a / .98)), 2)) < 1e-14);
        CHECK(std::abs(trial.certificate_upper - std::exp(upper_log)) < 1e-14);
      }
      CHECK(committed == planned.stages.size());
      CHECK(selected_native > 0);
      REQUIRE(trials.back().accepted);
      CHECK(trials.back().stored_bytes == storage.serialized_state_bytes);
      CHECK(trials.back().native_planes == storage.interleaved_blocks);
      const auto retained = result.amplitudes({0, 37, 4096, 16383});
      const std::vector<std::complex<double>> expected{values[0], values[37], values[4096], values[16383]};
      CHECK(retained == expected);
      if (session.rank == 0)
        std::cout << "FIDELITY_AOS codec=" << codec << " proposal=" << int(proposal)
                  << " ranks=" << session.size << " stages=" << committed
                  << " remote_after_compression=" << remote_after_compression
                  << " interleaved_blocks=" << storage.interleaved_blocks
                  << " stored_bytes=" << storage.serialized_state_bytes << " H=" << h << '\n';
    }
  }
}

TEST_CASE("interleaved single-stage seed and exact target preserve the original source state",
          "[integration][fidelity-aos][boundary]") {
  using namespace compqsim;
  CircuitBuilder builder(12);
  for (unsigned q = 0; q < 12; ++q) builder.ry(.13 + .021 * q, q);
  const auto circuit = builder.cnot(0, 11).ry(.317, 3).build();
  const auto indices = all_indices(std::size_t{1} << 12);
  Options exact_options;
  exact_options.codec = "raw";
  exact_options.block_qubits = 12; exact_options.group_qubits = 12;
  auto exact_result = simulate(circuit, exact_options);
  const auto exact_values = exact_result.amplitudes(indices);
  for (const auto* codec : {"pfpl_raw", "hipsz"}) {
    for (const double target : {.999, 1.0}) {
      INFO("codec=" << codec << " target=" << target);
      Options options;
      options.codec = codec;
      options.block_qubits = 12; options.group_qubits = 12;
      options.fidelity_layout = FidelityLayout::kInterleaved;
      options.fidelity_proposal = FidelityProposal::kAbsolute;
      options.fidelity_abs_error_bound = 1e6;
      options.fidelity_target = target;
      auto result = simulate(circuit, options);
      const auto& trials = result.stats().compression_trials;
      REQUIRE(trials.size() == 1);
      const auto& selected = trials.front();
      CHECK(selected.accepted);
      CHECK(selected.feasible);
      const auto storage = result.storage_summary();
      check_single_stream_storage(storage, codec);
      CHECK(selected.stored_bytes == storage.serialized_state_bytes);
      if (target == 1.0) {
        CHECK(selected.exact);
        CHECK(selected.absolute_bound == 0.0);
        CHECK(selected.native_planes == 0);
        CHECK(storage.interleaved_blocks == 0);
        CHECK(result.amplitudes(indices) == exact_values);
      } else {
        const double seed = .99 * std::sin(.98 * std::asin(std::sqrt(.99 * (1.0 - target)))) /
                            std::sqrt(2.0 * double(indices.size()));
        CHECK_FALSE(selected.exact);
        CHECK(std::abs(selected.absolute_bound - seed) < 1e-18);
        CHECK(selected.native_planes > 0);
        CHECK(storage.interleaved_blocks > 0);
        CHECK(external_h(result.amplitudes(indices), test::reference_statevector(circuit)) >= target);
      }
      CHECK(exact_result.amplitudes(indices) == exact_values);
    }
  }
}
