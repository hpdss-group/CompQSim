// Whole-stage transactions through the real window driver. Only the acceptance
// summaries are injected; kernels, packets, persistence and queries stay real.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "communication/mpi_exchange.hpp"
#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/simulator.hpp"
#include "compression/error_control.hpp"
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/errors.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_driver.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;
namespace comm = compqsim::communication;

Options transaction_options() {
  Options options;
  options.device_id = resolve_device_id(-1, available_device_count(),
                                        execution_session_info().local_rank);
  options.block_qubits = 2;
  options.group_qubits = 3;
  options.codec = "pfpl_raw";
  options.error_control = ErrorControl::kFidelity;
  return options;
}

Circuit transaction_circuit(int ranks, unsigned minimum_qubits = 6,
                            unsigned group_qubits = 3) {
  unsigned n = minimum_qubits;
  // Every rank executes at least two windows even in the larger MPI fixtures.
  while ((std::uint64_t{1} << (n - group_qubits)) < 2 * std::uint64_t(ranks)) ++n;
  CircuitBuilder builder(n);
  for (unsigned q = 0; q < n; ++q)
    builder.ry(.21 + .03 * q, q).rz(-.17 + .07 * q, q);
  builder.cnot(0, 3).rx(.47, 1).ry(-.29, 4).cnot(1, 5)
      .rx(.23, 2).cnot(0, 4).h(5).rz(.41, 0);
  return builder.build();
}

class RejectingQualityContext final : public ExecutionContext {
 public:
  enum class Rejection { kEveryLossy, kFinalProbes };
  struct Trial {
    bool exact;
    std::size_t expected_blocks;
    std::size_t observed_blocks = 0;
    std::size_t injected_index = 0;
    bool injected = false;
    bool valid_summary = false;
  };

  RejectingQualityContext(std::unique_ptr<ExecutionContext> real, bool last,
                          Rejection mode = Rejection::kEveryLossy,
                          std::size_t final_stage = 0)
      : real_(std::move(real)), last_(last), mode_(mode), final_stage_(final_stage) {}

  std::uint64_t workspace_amplitudes() const override {
    return real_->workspace_amplitudes();
  }
  const void* workspace_handle() const override { return real_->workspace_handle(); }
  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    real_->upload_block(rank, meta, payload, len);
  }
  void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                           const void* payload, std::uint64_t len) override {
    real_->upload_block_device(rank, meta, payload, len);
  }
  void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) override {
    real_->decode_block(rank, meta);
  }
  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t qubits) override {
    real_->apply_gates_ws(gates, count, qubits);
  }
  void set_valid_range(std::uint64_t amplitudes) override {
    real_->set_valid_range(amplitudes);
  }
  void scale_working_set(std::complex<double> factor) override {
    real_->scale_working_set(factor);
  }
  EncodedResult encode_block(std::uint64_t rank, std::uint32_t b,
                             const compression::CodecParams& requested) override {
    return real_->encode_block(rank, b, requested);
  }
  AsyncEncode begin_encode(std::uint64_t rank, std::uint32_t b,
                           const compression::CodecParams& requested) override {
    return real_->begin_encode(rank, b, requested);
  }
  bool advance_encode(AsyncEncode& state, EncodedResult& out) override {
    return real_->advance_encode(state, out);
  }
  void persist(const EncodedResult& result, std::byte* dst, std::uint64_t cap) override {
    real_->persist(result, dst, cap);
  }
  void persist_to_device(const EncodedResult& result, void* dst,
                         std::uint64_t cap) override {
    real_->persist_to_device(result, dst, cap);
  }
  void persist_async(const EncodedResult& result, std::byte* dst,
                     std::uint64_t cap) override {
    real_->persist_async(result, dst, cap);
  }
  bool poll_persists() override { return real_->poll_persists(); }
  void read_workspace(std::byte* out, std::uint64_t bytes) override {
    real_->read_workspace(out, bytes);
  }
  void synchronize() override { real_->synchronize(); }
  void configure_trial(double relative_bound, bool exact,
                        std::size_t expected_blocks) override {
    real_->configure_trial(relative_bound, exact, expected_blocks);
    trials.push_back(Trial{exact, expected_blocks});
  }
  void configure_dither_trial(std::uint64_t stage, std::uint64_t attempt) override {
    real_->configure_dither_trial(stage, attempt);
  }
  void set_encode_block_id(std::uint64_t block_id) override {
    real_->set_encode_block_id(block_id);
  }
  std::vector<compression::BlockQuality> take_trial_quality() override {
    auto blocks = real_->take_trial_quality();
    auto& trial = trials.back();
    trial.observed_blocks = blocks.size();
    const auto& previous = real_->stats().compression_trials;
    const bool reject = mode_ == Rejection::kEveryLossy ||
        std::any_of(previous.begin(), previous.end(), [&](const auto& prior) {
          return prior.stage == final_stage_ && prior.feasible;
        });
    if (reject && !trial.exact && !blocks.empty()) {
      trial.injected_index = last_ ? blocks.size() - 1 : 0;
      // Exact moments of u=(1), v=(10): finite, internally consistent, and
      // deliberately outside H's norm budget even if this window was all zero.
      const std::complex<double> input{1.0, 0.0}, output{10.0, 0.0};
      blocks[trial.injected_index] =
          compression::measure_block_quality(&input, &output, 1);
      trial.injected = true;
    }
    trial.valid_summary = compression::summarize_quality(blocks).valid;
    return blocks;
  }
  const RunStats& stats() const override { return real_->stats(); }
  RunStats& stats() override { return real_->stats(); }

  std::vector<Trial> trials;

 private:
  std::unique_ptr<ExecutionContext> real_;
  bool last_;
  Rejection mode_;
  std::size_t final_stage_;
};

comm::ExchangeConfig exchange_config(const Options& options, const StateLayout& layout) {
  comm::ExchangeConfig config;
  config.message_bound = comm::message_upper_bound(options.aggregate_bytes,
                                                   options.codec, layout.block_qubits);
  return config;
}

std::vector<std::byte> source_snapshot(const CompressedState& state) {
  std::vector<const compression::CompressedBlock*> blocks;
  state.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
    if (block.meta.payload_len != 0) static_cast<void>(state.host_materialize(id));
    blocks.push_back(&block);
  });
  return comm::encode_message(comm::MessageType::kBlockBatch, blocks);
}

struct BudgetPressure {
  memory::MemoryManager& manager;
  int device;
  std::string key;
  ~BudgetPressure() {
    manager.note_external_host_usage(key, 0);
    manager.note_external_device_usage(device, key, 0);
  }
};

void require_host_rejection_preserves_source(bool reserve_quality_first) {
  const auto session = execution_session_info();
  auto options = transaction_options();
  options.host_memory_budget_mb = 8;
  options.device_memory_budget_mb = 16;
  const auto planned = plan(transaction_circuit(session.size), options);
  auto& manager = memory::MemoryManager::instance();
  REQUIRE(manager.sets_empty());
  manager.reclaim_idle(true);
  const auto initial_external_host = manager.external_host_bytes();
  {
    auto context = create_execution_context(options, planned);
    CompressedState source(planned.layout, session.rank, session.size);
    initialize_state(source, options, *context);
    const auto storage_id = source.storage_set();
    const auto original = source_snapshot(source);
    const WindowScheduler scheduler(session.size);
    const StageDistribution target(planned.layout, planned.stages.front().inner,
                                    session.size, scheduler.policy());
    if (reserve_quality_first)
      context->configure_trial(1e-4, false, target.held_count(session.rank));
    manager.reclaim_idle(true);
    const auto original_metadata = manager.metadata_bytes();
    const auto host = manager.global_accounting(MemoryTier::kHost);
    const auto used_host = host.reserved_in_use + host.reserved_idle_retained +
                           manager.external_host_bytes() + manager.metadata_bytes();
    const std::uint64_t host_budget = options.host_memory_budget_mb << 20;
    REQUIRE(used_host < host_budget);
    {
      // Model resources already held by another result/cache. This exercises
      // real admission accounting without allocating large buffers or an OOM.
      BudgetPressure pressure{manager, options.device_id,
                               "transaction-pressure:" + std::to_string(storage_id)};
      manager.note_external_host_usage(pressure.key, host_budget - used_host);
      if (reserve_quality_first) {
        const auto used_device = manager.device_occupied_bytes(options.device_id);
        const std::uint64_t device_budget = options.device_memory_budget_mb << 20;
        REQUIRE(used_device < device_budget);
        manager.note_external_device_usage(options.device_id, pressure.key,
                                            device_budget - used_device);
      }
      comm::MpiBlockExchange exchange(exchange_config(options, planned.layout));
      std::string rejected;
      try {
        static_cast<void>(execute_distributed(planned, source, options, *context,
                                              exchange, scheduler));
      } catch (const UniformConfigError& error) {
        rejected = error.what();
      }
      const std::string expected = reserve_quality_first
          ? "window admission: a single group is inadmissible"
          : "stage quality reservation failed:";
      CHECK_THAT(rejected, Catch::Matchers::ContainsSubstring(expected));
      CHECK(context->stats().compression_trials.empty());
      CHECK(source.storage_set() == storage_id);
      CHECK(manager.has_set(storage_id));
      CHECK(manager.metadata_bytes() == original_metadata);
      CHECK(source_snapshot(source) == original);
    }
  }
  CHECK(manager.external_host_bytes() == initial_external_host);
  CHECK(manager.sets_empty());
}

void require_replay_from_source(bool last) {
  const auto session = execution_session_info();
  const auto options = transaction_options();
  const auto circuit = transaction_circuit(session.size);
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  for (const auto& stage : planned.stages) {
    const BlockGroupIterator groups(planned.layout, stage.inner);
    REQUIRE(groups.group_count() >= 2 * std::uint64_t(session.size));
  }

  auto& manager = memory::MemoryManager::instance();
  REQUIRE(manager.sets_empty());
  {
    RejectingQualityContext context(create_execution_context(options, planned), last);
    CompressedState state(planned.layout, session.rank, session.size);
    // Standalone fixture identities cannot alias simulate's collective run IDs.
    REQUIRE((state.storage_set() >> 63) == 1);
    initialize_state(state, options, context);
    REQUIRE(state.held_count() == state.initial_block_count());
    REQUIRE(context.stats().encode_round_error_bounds == std::vector<double>{0.0});

    comm::MpiBlockExchange exchange(exchange_config(options, planned.layout));
    const WindowScheduler scheduler(session.size);
    auto distribution = execute_distributed(planned, state, options, context, exchange, scheduler);
    const auto& attempts = context.stats().compression_trials;
    REQUIRE(attempts.size() == 7 * planned.stages.size());
    REQUIRE(context.trials.size() == attempts.size());
    std::uint64_t accepted_local_groups = 0;
    for (std::size_t stage = 0; stage < planned.stages.size(); ++stage) {
      const BlockGroupIterator groups(planned.layout, planned.stages[stage].inner);
      const StageDistribution target(planned.layout, planned.stages[stage].inner, session.size,
                                      scheduler.policy());
      accepted_local_groups += target.held_count(session.rank) / groups.blocks_per_group();
      for (std::size_t attempt = 0; attempt < 7; ++attempt) {
        CAPTURE(stage, attempt, last);
        const auto index = stage * 7 + attempt;
        const auto& observed = context.trials[index];
        const auto& reported = attempts[index];
        CHECK(reported.stage == stage);
        CHECK(reported.attempt == attempt);
        CHECK(reported.accepted == (attempt == 6));
        CHECK(reported.exact == (attempt == 6));
        CHECK(observed.exact == (attempt == 6));
        CHECK(observed.expected_blocks == target.held_count(session.rank));
        CHECK(observed.observed_blocks == observed.expected_blocks);
        REQUIRE(observed.observed_blocks >= 2 * groups.blocks_per_group());
        CHECK(observed.injected == (attempt != 6));
        if (attempt != 6) {
          CHECK(observed.valid_summary);
          CHECK(observed.injected_index == (last ? observed.observed_blocks - 1 : 0));
          CHECK(reported.log_norm > 1.0);
        } else {
          CHECK(reported.relative_l2 == 0.0);
          CHECK(reported.angle == 0.0);
          CHECK(reported.log_norm == 0.0);
        }
      }
    }
    CHECK(context.stats().encode_round_error_bounds ==
          std::vector<double>(planned.stages.size() + 1, 0.0));
    CHECK(context.stats().attempted_groups == 7 * accepted_local_groups);
#if COMPQSIM_PROFILING
    CHECK(context.stats().groups == accepted_local_groups);
    CHECK(context.stats().stages == planned.stages.size());
#endif

    const auto run_id = comm::allocate_run_id();
    auto result = make_simulation_result(std::move(state), std::move(distribution),
                                         circuit.global_phase, context.stats(), options, run_id);
    const auto expected = test::reference_statevector(circuit);
    std::vector<std::uint64_t> indices(expected.size());
    std::iota(indices.begin(), indices.end(), std::uint64_t{0});
    // The independent oracle applies each gate once. Reusing any rejected
    // candidate as the next attempt's source changes this asymmetric circuit.
    test::require_fp32_amplitudes_close(result.amplitudes(indices), expected,
                                        test::fp32_tolerance(circuit.ops.size()));
  }
  CHECK(manager.sets_empty());
}
}  // namespace

TEST_CASE("whole-stage rejection replays early and late windows from the original state",
          "[integration][transaction][replay]") {
  SECTION("first window supplies the rejected quality") { require_replay_from_source(false); }
  SECTION("last window supplies the rejected quality") { require_replay_from_source(true); }
}

TEST_CASE("final search retains its earlier candidate when later real probes are rejected",
          "[integration][transaction][fidelity-search][earlier-candidate][stage-storage]") {
  using namespace compqsim;
  const auto session = execution_session_info();
  auto options = transaction_options();
  options.block_qubits = 12;
  options.group_qubits = 13;
  options.fidelity_layout = FidelityLayout::kInterleaved;
  const auto circuit = transaction_circuit(session.size, 14, options.group_qubits);
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  const auto final_stage = planned.stages.size() - 1;
  const auto expected = test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(expected.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  const auto check_reference = [&](const std::vector<std::complex<double>>& values) {
    REQUIRE(values.size() == expected.size());
    std::complex<double> overlap{};
    for (std::size_t i = 0; i < values.size(); ++i) {
      REQUIRE(std::isfinite(values[i].real()));
      REQUIRE(std::isfinite(values[i].imag()));
      overlap += std::conj(expected[i]) * values[i];
    }
    CHECK(1.0 - std::abs(1.0 - std::norm(overlap)) >= options.fidelity_target);
  };

  auto& manager = memory::MemoryManager::instance();
  REQUIRE(manager.sets_empty());
  std::vector<std::complex<double>> baseline_values;
  std::vector<CompressionTrialStats> baseline_trials;
  std::vector<double> baseline_bounds;
  std::uint64_t baseline_bytes = 0;
  {
    auto baseline = simulate(circuit, options);
    baseline_values = baseline.amplitudes(indices);
    baseline_trials = baseline.stats().compression_trials;
    baseline_bounds = baseline.stats().encode_round_error_bounds;
    baseline_bytes = baseline.storage_summary().serialized_state_bytes;
    check_reference(baseline_values);
  }
  REQUIRE(manager.sets_empty());
  REQUIRE_FALSE(baseline_trials.empty());

  options.fidelity_search = FidelitySearch::kFinalSearch;
  {
    // Every encode and packet is real. Only the later probes' measured quality
    // is replaced, so this coverage does not depend on a quantizer's winner.
    RejectingQualityContext context(create_execution_context(options, planned), false,
        RejectingQualityContext::Rejection::kFinalProbes, final_stage);
    CompressedState state(planned.layout, session.rank, session.size);
    initialize_state(state, options, context);
    comm::MpiBlockExchange exchange(exchange_config(options, planned.layout));
    const WindowScheduler scheduler(session.size);
    auto distribution = execute_distributed(planned, state, options, context, exchange, scheduler);
    const auto& trials = context.stats().compression_trials;
    REQUIRE(trials.size() == baseline_trials.size() + 2);
    const auto& stages = context.stats().stage_storage;
    REQUIRE(stages.size() == planned.stages.size());
    REQUIRE(context.trials.size() == trials.size());
    REQUIRE(context.stats().native_compress_calls > 0);
    std::size_t chosen = trials.size();
    unsigned probes = 0;
    for (std::size_t i = 0; i < trials.size(); ++i) {
      CAPTURE(i);
      const auto& trial = trials[i];
      const auto& observed = context.trials[i];
      if (i < baseline_trials.size()) {
        const auto& baseline = baseline_trials[i];
        CHECK_FALSE(observed.injected);
        CHECK(trial.stage == baseline.stage);
        CHECK(trial.attempt == baseline.attempt);
        CHECK(trial.accepted == baseline.accepted);
        CHECK(trial.factor == baseline.factor);
        CHECK(trial.tau == baseline.tau);
        CHECK(trial.stored_bytes == baseline.stored_bytes);
        CHECK(trial.angle == baseline.angle);
        CHECK(trial.log_norm == baseline.log_norm);
        CHECK(trial.certificate_lower == baseline.certificate_lower);
        CHECK(trial.certificate_upper == baseline.certificate_upper);
      } else {
        CHECK(observed.injected);
        CHECK(observed.valid_summary);
        CHECK(trial.stage == final_stage);
        CHECK(trial.search_probe != 0);
        CHECK_FALSE(trial.feasible);
        CHECK_FALSE(trial.accepted);
        ++probes;
      }
      if (trial.stage == final_stage && trial.accepted) {
        REQUIRE(chosen == trials.size());
        chosen = i;
      }
      if (trial.accepted) {
        REQUIRE(trial.stage < stages.size());
        CHECK(stages[trial.stage].stage == trial.stage);
        CHECK(stages[trial.stage].raw_bytes == trial.raw_bytes);
        CHECK(stages[trial.stage].stored_bytes == trial.stored_bytes);
      }
    }
    CHECK(probes == 2);
    REQUIRE(chosen + 1 < trials.size());
    CHECK(chosen + 1 == baseline_trials.size());
    CHECK(context.stats().encode_round_error_bounds == baseline_bounds);
    const auto run_id = comm::allocate_run_id();
    auto result = make_simulation_result(std::move(state), std::move(distribution),
        circuit.global_phase, context.stats(), options, run_id);
    CHECK(result.storage_summary().serialized_state_bytes == baseline_bytes);
    CHECK(result.storage_summary().serialized_state_bytes == trials[chosen].stored_bytes);
    CHECK(stages.back().stored_bytes == trials[chosen].stored_bytes);
    const auto values = result.amplitudes(indices);
    CHECK(values == baseline_values);
    check_reference(values);
  }
  CHECK(manager.sets_empty());
}

TEST_CASE("explicit device budget rejects context before private allocation",
          "[integration][transaction][budget]") {
  using namespace compqsim;
  auto options = transaction_options();
  options.device_memory_budget_mb = 1;
  options.block_qubits = 18;
  options.group_qubits = 19;
  const auto planned = plan(CircuitBuilder(20).h(18).build(), options);
  auto& manager = memory::MemoryManager::instance();
  const auto occupied = manager.device_occupied_bytes(options.device_id);
  const auto allocations = manager.device_meters(options.device_id).device_pool_allocs;
  const auto host = manager.external_host_bytes();
  REQUIRE_THROWS_WITH(create_execution_context(options, planned),
                      Catch::Matchers::ContainsSubstring("before context allocation"));
  CHECK(manager.device_occupied_bytes(options.device_id) == occupied);
  CHECK(manager.device_meters(options.device_id).device_pool_allocs == allocations);
  CHECK(manager.external_host_bytes() == host);
  CHECK(manager.sets_empty());
}

TEST_CASE("coordinated Host budget rejection preserves source bytes and storage identity",
          "[integration][transaction][budget]") {
  SECTION("stage quality reservation cannot fit") {
    require_host_rejection_preserves_source(false);
  }
  SECTION("one persistent candidate group cannot fit") {
    require_host_rejection_preserves_source(true);
  }
}
