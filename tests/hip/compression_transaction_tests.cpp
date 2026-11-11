// Whole-stage transactions through the real window driver. Only the acceptance
// summaries are injected; kernels, packets, persistence and queries stay real.
#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <tuple>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "build_config.hpp"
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
  struct Trial {
    bool exact;
    std::size_t expected_blocks;
    std::size_t observed_blocks = 0;
    std::size_t skipped_zero_blocks = 0;
    std::size_t secondary_selections = 0;
    std::size_t injected_index = 0;
    bool injected = false;
    bool valid_summary = false;
  };

  RejectingQualityContext(std::unique_ptr<ExecutionContext> real, bool last, bool reject = true)
      : real_(std::move(real)), last_(last), reject_(reject) {}

  std::uint64_t workspace_amplitudes() const override {
    return real_->workspace_amplitudes();
  }
  bool stage_pipeline_enabled() const noexcept override { return real_->stage_pipeline_enabled(); }
  void select_group_workspace(unsigned bank) override {
    real_->select_group_workspace(bank);
    if (bank == 1 && !trials.empty()) ++trials.back().secondary_selections;
  }
  void begin_overlap_gates() override { real_->begin_overlap_gates(); }
  void end_overlap_gates() override { real_->end_overlap_gates(); }
  bool overlap_gates_running(unsigned bank) override { return real_->overlap_gates_running(bank); }
  void wait_overlap_gates() override { real_->wait_overlap_gates(); }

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
  std::size_t reload_group_native(std::uint64_t rank,
      const compression::CompressedBlock* const* blocks, std::size_t count) override {
    return real_->reload_group_native(rank, blocks, count);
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
  EncodedResult encode_block(std::uint64_t rank, std::uint32_t b) override {
    return real_->encode_block(rank, b);
  }
  AsyncEncode begin_encode(std::uint64_t rank, std::uint32_t b) override {
    return real_->begin_encode(rank, b);
  }
  void prepare_group_encode_batch(std::uint64_t first, std::uint64_t count,
                                  void (*after_submit)(void*) = nullptr, void* user = nullptr) override {
    real_->prepare_group_encode_batch(first, count, after_submit, user);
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
  void configure_trial(double abs_bound, bool exact,
                        std::size_t expected_blocks) override {
    real_->configure_trial(abs_bound, exact, expected_blocks);
    trials.push_back(Trial{exact, expected_blocks});
  }
  void append_zero_quality(std::size_t count) override {
    real_->append_zero_quality(count);
    trials.back().skipped_zero_blocks += count;
  }
  std::vector<compression::BlockQuality> take_trial_quality() override {
    auto blocks = real_->take_trial_quality();
    auto& trial = trials.back();
    trial.observed_blocks = blocks.size();
    std::size_t exact_zero_summaries = 0;
    for (const auto& block : blocks) {
      const auto& m = block.moments;
      if (m.n == 0.0 && m.o == 0.0 && m.d_re == 0.0 && m.d_im == 0.0 &&
          m.e == 0.0 && m.nonfinite == 0 && block.projection == std::complex<double>{} &&
          block.residual == 0.0 && block.residual_overlap == std::complex<double>{})
        ++exact_zero_summaries;
    }
    CHECK(exact_zero_summaries >= trial.skipped_zero_blocks);
    if (reject_ && !trial.exact && !blocks.empty()) {
      trial.injected_index = last_ ? blocks.size() - 1 : 0;
      // Exact moments of u=(1,0), v=(10,10): finite and consistent, with
      // both excessive norm and a nonzero angle that no scalar gain can repair.
      // This also rejects when injection replaces the sole nonzero basis block.
      const std::complex<double> input[] = {{1.0, 0.0}, {0.0, 0.0}};
      const std::complex<double> output[] = {{10.0, 0.0}, {10.0, 0.0}};
      blocks[trial.injected_index] =
          compression::measure_block_quality(input, output, 2);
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
  bool reject_;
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
          // Four-profile trials may report the compensated response; the
          // injected norm fault remains visible in its unscaled measurement.
          CHECK(reported.unscaled_log_norm > 1.0);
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
// Move sparse support between groups/slots, including a Zero first slot with
// a live later slot. The batch variant seeds four live blocks in one group,
// so Raw/XOR cannot silently fall back to singleton scalar compression.
struct SparseReceipt {
  RunStats stats;
  StorageSummary storage;
  std::vector<std::complex<double>> amplitudes;
  double h = 0;
  std::uint64_t banks = 0;
};
struct PipelineSetting {
  bool had_prior = std::getenv("COMPQSIM_S3_PIPELINE") != nullptr;
  std::string saved = had_prior ? std::getenv("COMPQSIM_S3_PIPELINE") : "";
  explicit PipelineSetting(bool on) { ::setenv("COMPQSIM_S3_PIPELINE", on ? "1" : "0", 1); }
  ~PipelineSetting() { if (had_prior) ::setenv("COMPQSIM_S3_PIPELINE", saved.c_str(), 1);
                      else ::unsetenv("COMPQSIM_S3_PIPELINE"); }
};
SparseReceipt require_sparse_zero_groups(Options options, bool reject = false, bool batched = false,
                                bool pipeline = false, unsigned test_b = 0, unsigned test_g = 0) {
  const auto session = execution_session_info();
  const unsigned b = test_b ? test_b : batched ? 16 : 12;  // Scalar Pcodec planes require at least 4096 values.
  options.block_qubits = b;
  // Geometry, not a batching switch, selects the native capacity.
  options.group_qubits = test_g ? test_g : b + (pipeline ? 6 : batched ? 2 : 1);
  unsigned n = pipeline ? std::max<unsigned>(b + 4, options.group_qubits + 1) : b + 4;
  if (pipeline)
    while ((std::uint64_t{1} << (n - options.group_qubits)) < 2 * std::uint64_t(session.size)) ++n;
  CircuitBuilder builder(n);
  if (test_b) builder.ry(.37, 0).rz(.29, 0);  // Both planes are live before compression.
  if (batched) builder.h(b).h(b + 1);
  // Seed successive groups so early loading cannot be hidden by an all-Zero
  // successor. Initial sparse stages still exercise Zero skips and regrouping.
  if (pipeline)
    for (unsigned q = b + 2; q < n; ++q) builder.h(q);
  auto circuit = builder.x(0).s(0).x(b).x(b + 1).cnot(0, b)
      .y(b + 2).cnot(b + 2, b + 1).x(b + 3).cz(0, b + 3).x(b).build();
  circuit.global_phase = .37;
  const auto planned = plan(circuit, options);
  REQUIRE(comm::allreduce_and(planned.stages.size() >= 2));
  std::size_t regroupings = 0, migrations = 0;
  for (std::size_t i = 1; i < planned.stages.size(); ++i) {
    regroupings += planned.stages[i - 1].inner != planned.stages[i].inner;
    const StageDistribution before(planned.layout, planned.stages[i - 1].inner,
                                    session.size, ExecutorPolicy::kRoundRobin);
    const StageDistribution after(planned.layout, planned.stages[i].inner,
                                   session.size, ExecutorPolicy::kRoundRobin);
    for (BlockId id = 0; id < planned.layout.num_blocks(); ++id)
      migrations += before.holder(id) != after.holder(id);
  }
  REQUIRE(comm::allreduce_and(regroupings > 0));
  if (session.size == 2) REQUIRE(comm::allreduce_and(migrations > 0));
  auto& manager = memory::MemoryManager::instance();
  REQUIRE(comm::allreduce_and(manager.sets_empty()));
  SparseReceipt receipt;
  {
    RejectingQualityContext context(create_execution_context(options, planned), false, reject);
    const bool enabled = context.stage_pipeline_enabled();
    if (pipeline) {
      const char* setting = std::getenv("COMPQSIM_S3_PIPELINE");
      REQUIRE(comm::allreduce_and(enabled == (!setting || std::string(setting) != "0")));
    }
    CompressedState state(planned.layout, session.rank, session.size);
    initialize_state(state, options, context);
    comm::MpiBlockExchange exchange(exchange_config(options, planned.layout));
    const WindowScheduler scheduler(session.size);
    auto distribution = execute_distributed(planned, state, options, context, exchange, scheduler);
    const auto& reported = context.stats().compression_trials;
    REQUIRE(comm::allreduce_and(context.trials.size() == reported.size()));
    std::uint64_t skipped = 0, secondary_selections = 0;
    std::size_t accepted = 0;
    for (std::size_t i = 0; i < context.trials.size(); ++i) {
      const auto& trial = context.trials[i];
      CAPTURE(i, reported[i].stage, reported[i].attempt, trial.exact);
      CHECK(trial.observed_blocks == trial.expected_blocks);
      skipped += trial.skipped_zero_blocks;
      secondary_selections += trial.secondary_selections;
      if (trial.exact) {
        CHECK(trial.skipped_zero_blocks == 0);
        CHECK(trial.secondary_selections == 0);
      }
      if (reject) {
        CHECK(trial.injected == !trial.exact);
        CHECK(reported[i].accepted == trial.exact);
      }
      if (reported[i].accepted) CHECK(reported[i].stage == accepted++);
    }
    CHECK(accepted == planned.stages.size());
    receipt.banks = comm::allreduce_sum_u64(secondary_selections);
    if (pipeline && enabled && !(kContractChecks && session.size > 1) &&
        (!test_b || session.size == 1))
      CHECK(receipt.banks > 0);
    const auto total_skipped = comm::allreduce_sum_u64(skipped);
    const auto native_calls = comm::allreduce_sum_u64(context.stats().native_compress_calls);
    if (batched)
      CHECK(comm::allreduce_sum_u64(context.stats().native_batched_encode_streams) > 0);
    if (options.fidelity_error_budget == 0.0) {
      CHECK(total_skipped == 0);
      CHECK(native_calls == 0);
      CHECK(context.trials.size() == planned.stages.size());
      for (const auto& trial : context.trials) CHECK(trial.exact);
    } else {
      CHECK(total_skipped > 0);  // Output checks alone would not prove skip was exercised.
      CHECK(native_calls > 0);   // The 12-way matrix also enters each real native backend.
      if (reject) CHECK(context.trials.size() == 7 * planned.stages.size());
    }
    receipt.stats = context.stats();
    auto result = make_simulation_result(std::move(state), std::move(distribution),
        circuit.global_phase, context.stats(), options, comm::allocate_run_id());
    auto reference = circuit;
    if (pipeline) {
      // q1..q(b-1) are untouched |0>. Compute the entire active subspace using
      // the independent CPU interpreter without allocating a 2^n host state.
      reference.num_qubits = n - b + 1;
      for (auto& op : reference.ops)
        for (auto& q : op.qubits) {
          REQUIRE((q == 0 || q >= b));
          if (q != 0) q -= b - 1;
        }
    }
    const auto expected = test::reference_statevector(reference);
    std::vector<std::uint64_t> indices(expected.size());
    std::iota(indices.begin(), indices.end(), std::uint64_t{0});
    if (pipeline)
      for (auto& index : indices) index = ((index >> 1) << b) | (index & 1);
    const auto actual = result.amplitudes(indices);
    receipt.amplitudes = actual;
    if (pipeline) {
      double support_norm2 = 0.0;
      for (const auto amplitude : actual) support_norm2 += std::norm(amplitude);
      const auto full_norm = result.norm();
      // Both measure the actual state. Any amplitude in omitted basis states
      // increases only the complete streamed norm.
      // Query materialization may apply a non-unit gain in FP32, whereas norm()
      // scales the reduced norm analytically. Account only for that rounding.
      const double scaling_roundoff = test_b &&
          receipt.stats.compression_trials.back().reconstruction_gain != 1.0f
          ? 4 * std::numeric_limits<float>::epsilon() * full_norm * full_norm : 0.0;
      CHECK(std::abs(full_norm * full_norm - support_norm2) < 1e-10 + scaling_roundoff);
    }
    REQUIRE(comm::allreduce_and(actual.size() == expected.size()));
    bool finite = true, correct_sign = true;
    double outside_support = 0.0, phase_error = 0.0;
    std::complex<double> overlap{};
    for (std::size_t i = 0; i < actual.size(); ++i) {
      finite = finite && std::isfinite(actual[i].real()) && std::isfinite(actual[i].imag());
      const auto component = std::conj(expected[i]) * actual[i];
      overlap += component;
      if (expected[i] == std::complex<double>{})
        outside_support = std::max(outside_support, std::abs(actual[i]));
      else {
        correct_sign = correct_sign && component.real() > 0.0;
        phase_error = std::max(phase_error, std::abs(component.imag()));
      }
    }
    REQUIRE(comm::allreduce_and(finite));
    if (reject || options.fidelity_error_budget == 0.0)
      test::require_fp32_amplitudes_close(actual, expected, test::kFp32Short);
    // Lossy quantization may change magnitude even for exact basis gates.
    // Check raw H independently, without normalization or phase alignment.
    receipt.h = 1.0 - std::abs(1.0 - std::norm(overlap));
    CHECK(receipt.h >= .999);
    CHECK(outside_support == 0.0);
    CHECK(correct_sign);
    // The original basis fixture has an exact relative phase. General RY/RZ
    // input permits the independently checked lossy H error in either plane.
    if (!test_b) CHECK(phase_error <= test::kFp32Short.atol);
    const auto storage = result.storage_summary();
    receipt.storage = storage;
    CHECK(storage.block_count == planned.layout.num_blocks());
    // Y/CZ may create signed zeros in materialized groups. These need not use
    // the canonical Zero packet, while skipped groups must still remain Zero.
    if (!test_b && options.fidelity_error_budget != 0.0 && !reject)
      CHECK(storage.zero_blocks > 0);
  }
  CHECK(manager.sets_empty());
  return receipt;
}

}  // namespace

TEST_CASE("whole-stage rejection replays early and late windows from the original state",
          "[integration][transaction][replay]") {
  SECTION("first window supplies the rejected quality") { require_replay_from_source(false); }
  SECTION("last window supplies the rejected quality") { require_replay_from_source(true); }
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

TEST_CASE("zero groups preserve complete quality and mixed regrouped states in all 12 modes",
          "[integration][transaction][zero-skip]") {
  for (const auto strategy : {FidelityStrategy::kTriangle, FidelityStrategy::kRss})
    for (const auto layout : {FidelityLayout::kInterleaved, FidelityLayout::kPlanar})
      for (const auto* codec : {"pfpl_raw", "pfpl_xor", "pcodec"}) {
        CAPTURE(int(strategy), int(layout), codec);
        auto options = transaction_options();
        options.fidelity_strategy = strategy;
        options.fidelity_layout = layout;
        options.codec = codec;
        require_sparse_zero_groups(options);
      }
}

TEST_CASE("sparse zero groups coexist with actual Raw/XOR batches",
          "[integration][transaction][zero-skip][batch]") {
  for (const auto layout : {FidelityLayout::kInterleaved, FidelityLayout::kPlanar})
    for (const auto* codec : {"pfpl_raw", "pfpl_xor"}) {
      CAPTURE(int(layout), codec);
      auto options = transaction_options();
      options.fidelity_layout = layout;
      options.fidelity_strategy = FidelityStrategy::kRss;
      options.codec = codec;
      require_sparse_zero_groups(options, false, true);
    }
}

TEST_CASE("zero group skipping preserves rejected source replay and bypasses exact trials",
          "[integration][transaction][zero-skip][replay]") {
  for (const auto layout : {FidelityLayout::kInterleaved, FidelityLayout::kPlanar}) {
    CAPTURE(int(layout));
    auto options = transaction_options();
    options.fidelity_layout = layout;
    options.fidelity_strategy = FidelityStrategy::kRss;
    options.codec = "pcodec";
    require_sparse_zero_groups(options, true);
    options.fidelity_error_budget = 0.0;
    require_sparse_zero_groups(options);
  }
}

TEST_CASE("two group workspaces preserve rejected source replay and exact fallback",
          "[integration][transaction][pipeline][replay]") {
  auto options = transaction_options();
  options.fidelity_layout = FidelityLayout::kPlanar;
  options.fidelity_strategy = FidelityStrategy::kRss;
  options.codec = "pcodec";
  require_sparse_zero_groups(options, true, true, true);
}

TEST_CASE("adaptive group pipelines preserve scalar and native width trajectories",
          "[integration][transaction][adaptive-pipeline]") {
  for (const auto [b, g] : {std::pair{16u, 22u}, {16u, 21u}, {16u, 20u},
                           {16u, 18u}, {16u, 17u}, {12u, 13u}}) {
    auto options = transaction_options();
    options.fidelity_strategy = FidelityStrategy::kRss;
    options.fidelity_layout = FidelityLayout::kPlanar;
    options.codec = "pcodec";
    SparseReceipt off, on;
    { PipelineSetting setting(false); off = require_sparse_zero_groups(options, false, b == 16, true, b, g); }
    { PipelineSetting setting(true); on = require_sparse_zero_groups(options, false, b == 16, true, b, g); }
    CAPTURE(b, g, execution_session_info().size, on.banks);
    const auto capacity = b == 16 ? std::uint64_t{1} << (g - b) : 0;
    CHECK(off.stats.native_batch_capacity_blocks == capacity);
    CHECK(on.stats.native_batch_capacity_blocks == capacity);
    CHECK(off.banks == 0);
    CHECK(off.h == on.h);
    CHECK(off.amplitudes == on.amplitudes);  // Entire active support; no normalization.
    CHECK(off.storage.serialized_state_bytes == on.storage.serialized_state_bytes);
    CHECK(off.storage.reconstruction_gain == on.storage.reconstruction_gain);
    CHECK(off.stats.encode_round_error_bounds == on.stats.encode_round_error_bounds);
    REQUIRE(off.stats.stage_storage.size() == on.stats.stage_storage.size());
    for (std::size_t i = 0; i < off.stats.stage_storage.size(); ++i)
      CHECK(off.stats.stage_storage[i].stored_bytes == on.stats.stage_storage[i].stored_bytes);
    REQUIRE(off.stats.compression_trials.size() == on.stats.compression_trials.size());
    const auto key = [](const CompressionTrialStats& t) {
      return std::tie(t.stage, t.attempt, t.accepted, t.feasible, t.search_probe, t.exact,
          t.absolute_bound, t.compensated_retry, t.input_reconstruction_gain,
          t.reconstruction_gain, t.angle, t.log_norm, t.raw_bytes, t.stored_bytes);
    };
    for (std::size_t i = 0; i < off.stats.compression_trials.size(); ++i)
      CHECK(key(off.stats.compression_trials[i]) == key(on.stats.compression_trials[i]));
    if (execution_session_info().rank == 0)
      std::cout << "ADAPTIVE b=" << b << " g=" << g << " capacity=" << capacity
                << " banks=" << on.banks << " H=" << on.h << '\n';
  }
  // AoS exercises its own output readback while the other bank is active.
  auto options = transaction_options();
  options.codec = "pcodec";
  options.fidelity_strategy = FidelityStrategy::kRss;
  options.fidelity_layout = FidelityLayout::kInterleaved;
  PipelineSetting enabled(true);
  require_sparse_zero_groups(options, false, true, true, 16, 18);
}

TEST_CASE("adaptive pipeline respects the original private memory admission",
          "[integration][transaction][adaptive-pipeline][budget]") {
  auto options = transaction_options();
  options.block_qubits = 16; options.group_qubits = 22;
  options.fidelity_layout = FidelityLayout::kPlanar;
  options.codec = "pcodec";
  const auto planned = plan(transaction_circuit(execution_session_info().size, 24, 22), options);
  auto& manager = memory::MemoryManager::instance();
  REQUIRE(manager.sets_empty());
  manager.reclaim_idle(true);
  std::uint64_t occupied = 0;
  {
    PipelineSetting disabled(false);
    const auto context = create_execution_context(options, planned);
    REQUIRE(context->stats().native_batch_capacity_blocks == 64);
    occupied = manager.device_occupied_bytes(options.device_id);
  }
  constexpr std::uint64_t mib = 1u << 20;
  options.device_memory_budget_mb = (occupied + mib - 1) / mib;
  PipelineSetting enabled(true);
  {
    const auto context = create_execution_context(options, planned);
    CHECK(context->stats().native_batch_capacity_blocks == 64);
    CHECK_FALSE(context->stage_pipeline_enabled());  // B64 fits; another dense bank does not.
  }
  REQUIRE(options.device_memory_budget_mb > 16);
  options.device_memory_budget_mb -= 16;
  const auto context = create_execution_context(options, planned);
  CHECK(context->stats().native_batch_capacity_blocks < 64);
  CHECK(context->stats().native_batch_capacity_blocks > 0);
}

TEST_CASE("skipped Zero quality obeys trial activation capacity and reset",
          "[integration][transaction][zero-skip][boundary]") {
  const auto options = transaction_options();
  const auto planned = plan(CircuitBuilder(6).x(3).build(), options);
  auto context = create_execution_context(options, planned);
  CHECK_THROWS_AS(context->append_zero_quality(1), std::logic_error);
  context->configure_trial(1e-4, false, 2);
  context->append_zero_quality(1);
  CHECK_THROWS_AS(context->append_zero_quality(2), std::logic_error);
  context->append_zero_quality(1);  // Rejection did not consume remaining capacity.
  const auto first = context->take_trial_quality();
  REQUIRE(comm::allreduce_and(first.size() == 2));
  for (const auto& block : first) {
    CHECK(block.moments.n == 0.0);
    CHECK(block.moments.o == 0.0);
    CHECK(block.moments.e == 0.0);
    CHECK(block.moments.d_re == 0.0);
    CHECK(block.moments.d_im == 0.0);
    CHECK(block.moments.nonfinite == 0);
    CHECK(block.projection == std::complex<double>{});
    CHECK(block.residual == 0.0);
    CHECK(block.residual_overlap == std::complex<double>{});
  }
  CHECK_THROWS_AS(context->append_zero_quality(1), std::logic_error);
  context->configure_trial(0.0, true, 1);
  CHECK_THROWS_AS(context->append_zero_quality(1), std::logic_error);
  CHECK(context->take_trial_quality().empty());
  context->configure_trial(1e-4, false, 2);
  context->append_zero_quality(2);
  context->configure_trial(1e-4, false, 1);  // Reconfiguration drops the previous attempt.
  context->append_zero_quality(1);
  CHECK(context->take_trial_quality().size() == 1);
}
