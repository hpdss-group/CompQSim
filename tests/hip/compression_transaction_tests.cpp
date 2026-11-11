// Real runtime replay; only the rejection summary is injected.
#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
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
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_driver.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;
namespace comm = compqsim::communication;

struct PipelineSetting {
  bool had_prior = std::getenv("COMPQSIM_S3_PIPELINE") != nullptr;
  std::string saved = had_prior ? std::getenv("COMPQSIM_S3_PIPELINE") : "";
  explicit PipelineSetting(bool on) { ::setenv("COMPQSIM_S3_PIPELINE", on ? "1" : "0", 1); }
  ~PipelineSetting() {
    if (had_prior) ::setenv("COMPQSIM_S3_PIPELINE", saved.c_str(), 1);
    else ::unsetenv("COMPQSIM_S3_PIPELINE");
  }
};

// Delegate every device operation unchanged. This wrapper observes bank use and
// injects a finite, unrepairable quality only after all real packets were made.
class RejectingContext final : public ExecutionContext {
 public:
  RejectingContext(std::unique_ptr<ExecutionContext> real, bool reject)
      : real_(std::move(real)), reject_(reject) {}
  std::uint64_t workspace_amplitudes() const override { return real_->workspace_amplitudes(); }
  bool stage_pipeline_enabled() const noexcept override { return real_->stage_pipeline_enabled(); }
  void select_group_workspace(unsigned bank) override {
    real_->select_group_workspace(bank);
    if (bank == 1) { CHECK_FALSE(exact_); ++banks; }
  }
  void begin_overlap_gates() override { real_->begin_overlap_gates(); }
  void end_overlap_gates() override { real_->end_overlap_gates(); }
  bool overlap_gates_running(unsigned bank) override { return real_->overlap_gates_running(bank); }
  void wait_overlap_gates() override { real_->wait_overlap_gates(); }
  void upload_block(std::uint64_t rank, const compression::BlockMeta& m,
                    const std::byte* p, std::uint64_t n) override { real_->upload_block(rank, m, p, n); }
  void upload_block_device(std::uint64_t rank, const compression::BlockMeta& m,
                           const void* p, std::uint64_t n) override { real_->upload_block_device(rank, m, p, n); }
  void decode_block(std::uint64_t rank, const compression::BlockMeta& m) override {
    real_->decode_block(rank, m);
  }
  std::size_t reload_group_native(std::uint64_t rank,
      const compression::CompressedBlock* const* b, std::size_t n) override {
    return real_->reload_group_native(rank, b, n);
  }
  void apply_gates_ws(const PreparedGate* g, std::size_t n, std::uint32_t q) override {
    real_->apply_gates_ws(g, n, q);
  }
  void set_valid_range(std::uint64_t n) override { real_->set_valid_range(n); }
  void scale_working_set(std::complex<double> f) override { real_->scale_working_set(f); }
  EncodedResult encode_block(std::uint64_t rank, std::uint32_t b) override { return real_->encode_block(rank, b); }
  AsyncEncode begin_encode(std::uint64_t rank, std::uint32_t b) override { return real_->begin_encode(rank, b); }
  void prepare_group_encode_batch(std::uint64_t first, std::uint64_t count,
      void (*callback)(void*) = nullptr, void* user = nullptr) override {
    real_->prepare_group_encode_batch(first, count, callback, user);
  }
  bool advance_encode(AsyncEncode& a, EncodedResult& out) override { return real_->advance_encode(a, out); }
  void persist(const EncodedResult& r, std::byte* p, std::uint64_t n) override { real_->persist(r, p, n); }
  void persist_to_device(const EncodedResult& r, void* p, std::uint64_t n) override { real_->persist_to_device(r, p, n); }
  void persist_async(const EncodedResult& r, std::byte* p, std::uint64_t n) override { real_->persist_async(r, p, n); }
  bool poll_persists() override { return real_->poll_persists(); }
  void read_workspace(std::byte* p, std::uint64_t n) override { real_->read_workspace(p, n); }
  void synchronize() override { real_->synchronize(); }
  void configure_trial(double bound, bool exact, std::size_t expected) override {
    real_->configure_trial(bound, exact, expected);
    exact_ = exact; expected_ = expected;
  }
  void append_zero_quality(std::size_t count) override {
    CHECK_FALSE(exact_);
    real_->append_zero_quality(count);
    skipped += count;
  }
  std::vector<compression::BlockQuality> take_trial_quality() override {
    auto blocks = real_->take_trial_quality();
    CHECK(blocks.size() == expected_);  // Zero groups must still supply every summary.
    if (reject_ && !exact_ && !blocks.empty()) {
      const std::complex<double> input[] = {{1, 0}, {0, 0}}, output[] = {{10, 0}, {10, 0}};
      blocks.front() = compression::measure_block_quality(input, output, 2);
    }
    return blocks;
  }
  const RunStats& stats() const override { return real_->stats(); }
  RunStats& stats() override { return real_->stats(); }
  std::uint64_t banks = 0, skipped = 0;
 private:
  std::unique_ptr<ExecutionContext> real_;
  bool reject_, exact_ = false;
  std::size_t expected_ = 0;
};

Options pipeline_options() {
  Options o;
  o.device_id = resolve_device_id(-1, available_device_count(), execution_session_info().local_rank);
  o.codec = "pcodec"; o.fidelity_layout = FidelityLayout::kPlanar;
  o.fidelity_strategy = FidelityStrategy::kRss;
  return o;
}

void run_transaction(Options options, bool reject) {
  const auto session = execution_session_info();
  const unsigned b = options.block_qubits, g = options.group_qubits;
  unsigned n = std::max(b + 4, g + 1);
  while ((std::uint64_t{1} << (n - g)) < 2 * std::uint64_t(session.size)) ++n;
  CircuitBuilder builder(n);
  builder.ry(.37, 0).rz(.29, 0);
  for (unsigned q = b; q < n; ++q) builder.h(q);
  auto circuit = builder.x(0).s(0).x(b).x(b + 1).cnot(0, b)
      .y(b + 2).cnot(b + 2, b + 1).x(b + 3).cz(0, b + 3).x(b).build();
  circuit.global_phase = .37;
  const auto planned = plan(circuit, options);
  REQUIRE(comm::allreduce_and(planned.stages.size() >= 2));
  auto& manager = memory::MemoryManager::instance();
  REQUIRE(comm::allreduce_and(manager.sets_empty()));
  {
    RejectingContext context(create_execution_context(options, planned), reject);
    REQUIRE(comm::allreduce_and(context.stage_pipeline_enabled()));
    CompressedState source(planned.layout, session.rank, session.size);
    initialize_state(source, options, context);
    comm::ExchangeConfig config;
    config.message_bound = comm::message_upper_bound(options.aggregate_bytes, options.codec, b);
    comm::MpiBlockExchange exchange(config);
    auto distribution = execute_distributed(planned, source, options, context, exchange,
                                            WindowScheduler(session.size));
    const auto banks = comm::allreduce_sum_u64(context.banks);
    if (!(kContractChecks && session.size > 1)) CHECK(banks > 0);
    CHECK(comm::allreduce_sum_u64(context.skipped) > 0);
    CHECK(comm::allreduce_sum_u64(context.stats().native_compress_calls) > 0);
    CHECK(context.stats().native_batch_capacity_blocks == (b == 16 ? 4 : 0));
    if (b == 16)
      CHECK(comm::allreduce_sum_u64(context.stats().native_batched_encode_streams) > 0);
    std::size_t accepted = 0;
    for (const auto& trial : context.stats().compression_trials) {
      if (reject) CHECK(trial.accepted == trial.exact);
      if (trial.accepted) CHECK(trial.stage == accepted++);
    }
    CHECK(accepted == planned.stages.size());
    if (reject) CHECK(context.stats().compression_trials.size() == 7 * planned.stages.size());

    auto result = make_simulation_result(std::move(source), std::move(distribution),
        circuit.global_phase, context.stats(), options, comm::allocate_run_id());
    // Untouched low bits stay |0>. An independent small CPU oracle covers the
    // whole active subspace; full streamed norm also checks omitted amplitudes.
    auto reference = circuit;
    reference.num_qubits = n - b + 1;
    for (auto& op : reference.ops)
      for (auto& q : op.qubits) if (q) q -= b - 1;
    const auto expected = test::reference_statevector(reference);
    std::vector<std::uint64_t> indices(expected.size());
    for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = ((i >> 1) << b) | (i & 1);
    const auto actual = result.amplitudes(indices);
    REQUIRE(actual.size() == expected.size());
    std::complex<double> overlap{};
    double support_norm = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      REQUIRE(std::isfinite(actual[i].real())); REQUIRE(std::isfinite(actual[i].imag()));
      overlap += std::conj(expected[i]) * actual[i];
      support_norm += std::norm(actual[i]);
    }
    if (reject) test::require_fp32_amplitudes_close(actual, expected, test::kFp32Short);
    CHECK(1.0 - std::abs(1.0 - std::norm(overlap)) >= .999);
    const double norm = result.norm(), norm2 = norm * norm;
    const float gain = result.storage_summary().reconstruction_gain;
    const double roundoff = gain != 1.0f ? 4 * std::numeric_limits<float>::epsilon() * norm2 : 0;
    CHECK(std::abs(norm2 - support_norm) < 1e-10 + roundoff);
    CHECK(result.storage_summary().serialized_state_bytes ==
          context.stats().compression_trials.back().stored_bytes);
  }
  CHECK(manager.sets_empty());
}
}  // namespace

TEST_CASE("group pipeline preserves rejected source and scalar fallback",
          "[integration][transaction][pipeline]") {
  PipelineSetting enabled(true);
  auto options = pipeline_options();
  SECTION("native batch rejects candidates and replays exact original source") {
    options.block_qubits = 16; options.group_qubits = 18;
    run_transaction(options, true);
  }
  SECTION("scalar geometry preserves the independently computed state") {
    options.block_qubits = 12; options.group_qubits = 13;
    run_transaction(options, false);
  }
}

TEST_CASE("pipeline admission preserves native width before declining the second bank",
          "[integration][transaction][pipeline][budget]") {
  auto options = pipeline_options();
  options.block_qubits = 16; options.group_qubits = 22;
  unsigned n = 24;
  while ((std::uint64_t{1} << (n - 22)) < 2 * std::uint64_t(execution_session_info().size)) ++n;
  CircuitBuilder builder(n);
  for (unsigned q = 0; q < n; ++q) builder.ry(.21 + .03*q, q).rz(-.17 + .07*q, q);
  const auto circuit = builder.cnot(0, 3).rx(.47, 1).ry(-.29, 4).cnot(1, 5)
      .rx(.23, 2).cnot(0, 4).h(5).rz(.41, 0).build();
  const auto planned = plan(circuit, options);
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
    CHECK_FALSE(context->stage_pipeline_enabled());
  }
  REQUIRE(options.device_memory_budget_mb > 16);
  options.device_memory_budget_mb -= 16;
  const auto context = create_execution_context(options, planned);
  CHECK(context->stats().native_batch_capacity_blocks < 64);
  CHECK(context->stats().native_batch_capacity_blocks > 0);
}
