// Real HIP materialization tests for a retained whole-state FP32 gain.
// The artificial-state oracle distinguishes applying gain to actual amplitudes
// from merely changing the controller ledger or final H evaluator.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/simulator.hpp"
#include "compression/block_format.hpp"
#include "compression/compensated_response.hpp"
#include "compression/invalid_recovery.hpp"
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "state/compressed_state.hpp"
#include "hip/support/group_harness.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;
using C = std::complex<double>;

compression::BlockMeta stage_raw_meta(const StateLayout& layout) {
  compression::BlockMeta meta;
  meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
  return meta;
}

std::vector<StateAmplitude> stage_values(const StateLayout& layout) {
  std::vector<StateAmplitude> values(std::size_t{1} << layout.num_qubits);
  for (std::size_t j = 0; j < layout.block_amplitudes(); ++j) {
    values[j] = {float(int(j % 5) - 2) * .1f + .03f,
                 float(int(j % 3) - 1) * .07f - .02f};
    // Exactly reconstructible PFPLraw values at a dyadic ABS.
    values[2 * layout.block_amplitudes() + j] = {
        float(int(j % 8) - 4) / 64.f, float(int(j % 5) - 2) / 128.f};
  }
  return values;
}

void fill_mixed_state(CompressedState& state, const std::vector<StateAmplitude>& values,
                      FidelityLayout layout_kind) {
  const auto& layout = state.layout();
  const auto raw = stage_raw_meta(layout);
  Options codec;
  codec.device_id = 0;
  codec.codec = "pfpl_raw";
  codec.fidelity_layout = layout_kind;
  auto encoder = create_query_context(codec, layout);
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    const StateAmplitude* source = values.data() + id * layout.block_amplitudes();
    if (id == 1 || id == 3) {
      compression::CompressedBlock zero;
      zero.id = id;
      zero.meta = raw;
      zero.meta.codec = compression::kCodecZero;
      zero.meta.payload_len = 0;
      zero.meta.params = compression::ZeroParams{};
      state.publish(std::move(zero));
    } else if (id == 2) {
      encoder->configure_trial(1.0 / 1024, false, 1);
      encoder->upload_block(0, raw, reinterpret_cast<const std::byte*>(source), raw.payload_len);
      const auto encoded = encoder->encode_block(0, layout.block_qubits);
      REQUIRE(encoded.meta.codec == compression::kCodecPFPLRaw);
      REQUIRE(encoded.meta.layout == (layout_kind == FidelityLayout::kInterleaved
          ? compression::PayloadLayout::kAoS : compression::PayloadLayout::kPlanar));
      compression::CompressedBlock block;
      block.id = id;
      block.meta = encoded.meta;
      auto& manager = memory::MemoryManager::instance();
      block.payload = manager.allocate_payload(encoded.length);
      encoder->persist(encoded, manager.host_write(block.payload, encoded.length), encoded.length);
      encoder->synchronize();
      state.publish(std::move(block));
    } else {
      state.publish(memory::make_block(id, raw, source, raw.payload_len));
    }
  }
}

std::vector<StateAmplitude> raw_state_values(const CompressedState& state) {
  const auto& layout = state.layout();
  std::vector<StateAmplitude> values(std::size_t{1} << layout.num_qubits);
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    const auto& block = state.read_held(id);
    REQUIRE(block.meta.codec == compression::kCodecRaw);
    std::memcpy(values.data() + id * layout.block_amplitudes(),
                state.host_materialize(id), layout.block_bytes());
  }
  return values;
}

CompressedState execute_test_stage(const Stage& stage, const StateLayout& layout,
                                   const Options& options, ExecutionContext& context,
                                   const CompressedState& source,
                                   double bound = 0.0, bool exact = true) {
  CompressedState destination(layout, 0, 1);
  const StagePreparation prep = prepare_stage(stage, layout.block_qubits);
  BlockGroupIterator it(layout, stage.inner);
  context.set_valid_range(it.blocks_per_group() * layout.block_amplitudes());
  context.configure_trial(bound, exact, layout.num_blocks());
  for (std::uint64_t group = 0; group < it.group_count(); ++group) {
    GroupOperation submitted(stage, prep, it, group, options, context,
        test::group_inputs(source, it, group), {}, source.reconstruction_gain());
    // The gain must survive moving a submitted operation before gate launch.
    GroupOperation op(std::move(submitted));
    while (!op.advance()) {}
    for (auto& block : op.take_outputs()) destination.publish(std::move(block));
  }
  return destination;
}

std::vector<StateAmplitude> decoded_state_values(const CompressedState& state, const Options& options) {
  const auto& layout = state.layout();
  auto context = create_query_context(options, layout);
  std::vector<StateAmplitude> values(std::size_t{1} << layout.num_qubits);
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    const auto& block = state.read_held(id);
    context->upload_block(0, block.meta, state.host_materialize(id), block.meta.payload_len);
    context->decode_block(0, block.meta);
    context->read_workspace(reinterpret_cast<std::byte*>(values.data() +
        id * layout.block_amplitudes()), layout.block_bytes());
  }
  return values;
}

void apply_oracle_stage(std::vector<C>& expected, const Circuit& circuit,
                        const Stage& stage, float gain) {
  for (auto& value : expected) {
    // Independent double product, explicitly rounded once to FP32. The gates
    // below are permutations/signs, so no gate-rounding tolerance is needed.
    value = C(float(value.real() * double(gain)), float(value.imag() * double(gain)));
  }
  for (std::size_t i = stage.first_op; i < stage.last_op; ++i)
    test::ref_detail::apply_reference_gate(expected, circuit.ops[i]);
}
}  // namespace

TEST_CASE("stage norm gain reaches every decoded codec before gates and survives replay",
          "[hip][compression][stage-norm]") {
  REQUIRE(execution_session_info().size == 1);
  Options options;
  options.device_id = 0;
  options.codec = "pfpl_raw";
  options.fidelity_layout = GENERATE(FidelityLayout::kInterleaved, FidelityLayout::kPlanar);
  options.fidelity_strategy = GENERATE(FidelityStrategy::kTriangle, FidelityStrategy::kRss);
  options.block_qubits = 11;
  options.group_qubits = 12;
  const auto circuit = CircuitBuilder(13).x(0).cnot(0, 11).cnot(1, 12).z(11).build();
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  auto context = create_execution_context(options, planned);
  CompressedState state(planned.layout, 0, 1);
  const auto initial = stage_values(planned.layout);
  fill_mixed_state(state, initial, options.fidelity_layout);
  state.set_reconstruction_gain(1.234567f);
  std::vector<C> expected(initial.begin(), initial.end());
  for (std::size_t s = 0; s < planned.stages.size(); ++s) {
    const auto gain = state.reconstruction_gain();
    auto first = execute_test_stage(planned.stages[s], planned.layout, options, *context, state);
    // Replay reads the same encoded source and reapplies gain exactly once;
    // neither the first candidate nor the source may be scaled in place.
    auto replay = execute_test_stage(planned.stages[s], planned.layout, options, *context, state);
    CHECK(raw_state_values(first) == raw_state_values(replay));
    CHECK(state.reconstruction_gain() == gain);
    CHECK(first.reconstruction_gain() == 1.0f);
    apply_oracle_stage(expected, circuit, planned.stages[s], gain);
    const auto actual = raw_state_values(first);
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) CHECK(C(actual[i]) == expected[i]);
    state = std::move(first);
    if (s + 1 < planned.stages.size()) state.set_reconstruction_gain(.8765432f);
  }
}

TEST_CASE("stage norm controller commits gains across real multi-stage execution",
          "[hip][compression][stage-norm][stage-norm-controller][stage-storage]") {
  REQUIRE(execution_session_info().size == 1);
  CircuitBuilder builder(13);
  for (unsigned q = 0; q < 13; ++q) builder.h(q);
  builder.cnot(0, 11).cnot(1, 12).cnot(2, 11);
  const auto circuit = builder.build();
  Options options;
  options.device_id = 0;
  options.codec = "pfpl_raw";
  options.fidelity_layout = FidelityLayout::kInterleaved;
  options.block_qubits = 11;
  options.group_qubits = 12;
  options.fidelity_layout = GENERATE(FidelityLayout::kInterleaved, FidelityLayout::kPlanar);
  options.fidelity_strategy = GENERATE(FidelityStrategy::kTriangle, FidelityStrategy::kRss);
  CAPTURE(int(options.fidelity_layout), int(options.fidelity_strategy));
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  auto result = simulate(circuit, options);
  const auto& trials = result.stats().compression_trials;
  REQUIRE_FALSE(trials.empty());
  const auto& stage_storage = result.stats().stage_storage;
  REQUIRE(stage_storage.size() == planned.stages.size());
  bool intermediate_gain = false, consumed_gain = false;
  float committed_gain = 1.0f;
  std::vector<float> stage_input_gain(planned.stages.size(), 1.0f);
  for (const auto& trial : trials) {
    if (trial.accepted && trial.stage + 1 < stage_input_gain.size())
      stage_input_gain[trial.stage + 1] = trial.reconstruction_gain;
  }
  for (const auto& trial : trials) {
    REQUIRE(trial.stage < stage_input_gain.size());
    CHECK(trial.input_reconstruction_gain == stage_input_gain[trial.stage]);
    if (trial.input_reconstruction_gain != 1.0f) consumed_gain = true;
    if (trial.accepted) {
      REQUIRE(trial.stage < stage_storage.size());
      CHECK(stage_storage[trial.stage].stage == trial.stage);
      CHECK(stage_storage[trial.stage].raw_bytes == trial.raw_bytes);
      CHECK(stage_storage[trial.stage].stored_bytes == trial.stored_bytes);
      committed_gain = trial.reconstruction_gain;
      if (trial.stage + 1 < planned.stages.size() && committed_gain != 1.0f)
        intermediate_gain = true;
      CHECK(trial.cumulative_log_norm_lower <= trial.cumulative_log_norm_upper);
    }
  }
  CHECK(consumed_gain == intermediate_gain);
  CHECK(stage_storage.back().stored_bytes == result.storage_summary().serialized_state_bytes);
  const auto reference = test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(reference.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  const auto actual = result.amplitudes(indices);
  REQUIRE(actual.size() == reference.size());
  C overlap{};
  for (std::size_t i = 0; i < actual.size(); ++i) {
    REQUIRE(std::isfinite(actual[i].real()));
    REQUIRE(std::isfinite(actual[i].imag()));
    overlap += std::conj(reference[i]) * actual[i];
  }
  CHECK(1.0 - std::abs(std::norm(overlap) - 1.0) >= options.fidelity_target());
}


TEST_CASE("measured invalid recovery and compensated retry preserve a live runtime source",
          "[hip][compression][stage-norm][compensated-response]") {
  REQUIRE(execution_session_info().size == 1);
  Options options;
  options.device_id = 0;
  options.codec = "pfpl_raw";
  options.block_qubits = 11;
  options.group_qubits = 12;
  options.fidelity_layout = GENERATE(FidelityLayout::kInterleaved, FidelityLayout::kPlanar);
  options.fidelity_strategy = GENERATE(FidelityStrategy::kTriangle, FidelityStrategy::kRss);
  CAPTURE(int(options.fidelity_layout), int(options.fidelity_strategy));
  const auto circuit = CircuitBuilder(13).x(0).cnot(0, 11).cnot(1, 12).z(11).build();
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  CompressedState source(planned.layout, 0, 1);
  std::vector<StateAmplitude> initial(std::size_t{1} << 13);
  double norm = 0.0;
  for (std::size_t i = 0; i < initial.size(); ++i) {
    initial[i] = {float(int(i % 23) - 11), float(int((7 * i) % 29) - 14)};
    norm += std::norm(C(initial[i]));
  }
  for (auto& value : initial) value /= float(std::sqrt(norm));
  const auto meta = stage_raw_meta(planned.layout);
  for (BlockId id = 0; id < planned.layout.num_blocks(); ++id)
    source.publish(memory::make_block(id, meta,
        initial.data() + id * planned.layout.block_amplitudes(), meta.payload_len));
  auto context = create_execution_context(options, planned);

  // Internal component fixture: public profiles have no independently writable
  // ABS proposal. A real excessive trial collapses all normalized components.
  auto invalid = execute_test_stage(planned.stages[0], planned.layout, options,
                                   *context, source, 1.0, false);
  const auto invalid_quality = compression::summarize_quality(context->take_trial_quality());
  REQUIRE(invalid_quality.moments.o == 0.0);
  CHECK(compression::invalid_quality_reason(invalid_quality, false, false) ==
        compression::InvalidQualityReason::kZeroOutput);
  compression::InvalidCandidateRecovery recovery;
  recovery.begin_stage();
  const auto recovered = recovery.recover(1.0, .003);
  REQUIRE(recovered.absolute_bound > 0.0);
  CHECK(recovered.origin == 2);
  CHECK(raw_state_values(source) == initial);

  compression::ErrorController controller(compression::ControlMode::kFidelityModel,
      options.fidelity_error_budget, planned.stages.size(), options.fidelity_strategy);
  double bound = recovered.absolute_bound;
  bool saw_retry = false;
  std::unique_ptr<CompressedState> accepted;
  for (unsigned guard = 0; guard <= 6; ++guard) {
    const auto proposal = controller.proposal();
    auto candidate = execute_test_stage(planned.stages[0], planned.layout, options,
        *context, source, proposal.exact ? 0.0 : bound, proposal.exact);
    const auto raw = compression::summarize_quality(context->take_trial_quality());
    const auto response = compression::make_compensated_response(raw, initial.size());
    const auto corrected = !proposal.exact && response.valid ? response.quality : raw;
    if (controller.accepts(corrected)) {
      candidate.set_reconstruction_gain(!proposal.exact && response.valid
          ? response.gain.gain : 1.0f);
      controller.commit(corrected);
      accepted = std::make_unique<CompressedState>(std::move(candidate));
      break;
    }
    CHECK(controller.completed_stages() == 0);
    CHECK(controller.used_angle() == 0.0);
    CHECK(controller.used_log_norm() == 0.0);
    const bool compensated_retry = response.valid &&
        controller.reject_compensated(response.quality, response.gain.alpha_roundoff);
    if (!compensated_retry) controller.reject(raw);
    saw_retry |= compensated_retry;
    bound *= controller.proposal().factor / proposal.factor;
    CHECK(raw_state_values(source) == initial);
  }
  REQUIRE(saw_retry);
  REQUIRE(accepted != nullptr);
  CHECK(controller.completed_stages() == 1);
  const auto decoded = decoded_state_values(*accepted, options);
  std::vector<C> expected(decoded.begin(), decoded.end());
  const float gain = accepted->reconstruction_gain();
  auto next = execute_test_stage(planned.stages[1], planned.layout, options, *context, *accepted);
  apply_oracle_stage(expected, circuit, planned.stages[1], gain);
  const auto actual = raw_state_values(next);
  REQUIRE(actual.size() == expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i) CHECK(C(actual[i]) == expected[i]);
  CHECK(accepted->reconstruction_gain() == gain);
  CHECK(next.reconstruction_gain() == 1.0f);
}
