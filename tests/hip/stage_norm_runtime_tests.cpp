// Real HIP materialization tests for a retained whole-state FP32 gain.
// The artificial-state oracle distinguishes applying gain to actual amplitudes
// from merely changing the controller ledger or final H evaluator.
#include <catch2/catch_test_macros.hpp>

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
  codec.error_control = ErrorControl::kFidelity;
  codec.fidelity_layout = layout_kind;
  codec.fidelity_proposal = FidelityProposal::kAbsolute;
  codec.fidelity_abs_error_bound = 1.0 / 1024;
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
      encoder->upload_block(0, raw, reinterpret_cast<const std::byte*>(source), raw.payload_len);
      const auto encoded = encoder->encode_block(0, layout.block_qubits,
          compression::make_requested_params("pfpl_raw", codec.fidelity_abs_error_bound));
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
                                   const CompressedState& source) {
  CompressedState destination(layout, 0, 1);
  const StagePreparation prep = prepare_stage(stage, layout.block_qubits);
  BlockGroupIterator it(layout, stage.inner);
  context.set_valid_range(it.blocks_per_group() * layout.block_amplitudes());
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
  options.codec = "raw";
  options.error_control = ErrorControl::kAbsolute;
  options.block_qubits = 11;
  options.group_qubits = 12;
  const auto circuit = CircuitBuilder(13).x(0).cnot(0, 11).cnot(1, 12).z(11).build();
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  auto context = create_execution_context(options, planned);
  CompressedState state(planned.layout, 0, 1);
  const auto initial = stage_values(planned.layout);
  auto layout_kind = FidelityLayout::kInterleaved;
  SECTION("interleaved packet") {}
  SECTION("planar packet") { layout_kind = FidelityLayout::kPlanar; }
  fill_mixed_state(state, initial, layout_kind);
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

#if COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN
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
  options.error_control = ErrorControl::kFidelity;
  options.fidelity_layout = FidelityLayout::kInterleaved;
  options.fidelity_proposal = FidelityProposal::kAbsolute;
  options.fidelity_predictor = FidelityPredictor::kCalibrated;
  options.fidelity_abs_error_bound = .003;
  options.fidelity_target = .999;
  options.block_qubits = 11;
  options.group_qubits = 12;
  SECTION("interleaved compensation") {}
#if COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN
  SECTION("planar compensation") { options.fidelity_layout = FidelityLayout::kPlanar; }
#endif
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  auto result = simulate(circuit, options);
  const auto& trials = result.stats().compression_trials;
  REQUIRE_FALSE(trials.empty());
  const auto& stage_storage = result.stats().stage_storage;
  REQUIRE(stage_storage.size() == planned.stages.size());
  bool intermediate_gain = false, consumed_gain = false;
  float committed_gain = 1.0f;
  for (const auto& trial : trials) {
    CHECK(trial.input_reconstruction_gain == committed_gain);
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
  CHECK(intermediate_gain);
  CHECK(consumed_gain);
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
  CHECK(1.0 - std::abs(std::norm(overlap) - 1.0) >= options.fidelity_target);
}
#endif

#if COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE
TEST_CASE("compensated rejection commits and consumes its forced gain on real HIP states",
          "[hip][compression][stage-norm][compensated-response][stage-storage][dither-runtime]") {
  REQUIRE(execution_session_info().size == 1);
  CircuitBuilder builder(13);
  // Dense, unequal complex amplitudes produce directional quantization error;
  // a uniform Hadamard state would exercise only radial rescue instead.
  for (unsigned q = 0; q < 13; ++q)
    builder.h(q).ry(.19 + .017 * q, q).rz(.23 + .011 * q, q);
  builder.cnot(0, 11).cnot(1, 12).ry(.317, 3).cnot(2, 11).rz(.173, 12);
  const auto circuit = builder.build();
  Options options;
  options.device_id = 0;
  options.codec = "pfpl_raw";
  options.error_control = ErrorControl::kFidelity;
  options.fidelity_layout = FidelityLayout::kInterleaved;
  options.fidelity_proposal = FidelityProposal::kAbsolute;
  options.fidelity_predictor = FidelityPredictor::kCalibrated;
  options.fidelity_abs_error_bound = .003;
  options.fidelity_target = .999;
  options.block_qubits = 11;
  options.group_qubits = 12;
  SECTION("deterministic PFPLraw") {}
  SECTION("subtractive dither uses real retries and retained gain") {
    options.pfpl_dither = true;
    options.pfpl_dither_seed = 13;
  }
  SECTION("zero-preserving dither uses real retries and retained gain") {
    options.pfpl_dither = true;
    options.pfpl_dither_preserve_zero = true;
    options.pfpl_dither_seed = 13;
  }
  SECTION("ratio-selected dither records actual packet choices through retries") {
    options.pfpl_dither = true;
    options.pfpl_dither_zero_threshold = .01;
    options.pfpl_dither_seed = 13;
  }
  const auto planned = plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  auto result = simulate(circuit, options);
  const auto& trials = result.stats().compression_trials;
  REQUIRE_FALSE(trials.empty());
  const auto& stage_storage = result.stats().stage_storage;
  REQUIRE(stage_storage.size() == planned.stages.size());
  bool saw_retry = false, saw_forced_commit = false, consumed_forced_gain = false;
  bool pending_retry = false, retained_forced_gain = false;
  double retry_factor = 0.0, ledger_lower = 0.0, ledger_upper = 0.0;
  float committed_gain = 1.0f;
  std::size_t committed = 0;
  unsigned expected_attempt = 0;
  for (const auto& trial : trials) {
    REQUIRE(trial.compensated_response_active);
    CHECK(trial.stage == committed);
    CHECK(trial.attempt == expected_attempt);
    CHECK(trial.input_reconstruction_gain == committed_gain);
    if (retained_forced_gain && trial.input_reconstruction_gain != 1.0f)
      consumed_forced_gain = true;
    if (pending_retry) {
      CHECK(trial.factor == retry_factor);
      CHECK(trial.forced_compensated == !trial.exact);
      CHECK(trial.proposal_compensated == !trial.exact);
      pending_retry = false;
    }
    if (trial.exact) {
      CHECK_FALSE(trial.proposal_compensated);
      CHECK_FALSE(trial.forced_compensated);
      CHECK_FALSE(trial.norm_gain_active);
      CHECK(trial.reconstruction_gain == 1.0f);
      CHECK_FALSE(trial.dynamic_model_valid);
    } else if (trial.proposal_compensated && trial.compensated_quality_valid) {
      CHECK(trial.norm_gain_active);
      CHECK(trial.reconstruction_gain == trial.compensated_gain);
      CHECK(trial.angle == trial.compensated_angle);
    }
    if (trial.dynamic_response_compensated && trial.dynamic_model_valid) {
      const double sine = std::sin(std::max(0.0,
          trial.compensated_angle - trial.compensated_angle_roundoff));
      CHECK(std::abs(trial.dynamic_observed_energy - sine * sine) < 1e-15);
      CHECK(trial.dynamic_predicted_log_norm == 0.0);
    }
    if (trial.accepted) {
      REQUIRE(committed < stage_storage.size());
      CHECK(stage_storage[committed].stage == trial.stage);
      CHECK(stage_storage[committed].raw_bytes == trial.raw_bytes);
      CHECK(stage_storage[committed].stored_bytes == trial.stored_bytes);
      ++committed;
      expected_attempt = 0;
      committed_gain = trial.reconstruction_gain;
      retained_forced_gain = trial.forced_compensated && committed_gain != 1.0f;
      saw_forced_commit = saw_forced_commit || retained_forced_gain;
      ledger_lower = trial.cumulative_log_norm_lower;
      ledger_upper = trial.cumulative_log_norm_upper;
    } else {
      ++expected_attempt;
      CHECK(trial.cumulative_log_norm_lower == ledger_lower);
      CHECK(trial.cumulative_log_norm_upper == ledger_upper);
    }
    if (trial.compensated_retry) {
      REQUIRE_FALSE(trial.accepted);
      CHECK(trial.retry_factor > 0.0);
      CHECK(trial.retry_factor < trial.factor);
      pending_retry = saw_retry = true;
      retry_factor = trial.retry_factor;
    }
  }
  CHECK(committed == planned.stages.size());
  CHECK_FALSE(pending_retry);
  CHECK(saw_retry);
  CHECK(saw_forced_commit);
  CHECK(consumed_forced_gain);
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
  const double h = 1.0 - std::abs(std::norm(overlap) - 1.0);
  INFO("independent raw H=" << h);
  CHECK(h >= options.fidelity_target);
  if (options.pfpl_dither) {
    const auto& choice = result.stats().dither;
    CHECK(choice.ptd1_calls + choice.ptd2_calls > 0);
    CHECK(choice.ptd1_calls + choice.ptd2_calls <= result.stats().native_compress_calls);
    CHECK(std::accumulate(choice.zero_ratio_histogram.begin(), choice.zero_ratio_histogram.end(),
                          std::uint64_t{0}) == choice.ptd1_calls + choice.ptd2_calls);
    std::uint64_t trial_ptd1 = 0, trial_ptd2 = 0;
    for (const auto& trial : trials) {
      trial_ptd1 += trial.dither.ptd1_calls; trial_ptd2 += trial.dither.ptd2_calls;
      CHECK(trial.dither.zero_count <= trial.dither.scalar_count);
      CHECK(trial.dither.negative_zero_count <= trial.dither.zero_count);
    }
    CHECK(trial_ptd1 == choice.ptd1_calls);
    CHECK(trial_ptd2 == choice.ptd2_calls);
    // Re-enter the public multi-stage pipeline: packet replay must not depend
    // on an RNG cursor left behind by a prior run, retry, or materialization.
    CHECK(result.storage_summary().interleaved_blocks > 0);
    auto replay = simulate(circuit, options);
    CHECK(replay.amplitudes(indices) == actual);
    ++options.pfpl_dither_seed;
    auto changed_seed = simulate(circuit, options);
    const auto changed = changed_seed.amplitudes(indices);
    REQUIRE(changed.size() == reference.size());
    CHECK(changed != actual);
    C changed_overlap{};
    for (std::size_t i = 0; i < changed.size(); ++i) {
      REQUIRE(std::isfinite(changed[i].real()));
      REQUIRE(std::isfinite(changed[i].imag()));
      changed_overlap += std::conj(reference[i]) * changed[i];
    }
    CHECK(1.0 - std::abs(std::norm(changed_overlap) - 1.0) >= options.fidelity_target);
  }
}
#endif
