// Artificial non-normalized states distinguish a real retained gain from
// normalization hidden inside an H evaluator. These tests use the public
// result queries and the existing internal result factory.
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
#include "backend/hip/codec/planar_device_buffer.hpp"
#include "compqsim/circuit_builder.hpp"
#include "planner/planner.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "hip/support/group_harness.hpp"
#include "hip/support/native_packet_fixture.hpp"
#include "support/reference_sim.hpp"
#include "communication/mpi_session.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/result_factory.hpp"

namespace {
using namespace compqsim;
using C = std::complex<double>;

compression::BlockMeta raw_meta(const StateLayout& layout) {
  compression::BlockMeta meta;
  meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
  return meta;
}

std::vector<StateAmplitude> artificial_values(const StateLayout& layout, bool native) {
  std::vector<StateAmplitude> values(std::size_t{1} << layout.num_qubits);
  const auto block_size = layout.block_amplitudes();
  // Different nonzero blocks plus two true Zero blocks. Raw decimals ensure
  // that multiplying in double and merely changing H cannot pass the oracle.
  for (std::size_t j = 0; j < block_size; ++j) {
    values[j] = {float(int(j % 5) - 2) * .1f + .03f,
                 float(int(j % 3) - 1) * .07f - .02f};
    values[2 * block_size + j] = native
        ? StateAmplitude(float(int(j % 8) - 4) / 64.f, float(int(j % 5) - 2) / 128.f)
        : StateAmplitude(float(int(j % 4) - 1) * .13f + .01f,
                         float(int(j % 5) - 2) * .09f + .04f);
  }
  return values;
}

CompressedState mixed_state(const StateLayout& layout,
                            const std::vector<StateAmplitude>& values, const Options& options) {
  const auto session = execution_session_info();
  CompressedState state(layout, session.rank, session.size);
  const bool native = options.codec != "raw";
  REQUIRE_NOTHROW(options.validate());
  for (std::uint64_t k = 0; k < state.initial_block_count(); ++k) {
    const BlockId id = state.initial_block_id(k);
    const auto meta = raw_meta(layout);
    const StateAmplitude* source = values.data() + id * layout.block_amplitudes();
    if (id == 1 || id == 3) {
      compression::CompressedBlock zero;
      zero.id = id;
      zero.meta = meta;
      zero.meta.codec = compression::kCodecZero;
      zero.meta.payload_len = 0;
      zero.meta.params = compression::ZeroParams{};
      state.publish(std::move(zero));
    } else if (native && id == 2) {
      namespace hip = backend::hip;
      hip::checked(hipSetDevice(options.device_id), "select fixture device");
      // Keep an independent, exactly reconstructible packet for both legacy
      // working layouts and for the small blocks used by the stage tests.
      const auto fixture =
          test::make_native_packet_fixture(source, layout.block_amplitudes(), nullptr, 1.0f / 1024);
      compression::CompressedBlock block;
      block.id = id;
      block.meta = fixture.meta;
      auto& manager = memory::MemoryManager::instance();
      block.payload = manager.allocate_payload(fixture.payload.size());
      std::memcpy(manager.host_write(block.payload, fixture.payload.size()),
                  fixture.payload.data(), fixture.payload.size());
      state.publish(std::move(block));
    } else {
      state.publish(memory::make_block(id, meta, source, meta.payload_len));
    }
  }
  return state;
}

SimulationResult retained_result(const StateLayout& layout,
                                 const std::vector<StateAmplitude>& values,
                                 float gain, double phase, bool native) {
  const auto session = execution_session_info();
  Options options;
  options.device_id = session.local_rank;
  options.codec = native ? "native" : "raw";
  auto state = mixed_state(layout, values, options);
  state.set_reconstruction_gain(gain);
  return make_simulation_result(std::move(state), StageDistribution::initial(layout, session.size),
      phase, RunStats{}, options, communication::allocate_run_id());
}

void check_queries(SimulationResult& result, const std::vector<StateAmplitude>& source,
                   float gain, double phase) {
  std::vector<C> expected(source.size());
  double squared_norm = 0.0, z0 = 0.0, zhigh = 0.0, zpair = 0.0;
  const auto highest = static_cast<unsigned>(result.num_qubits() - 1);
  const C phase_factor = std::polar(1.0, phase);
  for (std::size_t i = 0; i < source.size(); ++i) {
    // FP64 product is exact for two FP32 inputs; explicitly round each result
    // to FP32 before promoting, independently of the production float loop.
    const float real = static_cast<float>(double(source[i].real()) * double(gain));
    const float imag = static_cast<float>(double(source[i].imag()) * double(gain));
    const C value{double(real), double(imag)};
    expected[i] = value * phase_factor;
    const double probability = std::norm(value);
    squared_norm += probability;
    z0 += (i & 1 ? -1 : 1) * probability;
    zhigh += (i & (std::size_t{1} << highest) ? -1 : 1) * probability;
    zpair += (((i & 1) != 0) != ((i & (std::size_t{1} << highest)) != 0) ? -1 : 1) * probability;
  }
  std::vector<std::uint64_t> indices(source.size());
  std::iota(indices.begin(), indices.end(), std::uint64_t{0});
  auto actual = result.amplitudes(indices);
  REQUIRE(actual.size() == expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) CHECK(actual[i] == expected[i]);
  const auto close = [](double a, double b) { CHECK(std::abs(a - b) <= 2e-12 * std::max(1.0, std::abs(b))); };
  for (const auto i : {std::uint64_t{0}, std::uint64_t{3},
                       std::uint64_t(source.size() / 2 + 1), std::uint64_t(source.size() - 1)}) {
    CHECK(result.amplitude(i) == expected[i]);
    const C value(static_cast<float>(double(source[i].real()) * gain),
                  static_cast<float>(double(source[i].imag()) * gain));
    CHECK(result.probability(i) == std::norm(value));
  }
  // Reload earlier blocks after the final cached block, including duplicates.
  CHECK(result.amplitudes({0, source.size() - 1, 0}) ==
        std::vector<C>{expected[0], expected.back(), expected[0]});
  close(result.norm(), std::sqrt(squared_norm));
  close(result.z_expectation({}), squared_norm);
  close(result.z_expectation({0}), z0);
  close(result.z_expectation({highest}), zhigh);
  close(result.z_expectation({0, highest}), zpair);
}

void check_storage(const SimulationResult& result, float gain, bool native) {
  const auto storage = result.storage_summary();
  CHECK(storage.block_count == 4);
  CHECK(storage.zero_blocks == 2);
  CHECK(storage.raw_blocks == (native ? 1 : 2));
  CHECK(storage.generic_blocks == (native ? 1 : 0));
  CHECK(storage.reconstruction_gain == gain);
  CHECK(storage.state_metadata_bytes == (gain == 1.0f ? 0 : 4));
  CHECK(storage.serialized_state_bytes == storage.payload_bytes + 4 * 20 +
        8 * storage.generic_blocks + storage.state_metadata_bytes);
}
std::vector<StateAmplitude> raw_state_values(CompressedState& state) {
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
  const PreparedGateGroup prep(stage, layout.block_qubits);
  BlockGroupIterator it(layout, stage.inner);
  context.set_valid_range(it.blocks_per_group() * layout.block_amplitudes());
  compqsim::CompressionStageConfig exact_stage;
  exact_stage.held_blocks = layout.num_blocks();
  exact_stage.blocks_per_group = it.blocks_per_group();
  exact_stage.rank_count = 1;
  context.begin_compression_stage(exact_stage);
  const auto capacity_bound = compression::max_encoded_bytes(options.codec, layout.block_qubits);
  for (std::uint64_t group = 0; group < it.group_count(); ++group) {
    GroupOperation submitted(prep, it, group, options, context, capacity_bound,
        test::group_inputs(source, it, group), false, source.reconstruction_gain());
    // The gain must survive moving a submitted operation before gate launch.
    GroupOperation op(std::move(submitted));
    while (!op.advance()) {}
    context.end_group();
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

TEST_CASE("retained FP32 gain changes all Raw and Zero result observables", "[result-gain][raw]") {
  const StateLayout layout(4, 2);
  const auto source = artificial_values(layout, false);
  for (const float gain : {1.0f, .5f, 1.25f}) {
    CAPTURE(gain);
    auto result = retained_result(layout, source, gain, .37, false);
    check_storage(result, gain, false);
    check_queries(result, source, gain, .37);
    auto moved = std::move(result);
    check_storage(moved, gain, false);
    check_queries(moved, source, gain, .37);
  }
}

TEST_CASE("retained FP32 gain covers mixed native Raw and Zero blocks", "[result-gain][native]") {
  const StateLayout layout(14, 12);
  const auto source = artificial_values(layout, true);
  for (const float gain : {.5f, 1.25f}) {
    CAPTURE(gain);
    auto result = retained_result(layout, source, gain, -.21, true);
    check_storage(result, gain, true);
    check_queries(result, source, gain, -.21);
  }
}

TEST_CASE("host query cache and decode scratch are admitted and released",
          "[result][budget]") {
  const auto session = execution_session_info();
  const StateLayout layout(8, 4);
  const auto source = artificial_values(layout, false);
  Options options;
  options.codec = "raw";
  options.host_memory_budget_mb = 64;
  auto state = mixed_state(layout, source, options);
  auto result = make_simulation_result(
      std::move(state), StageDistribution::initial(layout, session.size), 0.0,
      RunStats{}, options, communication::allocate_run_id());

  auto& manager = memory::MemoryManager::instance();
  const std::uint64_t before = manager.external_host_bytes();
  const std::uint64_t cache_bytes =
      layout.block_amplitudes() * sizeof(StateAmplitude);

  // A single-block query retains exactly one decoded block (capacity, not the
  // requested index count) until the result is destroyed.
  CHECK(result.amplitude(0) == C(source[0].real(), source[0].imag()));
  CHECK(manager.external_host_bytes() == before + cache_bytes);

  // Streamed norm/z decoding reserves one block temporarily and releases it
  // before returning; the retained cache remains charged.
  CHECK(std::isfinite(result.norm()));
  CHECK(manager.external_host_bytes() == before + cache_bytes);
  CHECK(std::isfinite(result.z_expectation({})));
  CHECK(manager.external_host_bytes() == before + cache_bytes);

  // Replacing the cached block does not double-count the old and new vector
  // after the replacement completes.
  CHECK(result.amplitude(layout.block_amplitudes()) == C(0.0, 0.0));
  CHECK(manager.external_host_bytes() == before + cache_bytes);

  // Batch output space is leased for the call and released with it.
  const auto batch = result.amplitudes({0, layout.block_amplitudes(), 0});
  REQUIRE(batch.size() == 3);
  CHECK(batch[0] == C(source[0].real(), source[0].imag()));
  CHECK(manager.external_host_bytes() == before + cache_bytes);
}

// A remote alias as the very first query must charge the retained cache
// (capacity) exactly like the ordinary-owner path, and release it with the
// result. Synthetic state: block 0 = Host Raw owner, block 1 = identity
// OrbitAlias onto block 0 (parity/phase/local_xor all zero), blocks 2/3 =
// Zero; layout 6q/b4 with round-robin initial placement over >= 2 ranks.
TEST_CASE("remote alias first query charges cache and destructor releases it",
          "[result][budget][alias]") {
  const auto session = execution_session_info();
  if (session.size < 2) return;
  const StateLayout layout(6, 4);
  REQUIRE(layout.num_blocks() == 4);
  std::vector<StateAmplitude> owner(layout.block_amplitudes());
  for (std::size_t j = 0; j < owner.size(); ++j) {
    owner[j] = {float(j) * .0625f - .5f, float(j % 4) * .25f - .375f};
  }
  Options options;
  options.codec = "native";
  options.device_id = session.local_rank;
  options.host_memory_budget_mb = 64;

  CompressedState state(layout, session.rank, session.size);
  for (std::uint64_t k = 0; k < state.initial_block_count(); ++k) {
    const BlockId id = state.initial_block_id(k);
    if (id == 0) {
      state.publish(memory::make_block(id, raw_meta(layout), owner.data(),
                                       raw_meta(layout).payload_len));
    } else if (id == 1) {
      compression::CompressedBlock alias;
      alias.id = id;
      alias.meta = raw_meta(layout);
      alias.meta.codec = compression::kCodecOrbitAlias;
      alias.meta.payload_len = 0;
      alias.meta.params = compression::OrbitAliasParams{0, 0, 0, 0};
      state.publish(std::move(alias));
    } else {
      compression::CompressedBlock zero;
      zero.id = id;
      zero.meta = raw_meta(layout);
      zero.meta.codec = compression::kCodecZero;
      zero.meta.payload_len = 0;
      zero.meta.params = compression::ZeroParams{};
      state.publish(std::move(zero));
    }
  }

  auto& manager = memory::MemoryManager::instance();
  const std::uint64_t before_construct = manager.external_host_bytes();
  const std::uint64_t cache_bytes =
      layout.block_amplitudes() * sizeof(StateAmplitude);
  {
    auto result = make_simulation_result(
        std::move(state), StageDistribution::initial(layout, session.size), 0.0,
        RunStats{}, options, communication::allocate_run_id());
    // Construction charges only the remote-alias index (no cache yet);
    // the first alias query must add exactly the retained cache on top.
    const std::uint64_t before = manager.external_host_bytes();
    CHECK(before > before_construct);
    // First-ever query is the remote alias block (identity rotation of the
    // owner block): the retained cache must be charged immediately.
    CHECK(result.amplitude(layout.block_amplitudes()) ==
          C(owner[0].real(), owner[0].imag()));
    CHECK(manager.external_host_bytes() == before + cache_bytes);
    // The ordinary owner block reuses the same single-block cache charge.
    CHECK(result.amplitude(0) == C(owner[0].real(), owner[0].imag()));
    CHECK(manager.external_host_bytes() == before + cache_bytes);
  }
  // 析构同时清账索引与缓存,回构造前基线。
  CHECK(manager.external_host_bytes() == before_construct);
}

TEST_CASE("stage norm gain reaches every decoded codec before gates and survives replay",
          "[hip][compression][stage-norm]") {
  REQUIRE(execution_session_info().size == 1);
  Options options;
  options.device_id = 0;
  options.codec = "native";
  const auto layout_kind = GENERATE(FidelityLayout::kInterleaved, FidelityLayout::kPlanar);
  options.fidelity_layout = layout_kind;
  options.block_qubits = 11;
  options.group_qubits = 12;
  const auto circuit = CircuitBuilder(13).x(0).cnot(0, 11).cnot(1, 12).z(11).build();
  const auto planned = plan(circuit, options, 1);
  REQUIRE(planned.stages.size() >= 2);
  auto context = create_execution_context(options, planned, {}, compression::RuntimeSwitches{});
  const auto initial = artificial_values(planned.layout, true);
  auto state = mixed_state(planned.layout, initial, options);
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
