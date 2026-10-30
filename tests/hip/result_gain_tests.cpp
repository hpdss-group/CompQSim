// Artificial non-normalized states distinguish a real retained gain from
// normalization hidden inside an H evaluator. These tests use the public
// result queries and the existing internal result factory.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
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

SimulationResult retained_result(const StateLayout& layout,
                                 const std::vector<StateAmplitude>& values,
                                 float gain, double phase, bool native) {
  const auto session = execution_session_info();
  CompressedState state(layout, session.rank, session.size);
  Options options;
  options.device_id = session.local_rank;
  options.codec = native ? "pfpl_raw" : "raw";
  options.error_control = native ? ErrorControl::kFidelity : ErrorControl::kAbsolute;
  if (native) {
    options.fidelity_layout = FidelityLayout::kInterleaved;
    options.fidelity_proposal = FidelityProposal::kAbsolute;
    options.fidelity_abs_error_bound = 1.0 / 1024;
  }
  REQUIRE_NOTHROW(options.validate());
  std::unique_ptr<ExecutionContext> encoder;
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
      encoder = create_query_context(options, layout);
      encoder->upload_block(0, meta, reinterpret_cast<const std::byte*>(source), meta.payload_len);
      // Power-of-two ABS and dyadic source give an independently known exact
      // native reconstruction, while retaining a real PFPLraw packet.
      const auto encoded = encoder->encode_block(0, layout.block_qubits,
          compression::make_requested_params("pfpl_raw", options.fidelity_abs_error_bound));
      REQUIRE(encoded.meta.codec == "pfpl_raw");
      REQUIRE(encoded.meta.layout == compression::PayloadLayout::kAoS);
      compression::CompressedBlock block;
      block.id = id;
      block.meta = encoded.meta;
      block.payload = memory::MemoryManager::instance().allocate_payload(encoded.length);
      encoder->persist(encoded,
          memory::MemoryManager::instance().host_write(block.payload, encoded.length), encoded.length);
      encoder->synchronize();
      state.publish(std::move(block));
    } else {
      state.publish(memory::make_block(id, meta, source, meta.payload_len));
    }
  }
  state.set_reconstruction_gain(gain);
  auto distribution = StageDistribution::initial(layout, session.size);
  return make_simulation_result(std::move(state), std::move(distribution), phase,
                                RunStats{}, options, communication::allocate_run_id());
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
  CHECK(storage.interleaved_blocks == (native ? 1 : 0));
  CHECK(storage.reconstruction_gain == gain);
  CHECK(storage.state_metadata_bytes == (gain == 1.0f ? 0 : 4));
  CHECK(storage.serialized_state_bytes == storage.payload_bytes + 4 * 21 +
        8 * storage.interleaved_blocks + storage.state_metadata_bytes);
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
