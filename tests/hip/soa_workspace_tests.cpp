// SoA context contract: public byte/payload ABI survives the internal layout.
#include <catch2/catch_test_macros.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/workspace_layout.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"

#include "support/block_fixture.hpp"

namespace {
using namespace compqsim;

Options soa_options() {
  Options options;
  options.device_id = 0;
  options.codec = compression::kCodecNative;
  options.block_qubits = 8;
  options.group_qubits = 10;
  options.fidelity_layout = FidelityLayout::kPlanar;
  return options;
}

ExecutionPlan workspace_plan() {
  ExecutionPlan plan;
  plan.layout = StateLayout(12, 8);
  Stage stage;
  stage.inner = {8, 9};
  plan.stages.push_back(stage);
  return plan;
}

using compqsim::test::raw_meta;

std::vector<StateAmplitude> values(std::size_t n) {
  std::vector<StateAmplitude> data(n);
  for (std::size_t i = 0; i < n; ++i)
    data[i] = {float(int(i % 37) - 18) / 64.f,
               float(int(i % 23) - 11) / 128.f};
  data[9] = {0.f, -0.f};
  return data;
}

std::vector<std::byte> bytes(const std::vector<StateAmplitude>& data) {
  std::vector<std::byte> result(data.size() * sizeof(StateAmplitude));
  std::memcpy(result.data(), data.data(), result.size());
  return result;
}

void require_bytes(const std::vector<std::byte>& got, const std::byte* want) {
  REQUIRE_FALSE(got.empty());
  CHECK(std::memcmp(got.data(), want, got.size()) == 0);
}

void upload(ExecutionContext& context, const ExecutionPlan& plan,
            const std::vector<StateAmplitude>& data) {
  const auto meta = raw_meta(plan.layout);
  for (std::uint64_t rank = 0; rank < 4; ++rank) {
    context.upload_block(rank, meta,
        reinterpret_cast<const std::byte*>(data.data() + rank * plan.layout.block_amplitudes()),
        meta.payload_len);
    // Raw decode is a no-op for old query callers; upload must materialize it.
  }
  context.synchronize();
}

std::vector<std::byte> read(ExecutionContext& context, std::size_t count) {
  std::vector<std::byte> out(count);
  context.read_workspace(out.data(), count);
  context.synchronize();
  return out;
}

void scale(std::vector<StateAmplitude>& data, std::size_t count, float re, float im) {
  for (std::size_t i = 0; i < count; ++i) {
    const auto v = data[i];
    // Inputs and coefficients are small dyadics: these independent host
    // operations have exact intermediate values and do not depend on FMA.
    data[i] = {v.real() * re - v.imag() * im,
               v.real() * im + v.imag() * re};
  }
}

struct DeviceBytes {
  void* pointer = nullptr;
  explicit DeviceBytes(std::size_t count) {
    REQUIRE(hipMalloc(&pointer, count) == hipSuccess);
  }
  ~DeviceBytes() { if (pointer) hipFree(pointer); }
};
}  // namespace

TEST_CASE("Prepared device packets survive scratch reuse when the window ends on host",
          "[hip][soa-workspace][prepared-persist]") {
  Options options;
  options.device_id = 0;
  options.block_qubits = 16;
  options.group_qubits = 18;
  options.fidelity_strategy = FidelityStrategy::kRss;
  auto plan = workspace_plan();
  plan.layout = StateLayout(18, 16);
  plan.stages[0].inner = {16, 17};
  auto context = create_execution_context(options, plan, {}, {});
  const auto n = plan.layout.block_amplitudes();
  const auto stride = plan.layout.block_bytes();
  auto input = values(4 * n);
  for (auto& x : input) x *= 1.f / 128.f;
  upload(*context, plan, input);
  CompressionStageConfig stage;
  stage.held_blocks = stage.blocks_per_group = 4;
  stage.exact = false;
  stage.offer = {.0005, .999, 1.001};
  stage.affine = {.0005L, 1.L};
  stage.energy_lower_bound = .1;
  stage.amplitudes = 4 * n;
  stage.numeric_bound = compression::numeric_bound(16, 4, 1);
  context->begin_compression_stage(stage);
  context->begin_group(0);
  const BlockId ids[] = {0, 1, 2, 3};
  DeviceBytes packets(2 * stride);
  compression::BlockMeta saved[2];
  std::vector<std::byte> host(2 * stride);
  // The next preparation reuses packet scratch before the group fence.
  for (unsigned i = 0; i < 4; ++i) {
    context->prepare_group_encode_batch_for_ids(i, i < 3 ? 3 - i : 1, ids + i);
    const auto result = context->encode_block(i, 16);
    REQUIRE(result.meta.codec == compression::kCodecNative);
    if (i < 2) {
      saved[i] = result.meta;
      context->persist_to_device(result, static_cast<std::byte*>(packets.pointer) + i * stride, stride);
    } else {
      context->persist_async(result, host.data() + (i - 2) * stride, stride);
    }
  }
  context->synchronize();
  while (context->poll_persists()) {}
  context->end_group();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 4);
  std::vector<StateAmplitude> decoded(n);
  for (unsigned i = 0; i < 2; ++i) {
    // The query staging buffer holds exactly one slot.
    context->upload_block_device(0, saved[i], static_cast<std::byte*>(packets.pointer) + i * stride,
                                 saved[i].payload_len);
    context->decode_block(0, saved[i]);
    context->read_workspace(reinterpret_cast<std::byte*>(decoded.data()), stride);
    context->synchronize();
    double error = 0.;
    for (std::size_t j = 0; j < n; ++j)
      error += std::norm(std::complex<double>(decoded[j]) - std::complex<double>(input[i * n + j]));
    CHECK(std::abs(error - quality[i].moments.e) < 1e-10);
  }
}

TEST_CASE("SoA workspace keeps its plane origin across valid ranges and Raw queries",
          "[hip][soa-workspace][component]") {
  const auto options = soa_options();
  REQUIRE(workspace_layout_for_options(options) == WorkspaceLayout::kSoA);
  const auto plan = workspace_plan();
  auto context = create_execution_context(options, plan, {}, compression::RuntimeSwitches{});
  REQUIRE(context->workspace_amplitudes() == 1024);
  auto expected = values(1024);
  upload(*context, plan, expected);
  auto expected_bytes = bytes(expected);
  require_bytes(read(*context, expected_bytes.size()), expected_bytes.data());
  require_bytes(read(*context, 17), expected_bytes.data());
  context->read_workspace(nullptr, 0);

  // A misplaced im origin based on validN overwrites other blocks here.
  context->set_valid_range(256);
  context->scale_working_set({-.5, .25});
  scale(expected, 256, -.5f, .25f);
  expected_bytes = bytes(expected);
  require_bytes(read(*context, expected_bytes.size()), expected_bytes.data());
  context->set_valid_range(1024);
  context->scale_working_set({-.25, -.5});
  scale(expected, 1024, -.25f, -.5f);
  expected_bytes = bytes(expected);
  require_bytes(read(*context, expected_bytes.size()), expected_bytes.data());

  // Device Raw query callers do upload -> read, with no decode call.
  const auto block_bytes = plan.layout.block_bytes();
  const auto block_amps = plan.layout.block_amplitudes();
  auto replacement = values(block_amps);
  replacement[0] = {-3.f, 7.f};
  DeviceBytes source(block_bytes);
  REQUIRE(hipMemcpy(source.pointer, replacement.data(), block_bytes, hipMemcpyHostToDevice) == hipSuccess);
  context->upload_block_device(3, raw_meta(plan.layout), source.pointer, block_bytes);
  std::copy(replacement.begin(), replacement.end(), expected.begin() + 3 * block_amps);
  expected_bytes = bytes(expected);
  require_bytes(read(*context, expected_bytes.size()), expected_bytes.data());
  CHECK_THROWS_AS(context->set_valid_range(1025), std::invalid_argument);
}

TEST_CASE("SoA Raw outputs retain bytes while queries and pinned slots are reused",
          "[hip][soa-workspace][lifetime]") {
  const auto options = soa_options();
  const auto plan = workspace_plan();
  auto context = create_execution_context(options, plan, {}, compression::RuntimeSwitches{});
  const auto input = values(1024);
  const auto input_bytes = bytes(input);
  upload(*context, plan, input);
  const auto count = static_cast<std::size_t>(plan.layout.block_bytes());
  std::vector<std::vector<std::byte>> retained(4, std::vector<std::byte>(count));
  DeviceBytes device_output(count);

  for (std::uint64_t rank = 0; rank < 4; ++rank) {
    const auto result = context->encode_block(rank, plan.layout.block_qubits);
    REQUIRE(result.meta.codec == compression::kCodecRaw);
    REQUIRE(result.meta.payload_len == count);
    // Reading must not overwrite the unconsumed Raw output's scratch.
    require_bytes(read(*context, input_bytes.size()), input_bytes.data());
    if (rank == 1 || rank == 3) {
      context->persist_async(result, retained[rank].data(), count);
      context->synchronize();
      while (context->poll_persists()) {}
    } else if (rank == 2) {
      context->persist_to_device(result, device_output.pointer, count);
      context->synchronize();
      REQUIRE(hipMemcpy(retained[rank].data(), device_output.pointer, count,
                        hipMemcpyDeviceToHost) == hipSuccess);
    } else {
      context->persist(result, retained[rank].data(), count);
      context->synchronize();
    }
    require_bytes(retained[rank], input_bytes.data() + rank * count);
  }
  // At least three subsequent packs/pinned-slot rotations cannot corrupt it.
  for (std::uint64_t rank = 0; rank < 4; ++rank)
    require_bytes(retained[rank], input_bytes.data() + rank * count);
}
