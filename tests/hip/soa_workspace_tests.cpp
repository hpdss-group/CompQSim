// SoA context contract: public byte/payload ABI survives the internal layout.
#include <catch2/catch_test_macros.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <complex>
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

namespace {
using namespace compqsim;

Options soa_options() {
  Options options;
  options.device_id = 0;
  options.codec = compression::kCodecPFPLRaw;
  options.block_qubits = 8;
  options.group_qubits = 10;
  options.fidelity_proposal = FidelityProposal::kAbsolute;
  options.fidelity_predictor = FidelityPredictor::kCalibrated;
  options.fidelity_layout = FidelityLayout::kPlanar;
  options.fidelity_abs_error_bound = 1e-6;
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

compression::BlockMeta raw_meta(const StateLayout& layout) {
  compression::BlockMeta meta;
  meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
  return meta;
}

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

TEST_CASE("SoA workspace keeps its plane origin across valid ranges and Raw queries",
          "[hip][soa-workspace][component]") {
  const auto options = soa_options();
  REQUIRE(workspace_layout_for_options(options) == WorkspaceLayout::kSoA);
  const auto plan = workspace_plan();
  auto context = create_execution_context(options, plan);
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
  const auto replacement_bytes = bytes(replacement);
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
  auto context = create_execution_context(options, plan);
  const auto input = values(1024);
  const auto input_bytes = bytes(input);
  upload(*context, plan, input);
  const auto count = static_cast<std::size_t>(plan.layout.block_bytes());
  std::vector<std::vector<std::byte>> retained(4, std::vector<std::byte>(count));
  DeviceBytes device_output(count);

  for (std::uint64_t rank = 0; rank < 4; ++rank) {
    const auto result = context->encode_block(rank, plan.layout.block_qubits,
                                              compression::RawParams{});
    REQUIRE(result.meta.codec == compression::kCodecRaw);
    REQUIRE(result.length == count);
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
