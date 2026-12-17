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
#include "memory/memory_manager.hpp"
#include "runtime/reload_group.hpp"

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

void begin_blocks(ExecutionContext& context, std::uint64_t n, int ranks,
                  std::uint64_t blocks = 4) {
  CompressionStageConfig stage;
  stage.held_blocks = stage.blocks_per_group = blocks;
  stage.rank_count = ranks;
  stage.exact = false;
  stage.offer = {.0005, .999, 1.001};
  stage.affine = {.0005L, 1.L};
  stage.energy_lower_bound = .1;
  stage.amplitudes = blocks * n;
  stage.numeric_bound = compression::numeric_bound(16, blocks, ranks);
  context.begin_compression_stage(stage);
  context.begin_group(0);
}

struct DeviceBytes {
  void* pointer = nullptr;
  explicit DeviceBytes(std::size_t count) {
    REQUIRE(hipMalloc(&pointer, count) == hipSuccess);
  }
  ~DeviceBytes() { if (pointer) hipFree(pointer); }
};
}  // namespace

TEST_CASE("Mixed orbit reload leaves ordinary slots between aliases intact",
          "[hip][soa-workspace][mixed-orbit]") {
  const auto plan = workspace_plan();
  const auto count = plan.layout.block_amplitudes();
  for (auto layout : {FidelityLayout::kInterleaved, FidelityLayout::kPlanar}) {
    CAPTURE(static_cast<int>(layout));
    auto options = soa_options();
    options.fidelity_layout = layout;
    auto context = create_execution_context(options, plan, {}, {});
    auto expected = values(4 * count);
    upload(*context, plan, expected);
    const compression::OrbitAliasParams transforms[] = {{0, 0, 1, 0}, {}, {2, 0, 0, 2}};
    context->apply_orbit_alias_batch(1, transforms, 3);
    for (std::size_t i = 0; i < count; i += 2)
      std::swap(expected[count+i], expected[count+i+1]);
    for (std::size_t i = 3 * count; i < 4 * count; ++i) expected[i] = -expected[i];
    const auto block_bytes = plan.layout.block_bytes();
    const auto want = bytes(expected);
    std::vector<std::byte> range(2 * block_bytes + 3);
    context->read_workspace_range(count - 1, range.data(), range.size());
    require_bytes(range, want.data() + block_bytes - sizeof(StateAmplitude));
    CHECK_THROWS_AS(context->read_workspace_range(UINT64_MAX, range.data(), 8),
                    std::invalid_argument);
    CHECK_THROWS_AS(context->read_workspace_range(0, range.data(), UINT64_MAX),
                    std::invalid_argument);
    std::vector<std::byte> got(block_bytes);
    for (unsigned rank = 0; rank < 4; ++rank) {
      const auto result = context->encode_block(rank, plan.layout.block_qubits);
      REQUIRE(result.meta.payload_len == block_bytes);
      context->persist(result, got.data(), got.size());
      require_bytes(got, want.data() + rank * block_bytes);
    }
  }
}

TEST_CASE("Zero reload clears only the contiguous prefix in the active workspace",
          "[hip][soa-workspace][zero-run]") {
  const auto plan = workspace_plan();
  const auto slots = plan.layout.block_amplitudes();
  for (auto layout : {FidelityLayout::kInterleaved, FidelityLayout::kPlanar}) {
    CAPTURE(static_cast<int>(layout));
    auto options = soa_options();
    options.fidelity_layout = layout;
    auto context = create_execution_context(options, plan, {}, {});
    auto expected = values(4 * slots);
    upload(*context, plan, expected);
    context->set_valid_range(3 * slots);

    compression::CompressedBlock a, b, stop;
    a.meta.codec = compression::kCodecZero;
    a.meta.params = compression::ZeroParams{};
    a.meta.amplitude_count = static_cast<std::uint32_t>(slots);
    b.meta = a.meta;
    stop.meta = raw_meta(plan.layout);
    const compression::CompressedBlock* inputs[] = {&a, &b, &stop};
    b.meta.payload_len = 1;
    CHECK_THROWS_AS(context->reload_group_native(0, inputs, 3), std::invalid_argument);
    b.meta.payload_len = 0;
    CHECK_THROWS_AS(context->reload_group_native(2, inputs, 3), std::invalid_argument);
    REQUIRE(context->reload_group_native(1, inputs, 3) == 2);

    // The first slot and the inactive fourth slot are sentinels on both planes.
    context->set_valid_range(0);
    const auto block_bytes = plan.layout.block_bytes();
    auto want = bytes(expected);
    std::fill_n(want.begin() + block_bytes, 2 * block_bytes, std::byte{0});
    std::vector<std::byte> got(block_bytes);
    for (unsigned rank = 0; rank < 4; ++rank) {
      const auto result = context->encode_block(rank, plan.layout.block_qubits);
      REQUIRE(result.meta.payload_len == block_bytes);
      context->persist(result, got.data(), got.size());
      require_bytes(got, want.data() + rank * block_bytes);
    }
  }
}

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
  begin_blocks(*context, n, 1);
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

TEST_CASE("Context honors a priced single workspace even when two fit", "[hip][workspace]") {
  Options options;
  options.device_id = 0;
  options.block_qubits = 16;
  options.group_qubits = 17;
  auto plan = workspace_plan();
  plan.layout = StateLayout(19, 16);
  plan.stages.resize(1);
  plan.stages[0].inner = {16};
  for (auto mode : {WorkspaceMode::kSingle, WorkspaceMode::kPipeline}) {
    plan.config.workspace = mode;
    const auto context = create_execution_context(options, plan, {}, {}, 2);
    CHECK(context->stage_pipeline_enabled() == (mode == WorkspaceMode::kPipeline));
  }
}

TEST_CASE("A narrow suffix keeps two non-overlapping logical workspaces",
          "[hip][workspace][narrow-suffix]") {
  Options options;
  options.device_id = 0;
  options.block_qubits = 16;
  options.group_qubits = 17;
  options.fidelity_strategy = FidelityStrategy::kRss;
  auto plan = workspace_plan();
  plan.layout = StateLayout(19, 16);
  plan.stages.resize(4);
  plan.stages[0].inner = plan.stages[2].inner = {16};
  auto context = create_execution_context(options, plan, {}, {}, 2);
  REQUIRE(context->stage_pipeline_enabled());
  const auto n = plan.layout.block_amplitudes();
  for (std::size_t i = 0; i < plan.stages.size(); ++i) {
    context->set_valid_range((i % 2 ? 1 : 2) * n);
    CompressionStageConfig stage;
    stage.stage = i;
    stage.rank_count = 2;
    stage.held_blocks = 4;
    stage.blocks_per_group = i % 2 ? 1 : 2;
    stage.exact = false;
    stage.offer = {.0005, .999, 1.001};
    stage.affine = {.0005L, 1.L};
    stage.energy_lower_bound = .1;
    stage.amplitudes = 8 * n;
    stage.numeric_bound = compression::numeric_bound(16, 4, 2);
    context->begin_compression_stage(stage);
    REQUIRE(context->workspace_amplitudes() == (i == 3 ? 1 : 2) * n);
    for (auto g = 0u; g < stage.held_blocks / stage.blocks_per_group; ++g)
      context->write_zero_quality(2 * g, stage.blocks_per_group);
    REQUIRE(context->take_trial_quality().size() == 4);
  }
  REQUIRE(context->stage_pipeline_enabled());
  CHECK_THROWS_AS(context->set_valid_range(2 * n), std::invalid_argument);
  const auto meta = raw_meta(plan.layout);
  const auto input = bytes(values(2 * n));
  const auto stride = plan.layout.block_bytes();
  for (unsigned bank : {0u, 1u}) {
    context->select_group_workspace(bank);
    context->upload_block(0, meta, input.data() + bank * stride, stride);
  }
  context->synchronize();
  for (unsigned bank : {1u, 0u}) {
    context->select_group_workspace(bank);
    require_bytes(read(*context, stride), input.data() + bank * stride);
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

TEST_CASE("Preallocated alias descriptors remain usable at a full rank budget",
          "[hip][workspace][orbit]") {
  Options options;
  options.device_id = 0;
  options.block_qubits = 16;
  options.group_qubits = 18;
  options.device_memory_budget_mb = 1024;
  auto plan = workspace_plan();
  plan.layout = StateLayout(19, 16);
  plan.stages[0].inner = {16, 17};
  auto context = create_execution_context(options, plan, {}, {}, 2);
  const auto count = plan.layout.block_amplitudes();
  auto expected = values(4 * count);
  upload(*context, plan, expected);

  auto& pool = memory::MemoryManager::instance();
  const auto held = pool.device_occupied_bytes(0) - pool.reclaimable_bytes(0);
  const auto quota = options.device_memory_budget_mb << 20;
  REQUIRE(held <= quota);
  struct Reservation {
    ~Reservation() {
      memory::MemoryManager::instance().note_external_device_usage(0, "alias-test", 0);
    }
  } reservation;
  pool.note_external_device_usage(0, "alias-test", quota - held);
  REQUIRE(context->orbit_alias_batch_width() >= 3);
  const compression::OrbitAliasParams transforms[] = {{4, 0, 1, 0}, {}, {5, 0, 0, 2}};
  context->apply_orbit_alias_batch(0, transforms, 3);
  for (std::size_t i = 0; i < count; i += 2)
    std::swap(expected[i], expected[i + 1]);
  for (std::size_t i = 2 * count; i < 3 * count; ++i) expected[i] = -expected[i];
  const auto wanted = bytes(expected);
  require_bytes(read(*context, wanted.size()), wanted.data());
  CHECK(pool.device_occupied_bytes(0) - pool.reclaimable_bytes(0) == quota);
}

TEST_CASE("A wider certificate must not displace a second local bank", "[hip][workspace]") {
  Options options;
  options.block_qubits = 16;
  options.group_qubits = 22;
  options.fidelity_strategy = FidelityStrategy::kRss;
  auto plan = workspace_plan();
  plan.layout = StateLayout(24, 16);
  plan.stages[0].inner = {16, 17, 18, 19, 20, 21};
  ContextMemorySnapshot snapshot;
  snapshot.rank_count = 2;
  const auto full = estimate_context_memory(options, plan, snapshot);
  snapshot.device_room_bytes = full.device_bytes - 1;
  const auto narrow = estimate_context_memory(options, plan, snapshot);
  CHECK(narrow.device_bytes <= snapshot.device_room_bytes);
  CHECK(narrow.host_bytes < full.host_bytes);
  // Force the same narrow width through host admission, now with one group per rank.
  snapshot.host_room_bytes = narrow.host_bytes;
  snapshot.rank_count = 4;
  const auto single = estimate_context_memory(options, plan, snapshot);
  CHECK(narrow.device_bytes == single.device_bytes + 64 * plan.layout.block_bytes());
}

TEST_CASE("Resident reload validates complete groups and restores interleaved ranks",
          "[hip][workspace][resident]") {
  Options options;
  options.device_id = 0;
  options.block_qubits = 16;
  options.group_qubits = 18;
  options.fidelity_strategy = FidelityStrategy::kRss;
  auto plan = workspace_plan();
  plan.layout = StateLayout(20, 16);
  plan.stages[0].inner = {16, 17};
  compression::CompressedBlock saved[4], zero;
  // Four groups: two local groups per rank can overlap, one cannot.
  ContextMemorySnapshot snapshot;
  snapshot.rank_count = 4;
  const auto single = estimate_context_memory(options, plan, snapshot);
  snapshot.rank_count = 2;
  const auto dual = estimate_context_memory(options, plan, snapshot);
  CHECK(dual.device_bytes == single.device_bytes + 4 * plan.layout.block_bytes());
  auto context = create_execution_context(options, plan, {}, {}, 2);
  REQUIRE(context->stage_pipeline_enabled());
  const auto n = plan.layout.block_amplitudes();
  const auto stride = plan.layout.block_bytes();
  auto input = values(4 * n);
  for (auto& x : input)
    x *= 1.f / 128.f;
  upload(*context, plan, input);
  begin_blocks(*context, n, 2);
  auto& manager = memory::MemoryManager::instance();
  const BlockId ids[] = {0, 1, 2, 3};
  for (unsigned i = 0; i < 4; ++i) {
    context->prepare_group_encode_batch_for_ids(i, 4 - i, ids + i);
    const auto result = context->encode_block(i, 16);
    REQUIRE(result.meta.codec == compression::kCodecNative);
    saved[i].meta = result.meta;
    saved[i].payload = manager.try_allocate_device(result.meta.payload_len, 0, 0);
    REQUIRE(saved[i].payload.tier == MemoryTier::kDevice);
    context->persist_to_device(result, manager.device_write(saved[i].payload, result.meta.payload_len),
                               result.meta.payload_len);
  }
  context->synchronize();
  context->end_group();
  REQUIRE(context->take_trial_quality().size() == 4);

  // Independent, single-packet decoder provides the expected bytes.
  std::vector<std::byte> expected[4];
  for (unsigned i = 0; i < 4; ++i) {
    const auto& block = saved[i];
    context->upload_block_device(0, block.meta, manager.device_read(block.payload),
                                 block.meta.payload_len);
    context->decode_block(0, block.meta);
    expected[i] = read(*context, stride);
  }
  context->select_group_workspace(1);
  // A complete local group on a two-rank stage can reuse old slots across
  // batch boundaries. Check both the admission identity and the actual data.
  zero.meta.codec = compression::kCodecZero;
  zero.meta.amplitude_count = n;
  zero.meta.params = compression::ZeroParams{};
  for (unsigned mode = 0; mode != 3; ++mode) {
    constexpr unsigned count = 128;
    auto big = options;
    big.group_qubits = 23;
    auto wide_plan = workspace_plan();
    wide_plan.layout = StateLayout(26, 16);
    wide_plan.stages[0].inner = {16, 17, 18, 19, 20, 21, 22};
    auto wide = create_execution_context(big, wide_plan, {}, {}, 2);
    REQUIRE(wide->stage_pipeline_enabled());
    std::vector<BlockId> outgoing(count);
    std::vector<const compression::CompressedBlock*> incoming(count);
    for (unsigned i = 0; i < count; ++i) {
      outgoing[i] = i;
      incoming[i] = saved + (i % 4);
      wide->upload_block(i, raw_meta(wide_plan.layout),
          reinterpret_cast<const std::byte*>(input.data()), stride);
    }
    wide->synchronize();
    begin_blocks(*wide, n, 2, count);
    REQUIRE(wide->can_refill_group(count));
    CHECK_FALSE(wide->can_refill_group(count - 1));
    wide->select_group_workspace(1);
    wide->begin_overlap_gates();
    wide->end_overlap_gates();
    wide->select_group_workspace(0);
    // Include a leading zero, a run spanning the batch boundary and
    // both Real and Native packets. Corrupt only the first slice in mode 2.
    compression::CompressedBlock real;
    std::vector<StateAmplitude> real_expected;
    if (mode) {
      for (auto& block : incoming) block = &zero;
      incoming[2] = &saved[2];
      incoming[65] = &saved[1];
      real.meta.codec = compression::kCodecReal;
      real.meta.amplitude_count = n;
      real.meta.payload_len = n * sizeof(float);
      real.meta.params = compression::InterleavedParams{0x1p-14};
      real.payload = manager.try_allocate_device(real.meta.payload_len, 0, 0);
      REQUIRE(real.payload.tier == MemoryTier::kDevice);
      const std::vector<float> plane(n, 0.25f);
      REQUIRE(hipMemcpy(manager.device_write(real.payload, real.meta.payload_len), plane.data(),
                        real.meta.payload_len, hipMemcpyHostToDevice) == hipSuccess);
      real_expected.assign(n, StateAmplitude{0.25f, 0.f});
      if (mode == 2) real.meta.payload_len = 128;
      incoming[1] = &real;
    }
    wide->offer_refill(incoming);
    std::vector<std::byte> tmp(stride);
    for (unsigned i = 0; i < count; ++i) {
      wide->prepare_group_encode_batch_for_ids(i, count - i, outgoing.data() + i);
      const auto result = wide->encode_block(i, 16);
      wide->persist(result, tmp.data(), stride);
    }
    wide->synchronize();
    wide->end_group();
    wide->select_group_workspace(1);
    wide->wait_overlap_gates();
    wide->select_group_workspace(0);
    std::swap(incoming[64], incoming[65]);
    CHECK_THROWS_AS(wide->reload_group_native_bucketed(0, incoming.data(), count), std::logic_error);
    std::swap(incoming[64], incoming[65]);
    if (mode)
      REQUIRE(wide->reload_group_native(0, incoming.data(), count) == count);
    else
      REQUIRE(wide->reload_group_native_bucketed(0, incoming.data(), count) == count);
    // The producer polls the retired bank while it still owns the other
    // workspace. Multiple queries must not consume the validation result.
    wide->select_group_workspace(1);
    REQUIRE(hipDeviceSynchronize() == hipSuccess);
    REQUIRE(wide->successor_ready());
    REQUIRE(wide->successor_ready());
    wide->select_group_workspace(0);
    if (mode == 2) {
      CHECK_THROWS_AS(wide->begin_overlap_gates(), std::invalid_argument);
      continue;
    }
    wide->begin_overlap_gates();
    wide->end_overlap_gates();
    wide->wait_overlap_gates();
    const std::vector<std::byte> empty(stride);
    for (auto i : {0, 1, 2, 31, 32, 63, 64, 65, 95, 96, 127}) {
      wide->read_workspace_range(i * n, tmp.data(), stride);
      wide->synchronize();
      if (incoming[i] == &zero) require_bytes(tmp, empty.data());
      else if (incoming[i] == &real) require_bytes(tmp, reinterpret_cast<const std::byte*>(real_expected.data()));
      else require_bytes(tmp, expected[i % 4].data());
    }
  }
  const compression::CompressedBlock* blocks[] = {saved, saved + 1, saved + 2, saved + 3};
  auto load = [&] {
    const auto loaded = context->reload_group_native_bucketed(0, blocks, 4);
    REQUIRE(loaded == 4);
    context->begin_overlap_gates();
    context->end_overlap_gates();
    context->wait_overlap_gates();
    context->synchronize();
  };
  auto compare = [&] {
    const std::vector<std::byte> empty(stride);
    std::vector<std::byte> got(stride);
    for (unsigned i = 0; i < 4; ++i) {
      const auto result = context->encode_block(i, 16);
      REQUIRE(result.meta.codec == compression::kCodecRaw);
      context->persist(result, got.data(), stride);
      require_bytes(got, blocks[i] == &zero ? empty.data() : expected[i].data());
    }
  };
  load();
  compare();
  blocks[1] = blocks[3] = &zero;
  load();
  compare();
  // Resolve a cached remote owner between ordinary packets. The alias
  // transform must leave its ordinary neighbours untouched.
  std::vector<compression::CompressedBlock> cache;
  saved[1].id = 5;
  cache.push_back(std::move(saved[1]));
  context->replace_remote_alias_owners(std::move(cache));
  compression::CompressedBlock alias;
  alias.id = 1;
  alias.meta.codec = compression::kCodecOrbitAlias;
  alias.meta.amplitude_count = n;
  alias.meta.params = compression::OrbitAliasParams{5, 0, 1, 0};
  blocks[1] = &alias;
  blocks[3] = saved + 3;
  for (std::size_t i = 0; i < 4; ++i)
    if (i != 1) saved[i].id = i;
  const std::vector<const compression::CompressedBlock*> inputs(std::begin(blocks), std::end(blocks));
  const std::vector<BlockId> ids_expected{0, 1, 2, 3};
  REQUIRE(submit_group_reload(*context, inputs, nullptr) == ids_expected);
  context->synchronize();
  for (std::size_t i = 0; i < n; i += 2) {
    auto first = expected[1].begin() + i * sizeof(StateAmplitude);
    std::swap_ranges(first, first + sizeof(StateAmplitude), first + sizeof(StateAmplitude));
  }
  compare();
  blocks[1] = context->remote_alias_owner(5);
  REQUIRE(blocks[1]);
  REQUIRE(hipMemset(manager.device_write(saved[3].payload, 16), 0, 16) == hipSuccess);
  CHECK_THROWS_AS(load(), std::invalid_argument);

  // Mix plain Real planes with native packets in alternating slots. Keep the
  // expected interleaved values independent of both GPU decoder paths.
  compression::CompressedBlock planes[2];
  std::vector<float> plane(n);
  for (unsigned i = 0; i < 2; ++i) {
    auto& block = planes[i];
    const unsigned slot = 2 * i + 1;
    block.meta.codec = compression::kCodecReal;
    block.meta.amplitude_count = n;
    block.meta.payload_len = n * sizeof(float);
    block.meta.params = compression::InterleavedParams{0x1p-14};
    block.payload = manager.try_allocate_device(block.meta.payload_len, 0, 0);
    REQUIRE(block.payload.tier == MemoryTier::kDevice);
    for (std::size_t j = 0; j < n; ++j) {
      plane[j] = float((j % 31) + slot) / 64.f;
      const StateAmplitude value{plane[j], 0.f};
      std::memcpy(expected[slot].data() + j * sizeof(value), &value, sizeof(value));
    }
    REQUIRE(hipMemcpy(manager.device_write(block.payload, block.meta.payload_len), plane.data(),
                      block.meta.payload_len, hipMemcpyHostToDevice) == hipSuccess);
    blocks[slot] = &block;
  }
  load();
  compare();
  // A shorter length denotes an encoded packet. Its invalid header must
  // surface at the group barrier, before any gate can consume this bank.
  planes[1].meta.payload_len = 128;
  REQUIRE(context->reload_group_native_bucketed(0, blocks, 4) == 4);
  CHECK_THROWS_AS(context->begin_overlap_gates(), std::invalid_argument);
}
