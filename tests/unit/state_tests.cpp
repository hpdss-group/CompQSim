// CompressedState / BlockMeta / 编码格式契约测试(HIP-free)。
// ③持有模型:publish/retract/for_each_held;初始轮转分布仅用于初始化
// 枚举。载荷经 MemoryManager 池分配(块表在存储集合内)。
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

#include <stdexcept>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "memory/zero_directory.hpp"
#include "support/block_fixture.hpp"
#include "state/compressed_state.hpp"
#include "runtime/runtime.hpp"

using compqsim::BlockId;
using compqsim::CompressedState;
using compqsim::StateLayout;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;

namespace {

using compqsim::test::raw_meta;

struct NullExecutionContext final : compqsim::ExecutionContext {
  compqsim::RunStats stats_{};
  std::uint64_t workspace_amplitudes() const override { return 1024; }
  void upload_block(std::uint64_t, const cf::BlockMeta&, const std::byte*,
                    std::uint64_t) override {}
  void upload_block_device(std::uint64_t, const cf::BlockMeta&, const void*,
                           std::uint64_t) override {}
  void decode_block(std::uint64_t, const cf::BlockMeta&) override {}
  void apply_gates_ws(const compqsim::PreparedGate*, std::size_t, std::uint32_t) override {}
  void set_valid_range(std::uint64_t) override {}
  void scale_working_set(std::complex<double>) override {}
  compqsim::EncodedResult encode_block(std::uint64_t, std::uint32_t) override { return {}; }
  void persist(const compqsim::EncodedResult&, std::byte*, std::uint64_t) override {}
  void persist_to_device(const compqsim::EncodedResult&, void*, std::uint64_t) override {}
  void persist_async(const compqsim::EncodedResult&, std::byte*, std::uint64_t) override {}
  bool poll_persists() override { return false; }
  void read_workspace(std::byte*, std::uint64_t) override {}
  void synchronize() override {}
  void begin_compression_stage(const compqsim::CompressionStageConfig&) override {}
  void write_zero_quality(std::uint64_t, std::size_t) override {}
  std::vector<cf::BlockQuality> take_trial_quality() override { return {}; }
  const compqsim::RunStats& stats() const override { return stats_; }
  compqsim::RunStats& stats() override { return stats_; }
};

struct InitFakeDeviceAllocator final : mem::DeviceAllocator {
  std::uint64_t total_b = 512ULL << 20;
  std::uint64_t free_b = 512ULL << 20;
  std::uint64_t succeed_limit = 0;  // 0 = unlimited unless always_oom
  bool always_oom = false;
  std::uint64_t alloc_count = 0;
  std::uint64_t live_allocs = 0;
  std::uint64_t next_addr = 0x20000000ull;

  void* allocate(std::uint64_t bytes) override {
    if (always_oom || (succeed_limit != 0 && alloc_count >= succeed_limit) || bytes > free_b) {
      throw mem::DeviceOOMError("injected init device OOM");
    }
    ++alloc_count;
    ++live_allocs;
    free_b -= bytes;
    void* p = reinterpret_cast<void*>(next_addr);
    next_addr += 0x1000000ull;
    return p;
  }
  bool deallocate(void* p) override {
    if (!p) return true;
    --live_allocs;
    return true;
  }
  std::uint64_t free_bytes() const override { return free_b; }
  std::uint64_t total_bytes() const override { return total_b; }
  void copy_d2h(const void*, void*, std::uint64_t) override {}
  void copy_h2d(const void*, void*, std::uint64_t) override {}
};

struct ExternalHostGuard {
  std::string key;
  ExternalHostGuard(std::string k, std::uint64_t bytes) : key(std::move(k)) {
    mem::MemoryManager::instance().note_external_host_usage(key, bytes);
  }
  ~ExternalHostGuard() {
    mem::MemoryManager::instance().note_external_host_usage(key, 0);
  }
};

}  // namespace

TEST_CASE("initialization cost is a joint maximum-coexistence estimate", "[state][init-cost]") {
  compqsim::Options options;
  options.codec = "native";
  const StateLayout layout(28, 10);  // 262144 blocks, 8192-byte blocks
  CompressedState owner(layout, 0, 2);
  const auto owner_cost = compqsim::initialization_cost(owner, options);
  CHECK(owner_cost.directory_bytes == 256 * mem::ZeroDirectory::page_bytes());
  CHECK(owner_cost.explicit_metadata_bytes == mem::kBlockMetaOverheadBytes);
  CHECK(owner_cost.persistent_payload_bytes == 8192);
  CHECK(owner_cost.temporary_bytes == 8192);
  CHECK(owner_cost.total() == 256 * mem::ZeroDirectory::page_bytes() +
                                  mem::kBlockMetaOverheadBytes + 8192 + 8192);

  CompressedState peer(layout, 1, 8);
  const auto peer_cost = compqsim::initialization_cost(peer, options);
  // Rotating peer touches every directory page but owns no seed payload.
  CHECK(peer_cost.directory_bytes == 256 * mem::ZeroDirectory::page_bytes());
  CHECK(peer_cost.explicit_metadata_bytes == 0);
  CHECK(peer_cost.persistent_payload_bytes == 0);
  CHECK(peer_cost.temporary_bytes == 0);
}

TEST_CASE("initialization admission enforces exact host budget and handles device OOM",
          "[state][init-cost]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.reclaim_idle(true);
  NullExecutionContext ctx;
  const StateLayout layout(16, 14);  // 4 blocks × 131,072 B
  constexpr std::uint64_t kBudgetBytes = 1ULL << 20;
  constexpr std::uint64_t kBlockBytes = 131072;
  constexpr std::uint64_t kMetaBytes = 4 * mem::kBlockMetaOverheadBytes;
  constexpr std::uint64_t kAllHostCost = 4 * kBlockBytes + kMetaBytes + kBlockBytes;

  SECTION("all-host placement accepts exact budget and rejects one byte over") {
    compqsim::Options opts;
    opts.codec = "raw";
    opts.device_id = 9101;  // no device allocator attached
    opts.host_memory_budget_mb = 1;

    {
      CompressedState state(layout);
      const std::uint64_t base = mgr.host_usage().occupied_bytes();
      REQUIRE(base + kAllHostCost <= kBudgetBytes);
      const std::uint64_t exact_fill = kBudgetBytes - base - kAllHostCost;
      ExternalHostGuard existing("test:init:exact", exact_fill);
      mgr.reset_host_transient_peak();
      REQUIRE_NOTHROW(compqsim::initialize_state(state, opts, ctx));
      CHECK(state.held_count() == 4);
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
      CHECK(mgr.host_peak_bytes() <= kBudgetBytes);
#endif
      CHECK(mgr.host_usage().occupied_bytes() <= kBudgetBytes);
    }
    mgr.reclaim_idle();

    {
      CompressedState state(layout);
      const std::uint64_t base = mgr.host_usage().occupied_bytes();
      const std::uint64_t exact_fill = kBudgetBytes - base - kAllHostCost;
      ExternalHostGuard existing("test:init:over1", exact_fill + 1);
      REQUIRE_THROWS_AS(compqsim::initialize_state(state, opts, ctx), std::invalid_argument);
      CHECK(state.held_count() == 0);
    }
    mgr.reclaim_idle();
  }

  SECTION("continuous device OOM after optimistic precheck cannot exceed host budget") {
    constexpr int kOomDev = 9102;
    auto alloc = std::make_unique<InitFakeDeviceAllocator>();
    alloc->always_oom = true;
    mgr.attach_device_allocator(kOomDev, std::move(alloc));

    compqsim::Options opts;
    opts.codec = "raw";
    opts.device_id = kOomDev;
    opts.host_memory_budget_mb = 1;

    // Enough room if payloads landed on device, but NOT enough when OOM spills to Host.
    const std::uint64_t base = mgr.host_usage().occupied_bytes();
    const std::uint64_t fill = 600000;
    REQUIRE(base + fill + kMetaBytes + kBlockBytes <= kBudgetBytes);
    REQUIRE(base + fill + kAllHostCost > kBudgetBytes);

    ExternalHostGuard existing("test:init:oom", fill);
    CompressedState state(layout);
    mgr.reset_host_transient_peak();
    REQUIRE_THROWS_AS(compqsim::initialize_state(state, opts, ctx), std::invalid_argument);
    CHECK(state.held_count() == 0);
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
    CHECK(mgr.host_peak_bytes() <= kBudgetBytes);
#endif
    CHECK(mgr.host_usage().occupied_bytes() <= kBudgetBytes);
    mgr.reclaim_idle(true);
  }

  SECTION("partial device placement releases leases on rejection and bounds host peak on accept") {
    constexpr int kPartDev = 9103;
    auto alloc = std::make_unique<InitFakeDeviceAllocator>();
    // Keep physical room < 128 MiB so each block allocates individually;
    // the first 2 blocks succeed on device and the 3rd triggers OOM.
    alloc->total_b = 128ULL << 20;
    alloc->free_b = 96ULL << 20;
    alloc->succeed_limit = 2;
    auto* raw_alloc = alloc.get();
    mgr.attach_device_allocator(kPartDev, std::move(alloc));

    compqsim::Options opts;
    opts.codec = "raw";
    opts.device_id = kPartDev;
    opts.host_memory_budget_mb = 1;

    const std::uint64_t partial_host_cost = 2 * kBlockBytes + kMetaBytes + kBlockBytes;

    // Rejection releases pre-acquired device leases cleanly.
    {
      CompressedState state(layout);
      const std::uint64_t base = mgr.host_usage().occupied_bytes();
      ExternalHostGuard existing("test:init:part-reject",
                                 kBudgetBytes - base - partial_host_cost + 1);
      REQUIRE_THROWS_AS(compqsim::initialize_state(state, opts, ctx), std::invalid_argument);
      CHECK(state.held_count() == 0);
      CHECK(mgr.global_accounting(compqsim::MemoryTier::kDevice).reserved_in_use == 0);
    }
    mgr.reclaim_idle(true);
    CHECK(raw_alloc->live_allocs == 0);

    // Acceptance with exact partial-host budget succeeds within budget.
    raw_alloc->alloc_count = 0;
    raw_alloc->free_b = 96ULL << 20;
    {
      CompressedState state(layout);
      const std::uint64_t base = mgr.host_usage().occupied_bytes();
      ExternalHostGuard existing("test:init:part-ok",
                                 kBudgetBytes - base - partial_host_cost);
      mgr.reset_host_transient_peak();
      REQUIRE_NOTHROW(compqsim::initialize_state(state, opts, ctx));
      CHECK(state.held_count() == 4);
      std::uint64_t on_device = 0, on_host = 0;
      state.for_each_held([&](BlockId, const cf::CompressedBlock& b) {
        if (b.payload.tier == compqsim::MemoryTier::kDevice) ++on_device;
        else ++on_host;
      });
      CHECK(on_device == 2);
      CHECK(on_host == 2);
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
      CHECK(mgr.host_peak_bytes() <= kBudgetBytes);
#endif
    }
    mgr.reclaim_idle(true);
  }

  SECTION("all-device placement does not charge persistent host payload bytes") {
    constexpr int kFullDev = 9104;
    auto alloc = std::make_unique<InitFakeDeviceAllocator>();
    mgr.attach_device_allocator(kFullDev, std::move(alloc));

    compqsim::Options opts;
    opts.codec = "raw";
    opts.device_id = kFullDev;
    opts.host_memory_budget_mb = 1;

    const std::uint64_t dev_only_host_cost = kMetaBytes + kBlockBytes;
    CompressedState state(layout);
    const std::uint64_t base = mgr.host_usage().occupied_bytes();
    ExternalHostGuard existing("test:init:all-dev", kBudgetBytes - base - dev_only_host_cost);
    mgr.reset_host_transient_peak();
    REQUIRE_NOTHROW(compqsim::initialize_state(state, opts, ctx));
    CHECK(state.held_count() == 4);
    state.for_each_held([&](BlockId, const cf::CompressedBlock& b) {
      CHECK(b.payload.tier == compqsim::MemoryTier::kDevice);
    });
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
    CHECK(mgr.host_peak_bytes() <= kBudgetBytes);
#endif
    mgr.reclaim_idle(true);
  }
}

TEST_CASE("block meta defaults", "[state][format]") {
  const cf::BlockMeta meta;
  CHECK(meta.representation == cf::Representation::kRaw);
  CHECK(meta.format_version == cf::kFormatVersion);
  CHECK(std::holds_alternative<cf::RawParams>(meta.params));


}

TEST_CASE("max encoded bytes per representation", "[state][format]") {
  CHECK(cf::max_encoded_bytes(cf::Representation::kRaw, 4) == 128);  // 2^4 × 8
  // Persisted blocks fall back to Raw; native scratch bounds are separate.
  for (const auto representation :
       {cf::Representation::kQuantized, cf::Representation::kZero, cf::Representation::kStructural,
        cf::Representation::kReal}) {
    CHECK(cf::max_encoded_bytes(representation, 1) == 16);
    CHECK(cf::max_encoded_bytes(representation, 16) == 524288);
  }
  CHECK(cf::max_encoded_bytes(cf::Representation::kAlias, 4) == 0);
  CHECK_THROWS_AS(cf::max_encoded_bytes(static_cast<cf::Representation>(99), 4),
                  std::invalid_argument);
}

TEST_CASE("held set: publish, replace, retract, iterate", "[state]") {
  const StateLayout layout(4, 2);  // 4 blocks × 4 amplitudes
  CompressedState state(layout);
  CHECK(state.held_count() == 0);
  CHECK_THROWS_AS(state.replace(mem::make_block(0, raw_meta(4, 32), std::byte{0xAB}, 32)),
                  std::invalid_argument);
  CHECK(state.held_count() == 0);

  state.publish(mem::make_block(0, raw_meta(4, 32), std::byte{0xAB}, 32));
  CHECK(state.is_held(0));
  CHECK(state.read_held(0).meta.payload_len == 32);
  CHECK(mem::block_payload_read(state.read_held(0))[0] == std::byte{0xAB});

  // 乱序发布合法(块表按 BlockId 组织)。
  state.publish(mem::make_block(2, raw_meta(4, 32), std::byte{0}, 32));
  state.publish(mem::make_block(1, raw_meta(4, 32), std::byte{0}, 32));
  CHECK(state.held_count() == 3);

  // Raw 原位替换必须显式走 replace;字节量随之更新,旧载荷租约释放。
  CHECK_THROWS_AS(state.publish(mem::make_block(2, raw_meta(4, 32), std::byte{0xCD}, 32)),
                  std::invalid_argument);
  state.replace(mem::make_block(2, raw_meta(4, 32), std::byte{0xCD}, 32));
  CHECK(state.held_count() == 3);
  CHECK(mem::block_payload_read(state.read_held(2))[0] == std::byte{0xCD});
  CHECK(mem::MemoryManager::instance()
            .set_accounting(state.storage_set())
            .payload_bytes == 3 * 32);

  // 撤销:记录移除、租约释放;未持有撤销抛错。
  state.retract(1);
  CHECK_FALSE(state.is_held(1));
  CHECK(state.held_count() == 2);
  CHECK_THROWS_AS(state.retract(1), std::invalid_argument);
  CHECK_THROWS_AS(state.read_held(3), std::invalid_argument);

  // 升序遍历。
  std::vector<BlockId> order;
  state.for_each_held(
      [&order](BlockId id, const cf::CompressedBlock&) { order.push_back(id); });
  CHECK(order == std::vector<BlockId>{0, 2});
}

TEST_CASE("initial placement enumerates the rotating shard", "[state]") {
  const StateLayout layout(3, 1);  // 4 blocks
  CompressedState a(layout, 0, 2);
  CHECK(a.initial_block_count() == 2);
  CHECK(a.initial_block_id(0) == 0);
  CHECK(a.initial_block_id(1) == 2);

  CompressedState b(layout, 1, 2);
  CHECK(b.initial_block_count() == 2);
  CHECK(b.initial_block_id(0) == 1);

}

TEST_CASE("storage set survives state move and dies with it", "[state]") {
  // 结果工厂模式:state 移动后集合身份转移,源析构不销毁集合。
  const StateLayout layout(2, 1);
  std::uint64_t set_id = 0;
  {
    CompressedState state(layout);
    set_id = state.storage_set();
    state.publish(mem::make_block(0, raw_meta(2, 16), std::byte{1}, 16));
    state.set_reconstruction_gain(1.25f);
    CHECK_THROWS_AS(state.set_reconstruction_gain(0.0f), std::invalid_argument);
    CHECK_THROWS_AS(state.set_reconstruction_gain(std::numeric_limits<float>::quiet_NaN()),
                    std::invalid_argument);
    CompressedState moved = std::move(state);
    CHECK(moved.reconstruction_gain() == 1.25f);
    CHECK(moved.state_metadata_bytes() == 4);
    CHECK(moved.storage_set() == set_id);
    CHECK(moved.held_count() == 1);
  }  // moved 析构 → 集合销毁
  CHECK(mem::MemoryManager::instance().sets_empty());  // 集合已随 state 析构销毁
}

// 峰值统计仅契约/统计构建维护(正式构建不执行任何峰值计算);与块表内
// 的门控条件保持同一步。
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
TEST_CASE("storage statistics track transient peak", "[state]") {
  const StateLayout layout(3, 1);  // 4 blocks
  CompressedState state(layout);
  for (BlockId id = 0; id < 4; ++id) {
    state.publish(mem::make_block(id, raw_meta(2, 16), std::byte{0}, 16));
  }
  auto& manager = mem::MemoryManager::instance();
  CHECK(state.held_count() == 4);
  CHECK(manager.set_accounting(state.storage_set()).payload_bytes == 64);
  CHECK(manager.peak_transient(state.storage_set()) == 64);

  // 当前组新旧载荷共存:64(旧)+ 32(新)→ 峰值 96。
  state.note_transient(32);
  CHECK(manager.peak_transient(state.storage_set()) == 96);
}
#endif  // COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING

TEST_CASE("representation routing distinguishes payload codecs from batch reload",
          "[state][format][routing]") {
  using cf::Representation;
  constexpr Representation all[] = {
      Representation::kRaw, Representation::kZero, Representation::kStructural,
      Representation::kQuantized, Representation::kReal, Representation::kAlias};
  for (const auto rep : all) {
    cf::BlockMeta meta;
    meta.representation = rep;
    const bool payload = rep == Representation::kStructural ||
                         rep == Representation::kQuantized ||
                         rep == Representation::kReal;
    const bool reload = payload || rep == Representation::kZero;
    CHECK(cf::is_encoded_payload_representation(rep) == payload);
    CHECK(cf::is_compressed_representation(meta) == payload);
    CHECK(cf::is_batch_reload_representation(rep) == reload);
  }
  CHECK_FALSE(cf::is_encoded_payload_representation(Representation::kZero));
  CHECK(cf::is_batch_reload_representation(Representation::kZero));
}

TEST_CASE("implicit zeros preserve held state", "[state]") {
  const StateLayout layout(20, 2);
  CompressedState state(layout);
  state.enable_zero_directory();
  CHECK(state.held_count() == 0);
  auto publish_zero = [&state](BlockId id) {
    cf::CompressedBlock b;
    b.id = id;
    b.meta.representation = cf::Representation::kZero;
    b.meta.amplitude_count = 4;
    b.meta.params = cf::ZeroParams{};
    state.publish(std::move(b));
  };
  const auto replace_zero = [&state](BlockId id) {
    cf::CompressedBlock b;
    b.id = id;
    b.meta.representation = cf::Representation::kZero;
    b.meta.amplitude_count = 4;
    b.meta.params = cf::ZeroParams{};
    state.replace(std::move(b));
  };
  const std::vector<BlockId> ids{1024, 0, 262143, 64, 1025, 63, 1023};
  for (const BlockId id : ids) publish_zero(id);
  CHECK_THROWS_AS(publish_zero(64), std::invalid_argument);
  CHECK(state.held_count() == ids.size());
  for (const BlockId id : ids) {
    CHECK(state.is_held(id));
    const auto& b = state.read_held(id);
    CHECK(b.id == id);
    CHECK(b.meta.representation == cf::Representation::kZero);
    CHECK(b.meta.amplitude_count == 4);
    CHECK(b.meta.payload_len == 0);
    CHECK(std::holds_alternative<cf::ZeroParams>(b.meta.params));
  }
  CHECK_FALSE(state.is_held(1));
  CHECK_THROWS_AS(state.read_held(1), std::invalid_argument);
  const auto& held64 = state.read_held(64);
  const auto* held64_address = &held64;
  CHECK(state.read_held(0).id == 0);
  CHECK(state.read_held(262143).id == 262143);
  CHECK(&state.read_held(64) == held64_address);
  CHECK(held64.id == 64);
  state.replace(mem::make_block(64, raw_meta(4, 32), std::byte{0xAB}, 32));
  CHECK(state.held_count() == ids.size());
  const auto& raw64 = state.read_held(64);
  CHECK(raw64.id == 64);
  CHECK(raw64.meta.representation == cf::Representation::kRaw);
  CHECK(raw64.meta.amplitude_count == 4);
  CHECK(raw64.meta.payload_len == 32);
  CHECK(mem::block_payload_read(raw64)[0] == std::byte{0xAB});
  std::vector<BlockId> seen;
  state.for_each_held([&](BlockId id, const cf::CompressedBlock& b) {
    CHECK(b.id == id);
    CHECK((seen.empty() || seen.back() < id));
    seen.push_back(id);
    if (id == 64) {
      CHECK(b.meta.representation == cf::Representation::kRaw);
      CHECK(mem::block_payload_read(b)[0] == std::byte{0xAB});
    } else {
      CHECK(b.meta.representation == cf::Representation::kZero);
      CHECK(b.meta.amplitude_count == 4);
      CHECK(std::holds_alternative<cf::ZeroParams>(b.meta.params));
    }
  });
  CHECK(seen == std::vector<BlockId>({0, 63, 64, 1023, 1024, 1025, 262143}));
  replace_zero(64);
  CHECK(state.held_count() == ids.size());
  const auto& zero64 = state.read_held(64);
  CHECK(zero64.id == 64);
  CHECK(zero64.meta.representation == cf::Representation::kZero);
  CHECK(zero64.meta.payload_len == 0);
  CHECK(std::holds_alternative<cf::ZeroParams>(zero64.meta.params));
  state.replace(mem::make_block(1023, raw_meta(4, 32), std::byte{0xCD}, 32));
  state.retract(1023);
  state.retract(0);
  CHECK_FALSE(state.is_held(1023));
  CHECK_FALSE(state.is_held(0));
  CHECK(state.held_count() == 5);
  CHECK_THROWS_AS(state.retract(1023), std::invalid_argument);
  CHECK_THROWS_AS(state.retract(0), std::invalid_argument);
  CHECK_THROWS_AS(state.read_held(0), std::invalid_argument);
  CompressedState moved = std::move(state);
  CHECK(state.held_count() == 0);
  CHECK_FALSE(state.is_held(64));
  CHECK(moved.held_count() == 5);
  CHECK(moved.is_held(64));
  CHECK(moved.read_held(64).id == 64);
  CHECK(moved.read_held(64).meta.representation == cf::Representation::kZero);
  std::vector<BlockId> remaining;
  moved.for_each_held([&remaining](BlockId id, const cf::CompressedBlock& b) {
    CHECK(b.id == id);
    remaining.push_back(id);
  });
  CHECK(remaining == std::vector<BlockId>({63, 64, 1024, 1025, 262143}));
}

TEST_CASE("zero directory metadata savings and on-demand cache", "[compressed_state][zero_directory]") {
  CompressedState s(StateLayout(20, 2));
  s.enable_zero_directory();
  auto& mgr = mem::MemoryManager::instance();
  const auto base = mgr.metadata_bytes();
  for (BlockId id = 0; id < 8192; ++id) {
    cf::CompressedBlock b;
    b.id = id;
    b.meta.representation = cf::Representation::kZero;
    b.meta.amplitude_count = 4;
    b.meta.params = cf::ZeroParams{};
    s.publish(std::move(b));
  }
  const auto sparse_bytes = mgr.metadata_bytes() - base;
  REQUIRE(sparse_bytes < 8192 * mem::kBlockMetaOverheadBytes / 32);
  BlockId previous = 0;
  bool first = true;
  std::size_t count = 0;
  const cf::CompressedBlock* held_4096 = nullptr;
  s.for_each_held([&](BlockId id, const cf::CompressedBlock& b) {
    REQUIRE(b.id == id);
    if (!first) {
      REQUIRE(id > previous);
    }
    first = false;
    previous = id;
    ++count;
    if (id == 1) {
      const auto& nested = s.read_held(4096);
      held_4096 = &nested;
      REQUIRE(nested.id == 4096);
      REQUIRE(nested.meta.representation == cf::Representation::kZero);
    }
    if (id == 4096) {
      REQUIRE(held_4096 != nullptr);
      REQUIRE(&s.read_held(id) == held_4096);
    }
  });
  REQUIRE(count == 8192);
  REQUIRE(held_4096 != nullptr);
  REQUIRE(&s.read_held(4096) == held_4096);
  REQUIRE(mgr.metadata_bytes() - base - sparse_bytes == mem::kBlockMetaOverheadBytes);
  const auto before_is_held = mgr.metadata_bytes();
  CHECK(s.is_held(7777));
  REQUIRE(mgr.metadata_bytes() == before_is_held);
  s.retract(4096);
  REQUIRE(mgr.metadata_bytes() == base + sparse_bytes);
}

TEST_CASE("zero directory releases empty pages when the last proof is erased",
          "[compressed_state][zero_directory]") {
  mem::ZeroDirectory directory;
  for (BlockId id = 0; id < 2048; ++id) REQUIRE(directory.insert(id));
  REQUIRE(directory.size() == 2048);
  REQUIRE(directory.bytes() > 0);
  for (BlockId id = 0; id < 1024; ++id) REQUIRE(directory.erase(id));
  CHECK_FALSE(directory.contains(0));
  CHECK(directory.contains(1024));
  const auto one_page_bytes = directory.bytes();
  for (BlockId id = 1024; id < 2048; ++id) REQUIRE(directory.erase(id));
  CHECK(directory.size() == 0);
  CHECK(directory.bytes() == 0);
  CHECK_FALSE(directory.erase(0));
  CHECK(one_page_bytes > 0);
}
