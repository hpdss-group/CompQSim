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

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"
#include "state/compressed_state.hpp"

using compqsim::BlockId;
using compqsim::CompressedState;
using compqsim::StateLayout;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;

namespace {

using compqsim::test::raw_meta;

}  // namespace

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

  state.publish(mem::make_block(0, raw_meta(4, 32), std::byte{0xAB}, 32));
  CHECK(state.is_held(0));
  CHECK(state.read_held(0).meta.payload_len == 32);
  CHECK(mem::block_payload_read(state.read_held(0))[0] == std::byte{0xAB});

  // 乱序发布合法(块表按 BlockId 组织)。
  state.publish(mem::make_block(2, raw_meta(4, 32), std::byte{0}, 32));
  state.publish(mem::make_block(1, raw_meta(4, 32), std::byte{0}, 32));
  CHECK(state.held_count() == 3);

  // 替换(发布同 id):字节量随之更新,旧载荷租约释放。
  state.publish(mem::make_block(2, raw_meta(4, 32), std::byte{0xCD}, 32));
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
  const std::vector<BlockId> ids{1024, 0, 262143, 64, 1025, 63, 1023};
  for (const BlockId id : ids) publish_zero(id);
  for (const BlockId id : ids) publish_zero(id);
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
  state.publish(mem::make_block(64, raw_meta(4, 32), std::byte{0xAB}, 32));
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
  publish_zero(64);
  CHECK(state.held_count() == ids.size());
  const auto& zero64 = state.read_held(64);
  CHECK(zero64.id == 64);
  CHECK(zero64.meta.representation == cf::Representation::kZero);
  CHECK(zero64.meta.payload_len == 0);
  CHECK(std::holds_alternative<cf::ZeroParams>(zero64.meta.params));
  state.publish(mem::make_block(1023, raw_meta(4, 32), std::byte{0xCD}, 32));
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
