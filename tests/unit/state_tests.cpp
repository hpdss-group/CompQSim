// CompressedState / BlockMeta / 编码格式契约测试(HIP-free)。
// ③持有模型:publish/retract/for_each_held;初始轮转分布仅用于初始化
// 枚举。载荷经 MemoryManager 池分配(块表在存储集合内)。
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "state/compressed_state.hpp"

using compqsim::BlockId;
using compqsim::CompressedState;
using compqsim::StateLayout;
using compqsim::StorageStats;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;

namespace {

cf::BlockMeta raw_meta(std::uint32_t amps, std::uint32_t payload_len) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecRaw;
  meta.amplitude_count = amps;
  meta.payload_len = payload_len;
  return meta;
}

}  // namespace

TEST_CASE("block meta defaults and requested params", "[state][format]") {
  const cf::BlockMeta meta;
  CHECK(meta.codec == cf::kCodecRaw);
  CHECK(meta.format_version == cf::kFormatVersion);
  CHECK(std::holds_alternative<cf::RawParams>(meta.params));

  CHECK(std::holds_alternative<cf::RawParams>(cf::make_requested_params("raw", 0.0)));
  for (const auto* codec : {"hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec"}) {
    const auto requested = cf::make_requested_params(codec, 1e-6);
    const auto* planes = std::get_if<cf::PlanarParams>(&requested);
    REQUIRE(planes != nullptr);
    CHECK(planes->codec == codec);
    CHECK(planes->planes[0].error_bound == 1e-6);
    CHECK(planes->planes[1].error_bound == 1e-6);
    CHECK_NOTHROW(cf::make_requested_params(codec, 0.0));  // runtime RMS/H proposal
    CHECK_THROWS_AS(cf::make_requested_params(codec, -1.0), std::invalid_argument);
  }
  CHECK_THROWS_AS(cf::make_requested_params("bitcomp", 1e-3), std::invalid_argument);
}

TEST_CASE("max encoded bytes per codec", "[state][format]") {
  CHECK(cf::max_encoded_bytes("raw", 4) == 128);  // 2^4 × 8
  // Persisted blocks fall back to Raw; native scratch bounds are separate.
  for (const auto* codec : {"hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec", "zero"}) {
    CHECK(cf::max_encoded_bytes(codec, 1) == 16);
    CHECK(cf::max_encoded_bytes(codec, 16) == 524288);
  }
  CHECK_THROWS_AS(cf::max_encoded_bytes("bogus", 4), std::invalid_argument);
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
  CHECK(state.storage_statistics().payload_bytes == 3 * 32);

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
    CompressedState moved = std::move(state);
    CHECK(moved.storage_set() == set_id);
    CHECK(moved.held_count() == 1);
  }  // moved 析构 → 集合销毁
  CHECK_FALSE(mem::MemoryManager::instance().has_set(set_id));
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
  const StorageStats stats = state.storage_statistics();
  CHECK(stats.block_count == 4);
  CHECK(stats.payload_bytes == 64);
  CHECK(stats.peak_transient_bytes == 64);

  // 当前组新旧载荷共存:64(旧)+ 32(新)→ 峰值 96。
  state.note_transient(32);
  CHECK(state.storage_statistics().peak_transient_bytes == 96);
}
#endif  // COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
