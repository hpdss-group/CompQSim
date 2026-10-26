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

#include "codec/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "state/compressed_state.hpp"

using compqsim::BlockId;
using compqsim::CompressedState;
using compqsim::StateLayout;
using compqsim::StorageStats;
namespace cf = compqsim::codec;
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

  CHECK(std::holds_alternative<cf::RawParams>(cf::make_requested_params("raw", 0.0, 0.0)));
  // abs 模式:error_bound 即请求值,rel 恒 0。
  const auto abs_params = cf::make_requested_params("hipszp", 1e-6, 0.0);
  const auto* ap = std::get_if<cf::HipSZpParams>(&abs_params);
  REQUIRE(ap != nullptr);
  CHECK(ap->bound_mode == cf::kBoundModeAbs);
  CHECK(ap->error_bound == 1e-6);
  CHECK(ap->rel_error_bound == 0.0);
  // rel 模式:error_bound 留 0(编码守护逐块解析回填),rel 记录请求。
  const auto rel_params = cf::make_requested_params("hipszp", 0.0, 1e-4);
  const auto* rp = std::get_if<cf::HipSZpParams>(&rel_params);
  REQUIRE(rp != nullptr);
  CHECK(rp->bound_mode == cf::kBoundModeRel);
  CHECK(rp->error_bound == 0.0);
  CHECK(rp->rel_error_bound == 1e-4);
  CHECK_THROWS_AS(cf::make_requested_params("hipszp", 0.0, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(cf::make_requested_params("hipszp", 1e-6, 1e-4), std::invalid_argument);
  CHECK_THROWS_AS(cf::make_requested_params("bitcomp", 1e-3, 0.0), std::invalid_argument);
}

TEST_CASE("max encoded bytes per codec", "[state][format]") {
  CHECK(cf::max_encoded_bytes("raw", 4) == 256);  // 2^4 × 16
  // hipszp(b=1):nbEle=4 → ceil(4/32)×129 + ceil(4/32768)×1024 = 129 + 1024
  CHECK(cf::max_encoded_bytes("hipszp", 1) == 129 + 1024);
  // hipszp(b=16):nbEle=131072 → 4096×129 + 4×1024
  CHECK(cf::max_encoded_bytes("hipszp", 16) == 4096 * 129 + 4 * 1024);
  CHECK_THROWS_AS(cf::max_encoded_bytes("bogus", 4), std::invalid_argument);
}

TEST_CASE("held set: publish, replace, retract, iterate", "[state]") {
  const StateLayout layout(4, 2);  // 4 blocks × 4 amplitudes
  CompressedState state(layout);
  CHECK(state.held_count() == 0);

  state.publish(mem::make_block(0, raw_meta(4, 64), std::byte{0xAB}, 64));
  CHECK(state.is_held(0));
  CHECK(state.read_held(0).meta.payload_len == 64);
  CHECK(mem::block_payload_read(state.read_held(0))[0] == std::byte{0xAB});

  // 乱序发布合法(块表按 BlockId 组织)。
  state.publish(mem::make_block(2, raw_meta(4, 64), std::byte{0}, 64));
  state.publish(mem::make_block(1, raw_meta(4, 64), std::byte{0}, 64));
  CHECK(state.held_count() == 3);

  // 替换(发布同 id):字节量随之更新;旧载荷所有权移出,由调用方释放。
  mem::MemoryManager::instance().release_payload(
      state.publish(mem::make_block(2, raw_meta(4, 64), std::byte{0xCD}, 64)));
  CHECK(state.held_count() == 3);
  CHECK(mem::block_payload_read(state.read_held(2))[0] == std::byte{0xCD});
  CHECK(state.storage_statistics().payload_bytes == 3 * 64);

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
    state.publish(mem::make_block(0, raw_meta(2, 32), std::byte{1}, 32));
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
    state.publish(mem::make_block(id, raw_meta(2, 32), std::byte{0}, 32));
  }
  const StorageStats stats = state.storage_statistics();
  CHECK(stats.block_count == 4);
  CHECK(stats.payload_bytes == 128);
  CHECK(stats.peak_transient_bytes == 128);

  // 当前组新旧载荷共存:128(旧)+ 64(新)→ 峰值 192。
  state.note_transient(64);
  CHECK(state.storage_statistics().peak_transient_bytes == 192);
}
#endif  // COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING

TEST_CASE("zero-certificated blocks: canonical state, accounting, lifecycle", "[state][zero]") {
  // 规范 Zero 状态:证书 + 零长度 + 空载荷;make_zero_meta/make_zero_block
  // 是唯一构造入口。
  const cf::BlockMeta zmeta = cf::make_zero_meta(cf::kCodecHipSZp,
                                                 cf::make_requested_params("hipszp", 1e-6, 0.0),
                                                 16);
  CHECK(zmeta.is_zero);
  CHECK(zmeta.payload_len == 0);
  CHECK(zmeta.amplitude_count == 16);
  CHECK(cf::zero_certificate_consistent(zmeta));

  const StateLayout layout(4, 2);
  CompressedState state(layout);
  state.publish(cf::make_zero_block(1, cf::kCodecRaw, cf::RawParams{}, 16));
  state.publish(cf::make_zero_block(2, cf::kCodecHipSZp,
                                    cf::make_requested_params("hipszp", 1e-6, 0.0), 16));
  REQUIRE(state.held_count() == 2);
  CHECK(state.read_held(1).meta.is_zero);
  CHECK(state.read_held(1).payload.null());

  // 记账:零块计入块数,不计载荷字节与保留容量(无租约)。
  const StorageStats stats = state.storage_statistics();
  CHECK(stats.payload_bytes == 0);
  CHECK(stats.reserved_bytes == 0);

  // 替换:零块被普通块替换 / 普通块被零块替换;替换出的旧载荷所有权
  // 移出(零块无载荷 → 空句柄),由调用方释放。
  state.publish(mem::make_block(1, raw_meta(16, 256), std::byte{5}, 256));
  CHECK(!state.read_held(1).meta.is_zero);
  CHECK(state.storage_statistics().payload_bytes == 256);
  mem::MemoryManager::instance().release_payload(
      state.publish(cf::make_zero_block(1, cf::kCodecRaw, cf::RawParams{}, 16)));
  CHECK(state.storage_statistics().payload_bytes == 0);

  // 撤销与析构正常(RAII 无租约可归还,不报错)。
  state.retract(2);
  CHECK(state.held_count() == 1);
}

TEST_CASE("zero certificate misuse is rejected", "[state][zero]") {
#if COMPQSIM_CONTRACT_CHECKS
  // 契约构建:带证书又带载荷/长度的构造被拒绝(make_block 与 install)。
  cf::BlockMeta bogus = cf::make_zero_meta(cf::kCodecRaw, cf::RawParams{}, 16);
  bogus.payload_len = 4;
  CHECK(!cf::zero_certificate_consistent(bogus));
  CHECK_THROWS_AS(mem::make_block(0, bogus, std::byte{1}, 4), std::invalid_argument);

  const StateLayout layout(4, 2);
  CompressedState state(layout);
  cf::CompressedBlock bad = cf::make_zero_block(0, cf::kCodecRaw, cf::RawParams{}, 16);
  bad.meta.payload_len = 4;
  CHECK_THROWS_AS(state.publish(std::move(bad)), std::invalid_argument);
#endif
  // 两构建一致:载荷读取对零块是明确误用。
  CompressedState state2(StateLayout(4, 2));
  state2.publish(cf::make_zero_block(0, cf::kCodecRaw, cf::RawParams{}, 16));
  CHECK_THROWS_AS(mem::block_payload_read(state2.read_held(0)), std::invalid_argument);
  CHECK_THROWS_AS(state2.host_materialize(0), std::invalid_argument);
}
