// CompressedState / BlockMeta / 编码格式契约测试(HIP-free)。
// 覆盖:块容器语义(发布/替换/归属拒绝)、存储统计与共存峰值、请求参数
// 规范化、raw/hipsz 容量上界。载荷经 MemoryManager 池分配(块表在存储
// 集合内,CompressedState 为门面)。
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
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
  const auto hipsz = cf::make_requested_params("hipsz", 1e-6);
  const auto* hp = std::get_if<cf::HipSZParams>(&hipsz);
  REQUIRE(hp != nullptr);
  CHECK(hp->error_bound == 1e-6);
  CHECK_THROWS_AS(cf::make_requested_params("hipsz", 0.0), std::invalid_argument);
  CHECK_THROWS_AS(cf::make_requested_params("bitcomp", 1e-3), std::invalid_argument);
}

TEST_CASE("max encoded bytes per codec", "[state][format]") {
  CHECK(cf::max_encoded_bytes("raw", 4) == 256);  // 2^4 × 16
  // hipsz(b=1):nbEle=4 → ceil(4/32)×129 + ceil(4/32768)×1024 = 129 + 1024
  CHECK(cf::max_encoded_bytes("hipsz", 1) == 129 + 1024);
  // hipsz(b=16):nbEle=131072 → 4096×129 + 4×1024
  CHECK(cf::max_encoded_bytes("hipsz", 16) == 4096 * 129 + 4 * 1024);
  CHECK_THROWS_AS(cf::max_encoded_bytes("bogus", 4), std::invalid_argument);
}

TEST_CASE("compressed state publish/replace/read", "[state]") {
  const StateLayout layout(4, 2);  // 4 blocks × 4 amplitudes
  CompressedState state(layout);
  CHECK(!state.complete());
  CHECK(state.storage_statistics().block_count == 0);

  state.replace_block(mem::make_block(0, raw_meta(4, 64), std::byte{0xAB}, 64));
  CHECK(state.read_block(0).meta.payload_len == 64);
  CHECK(mem::block_payload_read(state.read_block(0))[0] == std::byte{0xAB});

  // 乱序发布合法(块表按 BlockId 组织;complete 仍要求分片齐全)。
  state.replace_block(mem::make_block(2, raw_meta(4, 64), std::byte{0}, 64));
  CHECK(!state.complete());

  // 补齐 1、3。
  state.replace_block(mem::make_block(1, raw_meta(4, 64), std::byte{0}, 64));
  state.replace_block(mem::make_block(3, raw_meta(4, 64), std::byte{0}, 64));
  CHECK(state.complete());
  CHECK(state.storage_statistics().payload_bytes == 4 * 64);

  // 替换(写回提交):新载荷就绪后替换,字节量随之更新,旧载荷租约释放。
  state.replace_block(mem::make_block(2, raw_meta(4, 64), std::byte{0xCD}, 64));
  CHECK(state.complete());
  CHECK(mem::block_payload_read(state.read_block(2))[0] == std::byte{0xCD});
  CHECK(state.storage_statistics().payload_bytes == 4 * 64);

  CHECK_THROWS_AS(state.read_block(4), std::invalid_argument);
}

TEST_CASE("replace_block rejects blocks owned by another shard", "[state]") {
  // 归属错误的唯一拦截点(容器不变式;驱动层不再重复检查)。
  const StateLayout layout(3, 1);  // 4 blocks
  CompressedState state(layout, 0, 2);
  state.replace_block(mem::make_block(0, raw_meta(4, 32), std::byte{0}, 32));  // owner 0

  CHECK_THROWS_AS(
      state.replace_block(mem::make_block(1, raw_meta(4, 32), std::byte{0}, 32)),
      std::invalid_argument);  // owner 1:非本分片
  CHECK(state.storage_statistics().block_count == 1);  // 未被污染
  CHECK(mem::block_payload_read(state.read_block(0))[0] == std::byte{0});
}

TEST_CASE("storage set survives state move and dies with it", "[state]") {
  // 结果工厂模式:state 移动后集合身份转移,源析构不销毁集合。
  const StateLayout layout(2, 1);
  std::uint64_t set_id = 0;
  {
    CompressedState state(layout);
    set_id = state.storage_set();
    state.replace_block(mem::make_block(0, raw_meta(2, 32), std::byte{1}, 32));
    CompressedState moved = std::move(state);
    CHECK(moved.storage_set() == set_id);
    CHECK((moved.complete() || moved.storage_statistics().block_count == 1));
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
    state.replace_block(mem::make_block(id, raw_meta(2, 32), std::byte{0}, 32));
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
