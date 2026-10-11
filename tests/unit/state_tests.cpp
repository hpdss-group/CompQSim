// CompressedState / BlockMeta / 编码格式契约测试(HIP-free)。
// 覆盖:块容器语义(顺序插入/原地替换/越界拒绝)、存储统计与共存峰值、
// 请求参数规范化、raw/hipsz 容量上界。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "state/compressed_state.hpp"

using compqsim::BlockId;
using compqsim::CompressedState;
using compqsim::StateLayout;
using compqsim::StorageStats;
namespace cf = compqsim::compression;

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

TEST_CASE("compressed state insert/replace/read", "[state]") {
  const StateLayout layout(4, 2);  // 4 blocks × 4 amplitudes
  CompressedState state(layout);
  CHECK(!state.complete());
  CHECK(state.storage_statistics().block_count == 0);

  cf::CompressedBlock block;
  block.id = 0;
  block.meta.amplitude_count = 4;
  block.meta.payload_len = 64;
  block.payload.assign(64, std::byte{0xAB});
  state.replace_block(std::move(block));
  CHECK(state.read_block(0).payload.size() == 64);

  // 跳号插入拒绝。
  cf::CompressedBlock skip;
  skip.id = 2;
  CHECK_THROWS_AS(state.replace_block(std::move(skip)), std::invalid_argument);

  // 补齐 1..3。
  for (BlockId id = 1; id < 4; ++id) {
    cf::CompressedBlock fill;
    fill.id = id;
    fill.meta.amplitude_count = 4;
    fill.meta.payload_len = 64;
    fill.payload.assign(64, std::byte{0});
    state.replace_block(std::move(fill));
  }
  CHECK(state.complete());
  CHECK(state.storage_statistics().payload_bytes == 4 * 64);

  // 原地替换(写回提交):新载荷就绪后替换,字节数随之更新。
  cf::CompressedBlock rewritten;
  rewritten.id = 2;
  rewritten.meta.amplitude_count = 4;
  rewritten.meta.payload_len = 64;
  rewritten.payload.assign(64, std::byte{0xCD});
  state.replace_block(std::move(rewritten));
  CHECK(state.complete());
  CHECK(state.read_block(2).payload.front() == std::byte{0xCD});
  CHECK(state.storage_statistics().payload_bytes == 4 * 64);

  CHECK_THROWS_AS(state.read_block(4), std::invalid_argument);
}

TEST_CASE("replace_block rejects blocks owned by another shard", "[state]") {
  // 归属错误的唯一拦截点(容器不变式;驱动层不再重复检查):非 owned
  // id 的 local_index 是合法下标,无守卫将静默覆盖他块槽位。
  const StateLayout layout(3, 1);  // 4 blocks
  CompressedState state(layout, 0, 2);
  cf::CompressedBlock mine;
  mine.id = 0;  // owner = 0 mod 2
  mine.meta.payload_len = 32;
  mine.payload.assign(32, std::byte{0});
  state.replace_block(std::move(mine));

  cf::CompressedBlock foreign;
  foreign.id = 1;  // owner = 1:非本分片
  foreign.meta.payload_len = 32;
  foreign.payload.assign(32, std::byte{0});
  CHECK_THROWS_AS(state.replace_block(std::move(foreign)), std::invalid_argument);
  CHECK(state.storage_statistics().block_count == 1);  // 未被污染
  CHECK(state.read_block(0).payload.front() == std::byte{0});
}

// 峰值统计仅契约/统计构建维护(正式构建不执行任何峰值计算,ADR 0009
// §7);与容器内的门控条件保持同一步。
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
TEST_CASE("storage statistics track transient peak", "[state]") {
  const StateLayout layout(3, 1);  // 4 blocks
  CompressedState state(layout);
  for (BlockId id = 0; id < 4; ++id) {
    cf::CompressedBlock block;
    block.id = id;
    block.meta.amplitude_count = 2;
    block.meta.payload_len = 32;
    block.payload.assign(32, std::byte{0});
    state.replace_block(std::move(block));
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
