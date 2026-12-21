// RCL1 目录往返与严格校验回归(计划 Step 1 闸门):
// 全表示往返、逐前缀截断、坏魔数/版本/条数/类型/几何/长度和/尾随/
// 重复/乱序、端点与轮次不符、2 GiB 算术。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <vector>

#include "communication/rccl_directory.hpp"
#include "compression/envelope_format.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;

namespace {

cf::CompressedBlock header_only(std::uint64_t id, cf::BlockMeta meta) {
  cf::CompressedBlock block;
  block.id = id;
  block.meta = meta;
  return block;
}

cf::BlockMeta raw_meta(std::uint32_t amps) {
  cf::BlockMeta meta;
  meta.representation = cf::Representation::kRaw;
  meta.amplitude_count = amps;
  meta.payload_len = amps * 8u;
  meta.params = cf::RawParams{};
  return meta;
}

cf::BlockMeta zero_meta(std::uint32_t amps) {
  cf::BlockMeta meta;
  meta.representation = cf::Representation::kZero;
  meta.amplitude_count = amps;
  meta.payload_len = 0;
  meta.params = cf::ZeroParams{};
  return meta;
}

cf::BlockMeta alias_meta(std::uint32_t amps) {
  cf::BlockMeta meta;
  meta.representation = cf::Representation::kAlias;
  meta.amplitude_count = amps;
  meta.payload_len = 0;
  meta.params = cf::OrbitAliasParams{5, 3, 7, 2};
  return meta;
}

cf::BlockMeta quantized_meta() {
  cf::BlockMeta meta;
  meta.representation = cf::Representation::kQuantized;
  meta.amplitude_count = 4096;
  meta.payload_len = 84;
  meta.params = cf::InterleavedParams{double(0.000001f)};
  return meta;
}

std::vector<cf::CompressedBlock> sample_blocks() {
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(header_only(10, raw_meta(1024)));
  blocks.push_back(header_only(20, zero_meta(1024)));
  blocks.push_back(header_only(30, alias_meta(1024)));
  blocks.push_back(header_only(40, quantized_meta()));
  return blocks;
}

std::vector<std::byte> sample_frame() {
  auto blocks = sample_blocks();
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& b : blocks) ptrs.push_back(&b);
  return comm::encode_directory(1, 2, 77, ptrs);
}

void put_le64(std::byte* data, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) data[i] = static_cast<std::byte>((value >> (8 * i)) & 0xFF);
}

}  // namespace

TEST_CASE("directory round-trips every representation", "[comm][directory]") {
  auto blocks = sample_blocks();
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& b : blocks) ptrs.push_back(&b);
  const auto frame = comm::encode_directory(1, 2, 77, ptrs);
  const auto decoded = comm::decode_directory(frame.data(), frame.size(), 1, 2, 77);
  REQUIRE(decoded.entries.size() == blocks.size());
  std::uint64_t total = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    CHECK(decoded.entries[i].id == blocks[i].id);
    CHECK(decoded.entries[i].meta.representation == blocks[i].meta.representation);
    CHECK(decoded.entries[i].meta.amplitude_count == blocks[i].meta.amplitude_count);
    CHECK(decoded.entries[i].meta.payload_len == blocks[i].meta.payload_len);
    total += decoded.entries[i].payload_bytes();
    if (i == 2) {
      const auto& alias = std::get<cf::OrbitAliasParams>(decoded.entries[i].meta.params);
      CHECK(alias.owner == 5);
      CHECK(alias.parity == 3);
      CHECK(alias.local_xor == 7);
      CHECK(alias.phase == 2);
    }
    if (i == 3) {
      CHECK(std::get<cf::InterleavedParams>(decoded.entries[i].meta.params).error_bound ==
            cf::InterleavedParams{double(0.000001f)}.error_bound);
    }
  }
  CHECK(decoded.total_bytes == total);
  CHECK(decoded.src == 1);
  CHECK(decoded.dst == 2);
  CHECK(decoded.round_seq == 77);
}

TEST_CASE("directory rejects every truncated prefix", "[comm][directory]") {
  const auto frame = sample_frame();
  for (std::size_t len = 0; len < frame.size(); ++len) {
    CHECK_THROWS(comm::decode_directory(frame.data(), len, 1, 2, 77));
  }
  CHECK_NOTHROW(comm::decode_directory(frame.data(), frame.size(), 1, 2, 77));
}

TEST_CASE("directory strict validation", "[comm][directory]") {
  const auto frame = sample_frame();
  // 坏魔数 / 版本 / flags。
  {
    auto bad = frame;
    bad[0] = static_cast<std::byte>(0xFF);
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  {
    auto bad = frame;
    bad[4] = static_cast<std::byte>(9);  // version u16 低字节
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  {
    auto bad = frame;
    bad[6] = static_cast<std::byte>(1);  // flags
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  // 尾随字节。
  {
    auto bad = frame;
    bad.push_back(std::byte{0});
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  // total_bytes 不符(header 偏移 28)。
  {
    auto bad = frame;
    put_le64(bad.data() + 28, 12345);
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  // 条数偏大 -> 截断拒绝;条数偏小 -> 尾随拒绝。
  {
    auto bad = frame;
    bad[24] = static_cast<std::byte>(9);  // count u32 低字节(原 4)
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  {
    auto bad = frame;
    bad[24] = static_cast<std::byte>(3);
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  // 未知表示码(entry1 表示字节偏移 36+8)。
  {
    auto bad = frame;
    bad[44] = static_cast<std::byte>(99);
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  // 重复 id:entry2 id(偏移 36+20=56,raw 信封 20B)改写为 entry1 的 id。
  {
    std::vector<cf::CompressedBlock> raw2;
    raw2.push_back(header_only(10, raw_meta(1024)));
    raw2.push_back(header_only(20, raw_meta(1024)));
    std::vector<const cf::CompressedBlock*> ptrs;
    for (const auto& b : raw2) ptrs.push_back(&b);
    auto bad = comm::encode_directory(0, 1, 3, ptrs);
    put_le64(bad.data() + 56, 10);
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 0, 1, 3));
    // 乱序:entry1 id 改为 25(> entry2 的 20)。
    auto bad2 = comm::encode_directory(0, 1, 3, ptrs);
    put_le64(bad2.data() + 36, 25);
    CHECK_THROWS(comm::decode_directory(bad2.data(), bad2.size(), 0, 1, 3));
  }
  // 端点/轮次不符。
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 2, 2, 77));
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 0, 77));
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 2, 78));
}

TEST_CASE("directory encode rejects unsorted, duplicate and empty inputs", "[comm][directory]") {
  auto blocks = sample_blocks();
  std::vector<const cf::CompressedBlock*> reversed;
  for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) reversed.push_back(&*it);
  CHECK_THROWS(comm::encode_directory(1, 2, 77, reversed));
  std::vector<const cf::CompressedBlock*> dup{&blocks[0], &blocks[0]};
  CHECK_THROWS(comm::encode_directory(1, 2, 77, dup));
  CHECK_THROWS(comm::encode_directory(1, 2, 77, {}));
}

TEST_CASE("directory 2 GiB arithmetic without payload allocation", "[comm][directory]") {
  auto big = header_only(1, raw_meta(std::uint32_t{1} << 28));  // payload 2 GiB
  const std::vector<const cf::CompressedBlock*> ptrs{&big};
  const auto frame = comm::encode_directory(3, 0, 9, ptrs);
  const auto decoded = comm::decode_directory(frame.data(), frame.size(), 3, 0, 9);
  REQUIRE(decoded.entries.size() == 1);
  // total_bytes 为纯载荷口径(信封只在目录内,不经 RCCL)。
  CHECK(decoded.total_bytes == (std::uint64_t{2} << 30));
  CHECK(decoded.entries[0].payload_bytes() == decoded.total_bytes);
}
