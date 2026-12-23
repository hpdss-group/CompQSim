// RCL1 目录往返与严格校验回归(计划 Step 1 闸门):
// 全表示往返、逐前缀截断、坏魔数/版本/条数/类型/几何/长度和/尾随/
// 重复/乱序、端点与轮次不符、2 GiB 算术。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <stdexcept>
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

TEST_CASE("directory zero runs preserve strides, geometry, aliases and payloads",
          "[comm][directory]") {
  std::vector<cf::CompressedBlock> blocks;
  // The first run spans two records. A different stride and geometry follow it.
  for (unsigned i = 0; i < 256; ++i) blocks.push_back(header_only(1000 + 8 * i, zero_meta(1024)));
  for (unsigned i = 0; i < 4; ++i) blocks.push_back(header_only(4000 + i, zero_meta(1024)));
  blocks.push_back(header_only(4004, zero_meta(512)));
  blocks.push_back(header_only(4005, alias_meta(1024)));
  blocks.push_back(header_only(4006, raw_meta(1024)));
  blocks.push_back(header_only(4007, quantized_meta()));
  blocks.push_back(header_only(UINT64_MAX - 1, zero_meta(64)));
  blocks.push_back(header_only(UINT64_MAX, zero_meta(64)));
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& b : blocks) ptrs.push_back(&b);
  const auto frame = comm::encode_directory(1, 2, 77, ptrs);
  REQUIRE(frame.size() == 36 + 4 * 29 + 21 + 41 + 20 + 28);
  CHECK(frame[6] == std::byte{1});
  const auto decoded = comm::decode_directory(frame.data(), frame.size(), 1, 2, 77);
  REQUIRE(decoded.entries.size() == blocks.size());
  CHECK(decoded.total_bytes == 8192 + 84);
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const auto& entry = decoded.entries[i];
    CHECK(entry.id == blocks[i].id);
    CHECK(entry.meta.representation == blocks[i].meta.representation);
    CHECK(entry.meta.amplitude_count == blocks[i].meta.amplitude_count);
    CHECK(entry.meta.payload_len == blocks[i].meta.payload_len);
  }
  CHECK(std::get<cf::OrbitAliasParams>(decoded.entries[261].meta.params).owner == 5);
}

TEST_CASE("directory keeps the plain frame when zero runs do not save bytes",
          "[comm][directory]") {
  // One pair saves 11 bytes but each of 11 isolated zeros would cost one extra byte.
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(header_only(0, zero_meta(8)));
  blocks.push_back(header_only(1, zero_meta(8)));
  for (unsigned i = 1; i <= 11; ++i) {
    blocks.push_back(header_only(2 * i, raw_meta(8)));
    blocks.push_back(header_only(2 * i + 1, zero_meta(8)));
  }
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& b : blocks) ptrs.push_back(&b);
  const auto frame = comm::encode_directory(1, 2, 77, ptrs);
  REQUIRE(frame.size() == 36 + 20 * blocks.size());
  CHECK(frame[6] == std::byte{0});
  const auto decoded = comm::decode_directory(frame.data(), frame.size(), 1, 2, 77);
  REQUIRE(decoded.entries.size() == blocks.size());
  CHECK(decoded.total_bytes == 11 * 8 * 8);
}

TEST_CASE("directory rejects malformed or oversized zero runs", "[comm][directory]") {
  std::vector<cf::CompressedBlock> blocks;
  for (unsigned i = 0; i < 129; ++i) blocks.push_back(header_only(1000 + 8 * i, zero_meta(1024)));
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& b : blocks) ptrs.push_back(&b);
  const auto frame = comm::encode_directory(1, 2, 77, ptrs);
  REQUIRE(frame.size() == 36 + 29 + 21);
  const auto decoded = comm::decode_directory(frame.data(), frame.size(), 1, 2, 77);
  REQUIRE(decoded.entries.size() == 129);
  CHECK(decoded.entries.back().id == 2024);
  for (std::size_t n = 0; n < frame.size(); ++n) {
    CHECK_THROWS(comm::decode_directory(frame.data(), n, 1, 2, 77));
  }
  for (unsigned length : {0u, 127u, 129u}) {
    auto bad = frame;
    bad[56] = static_cast<std::byte>(length);
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  for (std::uint64_t stride : {std::uint64_t{0}, UINT64_MAX}) {
    auto bad = frame;
    put_le64(bad.data() + 57, stride);
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  }
  auto bad = frame;
  put_le64(bad.data() + 65, 2016);  // duplicates the last id of the first run
  CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  bad = frame;
  bad[24] = std::byte{127};  // first run exceeds the logical count
  CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77));
  std::memset(bad.data() + 24, 0xff, 4);
  CHECK_THROWS_AS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77), std::runtime_error);
  blocks[20].meta.payload_len = 1;
  CHECK_THROWS(comm::encode_directory(1, 2, 77, ptrs));
}

TEST_CASE("static route mixed directory", "[comm][directory]") {
  const comm::StaticDirectoryRoute route{17, 4096, 129, [](const auto& emit) {
    for (std::uint64_t i = 0; i < 129; ++i) emit(i + 2);
  }};
  std::vector<cf::CompressedBlock> blocks;
  for (std::uint64_t i = 0; i < route.count; ++i)
    blocks.push_back(header_only(i + 2, i % 2 ? raw_meta(4096) : zero_meta(4096)));
  blocks[3].meta = quantized_meta();
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& block : blocks) ptrs.push_back(&block);

  const auto frame = comm::encode_directory(1, 2, 77, ptrs, &route);
  REQUIRE(frame.size() == 44 + 17 + 64 * 20 + 8);
  CHECK(frame[6] == std::byte{comm::kDirectoryBitmap});
  CHECK(frame[44] == std::byte{0xaa});
  CHECK(frame[60] == std::byte{0});
  const auto decoded = comm::decode_directory(frame.data(), frame.size(), 1, 2, 77, &route);
  REQUIRE(decoded.entries.size() == blocks.size());
  CHECK(decoded.total_bytes == 63 * 4096 * 8 + 84);
  for (std::size_t i = 0; i < decoded.entries.size(); ++i) {
    const auto& entry = decoded.entries[i];
    CHECK(entry.id == blocks[i].id);
    CHECK(entry.meta.representation == blocks[i].meta.representation);
    CHECK(entry.meta.amplitude_count == route.amplitudes);
    CHECK(entry.meta.payload_len == blocks[i].meta.payload_len);
    CHECK(entry.meta.params.index() == blocks[i].meta.params.index());
  }
  CHECK(std::get<cf::InterleavedParams>(decoded.entries[3].meta.params).error_bound ==
        std::get<cf::InterleavedParams>(blocks[3].meta.params).error_bound);

  for (std::size_t size = 0; size < frame.size(); ++size)
    CHECK_THROWS(comm::decode_directory(frame.data(), size, 1, 2, 77, &route));
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 2, 77));
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 2, 78, &route));
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 2, 1, 77, &route));
  auto reject = [&](const std::vector<std::byte>& bad) {
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77, &route));
  };
  // Count, bytes, group, bitmap, padding, nonzero id.
  for (auto offset : {24, 28, 36, 44, 60, 61}) {
    auto bad = frame;
    bad[offset] ^= std::byte{0x80};
    reject(bad);
  }
  auto bad = frame;
  bad.push_back(std::byte{0});
  reject(bad);

  // Even a valid zero envelope cannot fill a nonzero bitmap slot.
  bad = frame;
  bad[61 + 8] = std::byte{1};
  std::memset(bad.data() + 61 + 15, 0, 4);
  put_le64(bad.data() + 28, decoded.total_bytes - 4096 * 8);
  reject(bad);

  blocks[1].meta = alias_meta(4096);
  CHECK(comm::encode_directory(1, 2, 77, ptrs, &route) == comm::encode_directory(1, 2, 77, ptrs));
  blocks[1].meta = raw_meta(4096);
  blocks[2].meta = zero_meta(512);
  CHECK(comm::encode_directory(1, 2, 77, ptrs, &route) == comm::encode_directory(1, 2, 77, ptrs));
  blocks[2].meta.payload_len = 1;
  CHECK_THROWS(comm::encode_directory(1, 2, 77, ptrs, &route));
}

TEST_CASE("static all-zero directory needs a complete ordered route", "[comm][directory]") {
  // Runs of four ids do not compress as well as one all-zero frame.
  auto id = [](std::uint64_t i) { return (i / 4) * 64 + i % 4; };
  const comm::StaticDirectoryRoute route{42, 16384, 16, [=](const auto& emit) {
    for (std::uint64_t i = 0; i < 16; ++i) emit(id(i));
  }};
  std::vector<cf::CompressedBlock> blocks;
  for (std::uint64_t i = 0; i < route.count; ++i)
    blocks.push_back(header_only(id(i), zero_meta(16384)));
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& block : blocks) ptrs.push_back(&block);

  const auto plain = comm::encode_directory(1, 2, 77, ptrs);
  const auto frame = comm::encode_directory(1, 2, 77, ptrs, &route);
  REQUIRE(frame.size() == 44);
  blocks[0].payload.capacity = 1;
  CHECK(comm::encode_directory(1, 2, 77, ptrs, &route) == plain);
  blocks[0].payload.capacity = 0;
  CHECK(frame[6] == std::byte{comm::kDirectoryAllZero});
  const auto decoded = comm::decode_directory(frame.data(), frame.size(), 1, 2, 77, &route);
  REQUIRE(decoded.entries.size() == 16);
  CHECK(decoded.total_bytes == 0);
  for (std::size_t i = 0; i < decoded.entries.size(); ++i) {
    const auto& entry = decoded.entries[i];
    CHECK(entry.id == id(i));
    CHECK(entry.meta.amplitude_count == route.amplitudes);
    CHECK(entry.meta.representation == cf::Representation::kZero);
    CHECK(entry.meta.payload_len == 0);
    CHECK(std::holds_alternative<cf::ZeroParams>(entry.meta.params));
  }

  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 2, 77));
  CHECK_NOTHROW(comm::decode_directory(plain.data(), plain.size(), 1, 2, 77, &route));
  for (auto n : {15, 16, 17}) {
    auto wrong = route;
    wrong.for_ids = [=](const auto& emit) {
      for (int i = 0; i < n; ++i) emit(id(n == 16 && i == 1 ? 0 : i));
    };
    CHECK(comm::encode_directory(1, 2, 77, ptrs, &wrong) == plain);
    CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 2, 77, &wrong));
  }
  auto wrong = route;
  wrong.for_ids = {};
  CHECK(comm::encode_directory(1, 2, 77, ptrs, &wrong) == plain);
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 2, 77, &wrong));
  wrong = route;
  wrong.amplitudes = 0;
  CHECK_THROWS(comm::decode_directory(frame.data(), frame.size(), 1, 2, 77, &wrong));
  for (auto offset : {6, 24, 28, 36}) {
    auto bad = frame;
    bad[offset] ^= std::byte{0x80};
    CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77, &route));
  }
  auto bad = frame;
  bad.push_back(std::byte{0});
  CHECK_THROWS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77, &route));
  bad = frame;
  std::memset(bad.data() + 24, 0xff, 4);
  CHECK_THROWS_AS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77, &route), std::runtime_error);
  wrong = route;
  wrong.count = UINT32_MAX;
  CHECK_THROWS_AS(comm::decode_directory(bad.data(), bad.size(), 1, 2, 77, &wrong), std::runtime_error);
}

TEST_CASE("static directory skips route enumeration on cheap legacy frames", "[comm][directory]") {
  std::vector<cf::CompressedBlock> blocks;
  for (unsigned i = 0; i < 128; ++i) blocks.push_back(header_only(i, zero_meta(65536)));
  std::vector<const cf::CompressedBlock*> ptrs;
  for (const auto& block : blocks) ptrs.push_back(&block);
  const comm::StaticDirectoryRoute route{0, 65536, 128, [](const auto&) {
    FAIL("expected a cheap fallback without enumerating any route");
  }};
  for (unsigned nonzero : {0u, 1u, 128u}) {
    for (unsigned i = 0; i < nonzero; ++i) blocks[i].meta = raw_meta(65536);
    auto frame = comm::encode_directory(1, 2, 77, ptrs, &route);
    CHECK(frame == comm::encode_directory(1, 2, 77, ptrs));
    CHECK_NOTHROW(comm::decode_directory(frame.data(), frame.size(), 1, 2, 77, &route));
  }
}
