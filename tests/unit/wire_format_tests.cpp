// 线格式 v3 契约测试(HIP/MPI-free):注册表、信封大小、AoS 单载荷、
// b>16 子包目录、往返保真、上界公式、畸形拒绝、打包阈值(K/B 与单大块独立成包)。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "compression/native_packet.hpp"
#include "memory/memory_manager.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;
using comm::MessageType;

namespace {

cf::CompressedBlock raw_block(std::uint64_t id, std::byte fill, std::uint32_t len) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecRaw;
  meta.amplitude_count = len / 8;
  meta.payload_len = len;
  return mem::make_block(id, meta, fill, len);
}

void put_le(std::byte* data, std::uint64_t value, unsigned width) {
  for (unsigned i = 0; i < width; ++i)
    data[i] = std::byte((value >> (8 * i)) & 0xff);
}

// Structurally valid native AoS envelope; bitstream decoding is tested on HIP.
cf::CompressedBlock interleaved_block(std::uint64_t id) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecNative;
  meta.amplitude_count = 4096;
  const double eb = double(0.000001f);
  meta.params = cf::InterleavedParams{eb};
  meta.payload_len = 84;
  auto block = mem::make_block(id, meta, std::byte{0}, meta.payload_len);
  auto* bytes = mem::MemoryManager::instance().host_write(block.payload, meta.payload_len);
  // Native header: raw extent u64, bound bits u32 at 8, legacy word at 12,
  // then a 2-entry directory for 32768 raw bytes.
  put_le(bytes, 32768, 8);
  const float f = float(eb);
  std::uint32_t bound = 0;
  std::memcpy(&bound, &f, sizeof(bound));
  put_le(bytes + 8, bound, 4);
  put_le(bytes + 16, 32, 2);
  put_le(bytes + 18, 32, 2);
  return block;
}

// One structural native packet stream with 32 one-byte chunks.
std::vector<std::byte> structural_stream(std::uint64_t raw_bytes, float bound) {
  const std::size_t chunks = std::size_t((raw_bytes + 16383) / 16384);
  std::vector<std::byte> out(16 + 2 * chunks + chunks);
  put_le(out.data(), raw_bytes, 8);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &bound, sizeof(bits));
  put_le(out.data() + 8, bits, 4);
  for (std::size_t i = 0; i < chunks; ++i) {
    put_le(out.data() + 16 + 2 * i, 1, 2);
    out[16 + 2 * chunks + i] = std::byte{0};
  }
  return out;
}

// b=17 block payload: uint32 chunk_count + two {u32 offset, f32 bound} entries
// followed by two structural 2^16-amplitude streams.
std::vector<std::byte> chunked_payload(float first_bound, float second_bound) {
  constexpr std::uint64_t chunk_raw = std::uint64_t(1) << 19;
  const auto first = structural_stream(chunk_raw, first_bound);
  const auto second = structural_stream(chunk_raw, second_bound);
  const std::size_t header = cf::kNativeChunkCountBytes + 2 * cf::kNativeChunkDirectoryEntryBytes;
  std::vector<std::byte> out(header + first.size() + second.size());
  put_le(out.data(), 2, 4);
  put_le(out.data() + 4, header, 4);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &first_bound, sizeof(bits));
  put_le(out.data() + 8, bits, 4);
  put_le(out.data() + 12, header + first.size(), 4);
  std::memcpy(&bits, &second_bound, sizeof(bits));
  put_le(out.data() + 16, bits, 4);
  std::copy(first.begin(), first.end(), out.begin() + header);
  std::copy(second.begin(), second.end(), out.begin() + header + first.size());
  return out;
}

cf::CompressedBlock chunked_block(std::uint64_t id, float first_bound, float second_bound) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecNative;
  meta.amplitude_count = 1u << 17;
  meta.params = cf::InterleavedParams{double(std::max(first_bound, second_bound))};
  const auto payload = chunked_payload(first_bound, second_bound);
  meta.payload_len = static_cast<std::uint32_t>(payload.size());
  auto block = mem::make_block(id, meta, std::byte{0}, meta.payload_len);
  std::memcpy(mem::MemoryManager::instance().host_write(block.payload, meta.payload_len),
              payload.data(), payload.size());
  return block;
}

std::vector<const cf::CompressedBlock*> ptrs_of(const std::vector<cf::CompressedBlock>& bs) {
  std::vector<const cf::CompressedBlock*> out;
  out.reserve(bs.size());
  for (const cf::CompressedBlock& b : bs) {
    out.push_back(&b);
  }
  return out;
}

}  // namespace

TEST_CASE("active packet formats preserve their wire ids and envelope sizes", "[wire]") {
  constexpr struct { const char* codec; std::uint8_t id; std::size_t bytes; } formats[] = {
      {"raw", 0, 20}, {"native", 3, 28}, {"zero", 6, 20}, {"index_template", 10, 20},
      {"real_projection", 11, 28}, {"orbit_alias", 12, 41}};
  cf::BlockMeta meta;
  for (const auto& format : formats) {
    CAPTURE(format.codec);
    meta.codec = format.codec;
    CHECK(cf::codec_to_code(meta.codec) == format.id);
    CHECK(cf::codec_from_code(format.id) == meta.codec);
    CHECK(cf::envelope_header_size(meta) == format.bytes);
  }
}

TEST_CASE("wire registry rejects retired codecs and unknown tags", "[wire]") {
  for (const auto* retired : {"hipsz", "pfpl"})
    CHECK_THROWS_AS(cf::codec_to_code(retired), std::runtime_error);
  for (const auto code : {1, 2, 4, 5, 14, 255})
    CHECK_THROWS_AS(cf::codec_from_code(static_cast<std::uint8_t>(code)), std::runtime_error);
}

TEST_CASE("native metadata rejects incompatible bounds layouts and geometry",
          "[wire][fidelity-aos]") {
  auto block = interleaved_block(1);
  const auto good = block.meta;
  for (const double bound : {0.0, -1.0, 1e-6,
                            std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
    auto bad = good;
    bad.params = cf::InterleavedParams{bound};
    CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
  }
  for (const auto length : {19u, 32760u, 32768u}) {
    auto bad = good; bad.payload_len = length;
    CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
  }
  auto bad = good; bad.params = cf::RawParams{};
  CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
  bad = good; bad.codec = "hipsz";
  CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
  bad = good; bad.amplitude_count = 3000;
  CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
  bad = good; bad.amplitude_count = 1u << 28;
  CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
}

TEST_CASE("native host ingress checks versions, extents and chunk directories", "[wire][native]") {
  auto block = interleaved_block(1);
  const auto good = comm::encode_message(MessageType::kBlockSingle, {&block});
  constexpr std::size_t offset = 13 + 28;
  REQUIRE(comm::decode_message(good.data(), good.size()).size() == 1);
  auto padding = good;
  put_le(padding.data() + offset + 12, 0xdeadbeefU, 4); // Legacy word is not a grid.
  CHECK(comm::decode_message(padding.data(), padding.size()).size() == 1);
  for (const auto version : {0x31475150U, 0x32475150U, 0x31445450U, 0x32445450U, 1U}) {
    auto bad = good;
    put_le(bad.data() + offset + 4, version, 4);
    CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  }
  for (const std::size_t position : {1u, 8u, 16u, 18u}) {
    auto bad = good;
    bad[offset + position] ^= std::byte{0x40};
    CAPTURE(position);
    CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  }
  auto planar_sized = good;
  put_le(planar_sized.data() + offset, 16384, 8);
  CHECK_THROWS_AS(comm::decode_message(planar_sized.data(), planar_sized.size()), std::invalid_argument);
  auto truncated = good; truncated.pop_back();
  CHECK_THROWS_AS(comm::decode_message(truncated.data(), truncated.size()), std::runtime_error);
  CHECK_THROWS_AS(cf::validate_host_block_payload(block.meta, mem::block_payload_read(block),
                                                 block.meta.payload_len - 1), std::invalid_argument);
  CHECK_THROWS_AS(cf::validate_host_block_payload(block.meta, nullptr, block.meta.payload_len),
                  std::invalid_argument);
}

TEST_CASE("b>16 native packets use a validated per-chunk directory", "[wire][native][chunk]") {
  auto block = chunked_block(3, 1.0f / 1024, 1.0f / 512);
  CHECK(block.meta.payload_len < (1u << 17) * 8);
  CHECK_NOTHROW(cf::validate_host_block_payload(
      block.meta, mem::block_payload_read(block), block.meta.payload_len));
  const auto message = comm::encode_message(MessageType::kBlockSingle, {&block});
  const auto decoded = comm::decode_message(message.data(), message.size());
  REQUIRE(decoded.size() == 1);
  CHECK(decoded[0].meta.amplitude_count == (1u << 17));
  CHECK(std::get<cf::InterleavedParams>(decoded[0].meta.params).error_bound ==
        double(1.0f / 512));

  // Each chunk keeps its own bound; the block representative is the maximum.
  auto different = chunked_block(4, 1.0f / 2048, 1.0f / 512);
  CHECK_NOTHROW(cf::validate_host_block_payload(
      different.meta, mem::block_payload_read(different), different.meta.payload_len));

  // A representative bound below the maximum chunk bound is a protocol error.
  different.meta.params = cf::InterleavedParams{double(1.0f / 2048)};
  CHECK_THROWS_AS(cf::validate_host_block_payload(
      different.meta, mem::block_payload_read(different),
      different.meta.payload_len), std::invalid_argument);

  const auto base = mem::block_payload_read(block);
  const std::size_t payload_len = block.meta.payload_len;
  const auto reject = [&](auto mutate) {
    std::vector<std::byte> bytes(base, base + payload_len);
    mutate(bytes);
    CHECK_THROWS_AS(cf::validate_host_block_payload(block.meta, bytes.data(), bytes.size()),
                    std::invalid_argument);
  };
  reject([](std::vector<std::byte>& b) { put_le(b.data(), 3, 4); });       // wrong count
  reject([](std::vector<std::byte>& b) { put_le(b.data() + 4, 24, 4); });  // first offset
  reject([](std::vector<std::byte>& b) { put_le(b.data() + 12, 20, 4); }); // non-increasing
  reject([](std::vector<std::byte>& b) { b[8] ^= std::byte{1}; });         // bad chunk bound
  reject([](std::vector<std::byte>& b) { put_le(b.data() + 20, 0, 8); });  // nested extent
  // A directory that does not cover the payload is also rejected.
  std::vector<std::byte> shortened(base, base + payload_len - 1);
  CHECK_THROWS_AS(cf::validate_host_block_payload(block.meta, shortened.data(), shortened.size()),
                  std::invalid_argument);
}

TEST_CASE("upper bound formulas cover raw fallback and aggregation cap", "[wire]") {
  // raw: 13 + 20 + 2^4×8 = 161.
  CHECK(comm::single_block_upper_bound("raw", 4) == 13 + 20 + 128);
  // The widest lossy envelope is 20 + 8 parameter bytes.
  CHECK(comm::single_block_upper_bound("native", 1) ==
        13 + 28 + cf::max_encoded_bytes("native", 1));
  CHECK(comm::single_block_upper_bound("native", 16) ==
        13 + 28 + cf::max_encoded_bytes("native", 16));
  CHECK(comm::message_upper_bound(100, "raw", 4) == 161);
  CHECK(comm::message_upper_bound(4096, "raw", 4) == 4096);
}

TEST_CASE("message round-trip preserves ids, metadata, params and payload", "[wire]") {
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(raw_block(0, std::byte{0xA}, 64));
  blocks.push_back(raw_block(0xFFFFFFFFFFFFFFFFULL, std::byte{0xB}, 16));
  cf::CompressedBlock zero;
  zero.id = 8; zero.meta.codec = cf::kCodecZero; zero.meta.amplitude_count = 4096;
  zero.meta.params = cf::ZeroParams{};
  blocks.push_back(std::move(zero));
  blocks.push_back(interleaved_block(9));
  blocks.push_back(chunked_block(10, 1.0f / 1024, 1.0f / 512));
  cf::CompressedBlock alias;
  alias.id = 11;
  alias.meta.codec = cf::kCodecOrbitAlias;
  alias.meta.amplitude_count = 1u << 16;
  alias.meta.payload_len = 0;
  alias.meta.params = cf::OrbitAliasParams{7, 0x1234, 9, 2};
  blocks.push_back(std::move(alias));

  const std::vector<std::byte> bytes =
      comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  REQUIRE(!bytes.empty());
  std::vector<cf::CompressedBlock> decoded = comm::decode_message(bytes.data(), bytes.size());

  REQUIRE(decoded.size() == 6);
  CHECK(decoded[0].id == 0);
  CHECK(decoded[0].meta.codec == "raw");
  CHECK(decoded[0].meta.payload_len == 64);
  CHECK(mem::block_payload_read(decoded[0])[0] == std::byte{0xA});

  CHECK(decoded[1].id == 0xFFFFFFFFFFFFFFFFULL);
  CHECK(mem::block_payload_read(decoded[1])[decoded[1].meta.payload_len - 1] ==
        std::byte{0xB});

  CHECK(decoded[2].meta.codec == cf::kCodecZero);
  CHECK(std::holds_alternative<cf::ZeroParams>(decoded[2].meta.params));

  CHECK(decoded[3].id == 9);
  CHECK(decoded[3].meta.codec == "native");
  REQUIRE(std::holds_alternative<cf::InterleavedParams>(decoded[3].meta.params));
  CHECK(std::get<cf::InterleavedParams>(decoded[3].meta.params).error_bound == double(1e-6f));
  CHECK(std::memcmp(mem::block_payload_read(decoded[3]), mem::block_payload_read(blocks[3]), 84) == 0);

  CHECK(decoded[4].id == 10);
  CHECK(decoded[4].meta.amplitude_count == (1u << 17));
  CHECK(std::memcmp(mem::block_payload_read(decoded[4]), mem::block_payload_read(blocks[4]),
                    blocks[4].meta.payload_len) == 0);

  REQUIRE(decoded[5].id == 11);
  CHECK(decoded[5].meta.codec == cf::kCodecOrbitAlias);
  CHECK(decoded[5].meta.payload_len == 0);
  const auto& alias_params = std::get<cf::OrbitAliasParams>(decoded[5].meta.params);
  CHECK(alias_params.owner == 7);
  CHECK(alias_params.parity == 0x1234);
  CHECK(alias_params.local_xor == 9);
  CHECK(alias_params.phase == 2);

  const std::size_t expected = 13 + 20 + 64 + 20 + 16 + 20 + 28 + 84 + 28 +
      blocks[4].meta.payload_len + 41;
  CHECK(bytes.size() == expected);
  CHECK(comm::encode_message(MessageType::kBlockBatch, {}).empty());
}

TEST_CASE("message capacity fits sender admission for Zero and mixed-length packets",
          "[wire][budget]") {
  std::vector<cf::CompressedBlock> blocks;
  SECTION("eight Zero blocks do not reserve unused parameter bytes") {
    for (std::uint64_t id = 0; id < 8; ++id) {
      cf::CompressedBlock block;
      block.id = id;
      block.meta.codec = cf::kCodecZero;
      block.meta.amplitude_count = 4096;
      block.meta.params = cf::ZeroParams{};
      blocks.push_back(std::move(block));
    }
  }
  SECTION("a short native block does not double a nearly full Raw packet") {
    blocks.push_back(raw_block(0, std::byte{1}, 32768));
    blocks.push_back(raw_block(1, std::byte{2}, 32768));
    blocks.push_back(interleaved_block(2));
  }
  std::uint64_t admission = 0, serialized = comm::kMessageHeaderSize;
  for (const auto& block : blocks) {
    admission += comm::kMessageHeaderSize + cf::kEnvelopePrefixSize
               + cf::kOrbitAliasParamsBytes + block.meta.payload_len;
    serialized += cf::envelope_header_size(block.meta) + block.meta.payload_len;
  }
  const auto bytes = comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  CHECK(bytes.size() == serialized);
  CHECK(bytes.capacity() <= admission);
  CHECK(comm::decode_message(bytes.data(), bytes.size()).size() == blocks.size());
}

TEST_CASE("malformed messages are rejected", "[wire]") {
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(raw_block(3, std::byte{1}, 32));
  std::vector<std::byte> bytes =
      comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  REQUIRE(bytes.size() == 13 + 20 + 32);

  CHECK_THROWS_AS(comm::decode_message(bytes.data(), bytes.size() - 1),
                  std::runtime_error);
  CHECK_THROWS_AS(comm::decode_message(bytes.data(), 5), std::runtime_error);
  CHECK_THROWS_AS(comm::decode_message(nullptr, 0), std::runtime_error);

  std::vector<std::byte> old_wire = bytes;
  old_wire[4] = std::byte{1};
  old_wire[5] = std::byte{0};
  CHECK_THROWS_AS(comm::decode_message(old_wire.data(), old_wire.size()),
                  std::runtime_error);
  std::vector<std::byte> old_block = bytes;
  old_block[22] = std::byte{2};  // message 13 + id 8 + codec 1
  CHECK_THROWS_AS(comm::decode_message(old_block.data(), old_block.size()),
                  std::runtime_error);

  std::vector<std::byte> bad_version = bytes;
  bad_version[4] = std::byte{0x63};
  CHECK_THROWS_AS(comm::decode_message(bad_version.data(), bad_version.size()),
                  std::runtime_error);

  std::vector<std::byte> bad_magic = bytes;
  bad_magic[0] = std::byte{0x00};
  CHECK_THROWS_AS(comm::decode_message(bad_magic.data(), bad_magic.size()),
                  std::runtime_error);

  std::vector<std::byte> bad_type = bytes;
  bad_type[6] = std::byte{0x00};
  CHECK_THROWS_AS(comm::decode_message(bad_type.data(), bad_type.size()),
                  std::runtime_error);

  std::vector<std::byte> bad_len = bytes;
  bad_len[9] = std::byte{0x7F};
  CHECK_THROWS_AS(comm::decode_message(bad_len.data(), bad_len.size()),
                  std::runtime_error);

  std::vector<std::byte> trailing = bytes;
  trailing.push_back(std::byte{0});
  CHECK_THROWS_AS(comm::decode_message(trailing.data(), trailing.size()),
                  std::runtime_error);

  std::vector<std::byte> bad_codec = bytes;
  bad_codec[21] = std::byte{0xFF};
  CHECK_THROWS_AS(comm::decode_message(bad_codec.data(), bad_codec.size()),
                  std::runtime_error);

  std::vector<std::byte> bad_count = bytes;
  bad_count[7] = std::byte{2};
  CHECK_THROWS_AS(comm::decode_message(bad_count.data(), bad_count.size()),
                  std::runtime_error);
}

TEST_CASE("packing honors K, B and the single-block exception", "[wire]") {
  comm::PackingConfig cfg;
  cfg.max_blocks_per_message = 2;
  cfg.max_message_bytes = 13 + 2 * (20 + 40);

  std::vector<cf::CompressedBlock> blocks;
  for (int i = 0; i < 5; ++i) {
    blocks.push_back(raw_block(static_cast<std::uint64_t>(i), std::byte{1}, 40));
  }
  std::vector<std::vector<std::byte>> packets = comm::pack_blocks(ptrs_of(blocks), cfg);
  REQUIRE(packets.size() == 3);
  std::vector<std::uint64_t> ids;
  for (const auto& packet : packets) {
    std::vector<cf::CompressedBlock> decoded = comm::decode_message(packet.data(), packet.size());
    CHECK(decoded.size() <= 2);
    for (const auto& block : decoded) {
      ids.push_back(block.id);
    }
  }
  REQUIRE(ids.size() == 5);
  for (int i = 0; i < 5; ++i) {
    CHECK(ids[static_cast<std::size_t>(i)] == static_cast<std::uint64_t>(i));
  }

  comm::PackingConfig tight;
  tight.max_blocks_per_message = 8;
  tight.max_message_bytes = 13 + 20 + 48;
  std::vector<cf::CompressedBlock> mixed;
  mixed.push_back(raw_block(0, std::byte{1}, 16));
  mixed.push_back(raw_block(1, std::byte{2}, 256));
  mixed.push_back(raw_block(2, std::byte{3}, 16));
  std::vector<std::vector<std::byte>> split = comm::pack_blocks(ptrs_of(mixed), tight);
  REQUIRE(split.size() == 3);
  CHECK(split[0].size() == 13 + 20 + 16);
  CHECK(static_cast<std::uint8_t>(split[0][6]) ==
        static_cast<std::uint8_t>(MessageType::kBlockBatch));
  CHECK(split[1].size() == 13 + 20 + 256);
  CHECK(static_cast<std::uint8_t>(split[1][6]) ==
        static_cast<std::uint8_t>(MessageType::kBlockSingle));
  CHECK(split[2].size() == 13 + 20 + 16);
  CHECK(static_cast<std::uint8_t>(split[2][6]) ==
        static_cast<std::uint8_t>(MessageType::kBlockBatch));

  CHECK(comm::pack_blocks({}, cfg).empty());
}

TEST_CASE("wire rejects incompatible scalar and geometry fields in every build",
          "[wire][format]") {
  auto raw = raw_block(7, std::byte{3}, 32);
  const auto raw_bytes = comm::encode_message(MessageType::kBlockBatch, {&raw});
  auto bad = raw_bytes;
  bad[32] = std::byte{8};  // FP64 scalar discriminator
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  bad = raw_bytes;
  bad[24] = std::byte{5};  // 5 amplitudes cannot occupy a 32-byte Raw payload
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);

  auto native = interleaved_block(9);
  const auto native_bytes = comm::encode_message(MessageType::kBlockBatch, {&native});
  bad = native_bytes;
  bad[28] = std::byte{83};  // payload length no longer matches the raw extent
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  native.meta.params = cf::RawParams{};
  CHECK_THROWS_AS(comm::encode_message(MessageType::kBlockBatch, {&native}),
                  std::invalid_argument);
}
