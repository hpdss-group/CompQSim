// 线格式 v2 契约测试(HIP/MPI-free):注册表、信封大小、往返保真、
// 上界公式、畸形拒绝、打包阈值(K/B 与单大块独立成包)。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"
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

cf::CompressedBlock hipsz_block(std::uint64_t id, double eb, std::uint32_t len) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecHipSZ;
  meta.amplitude_count = 4096;
  meta.payload_len = len;
  cf::PlanarParams params;
  params.codec = "hipsz";
  meta.layout = cf::PayloadLayout::kPlanar;
  for (auto& plane : params.planes) {
    plane.kind = cf::PlaneKind::kNative;
    plane.error_bound = static_cast<double>(static_cast<float>(eb));
    plane.payload_len = len / 2;
  }
  meta.params = params;
  return mem::make_block(id, meta, std::byte{0x7}, len);
}

// 指针视图(存储由调用点持有;encode/pack 仅在调用内解引用)。
std::vector<const cf::CompressedBlock*> ptrs_of(const std::vector<cf::CompressedBlock>& bs) {
  std::vector<const cf::CompressedBlock*> out;
  out.reserve(bs.size());
  for (const cf::CompressedBlock& b : bs) {
    out.push_back(&b);
  }
  return out;
}

}  // namespace

TEST_CASE("codec registry round-trips and rejects unknown", "[wire]") {
  CHECK(comm::codec_to_code("raw") == 0);
  CHECK(comm::codec_to_code("hipsz") == 1);
  CHECK(comm::codec_from_code(0) == "raw");
  CHECK(comm::codec_from_code(1) == "hipsz");
  CHECK_THROWS_AS(comm::codec_to_code("bitcomp"), std::runtime_error);
  CHECK_THROWS_AS(comm::codec_from_code(9), std::runtime_error);
  CHECK(std::string_view(cf::kCodecRaw) == "raw");
  CHECK(std::string_view(cf::kCodecHipSZ) == "hipsz");
}

TEST_CASE("envelope sizes follow the codec parameter layout", "[wire]") {
  cf::BlockMeta raw;
  raw.codec = cf::kCodecRaw;
  CHECK(comm::envelope_header_size(raw) == 21);

  cf::BlockMeta hipsz;
  hipsz.codec = cf::kCodecHipSZ;
  hipsz.layout = cf::PayloadLayout::kPlanar;
  CHECK(comm::envelope_header_size(hipsz) == 47);
  hipsz.layout = cf::PayloadLayout::kAoS;
  CHECK(comm::envelope_header_size(hipsz) == 31);
  CHECK(comm::kMessageHeaderSize == 13);
}

TEST_CASE("v2 messages preserve interleaved hipSZ beside planar and Raw blocks", "[wire][hipsz-interleaved]") {
  cf::BlockMeta meta;
  meta.codec = "hipsz";
  meta.amplitude_count = 4096;
  meta.payload_len = 2048;
  meta.params = cf::HipSZParams{0, double(1e-6f), 0};
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(mem::make_block(1, meta, std::byte{0}, meta.payload_len));
  auto* native = mem::MemoryManager::instance().host_write(blocks.back().payload, meta.payload_len);
  for (unsigned i = 0; i < 128; ++i) native[i] = std::byte{1};  // 128 * 8 data bytes.
  native[2047] = std::byte{0x35};
  blocks.push_back(hipsz_block(2, 1e-6, 2048));
  blocks.push_back(raw_block(3, std::byte{0x42}, 32768));
  const auto bytes = comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  const auto decoded = comm::decode_message(bytes.data(), bytes.size());
  REQUIRE(decoded.size() == 3);
  CHECK(decoded[0].meta.format_version == cf::kFormatVersion);
  CHECK(decoded[0].meta.scalar_type == cf::ScalarType::kFp32);
  CHECK(decoded[0].meta.layout == cf::PayloadLayout::kAoS);
  const auto* params = std::get_if<cf::HipSZParams>(&decoded[0].meta.params);
  REQUIRE(params != nullptr);
  CHECK(params->mode == 0);
  CHECK(params->component_layout == 0);
  CHECK(params->error_bound == double(1e-6f));
  CHECK(decoded[0].meta.payload_len == meta.payload_len);
  CHECK(mem::block_payload_read(decoded[0])[2047] == std::byte{0x35});
  CHECK(std::holds_alternative<cf::PlanarParams>(decoded[1].meta.params));
  CHECK(std::holds_alternative<cf::RawParams>(decoded[2].meta.params));
  auto bad = meta;
  std::get<cf::HipSZParams>(bad.params).component_layout = 1;
  CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
  bad = meta;
  bad.payload_len = 1023;  // Shorter than the native format's fixed header.
  CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
  bad = meta;
  bad.payload_len = 32768;  // The original compressor must select Raw on expansion.
  CHECK_THROWS_AS(cf::validate_block_meta(bad), std::invalid_argument);
}

TEST_CASE("host ingress rejects malformed interleaved rates and extents before device decode",
          "[wire][hipsz-interleaved]") {
  cf::BlockMeta meta;
  meta.codec = "hipsz";
  meta.amplitude_count = 4096;
  meta.payload_len = 1024;
  meta.params = cf::HipSZParams{0, double(1e-6f), 0};
  auto block = mem::make_block(1, meta, std::byte{0}, meta.payload_len);
  const auto good = comm::encode_message(MessageType::kBlockSingle, {&block});
  REQUIRE(comm::decode_message(good.data(), good.size()).size() == 1);
  constexpr std::size_t payload_offset = comm::kMessageHeaderSize + 31;
  for (const auto rate : {std::byte{1}, std::byte{32}, std::byte{255}}) {
    auto bad = good;
    bad[payload_offset] = rate;
    CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  }
  auto bad = good;
  bad[payload_offset + 256] = std::byte{1};  // Outside the 8192-scalar lane range.
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  std::vector<std::byte> extra(1032, std::byte{0});
  meta.payload_len = extra.size();
  CHECK_THROWS_AS(cf::validate_host_block_payload(meta, extra.data(), extra.size()),
                  std::invalid_argument);
  CHECK_THROWS_AS(cf::validate_host_block_payload(meta, nullptr, extra.size()),
                  std::invalid_argument);
}

TEST_CASE("upper bound formulas cover raw fallback and aggregation cap", "[wire]") {
  // raw:13 + 21 + 2^4×8 = 13+21+128 = 162。
  CHECK(comm::single_block_upper_bound("raw", 4) == 13 + 21 + 128);
  // hipSZ 编码上界经 codec 模块 API 取得(公式钉板由 state_tests 权威
  // 承载);wire 层只手推自身公式:封套 13+47 与 raw 回退 max。
  CHECK(comm::single_block_upper_bound("hipsz", 1) ==
        13 + 47 + cf::max_encoded_bytes("hipsz", 1));
  // b=16 时持久上界为 Raw 的 512 KiB；另加最大平面参数封套。
  CHECK(comm::single_block_upper_bound("hipsz", 16) ==
        13 + 47 + cf::max_encoded_bytes("hipsz", 16));
  // 消息上界 = max(B, 单块包上界)。
  CHECK(comm::message_upper_bound(100, "raw", 4) == 162);
  CHECK(comm::message_upper_bound(4096, "raw", 4) == 4096);
}

TEST_CASE("message round-trip preserves ids, metadata, params and payload", "[wire]") {
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(raw_block(0, std::byte{0xA}, 64));
  blocks.push_back(hipsz_block(7, 1e-6, 48));
  blocks.push_back(raw_block(0xFFFFFFFFFFFFFFFFULL, std::byte{0xB}, 16));

  const std::vector<std::byte> bytes =
      comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  REQUIRE(!bytes.empty());
  std::vector<cf::CompressedBlock> decoded = comm::decode_message(bytes.data(), bytes.size());

  REQUIRE(decoded.size() == 3);
  CHECK(decoded[0].id == 0);
  CHECK(decoded[0].meta.codec == "raw");
  CHECK(decoded[0].meta.payload_len == 64);
  CHECK(mem::block_payload_read(decoded[0])[0] == std::byte{0xA});

  CHECK(decoded[1].id == 7);
  CHECK(decoded[1].meta.codec == "hipsz");
  const auto* hp = std::get_if<cf::PlanarParams>(&decoded[1].meta.params);
  REQUIRE(hp != nullptr);
  CHECK(hp->codec == "hipsz");
  CHECK(hp->planes[0].error_bound == static_cast<double>(1e-6f));
  CHECK(hp->planes[1].payload_len == 24);

  CHECK(decoded[2].id == 0xFFFFFFFFFFFFFFFFULL);
  CHECK(mem::block_payload_read(decoded[2])[decoded[2].meta.payload_len - 1] ==
        std::byte{0xB});

  // 空集合:不产生消息。
  CHECK(comm::encode_message(MessageType::kBlockBatch, {}).empty());
}

TEST_CASE("malformed messages are rejected", "[wire]") {
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(raw_block(3, std::byte{1}, 32));
  std::vector<std::byte> bytes =
      comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  REQUIRE(bytes.size() == 13 + 21 + 32);

  // 截断:Reader::need 为保留的轻量守卫(越界读防线),两构建都拒绝。
  CHECK_THROWS_AS(comm::decode_message(bytes.data(), bytes.size() - 1),
                  std::runtime_error);
  CHECK_THROWS_AS(comm::decode_message(bytes.data(), 5), std::runtime_error);
  CHECK_THROWS_AS(comm::decode_message(nullptr, 0), std::runtime_error);

  // FP64 v1 消息/载荷在 Debug 与 Release 均拒绝，不能误读为 FP32。
  std::vector<std::byte> old_wire = bytes;
  old_wire[4] = std::byte{1};
  old_wire[5] = std::byte{0};
  CHECK_THROWS_AS(comm::decode_message(old_wire.data(), old_wire.size()),
                  std::runtime_error);
  std::vector<std::byte> old_block = bytes;
  old_block[22] = std::byte{1};  // message 13 + id 8 + codec 1
  old_block[23] = std::byte{0};
  CHECK_THROWS_AS(comm::decode_message(old_block.data(), old_block.size()),
                  std::runtime_error);

  // 不支持的未来版本同样在两种构建中拒绝。
  std::vector<std::byte> bad_version = bytes;
  bad_version[4] = std::byte{0x63};
  CHECK_THROWS_AS(comm::decode_message(bad_version.data(), bad_version.size()),
                  std::runtime_error);

  // 消息结构检查在 Debug/Release 均执行。
  // 坏 magic。
  std::vector<std::byte> bad_magic = bytes;
  bad_magic[0] = std::byte{0x00};
  CHECK_THROWS_AS(comm::decode_message(bad_magic.data(), bad_magic.size()),
                  std::runtime_error);

  // 未知消息类型。
  std::vector<std::byte> bad_type = bytes;
  bad_type[6] = std::byte{0x00};
  CHECK_THROWS_AS(comm::decode_message(bad_type.data(), bad_type.size()),
                  std::runtime_error);

  // payload_len 与总长不一致(低字节翻转放大)。
  std::vector<std::byte> bad_len = bytes;
  bad_len[9] = std::byte{0x7F};
  CHECK_THROWS_AS(comm::decode_message(bad_len.data(), bad_len.size()),
                  std::runtime_error);

  // 尾随字节。
  std::vector<std::byte> trailing = bytes;
  trailing.push_back(std::byte{0});
  CHECK_THROWS_AS(comm::decode_message(trailing.data(), trailing.size()),
                  std::runtime_error);

  // 未知 codec 码(信封 codec 字节在偏移 13+8=21):解析必需(无法定位
  // 下一信封),两构建都拒绝。
  std::vector<std::byte> bad_codec = bytes;
  bad_codec[21] = std::byte{0xFF};
  CHECK_THROWS_AS(comm::decode_message(bad_codec.data(), bad_codec.size()),
                  std::runtime_error);

  // count 与实际信封数不一致(count 改 2):由保留的 need 守卫以截断
  // 暴露,两构建都拒绝。
  std::vector<std::byte> bad_count = bytes;
  bad_count[7] = std::byte{2};
  CHECK_THROWS_AS(comm::decode_message(bad_count.data(), bad_count.size()),
                  std::runtime_error);
}

TEST_CASE("packing honors K, B and the single-block exception", "[wire]") {
  comm::PackingConfig cfg;
  cfg.max_blocks_per_message = 2;
  cfg.max_message_bytes = 13 + 2 * (21 + 40);  // 恰容 2 块 40B 载荷

  std::vector<cf::CompressedBlock> blocks;
  for (int i = 0; i < 5; ++i) {
    blocks.push_back(raw_block(static_cast<std::uint64_t>(i), std::byte{1}, 40));
  }
  std::vector<std::vector<std::byte>> packets = comm::pack_blocks(ptrs_of(blocks), cfg);
  // 5 块、每包至多 2 块 → 3 包;逐包可解且保序。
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

  // 单块超 B:独立成包(类型字节偏移 6 处为 kBlockSingle=2),前后小块
  // 各自成批(块序保持,不可跨越大块合并)。
  comm::PackingConfig tight;
  tight.max_blocks_per_message = 8;
  tight.max_message_bytes = 13 + 21 + 48;  // 一块 ≤48B 可入批
  std::vector<cf::CompressedBlock> mixed;
  mixed.push_back(raw_block(0, std::byte{1}, 16));
  mixed.push_back(raw_block(1, std::byte{2}, 256));  // 13+21+256=290 > 82
  mixed.push_back(raw_block(2, std::byte{3}, 16));
  std::vector<std::vector<std::byte>> split = comm::pack_blocks(ptrs_of(mixed), tight);
  REQUIRE(split.size() == 3);
  CHECK(split[0].size() == 13 + 21 + 16);
  CHECK(static_cast<std::uint8_t>(split[0][6]) ==
        static_cast<std::uint8_t>(MessageType::kBlockBatch));
  CHECK(split[1].size() == 13 + 21 + 256);
  CHECK(static_cast<std::uint8_t>(split[1][6]) ==
        static_cast<std::uint8_t>(MessageType::kBlockSingle));
  CHECK(split[2].size() == 13 + 21 + 16);
  CHECK(static_cast<std::uint8_t>(split[2][6]) ==
        static_cast<std::uint8_t>(MessageType::kBlockBatch));

  // 空输入无包。
  CHECK(comm::pack_blocks({}, cfg).empty());
}

TEST_CASE("wire rejects incompatible scalar layout and plane lengths in every build",
          "[wire][format]") {
  auto raw = raw_block(7, std::byte{3}, 32);
  const auto raw_bytes = comm::encode_message(MessageType::kBlockBatch, {&raw});
  auto bad = raw_bytes;
  bad[32] = std::byte{8};  // FP64 scalar discriminator
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  bad = raw_bytes;
  bad[33] = std::byte{2};  // unsupported SoA
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  bad = raw_bytes;
  bad[24] = std::byte{5};  // 5 amplitudes cannot occupy a 32-byte Raw payload
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);

  auto planar = hipsz_block(9, 1e-6, 48);
  const auto planar_bytes = comm::encode_message(MessageType::kBlockBatch, {&planar});
  bad = planar_bytes;
  bad[43] = std::byte{25};  // plane lengths no longer sum to the payload length
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  bad = planar_bytes;
  bad[34] = std::byte{0xFF};  // unsupported plane kind
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  bad = planar_bytes;
  bad[33] = std::byte{2};
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::runtime_error);
  bad = planar_bytes;
  bad[33] = std::byte{0};  // Planar parameters do not form valid AoS hipSZ metadata.
  CHECK_THROWS_AS(comm::decode_message(bad.data(), bad.size()), std::invalid_argument);
  planar.meta.layout = cf::PayloadLayout::kAoS;
  planar.meta.params = cf::HipSZParams{0, 1e-6, 0};
  CHECK_THROWS_AS(comm::encode_message(MessageType::kBlockBatch, {&planar}),
                  std::invalid_argument);
}

TEST_CASE("all native codecs and exact zero have distinct wire identities", "[wire][format]") {
  const char* codecs[] = {"raw", "hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec", "zero"};
  for (std::uint8_t code = 0; code < 7; ++code) {
    CHECK(comm::codec_to_code(codecs[code]) == code);
    CHECK(comm::codec_from_code(code) == codecs[code]);
  }
  for (const auto* codec : {"hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec"}) {
    auto block = hipsz_block(19, 1e-6, 48);
    block.meta.codec = codec;
    std::get<cf::PlanarParams>(block.meta.params).codec = codec;
    const auto bytes = comm::encode_message(MessageType::kBlockBatch, {&block});
    const auto decoded = comm::decode_message(bytes.data(), bytes.size());
    REQUIRE(decoded.size() == 1);
    CHECK(decoded[0].meta.codec == codec);
    CHECK(decoded[0].meta.scalar_type == cf::ScalarType::kFp32);
    CHECK(decoded[0].meta.layout == cf::PayloadLayout::kPlanar);
    CHECK(decoded[0].meta.amplitude_count == 4096);
  }
  cf::CompressedBlock zero;
  zero.id = 7;
  zero.meta.codec = "zero";
  zero.meta.amplitude_count = 16;
  zero.meta.params = cf::ZeroParams{};
  const auto bytes = comm::encode_message(MessageType::kBlockBatch, {&zero});
  CHECK(bytes.size() == 13 + 21);
  const auto decoded = comm::decode_message(bytes.data(), bytes.size());
  REQUIRE(decoded.size() == 1);
  CHECK(decoded[0].payload.null());
  CHECK(decoded[0].meta.payload_len == 0);
  CHECK(std::holds_alternative<cf::ZeroParams>(decoded[0].meta.params));
}
