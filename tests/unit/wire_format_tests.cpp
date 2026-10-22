// 线格式契约测试(HIP/MPI-free):注册表、信封大小、往返保真、
// 上界公式、畸形拒绝、打包阈值(K/B 与单大块独立成包)。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "communication/wire_format.hpp"
#include "codec/block_format.hpp"
#include "memory/memory_manager.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::codec;
namespace mem = compqsim::memory;
using comm::MessageType;

namespace {

cf::CompressedBlock raw_block(std::uint64_t id, std::byte fill, std::uint32_t len) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecRaw;
  meta.amplitude_count = len / 16;
  meta.payload_len = len;
  return mem::make_block(id, meta, fill, len);
}

cf::CompressedBlock hipszp_block(std::uint64_t id, double eb, std::uint32_t len) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecHipSZp;
  meta.amplitude_count = 4;
  meta.payload_len = len;
  meta.params = cf::make_requested_params(cf::kCodecHipSZp, eb, 0.0);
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
  CHECK(comm::codec_to_code("hipszp") == 2);
  CHECK(comm::codec_from_code(0) == "raw");
  CHECK(comm::codec_from_code(2) == "hipszp");
  CHECK_THROWS_AS(comm::codec_to_code("bitcomp"), std::runtime_error);
  CHECK_THROWS_AS(comm::codec_from_code(9), std::runtime_error);
  // 退役码不复用:hipsz(u8=1)载荷已不可解码,遇之显式报协议错误。
  CHECK_THROWS_AS(comm::codec_from_code(1), std::runtime_error);
  CHECK_THROWS_AS(comm::codec_to_code("hipsz"), std::runtime_error);
  CHECK(std::string_view(cf::kCodecRaw) == "raw");
  CHECK(std::string_view(cf::kCodecHipSZp) == "hipszp");
}

TEST_CASE("envelope sizes follow the codec parameter layout", "[wire]") {
  cf::BlockMeta raw;
  raw.codec = cf::kCodecRaw;
  CHECK(comm::envelope_header_size(raw) == 20);

  cf::BlockMeta hipszp;
  hipszp.codec = cf::kCodecHipSZp;
  CHECK(comm::envelope_header_size(hipszp) == 37);  // 前缀 20 + 参数 17
  CHECK(comm::kMessageHeaderSize == 13);
}

TEST_CASE("upper bound formulas cover raw fallback and aggregation cap", "[wire]") {
  // raw:13 + 20 + 2^4×16 = 289(v2 信封含 is_zero 标志字节)。
  CHECK(comm::single_block_upper_bound("raw", 4) == 13 + 20 + 256);
  // hipszp 编码上界经 codec 模块 API 取得(公式钉板由 state_tests 权威
  // 承载);wire 层只手推自身公式:封套 13+37 与 raw 回退 max。
  CHECK(comm::single_block_upper_bound("hipszp", 1) ==
        13 + 37 + cf::max_encoded_bytes("hipszp", 1));
  // b=16 时 raw(1 MiB)大于 hipszp 上界 → 上界取 raw(回退路径)。
  CHECK(comm::single_block_upper_bound("hipszp", 16) ==
        13 + 37 + (std::uint64_t{1} << 20));
  // 消息上界 = max(B, 单块包上界)。
  CHECK(comm::message_upper_bound(100, "raw", 4) == 13 + 20 + 256);
  CHECK(comm::message_upper_bound(4096, "raw", 4) == 4096);
}

TEST_CASE("message round-trip preserves ids, metadata, params and payload", "[wire]") {
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(raw_block(0, std::byte{0xA}, 64));
  blocks.push_back(hipszp_block(7, 1e-6, 48));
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
  CHECK(decoded[1].meta.codec == "hipszp");
  const auto* hp = std::get_if<cf::HipSZpParams>(&decoded[1].meta.params);
  REQUIRE(hp != nullptr);
  CHECK(hp->bound_mode == cf::kBoundModeAbs);
  CHECK(hp->error_bound == 1e-6);
  CHECK(hp->rel_error_bound == 0.0);

  CHECK(decoded[2].id == 0xFFFFFFFFFFFFFFFFULL);
  CHECK(mem::block_payload_read(decoded[2])[decoded[2].meta.payload_len - 1] ==
        std::byte{0xB});

  // 空集合:不产生消息。
  CHECK(comm::encode_message(MessageType::kBlockBatch, {}).empty());
}

TEST_CASE("zero-certificated blocks travel as envelopes without payload bytes", "[wire]") {
  // 混合消息:零证书块(raw + hipsz)与普通块同批。
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(raw_block(0, std::byte{0xA}, 64));
  blocks.push_back(cf::make_zero_block(1, cf::kCodecRaw, cf::RawParams{}, 4));
  cf::HipSZpParams params;
  params.bound_mode = cf::kBoundModeAbs;
  params.error_bound = 1e-6;
  params.rel_error_bound = 0.0;
  blocks.push_back(cf::make_zero_block(7, cf::kCodecHipSZp, params, 4));

  const std::vector<std::byte> bytes =
      comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  // 恰好:头 13 + raw 信封 20 + 64 载荷 + 零 raw 信封 20 + 零 hipszp 信封 37。
  REQUIRE(bytes.size() == 13 + (20 + 64) + 20 + 37);
  std::vector<cf::CompressedBlock> decoded = comm::decode_message(bytes.data(), bytes.size());

  REQUIRE(decoded.size() == 3);
  CHECK(!decoded[0].meta.is_zero);
  CHECK(decoded[0].meta.payload_len == 64);

  CHECK(decoded[1].meta.is_zero);
  CHECK(decoded[1].meta.payload_len == 0);
  CHECK(decoded[1].payload.null());  // 无池租约
  CHECK(decoded[1].meta.amplitude_count == 4);

  CHECK(decoded[2].meta.is_zero);
  CHECK(decoded[2].payload.null());
  const auto* hp = std::get_if<cf::HipSZpParams>(&decoded[2].meta.params);
  REQUIRE(hp != nullptr);
  CHECK(hp->error_bound == 1e-6);  // 编码参数随证书传播(下游一致性)

  // 零块不参与载荷读取:明确的误用错误,而非空指针解引用。
  CHECK_THROWS_AS(mem::block_payload_read(decoded[1]), std::invalid_argument);

#if COMPQSIM_CONTRACT_CHECKS
  // 契约拒绝:零证书 + 非零 payload_len(信封 payload_len 低字节在
  // 13+8+1+2+4=28,is_zero 在其后偏移 32)。
  const std::vector<const cf::CompressedBlock*> zero_ptr{&blocks[1]};
  std::vector<std::byte> bogus =
      comm::encode_message(MessageType::kBlockBatch, zero_ptr);
  REQUIRE(bogus.size() == 13 + 20);
  bogus[28] = std::byte{4};  // payload_len = 4
  CHECK_THROWS_AS(comm::decode_message(bogus.data(), bogus.size()), std::runtime_error);
  // 契约拒绝:is_zero 标志字节非 0/1。
  std::vector<std::byte> bad_flag =
      comm::encode_message(MessageType::kBlockBatch, zero_ptr);
  bad_flag[32] = std::byte{2};
  CHECK_THROWS_AS(comm::decode_message(bad_flag.data(), bad_flag.size()),
                  std::runtime_error);
#endif

  // 打包:零块按信封字节计入 K/B 阈值(20/37,无载荷)。
  comm::PackingConfig cfg;
  cfg.max_blocks_per_message = 8;
  cfg.max_message_bytes = 13 + 37;  // 恰容一块零 hipszp
  std::vector<cf::CompressedBlock> zeros;
  zeros.push_back(cf::make_zero_block(0, cf::kCodecHipSZp, params, 4));
  zeros.push_back(cf::make_zero_block(1, cf::kCodecHipSZp, params, 4));
  std::vector<std::vector<std::byte>> packets = comm::pack_blocks(ptrs_of(zeros), cfg);
  REQUIRE(packets.size() == 2);  // 第二块超 B 独立成批
}

TEST_CASE("malformed messages are rejected", "[wire]") {
  std::vector<cf::CompressedBlock> blocks;
  blocks.push_back(raw_block(3, std::byte{1}, 32));
  std::vector<std::byte> bytes =
      comm::encode_message(MessageType::kBlockBatch, ptrs_of(blocks));
  REQUIRE(bytes.size() == 13 + 20 + 32);

  // 截断:Reader::need 为保留的轻量守卫(越界读防线),两构建都拒绝。
  CHECK_THROWS_AS(comm::decode_message(bytes.data(), bytes.size() - 1),
                  std::runtime_error);
  CHECK_THROWS_AS(comm::decode_message(bytes.data(), 5), std::runtime_error);
  CHECK_THROWS_AS(comm::decode_message(nullptr, 0), std::runtime_error);

#if COMPQSIM_CONTRACT_CHECKS
  // 以下五项为契约检查:正式解码信任内部消息,不验证。
  // 坏 magic。
  std::vector<std::byte> bad_magic = bytes;
  bad_magic[0] = std::byte{0x00};
  CHECK_THROWS_AS(comm::decode_message(bad_magic.data(), bad_magic.size()),
                  std::runtime_error);

  // 不支持的版本。
  std::vector<std::byte> bad_version = bytes;
  bad_version[4] = std::byte{0x63};
  CHECK_THROWS_AS(comm::decode_message(bad_version.data(), bad_version.size()),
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
#endif  // COMPQSIM_CONTRACT_CHECKS

  // 未知 codec 码(信封 codec 字节在偏移 13+8=21):解析必需(无法定位
  // 下一信封),两构建都拒绝。
  std::vector<std::byte> bad_codec = bytes;
  bad_codec[21] = std::byte{0x5};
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
  cfg.max_message_bytes = 13 + 2 * (20 + 40);  // 恰容 2 块 40B 载荷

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
  tight.max_message_bytes = 13 + 20 + 48;  // 一块 ≤48B 可入批
  std::vector<cf::CompressedBlock> mixed;
  mixed.push_back(raw_block(0, std::byte{1}, 16));
  mixed.push_back(raw_block(1, std::byte{2}, 256));  // 13+19+256=288 > 80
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

  // 空输入无包。
  CHECK(comm::pack_blocks({}, cfg).empty());
}
