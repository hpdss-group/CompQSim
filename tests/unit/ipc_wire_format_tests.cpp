// IPC1 线格式纯字节单测(HIP/MPI-free):往返保真、魔数分发、全部
// 畸形包校验分支(bad magic/version、截断头/条目、坏格式版本、未知
// codec、空条目带载荷、slab 越界/未对齐、inline 越界、未知 kind、
// 尾随字节)。此类失败原先只能在真实 DCU 上经集成测试触发。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "communication/ipc_wire_format.hpp"
#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"
#include "support/block_fixture.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;

namespace {

using compqsim::test::raw_block;

cf::CompressedBlock zero_block(std::uint64_t id) {
  cf::CompressedBlock block;
  block.id = id;
  block.meta.representation = cf::Representation::kZero;
  block.meta.amplitude_count = 16;
  block.meta.payload_len = 0;
  block.meta.params = cf::ZeroParams{};
  return block;
}

compqsim::IpcMemHandle sample_handle() {
  compqsim::IpcMemHandle handle;
  for (std::size_t i = 0; i < handle.bytes.size(); ++i) {
    handle.bytes[i] = static_cast<std::byte>(i * 7 + 1);
  }
  return handle;
}

// 三条目样包:空条目(零长 Raw)、slab 条目(32B @ offset 0)、
// inline 条目(16B 宿主字节在包内)。
struct Sample {
  cf::CompressedBlock empty_block = zero_block(1);
  cf::CompressedBlock slab_block = raw_block(2, std::byte{0xAB}, 32);
  cf::CompressedBlock inline_block = raw_block(3, std::byte{0xCD}, 16);
  std::vector<std::byte> bytes;
  Sample() {
    const comm::IpcSendEntry entries[] = {
        {&empty_block, nullptr, 0, comm::kIpcKindEmpty},
        {&slab_block, nullptr, 0, comm::kIpcKindSlab},
        {&inline_block, nullptr, comm::kIpcKindInlineHost},
    };
    // inline 条目须已解析宿主字节:经 port 无关的本地字节数组提供。
    static thread_local std::byte payload[16];
    for (auto& b : payload) b = std::byte{0xCD};
    const comm::IpcSendEntry with_payload[] = {
        entries[0], entries[1], {&inline_block, payload, 0, comm::kIpcKindInlineHost}};
    bytes = comm::encode_ipc_packet(7, sample_handle(), 32, with_payload, 3);
  }
};

}  // namespace

TEST_CASE("ipc1 packet round-trips header and all entry kinds", "[ipc1][wire]") {
  const Sample sample;
  REQUIRE(comm::ipc_packet_magic_at(sample.bytes.data(), sample.bytes.size()));

  const comm::IpcParsedPacket parsed =
      comm::parse_ipc_packet(sample.bytes.data(), sample.bytes.size());
  CHECK(parsed.slab_gen == 7);
  CHECK(parsed.total_slab_bytes == 32);
  CHECK(parsed.handle.bytes == sample_handle().bytes);
  REQUIRE(parsed.entries.size() == 3);

  CHECK(parsed.entries[0].block.id == 1);
  CHECK(parsed.entries[0].storage_kind == comm::kIpcKindEmpty);
  CHECK(parsed.entries[0].block.meta.payload_len == 0);

  CHECK(parsed.entries[1].block.id == 2);
  CHECK(parsed.entries[1].storage_kind == comm::kIpcKindSlab);
  CHECK(parsed.entries[1].slab_offset == 0);
  CHECK(parsed.entries[1].block.meta.payload_len == 32);

  CHECK(parsed.entries[2].block.id == 3);
  CHECK(parsed.entries[2].storage_kind == comm::kIpcKindInlineHost);
  REQUIRE(parsed.entries[2].inline_payload != nullptr);
  CHECK(parsed.entries[2].inline_payload[0] == std::byte{0xCD});
  CHECK(parsed.entries[2].inline_payload[15] == std::byte{0xCD});

  // 封包长度与条目字节和一致(90B 头 + 条目)。
  std::uint64_t expect = comm::kIpcPacketHeaderSize;
  const comm::IpcSendEntry view[] = {
      {&sample.empty_block, nullptr, 0, comm::kIpcKindEmpty},
      {&sample.slab_block, nullptr, 0, comm::kIpcKindSlab},
      {&sample.inline_block, sample.bytes.data(), 0, comm::kIpcKindInlineHost}};
  for (const auto& e : view) expect += comm::ipc_entry_bytes(e);
  CHECK(sample.bytes.size() == expect);
}

TEST_CASE("ipc1 magic dispatch rejects short and foreign buffers", "[ipc1][wire]") {
  const std::byte tiny[3] = {std::byte{0x31}, std::byte{0x43}, std::byte{0x50}};
  CHECK_FALSE(comm::ipc_packet_magic_at(tiny, sizeof(tiny)));
  const std::byte wire[4] = {std::byte{0x31}, std::byte{0x53}, std::byte{0x43}, std::byte{0x51}};
  CHECK_FALSE(comm::ipc_packet_magic_at(wire, sizeof(wire)));  // "CQS1" != "IPC1"
  CHECK_THROWS_AS(comm::parse_ipc_packet(wire, sizeof(wire)), std::runtime_error);
}

TEST_CASE("ipc1 malformed packets are rejected branch by branch", "[ipc1][wire]") {
  const Sample sample;
  const auto expect_throw = [&](std::vector<std::byte> mutated) {
    CHECK_THROWS_AS(comm::parse_ipc_packet(mutated.data(), mutated.size()), std::runtime_error);
  };

  // 头部截断(40B < 90B 头)。
  expect_throw(std::vector<std::byte>(sample.bytes.begin(), sample.bytes.begin() + 40));
  // 空输入。
  expect_throw({});
  // 坏魔数。
  auto bad_magic = sample.bytes;
  bad_magic[0] = std::byte{0xFF};
  expect_throw(bad_magic);
  // 坏版本(u16 @4)。
  auto bad_version = sample.bytes;
  bad_version[4] = std::byte{1};  // retired IPC v1
  expect_throw(bad_version);
  // 截断的 inline 条目载荷。
  expect_throw(std::vector<std::byte>(sample.bytes.begin(), sample.bytes.end() - 4));
  // 尾随字节。
  auto trailing = sample.bytes;
  trailing.push_back(std::byte{1});
  expect_throw(trailing);
  // 条目信封:90B 头后为 id(8B)+codec code(1B)+format_version(u16 @99);
  // 未知 codec 码与坏格式版本。
  auto bad_codec = sample.bytes;
  bad_codec[90 + 8] = std::byte{0x7F};
  expect_throw(bad_codec);
  auto bad_fmt = sample.bytes;
  bad_fmt[90 + 9] = std::byte{0xFF};
  expect_throw(bad_fmt);
  // 未知 storage kind:首条目信封 20B(空条目 Raw 无参数)后 kind @110。
  auto bad_kind = sample.bytes;
  bad_kind[110] = std::byte{9};
  expect_throw(bad_kind);
}

TEST_CASE("ipc1 entry bound violations are rejected", "[ipc1][wire]") {
  // 空条目不得带载荷。
  {
    auto block = raw_block(9, std::byte{1}, 16);
    const comm::IpcSendEntry entry{&block, nullptr, 0, comm::kIpcKindEmpty};
    const auto bytes = comm::encode_ipc_packet(1, sample_handle(), 0, &entry, 1);
    CHECK_THROWS_AS(comm::parse_ipc_packet(bytes.data(), bytes.size()), std::runtime_error);
  }
  // slab 偏移未 16 对齐。
  {
    auto block = raw_block(10, std::byte{2}, 32);
    const comm::IpcSendEntry entry{&block, nullptr, 8, comm::kIpcKindSlab};
    const auto bytes = comm::encode_ipc_packet(1, sample_handle(), 64, &entry, 1);
    CHECK_THROWS_AS(comm::parse_ipc_packet(bytes.data(), bytes.size()), std::runtime_error);
  }
  // slab 偏移越界(offset + len > total)。
  {
    auto block = raw_block(11, std::byte{3}, 32);
    const comm::IpcSendEntry entry{&block, nullptr, 48, comm::kIpcKindSlab};
    const auto bytes = comm::encode_ipc_packet(1, sample_handle(), 64, &entry, 1);
    CHECK_THROWS_AS(comm::parse_ipc_packet(bytes.data(), bytes.size()), std::runtime_error);
  }
  // slab 条目零载荷。
  {
    auto block = zero_block(12);
    const comm::IpcSendEntry entry{&block, nullptr, 0, comm::kIpcKindSlab};
    const auto bytes = comm::encode_ipc_packet(1, sample_handle(), 64, &entry, 1);
    CHECK_THROWS_AS(comm::parse_ipc_packet(bytes.data(), bytes.size()), std::runtime_error);
  }
  // inline 条目零载荷。
  {
    auto block = zero_block(13);
    const comm::IpcSendEntry entry{&block, nullptr, 0, comm::kIpcKindInlineHost};
    const auto bytes = comm::encode_ipc_packet(1, sample_handle(), 0, &entry, 1);
    CHECK_THROWS_AS(comm::parse_ipc_packet(bytes.data(), bytes.size()), std::runtime_error);
  }
  // inline 封包缺已解析载荷指针(契约错误,封包期拒绝)。
  {
    auto block = raw_block(14, std::byte{6}, 16);
    const comm::IpcSendEntry entry{&block, nullptr, 0, comm::kIpcKindInlineHost};
    CHECK_THROWS_AS(comm::encode_ipc_packet(1, sample_handle(), 0, &entry, 1),
                    std::invalid_argument);
  }
}

TEST_CASE("ipc1 alias parameters survive the packet", "[ipc1][wire]") {
  cf::CompressedBlock alias = raw_block(21, std::byte{0}, 65536);
  alias.meta.payload_len = 0;
  alias.meta.representation = cf::Representation::kAlias;
  alias.meta.params = cf::OrbitAliasParams{42, 0x1234, 7, 3};
  const comm::IpcSendEntry entry{&alias, nullptr, 0, comm::kIpcKindEmpty};
  const auto bytes = comm::encode_ipc_packet(3, sample_handle(), 0, &entry, 1);
  const auto parsed = comm::parse_ipc_packet(bytes.data(), bytes.size());
  REQUIRE(parsed.entries.size() == 1);
  const auto* params = std::get_if<cf::OrbitAliasParams>(&parsed.entries[0].block.meta.params);
  REQUIRE(params != nullptr);
  CHECK(params->owner == 42);
  CHECK(params->parity == 0x1234);
  CHECK(params->local_xor == 7);
  CHECK(params->phase == 3);
}

TEST_CASE("ipc1 rejects oversized counts and invalid metadata before allocation",
          "[ipc1][wire]") {
  const Sample sample;
  // A 90-byte header declaring UINT32_MAX entries must fail before reserve.
  const std::uint64_t header_only = comm::kIpcPacketHeaderSize;
  CHECK(sample.bytes.size() > header_only);
  std::vector<std::byte> huge(sample.bytes.begin(), sample.bytes.begin() + header_only);
  // block_count is the final u32 of the 90-byte header.
  for (unsigned i = 0; i < 4; ++i)
    huge[header_only - 4 + i] = std::byte{0xFF};
  CHECK_THROWS_AS(comm::parse_ipc_packet(huge.data(), huge.size()), std::runtime_error);

  // A multi-block header whose declared count exceeds the remaining minimum
  // envelope bytes is rejected even when the count is modest.
  auto count_two = sample.bytes;
  count_two[header_only - 4] = std::byte{2};
  CHECK_THROWS_AS(comm::parse_ipc_packet(count_two.data(), count_two.size()),
                  std::runtime_error);

  // Invalid block metadata is classified as a protocol error preserving the
  // original reason: scalar_type is the byte after prefix 20 (offset 109).
  auto bad_meta = sample.bytes;
  bad_meta[header_only + 19] = std::byte{8};
  try {
    (void)comm::parse_ipc_packet(bad_meta.data(), bad_meta.size());
    FAIL("invalid IPC1 block metadata was accepted");
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    CHECK(what.find("malformed IPC1 packet") != std::string::npos);
    CHECK(what.find("invalid block metadata") != std::string::npos);
  }

  // Encoder rejects a count that cannot be represented by the u32 field.
  if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
    CHECK_THROWS_AS(comm::encode_ipc_packet(0, sample_handle(), 0, nullptr,
                                            std::size_t{1} << 32),
                    std::runtime_error);
  }
  // Zero-length inline entry with a null pointer must encode without pointer
  // arithmetic UB and then be rejected by the parser as an empty inline entry.
  const cf::CompressedBlock empty = zero_block(77);
  const comm::IpcSendEntry inline_zero{&empty, nullptr, 0, comm::kIpcKindInlineHost};
  const auto zero_bytes =
      comm::encode_ipc_packet(0, sample_handle(), 0, &inline_zero, 1);
  CHECK_THROWS_AS(comm::parse_ipc_packet(zero_bytes.data(), zero_bytes.size()),
                  std::runtime_error);
}
