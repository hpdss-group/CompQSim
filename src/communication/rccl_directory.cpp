// RCL1 目录编解码(严格校验;复用 wire_codec_internal 信封原语)。
#include "communication/rccl_directory.hpp"

#include <limits>
#include <stdexcept>
#include <string>

#include "communication/wire_codec_internal.hpp"
#include "compression/envelope_format.hpp"

namespace compqsim {
namespace communication {
namespace {

constexpr const char* kErr = "compqsim: rccl_directory: ";

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error(std::string(kErr) + what);
}

}  // namespace

std::uint64_t DirectoryEntry::packet_bytes() const noexcept {
  return static_cast<std::uint64_t>(compression::envelope_header_size(meta)) +
         meta.payload_len;
}

std::vector<std::byte> encode_directory(
    int src, int dst, std::uint64_t round_seq,
    const std::vector<const compression::CompressedBlock*>& blocks) {
  if (blocks.empty()) fail("empty directory");
  if (blocks.size() > (std::numeric_limits<std::uint32_t>::max)()) {
    fail("entry count exceeds u32");
  }
  std::uint64_t total = 0;
  bool have_prev = false;
  BlockId prev = 0;
  for (const auto* block : blocks) {
    if (block == nullptr) fail("null block pointer");
    if (have_prev && !(prev < block->id)) {
      fail("block ids not strictly increasing");
    }
    have_prev = true;
    prev = block->id;
    compression::validate_block_meta(block->meta);
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(compression::envelope_header_size(block->meta)) +
        block->meta.payload_len;
    if (bytes > (std::numeric_limits<std::uint64_t>::max)() - total) {
      fail("total_bytes overflow");
    }
    total += bytes;
  }
  std::vector<std::byte> out;
  out.reserve(36 + blocks.size() * compression::kEnvelopePrefixSize);
  wire_codec::put_u32(out, kDirectoryMagic);
  wire_codec::put_u16(out, kDirectoryVersion);
  wire_codec::put_u16(out, 0);  // flags
  wire_codec::put_u32(out, static_cast<std::uint32_t>(src));
  wire_codec::put_u32(out, static_cast<std::uint32_t>(dst));
  wire_codec::put_u64(out, round_seq);
  wire_codec::put_u32(out, static_cast<std::uint32_t>(blocks.size()));
  wire_codec::put_u64(out, total);
  for (const auto* block : blocks) {
    wire_codec::write_envelope_header(out, *block, "compqsim: rccl_directory: no wire encoding");
  }
  return out;
}

BlockDirectory decode_directory(const std::byte* data, std::size_t len, int expect_src,
                                int expect_dst, std::uint64_t expect_round_seq) {
  if (data == nullptr) fail("null directory data");
  wire_codec::Reader reader{data, len, 0, kErr};
  const std::uint32_t magic = reader.u32();
  if (magic != kDirectoryMagic) fail("bad magic");
  const std::uint16_t version = reader.u16();
  if (version != kDirectoryVersion) {
    fail("unsupported directory version " + std::to_string(version));
  }
  const std::uint16_t flags = reader.u16();
  if (flags != 0) fail("nonzero flags");
  const int src = static_cast<int>(static_cast<std::int32_t>(reader.u32()));
  const int dst = static_cast<int>(static_cast<std::int32_t>(reader.u32()));
  const std::uint64_t round_seq = reader.u64();
  const std::uint32_t count = reader.u32();
  const std::uint64_t total_bytes = reader.u64();
  if (src != expect_src || dst != expect_dst) {
    fail("directory endpoints " + std::to_string(src) + "->" + std::to_string(dst) +
         ", expected " + std::to_string(expect_src) + "->" + std::to_string(expect_dst));
  }
  if (round_seq != expect_round_seq) {
    fail("directory round_seq " + std::to_string(round_seq) + ", expected " +
         std::to_string(expect_round_seq));
  }
  if (count == 0) fail("empty directory");
  BlockDirectory directory;
  directory.src = src;
  directory.dst = dst;
  directory.round_seq = round_seq;
  directory.total_bytes = total_bytes;
  directory.entries.reserve(count);
  std::uint64_t sum = 0;
  bool have_prev = false;
  BlockId prev = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::size_t entry_start = reader.pos;
    const compression::CompressedBlock block = wire_codec::read_block_envelope(reader);
    const std::size_t consumed = reader.pos - entry_start;
    if (consumed != compression::envelope_header_size(block.meta)) {
      fail("envelope header size mismatch");
    }
    if (have_prev && !(prev < block.id)) {
      fail("block ids not strictly increasing");
    }
    have_prev = true;
    prev = block.id;
    const std::uint64_t bytes = static_cast<std::uint64_t>(consumed) + block.meta.payload_len;
    if (bytes > (std::numeric_limits<std::uint64_t>::max)() - sum) {
      fail("total_bytes overflow");
    }
    sum += bytes;
    directory.entries.push_back(DirectoryEntry{block.id, block.meta});
  }
  if (reader.remaining() != 0) fail("trailing bytes after directory entries");
  if (sum != total_bytes) {
    fail("total_bytes mismatch: header " + std::to_string(total_bytes) + ", entries sum " +
         std::to_string(sum));
  }
  if (directory.entries.empty()) fail("empty directory");
  return directory;
}

}  // namespace communication
}  // namespace compqsim
