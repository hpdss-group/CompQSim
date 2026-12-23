// RCL1 目录编解码(严格校验;复用 wire_codec_internal 信封原语)。
#include "communication/rccl_directory.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "communication/wire_codec_internal.hpp"
#include "compression/envelope_format.hpp"

namespace compqsim {
namespace communication {
namespace {

constexpr const char* kErr = "compqsim: rccl_directory: ";
constexpr std::uint16_t kZeroRuns = 1;
constexpr std::size_t kHeaderBytes = 36;
constexpr std::size_t kStaticHeaderBytes = kHeaderBytes + 8;
constexpr std::size_t kMaxRun = 128;

constexpr std::size_t bitmap_bytes(std::size_t n) { return (n + 7) / 8; }

// Called only after every input has passed geometry and strict id checks.
// All validated kZero headers match except for id and amplitude_count.
std::size_t zero_run(const std::vector<const compression::CompressedBlock*>& blocks,
                     std::size_t first) {
  const auto amps = blocks[first]->meta.amplitude_count;
  std::size_t n = 1;
  while (n < kMaxRun && n < blocks.size() - first) {
    const auto* next = blocks[first + n];
    if (next->meta.representation != compression::Representation::kZero ||
        next->meta.amplitude_count != amps) break;
    if (n > 1 && next->id - blocks[first + n - 1]->id !=
                     blocks[first + 1]->id - blocks[first]->id) break;
    ++n;
  }
  return n;
}

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error(std::string(kErr) + what);
}

bool valid_route(const StaticDirectoryRoute* route, std::size_t count) {
  return route && route->count == count && route->for_ids && route->amplitudes &&
         !(route->amplitudes & (route->amplitudes - 1));
}

// Compare the existing run estimate against the bitmap before walking the
// route. Extra nonzero parameters cancel in the absolute savings, but must
// still be counted for the relative threshold.
std::uint16_t static_format(const std::vector<const compression::CompressedBlock*>& blocks,
                            const StaticDirectoryRoute& route, std::size_t zeros,
                            std::size_t& reserve_bytes) {
  const auto old_bytes = reserve_bytes;
  const auto n = blocks.size();
  const bool all = zeros == n;
  const auto mixed_bytes = bitmap_bytes(n) + (n - zeros) * compression::kEnvelopePrefixSize;
  const auto bytes = kStaticHeaderBytes + (all ? 0 : mixed_bytes);
  // Short frames need larger savings to amortize route validation.
  const auto zero_savings = n * (n < 64 ? 4 : 3);
  if (all ? (n < 16 || old_bytes < bytes + zero_savings)
          : (n < 128 || old_bytes < bytes + 5 * n || 2 * old_bytes < 3 * bytes))
    return 0;

  std::size_t i = 0;
  std::size_t extra = 0;
  bool matches = true;
  route.for_ids([&](BlockId id) {
    if (i == n || blocks[i]->id != id) {
      matches = false;
      return;
    }
    const auto& block = *blocks[i++];
    const auto& meta = block.meta;
    if (meta.representation == compression::Representation::kZero) {
      if (!compression::is_canonical_zero(block, route.amplitudes)) matches = false;
    } else {
      if (meta.amplitude_count != route.amplitudes ||
          meta.representation == compression::Representation::kAlias)
        matches = false;
      extra += compression::envelope_header_size(meta) - compression::kEnvelopePrefixSize;
    }
  });
  if (!matches || i != n || (!all && 2 * (old_bytes + extra) < 3 * (bytes + extra)))
    return 0;
  reserve_bytes = bytes + extra;
  return all ? kDirectoryAllZero : kDirectoryBitmap;
}

void write_static_entries(std::vector<std::byte>& out,
                          const std::vector<const compression::CompressedBlock*>& blocks,
                          const StaticDirectoryRoute& route, bool all_zero) {
  wire_codec::put_u64(out, route.group);
  if (all_zero) return;
  const auto offset = out.size();
  out.resize(offset + bitmap_bytes(blocks.size()), std::byte{0});
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i]->meta.representation != compression::Representation::kZero) {
      out[offset + i / 8] |= static_cast<std::byte>(1u << (i % 8));
      wire_codec::write_envelope_header(out, *blocks[i], kErr);
    }
  }
}

void read_static_entries(wire_codec::Reader& reader, BlockDirectory& directory,
                         const StaticDirectoryRoute& route, bool all_zero) {
  if (reader.u64() != route.group) fail("static directory group mismatch");
  const auto n = static_cast<std::size_t>(route.count);
  const std::byte* bitmap = nullptr;
  if (all_zero) {
    if (directory.total_bytes || reader.remaining()) fail("nonempty all-zero directory");
  } else {
    const auto bytes = bitmap_bytes(n);
    reader.need(bytes);
    bitmap = reader.data + reader.pos;
    reader.pos += bytes;
    if (n % 8 && (std::to_integer<unsigned>(bitmap[bytes - 1]) >> (n % 8)))
      fail("nonzero bitmap padding");
  }

  compression::BlockMeta zero;
  zero.representation = compression::Representation::kZero;
  zero.amplitude_count = route.amplitudes;
  zero.params = compression::ZeroParams{};
  compression::validate_block_meta(zero);
  auto& entries = directory.entries;
  // In particular a 44-byte all-zero frame must not trigger an allocation
  // proportional to an unverified wire count. Grow only as local ids arrive.
  entries.reserve(std::min<std::size_t>(n, 4096));
  std::uint64_t sum = 0;
  std::size_t nonzero = 0;
  route.for_ids([&](BlockId id) {
    const auto i = entries.size();
    if (i >= n || (i && id <= entries.back().id)) fail("invalid static directory route");
    if (!bitmap || !(std::to_integer<unsigned>(bitmap[i / 8]) & (1u << (i % 8)))) {
      entries.push_back(DirectoryEntry{id, zero});
      return;
    }
    const auto start = reader.pos;
    const auto block = wire_codec::read_block_envelope(reader);
    const auto& meta = block.meta;
    if (block.id != id || meta.amplitude_count != route.amplitudes ||
        meta.representation == compression::Representation::kZero ||
        meta.representation == compression::Representation::kAlias ||
        reader.pos - start != compression::envelope_header_size(meta))
      fail("invalid static directory envelope");
    // Both payload length and logical count are bounded by u32.
    sum += meta.payload_len;
    ++nonzero;
    entries.push_back(DirectoryEntry{id, meta});
  });
  if (entries.size() != n) fail("incomplete static directory route");
  if (bitmap && (!nonzero || nonzero == n)) fail("expected a mixed bitmap");
  if (reader.remaining() || sum != directory.total_bytes) fail("static directory length mismatch");
}

}  // namespace

std::vector<std::byte> encode_directory(
    int src, int dst, std::uint64_t round_seq,
    const std::vector<const compression::CompressedBlock*>& blocks,
    const StaticDirectoryRoute* route) {
  if (blocks.empty()) fail("empty directory");
  if (blocks.size() > (std::numeric_limits<std::uint32_t>::max)()) {
    fail("entry count exceeds u32");
  }
  std::uint64_t total = 0;
  std::size_t zeros = 0;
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
    const std::uint64_t bytes = block->meta.payload_len;
    if (bytes > (std::numeric_limits<std::uint64_t>::max)() - total) {
      fail("total_bytes overflow");
    }
    total += bytes;
    zeros += block->meta.representation == compression::Representation::kZero;
  }
  // Keep dense and isolated-zero directories byte-for-byte unchanged.
  const auto plain_bytes = blocks.size() * compression::kEnvelopePrefixSize;
  auto run_bytes = plain_bytes;
  if (zeros > 1) {
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (blocks[i]->meta.representation != compression::Representation::kZero) continue;
      const auto n = zero_run(blocks, i);
      run_bytes -= (n - 1) * compression::kEnvelopePrefixSize;
      run_bytes += 1 + (n > 1 ? 8 : 0);
      i += n - 1;
    }
  }
  const bool compact = run_bytes < plain_bytes;
  std::size_t bytes = kHeaderBytes + (compact ? run_bytes : plain_bytes);
  const auto format = zeros > 1 && valid_route(route, blocks.size())
                          ? static_format(blocks, *route, zeros, bytes)
                          : 0;
  std::vector<std::byte> out;
  out.reserve(bytes);
  wire_codec::put_u32(out, kDirectoryMagic);
  wire_codec::put_u16(out, kDirectoryVersion);
  wire_codec::put_u16(out, format ? format : (compact ? kZeroRuns : 0));
  wire_codec::put_u32(out, static_cast<std::uint32_t>(src));
  wire_codec::put_u32(out, static_cast<std::uint32_t>(dst));
  wire_codec::put_u64(out, round_seq);
  wire_codec::put_u32(out, static_cast<std::uint32_t>(blocks.size()));
  wire_codec::put_u64(out, total);
  if (format) {
    write_static_entries(out, blocks, *route, format == kDirectoryAllZero);
    return out;
  }
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const auto* block = blocks[i];
    wire_codec::write_envelope_header(out, *block, "compqsim: rccl_directory: no wire encoding");
    if (compact && block->meta.representation == compression::Representation::kZero) {
      const auto n = zero_run(blocks, i);
      out.push_back(static_cast<std::byte>(n));
      if (n > 1) wire_codec::put_u64(out, blocks[i + 1]->id - block->id);
      i += n - 1;
    }
  }
  return out;
}

BlockDirectory decode_directory(const std::byte* data, std::size_t len, int expect_src,
                                int expect_dst, std::uint64_t expect_round_seq,
                                const StaticDirectoryRoute* route) {
  if (data == nullptr) fail("null directory data");
  wire_codec::Reader reader{data, len, 0, kErr};
  const std::uint32_t magic = reader.u32();
  if (magic != kDirectoryMagic) fail("bad magic");
  const std::uint16_t version = reader.u16();
  if (version != kDirectoryVersion) {
    fail("unsupported directory version " + std::to_string(version));
  }
  const std::uint16_t flags = reader.u16();
  const bool routed = flags == kDirectoryBitmap || flags == kDirectoryAllZero;
  if (flags != 0 && flags != kZeroRuns && !routed) fail("unknown flags");
  const bool compact = flags == kZeroRuns;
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
  if (routed) {
    if (!valid_route(route, count)) fail("missing or mismatched static directory route");
    read_static_entries(reader, directory, *route, flags == kDirectoryAllZero);
    return directory;
  }
  // Bound expansion before allocating, even with a corrupt logical count.
  const auto min_headers = compact ? 1 + (count - 1) / kMaxRun : count;
  if (min_headers > reader.remaining() / compression::kEnvelopePrefixSize) {
    fail("entry count exceeds directory size");
  }
  directory.entries.reserve(count);
  std::uint64_t sum = 0;
  bool have_prev = false;
  BlockId prev = 0;
  bool saw_run = false;
  while (directory.entries.size() < count) {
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
    const std::uint64_t bytes = block.meta.payload_len;
    if (bytes > (std::numeric_limits<std::uint64_t>::max)() - sum) {
      fail("total_bytes overflow");
    }
    sum += bytes;
    directory.entries.push_back(DirectoryEntry{block.id, block.meta});
    if (compact && block.meta.representation == compression::Representation::kZero) {
      const auto n = reader.u8();
      if (!n || n > kMaxRun || n - 1u > count - directory.entries.size()) {
        fail("invalid zero run length");
      }
      if (n == 1) continue;
      const auto stride = reader.u64();
      if (!stride || stride > (std::numeric_limits<BlockId>::max() - prev) / (n - 1u)) {
        fail("invalid zero run stride");
      }
      saw_run = true;
      for (unsigned j = 1; j < n; ++j) {
        prev += stride;
        directory.entries.push_back(DirectoryEntry{prev, block.meta});
      }
    }
  }
  if (compact && !saw_run) fail("zero run flag without a run");
  if (reader.remaining() != 0) fail("trailing bytes after directory entries");
  if (sum != total_bytes) {
    fail("total_bytes mismatch: header " + std::to_string(total_bytes) + ", entries sum " +
         std::to_string(sum));
  }
  return directory;
}

}  // namespace communication
}  // namespace compqsim
