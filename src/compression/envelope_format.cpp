#include "compression/envelope_format.hpp"

#include <limits>
#include <stdexcept>

namespace compqsim::compression {
namespace {

// codec 注册表唯一定义:字符串 ↔ 线格式码一处双向。Tags 4、5、14 曾用于
// 已退役格式,不得复用。
struct CodecEntry {
  const char* name;
  std::uint8_t code;
};
constexpr CodecEntry kCodecRegistry[] = {
    {kCodecRaw, 0},       {kCodecNative, 3},     {kCodecZero, 6},
    {kCodecTemplate, 10}, {kCodecReal, 11},      {kCodecOrbitAlias, 12},
};

[[noreturn]] void throw_registry(const std::string& what) {
  throw std::runtime_error("compqsim: wire: " + what);
}

}  // namespace

std::uint8_t codec_to_code(const std::string& codec) {
  for (const CodecEntry& entry : kCodecRegistry) {
    if (codec == entry.name) return entry.code;
  }
  throw_registry("unknown codec \"" + codec + "\" has no registry code");
}

std::string codec_from_code(std::uint8_t code) {
  for (const CodecEntry& entry : kCodecRegistry) {
    if (code == entry.code) return entry.name;
  }
  throw_registry("unknown codec code " + std::to_string(static_cast<int>(code)));
}

bool state_byte_counts_fit(const StateLayout& layout) noexcept {
  constexpr auto limit = std::numeric_limits<std::uint64_t>::max() - sizeof(float);
  constexpr auto header = kEnvelopePrefixSize + kOrbitAliasParamsBytes;
  static_assert(kOrbitAliasParamsBytes >= kInterleavedParamsBytes);
  return layout.num_blocks() && layout.block_bytes() <= limit - header &&
         layout.num_blocks() <= limit / (layout.block_bytes() + header);
}

std::size_t envelope_header_size(const BlockMeta& meta) {
  if (meta.codec == kCodecOrbitAlias)
    return kEnvelopePrefixSize + kOrbitAliasParamsBytes;
  if (meta.codec == kCodecRaw || meta.codec == kCodecZero ||
      meta.codec == kCodecTemplate) {
    return kEnvelopePrefixSize;
  }
  if (is_lossy_codec(meta.codec))
    return kEnvelopePrefixSize + kInterleavedParamsBytes;
  throw_registry("unknown codec \"" + meta.codec + "\"");
}

}  // namespace compqsim::compression
