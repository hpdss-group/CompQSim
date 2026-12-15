#include "compression/envelope_format.hpp"

#include <stdexcept>

namespace compqsim::compression {
namespace {

constexpr std::uint8_t kCodecRawCode = 0;

[[noreturn]] void throw_registry(const std::string& what) {
  throw std::runtime_error("compqsim: wire: " + what);
}

}  // namespace

std::uint8_t codec_to_code(const std::string& codec) {
  if (codec == kCodecRaw) return kCodecRawCode;
  if (codec == kCodecNative) return 3;
  if (codec == kCodecZero) return 6;
  if (codec == kCodecTemplate) return 10;
  if (codec == kCodecOrbitAlias) return 12;
  if (codec == kCodecReal) return 11;
  throw_registry("unknown codec \"" + codec + "\" has no registry code");
}

std::string codec_from_code(std::uint8_t code) {
  switch (code) {
    case kCodecRawCode:
      return kCodecRaw;
    case 3: return kCodecNative;
    // Tags 4, 5, and 14 were used by retired formats.
    case 6: return kCodecZero;
    case 10: return kCodecTemplate;
    case 12: return kCodecOrbitAlias;
    case 11: return kCodecReal;
    default:
      throw_registry("unknown codec code " + std::to_string(static_cast<int>(code)));
  }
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
