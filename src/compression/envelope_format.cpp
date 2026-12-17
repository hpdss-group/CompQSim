#include "compression/envelope_format.hpp"

#include <stdexcept>
#include <string>

namespace compqsim::compression {
namespace {

[[noreturn]] void throw_registry(const std::string& what) {
  throw std::runtime_error("compqsim: wire: " + what);
}

}  // namespace

std::uint8_t representation_to_code(Representation representation) {
  switch (representation) {
    case Representation::kRaw:
    case Representation::kZero:
    case Representation::kStructural:
    case Representation::kQuantized:
    case Representation::kReal:
    case Representation::kAlias:
      return static_cast<std::uint8_t>(representation);
  }
  throw_registry("unknown representation id " +
                 std::to_string(static_cast<int>(static_cast<std::uint8_t>(representation))));
}

Representation representation_from_code(std::uint8_t code) {
  switch (code) {
    case static_cast<std::uint8_t>(Representation::kRaw): return Representation::kRaw;
    case static_cast<std::uint8_t>(Representation::kZero): return Representation::kZero;
    case static_cast<std::uint8_t>(Representation::kStructural): return Representation::kStructural;
    case static_cast<std::uint8_t>(Representation::kQuantized): return Representation::kQuantized;
    case static_cast<std::uint8_t>(Representation::kReal): return Representation::kReal;
    case static_cast<std::uint8_t>(Representation::kAlias): return Representation::kAlias;
    default:
      throw_registry("unknown representation code " + std::to_string(static_cast<int>(code)));
  }
}

std::size_t envelope_header_size(const BlockMeta& meta) {
  switch (meta.representation) {
    case Representation::kAlias:
      return kEnvelopePrefixSize + kOrbitAliasParamsBytes;
    case Representation::kRaw:
    case Representation::kZero:
    case Representation::kStructural:
      return kEnvelopePrefixSize;
    case Representation::kQuantized:
    case Representation::kReal:
      return kEnvelopePrefixSize + kInterleavedParamsBytes;
  }
  throw_registry("unknown representation");
}

}  // namespace compqsim::compression
