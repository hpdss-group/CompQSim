// Scalar discrimination shared by block metadata. The retired planar payload
// envelope and layout tags are gone: every Native payload is AoS.
#pragma once

#include <cstdint>

namespace compqsim::compression {

enum class ScalarType : std::uint8_t { kFp32 = 4 };

// Exact positive-zero AoS block; no payload.
struct ZeroParams {};

}  // namespace compqsim::compression
