// Scalar discrimination shared by block metadata. The retired planar payload
// envelope and layout tags are gone: every Native payload is AoS.
#pragma once

#include <cstdint>

namespace compqsim::compression {

// kFp32=4 为 v3 信封标量字节(唯一取值;线格式兼容保留,勿删字节)。
enum class ScalarType : std::uint8_t { kFp32 = 4 };

// Exact positive-zero AoS block; no payload.
struct ZeroParams {};

}  // namespace compqsim::compression
