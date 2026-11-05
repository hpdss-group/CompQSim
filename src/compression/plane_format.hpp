// Persistent FP32 component streams for the four AoS/SoA profiles.
#pragma once

#include <array>
#include <cstdint>

namespace compqsim::compression {

enum class ScalarType : std::uint8_t { kFp32 = 4 };
enum class PayloadLayout : std::uint8_t { kAoS = 0, kPlanar = 1 };
enum class PlaneKind : std::uint8_t { kRaw = 0, kZero = 1, kNative = 2 };

struct ZeroParams {};  // Exact positive-zero AoS block; no payload.
struct PlaneParams {
  PlaneKind kind = PlaneKind::kNative;
  double error_bound = 0.0;
  std::uint32_t payload_len = 0;
};

struct PlanarParams {
  std::array<PlaneParams, 2> planes{};  // real then imaginary
};

inline constexpr std::uint64_t kPlanarParamsBytes = 26;

}  // namespace compqsim::compression
