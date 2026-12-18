#pragma once

#include "backend/hip/complex_view.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"

namespace compqsim::backend::hip {

// Produced for the current contiguous AoS batch, before quantization.
// live counts numerically nonzero components. Bit 0 of support_flags also
// detects signed zero for exact packets. Bits 1..4 match the codec scan:
// any zero real, zero imaginary, active real and active imaginary.
struct NativeInputStats {
  double norm;
  unsigned imag, live, viable, support_flags, dominant;
};

struct PlanarEncodeStats {
  unsigned native_compress_calls = 0;
  bool prepared_scan = false;
  bool prepared_quality = false;
  unsigned native_streams = 0;  // Retained interleaved streams, including structure packets.
  bool raw_fallback = false;
  bool abs_rejected = false;
  double compress_ms = 0.0;
  double validation_ms = 0.0;
  double prepare_ms = 0.0;
};

struct PlanarEncodeResult {
  compression::BlockMeta meta;
  // Borrowed until the next encode/decode or destruction. Raw fallback points
  // at AoS input or codec-owned packed SoA scratch. Zero is null.
  const void* device_payload = nullptr;
  compression::BlockQuality quality;
  PlanarEncodeStats stats;
};

struct NativeDecodeItem {
  const compression::BlockMeta* meta;
  const void* device_payload;
  ComplexView output;
};

}  // namespace compqsim::backend::hip
