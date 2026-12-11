#pragma once

#include "backend/hip/complex_view.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"

namespace compqsim::backend::hip {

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
