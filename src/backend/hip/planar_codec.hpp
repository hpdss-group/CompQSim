// FP32 AoS <-> independent component packets. All operations complete on return.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <hip/hip_runtime.h>

#include "compression/block_format.hpp"
#include "compression/error_control.hpp"

namespace compqsim::backend::hip {

struct PlanarEncodeStats {
  unsigned native_compress_calls = 0;
  unsigned native_planes = 0;
  unsigned raw_planes = 0;
  unsigned zero_planes = 0;
  bool raw_fallback = false;
  bool abs_rejected = false;
  double compress_ms = 0.0;
  double validation_ms = 0.0;
  double split_join_ms = 0.0;
  std::array<double, 2> plane_rms{};
  std::array<double, 2> effective_bounds{};
  std::array<double, 2> max_abs_error{};
};

struct PlanarEncodeResult {
  compression::BlockMeta meta;
  // Borrowed until the next encode/decode or destruction. Raw fallback points
  // at input, whose lifetime remains the caller's responsibility; zero is null.
  const void* device_payload = nullptr;
  compression::BlockQuality quality;
  PlanarEncodeStats stats;
};

class PlanarCodec {
 public:
  // codec: raw / pfpl / pfpl_raw / pfpl_xor / pcodec / hipsz. A context is bound to
  // the current device and fixed N. Serialize use of each instance; native
  // PFPL calls across all instances use a shared mutex for their device.
  PlanarCodec(const std::string& codec, std::size_t amplitude_count, hipStream_t stream);
  ~PlanarCodec();
  PlanarCodec(const PlanarCodec&) = delete;
  PlanarCodec& operator=(const PlanarCodec&) = delete;

  // Complete device allocation budget, including native scratch and all IO.
  // Pcodec's vendor hipCUB temporary-size query allocates/launches no work.
  static std::uint64_t estimate_device_bytes(const std::string& codec,
                                            std::size_t amplitude_count);
  std::uint64_t workspace_bytes() const noexcept;
  // Persistent pinned host readback only; excludes ordinary C++ control
  // objects and HIP runtime resources, which are not payload allocations.
  std::uint64_t host_workspace_bytes() const noexcept;

  // relative: each plane's requested ABS bound is bound * original plane RMS.
  // Otherwise bound is the common ABS bound. Zero requests encode exactly.
  // Input is never modified. Native API/device failures throw; unsupported
  // quantization, failed strict ABS verification, or packet growth use Raw.
  PlanarEncodeResult encode(const float2* input, double bound, bool relative);
  void decode(const compression::BlockMeta& meta, const void* device_payload,
              float2* output);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
