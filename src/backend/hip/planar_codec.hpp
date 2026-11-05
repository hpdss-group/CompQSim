// FP32 complex working views <-> component packets or an interleaved stream.
// encode/decode complete on return, including the measured round trip.
// Explicit packing helpers only enqueue work on the supplied stream.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <hip/hip_runtime.h>
#include <compqsim/result.hpp>

#include "backend/hip/complex_view.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"

namespace compqsim::backend::hip {

struct PlanarEncodeStats {
  unsigned native_compress_calls = 0;
  unsigned native_planes = 0;
  unsigned native_streams = 0;  // Retained interleaved streams; not component planes.
  unsigned raw_planes = 0;
  unsigned zero_planes = 0;
  bool raw_fallback = false;
  bool abs_rejected = false;
  double compress_ms = 0.0;
  double validation_ms = 0.0;
  double split_join_ms = 0.0;
  std::array<double, 2> plane_rms{};
  double joint_scalar_rms = 0.0;
  std::array<double, 2> effective_bounds{};
  std::array<double, 2> max_abs_error{};
};

struct PlanarEncodeResult {
  compression::BlockMeta meta;
  // Borrowed until the next encode/decode or destruction. Raw fallback points
  // at AoS input or codec-owned packed SoA scratch; zero is null.
  const void* device_payload = nullptr;
  compression::BlockQuality quality;
  PlanarEncodeStats stats;
};

// Queue a bounded AoS readback packing to caller-owned scratch on stream.
void pack_interleaved(ConstComplexView input, WorkspaceLayout layout, std::size_t count,
                      float2* output, hipStream_t stream);

class PlanarCodec {
 public:
  // codec: raw / pfpl / pfpl_raw / pfpl_xor / pcodec / hipsz. A context is bound to
  // the current device and fixed N. Serialize use of each instance; native
  // PFPL calls across all instances use a shared mutex for their device.
  // AoS packets can decode to a SoA view; encoding that combination is disabled.
  PlanarCodec(const std::string& codec, std::size_t amplitude_count, hipStream_t stream,
              compression::PayloadLayout layout = compression::PayloadLayout::kPlanar,
              WorkspaceLayout workspace_layout = WorkspaceLayout::kAoS);
  ~PlanarCodec();
  PlanarCodec(const PlanarCodec&) = delete;
  PlanarCodec& operator=(const PlanarCodec&) = delete;

  // Complete device allocation budget, including native scratch and all IO.
  // Pcodec's vendor hipCUB temporary-size query allocates/launches no work.
  static std::uint64_t estimate_device_bytes(const std::string& codec,
                                            std::size_t amplitude_count,
                                            compression::PayloadLayout layout =
                                                compression::PayloadLayout::kPlanar,
                                            WorkspaceLayout workspace_layout = WorkspaceLayout::kAoS);
  std::uint64_t workspace_bytes() const noexcept;
  // Persistent pinned host readback only; excludes ordinary C++ control
  // objects and HIP runtime resources, which are not payload allocations.
  std::uint64_t host_workspace_bytes() const noexcept;

  // relative: planar uses each original plane RMS; interleaved uses the joint
  // scalar RMS sqrt(sum(re^2+im^2)/(2N)) for its one 2N-value stream.
  // Otherwise bound is the common ABS bound. Zero requests encode exactly.
  // Input is never modified. Native API/device failures throw; unsupported
  // quantization, failed strict ABS verification, or packet growth use Raw.
  PlanarEncodeResult encode(const float2* input, double bound, bool relative);
  PlanarEncodeResult encode(ConstComplexView input, double bound, bool relative);
  // Queues a bounded exact AoS packing only; no quality/native work. The
  // caller must retain input and consume the borrowed output before reuse.
  const void* pack_raw(ConstComplexView input, std::size_t count);
  void decode(const compression::BlockMeta& meta, const void* device_payload,
              float2* output);
  void decode(const compression::BlockMeta& meta, const void* device_payload,
              ComplexView output);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
