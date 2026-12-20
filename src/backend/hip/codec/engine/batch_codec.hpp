#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <hip/hip_runtime_api.h>

namespace compqsim::backend::hip::native_codec {
// The fused worker also stores the two components of <x, q-x>.
// Generic scans and standalone reductions need only the first five.
struct Reduction {
  static constexpr unsigned kCenteredFields = 7;
  double value[kCenteredFields];
  unsigned long long flags[4];
};
static_assert(sizeof(Reduction) == 88);

struct CheckedPreview {
  Reduction sums;
  std::size_t extent;
};

// A full native slot uses one partial per 16 KiB chunk and one report
// per packet. Both device arrays stay live through finish_compression.
struct BatchQuality {
  static constexpr unsigned kChunks = 32;
  Reduction* partials = nullptr;
  CheckedPreview* reports = nullptr;
};

// One worker can encode two independently keyed runs of up to 16 packets.
// Zero blocks leave no packet, so the second run can start before packet 16.
struct DitherRuns {
  static constexpr unsigned kPackets = 16;
  std::uint64_t flags[2]{};
  unsigned split = kPackets;
};

struct BatchMemoryRequirements {
  std::size_t input_stride;
  std::size_t packet_stride;
  std::size_t workspace_bytes;
  std::size_t host_workspace_bytes;
};

// Each slot is a native FP32 packet. Keep the construction device selected
// and keep the stream and disjoint buffers live through completion. A null
// stream selects HIP's default stream. Submit one operation at a time.
struct EncodeOptions {
  bool rice = false;
  bool predict = false;
};

class BatchCodecF32 final {
 public:
  static std::size_t packet_capacity(std::size_t values);
  static BatchMemoryRequirements estimate(std::size_t values, std::size_t max_packets);
  BatchCodecF32(std::size_t values, std::size_t max_packets, hipStream_t borrowed,
                EncodeOptions options = {});
  ~BatchCodecF32();
  BatchCodecF32(const BatchCodecF32&) = delete;
  BatchCodecF32& operator=(const BatchCodecF32&) = delete;

  BatchMemoryRequirements memory_requirements() const noexcept;
  void submit_compression(const float* input, void* packets, std::size_t count, float bound);
  // The optional device preview is disjoint and uses the decoded slot stride.
  // enable_dither_grid is the per-submit dithered-grid choice (only takes
  // effect with a preview or report); callers pass it explicitly instead of
  // relying on ambient thread-local state. Optional support packs the four
  // zero/active component flags per packet. Empty flags request the device scan.
  // A quality report can replace the decoded preview or accompany it.
  // Deterministic dither key replay (COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY):
  // a non-null dither_replay_position selects the shared Quantized replay
  // stream; null selects system entropy. The caller owns and advances the
  // position; it is only consumed when the dithered grid is active.
  void submit_compression(const float* input, void* packets, std::size_t count,
                          float bound, float* encoded_preview,
                          bool enable_dither_grid = false, DitherRuns support = {},
                          BatchQuality quality = {},
                          std::uint64_t* dither_replay_position = nullptr);
  // With deferral, zero length requests a caller-owned exact fallback.
  void finish_compression(std::size_t* lengths, bool defer_invalid_extent = false);
  void submit_decompression(const void* packets, const std::size_t* lengths,
                            float* output, std::size_t count, double required_bound = 0.0);
  void submit_decompression_with_bounds(const void* packets, const std::size_t* lengths,
                                        float* output, std::size_t count,
                                        const float* packet_required_bounds);
  // A nonzero status leaves the corresponding decoded output unwritten.
  // Packet failures throw when no status array is supplied. HIP failures throw.
  void finish_decompression(int* statuses = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace compqsim::backend::hip::native_codec
