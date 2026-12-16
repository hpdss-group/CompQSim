#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <hip/hip_runtime_api.h>

namespace compqsim::backend::hip::native_codec {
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
  // effect together with a preview); callers pass it explicitly instead of
  // relying on ambient thread-local state. Optional support packs the four
  // zero/active component flags per packet. Zero requests the device scan.
  void submit_compression(const float* input, void* packets, std::size_t count,
                          float bound, float* encoded_preview,
                          bool enable_dither_grid = false, std::uint64_t support = 0);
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
