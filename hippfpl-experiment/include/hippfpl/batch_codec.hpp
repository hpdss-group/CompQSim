#pragma once

#include "codec.hpp"
#include <hip/hip_runtime_api.h>

namespace hippfpl {
struct BatchMemoryRequirements {
  std::size_t input_stride;           // Bytes per decoded FP32 slot.
  std::size_t packet_stride;          // Bytes per native packet slot.
  std::size_t workspace_bytes;        // Aggregate device scratch owned by this context.
  std::size_t host_workspace_bytes;   // Aggregate pinned host scratch owned by this context.
};

// Each slot is an independent, ordinary FP32 packet. Select the construction
// device and keep the caller-owned stream and disjoint buffers live through
// completion. The context never destroys the stream. Submit one operation at a
// time. Input scalars must meet the ordinary codec preflight requirements.
class BatchCodecF32 final {
 public:
  static BatchMemoryRequirements estimate(CodecKind kind, std::size_t values,
                                          std::size_t max_packets);
  BatchCodecF32(CodecKind kind, std::size_t values, std::size_t max_packets,
                hipStream_t borrowed);
  ~BatchCodecF32();
  BatchCodecF32(const BatchCodecF32&) = delete;
  BatchCodecF32& operator=(const BatchCodecF32&) = delete;

  BatchMemoryRequirements memory_requirements() const noexcept;
  hipStream_t stream() const noexcept;

  void submit_compression(const float* input, void* packets, std::size_t count, float bound);
  // An optional PFPL Raw preview is written from the selected QABS words
  // and raw chunks. Use a disjoint device buffer with the decoded slot stride.
  void submit_compression(const float* input, void* packets, std::size_t count,
                          float bound, float* encoded_preview, bool defer_payload = false);
  // PFPL Raw/XOR only. The count FP32 bounds are copied during submit.
  void submit_compression(const float* input, void* packets, std::size_t count,
                          const float* packet_bounds, float* encoded_preview);
  // Finish a deferred quote before emitting its payload on the consumer stream.
  // A later submission may supersede an unmaterialized quote.
  bool materialize_compression(void* packets, hipStream_t consumer_stream);
  void finish_compression(std::size_t* lengths, bool defer_invalid_extent = false);
  void submit_decompression(const void* packets, const std::size_t* lengths,
                            float* output, std::size_t count, double required_bound = 0.0);
  void submit_decompression_with_bounds(const void* packets, const std::size_t* lengths,
                                        float* output, std::size_t count,
                                        const float* packet_required_bounds);
  void finish_decompression(int* statuses = nullptr);

  // Only Raw/XOR support candidate deferral. Invalid encoded extents then give
  // zero length; nonzero required_bound is checked before parsing a directory.
  // An invalid packet's nonzero status means its decoded output is unwritten.
  // With default options packet failures throw. HIP/runtime failures always throw.
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace hippfpl
