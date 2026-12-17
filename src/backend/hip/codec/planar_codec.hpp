// FP32 complex working views <-> component packets or an interleaved stream.
// Preparation and decode complete on return, including packet validation.
// Explicit packing helpers only enqueue work on the supplied stream.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/hip/codec/native_codec_types.hpp"
#include "compression/unified_window_budget.hpp"
#include "compression/numeric_bound.hpp"

namespace compqsim::backend::hip {

struct PlanarWindowBudget {
  double direction = 0., norm_lo = 1., norm_hi = 1.;
  double stage_energy = 0.;
  std::uint64_t stage_amplitudes = 0;
  long double credit = 0.L, affine_direction = 0.L, affine_slope = 0.L, stage_gain_cap = -1.L;
  compression::NumericBound bound;
};

// Queue a bounded AoS readback packing to caller-owned scratch on stream.
void pack_interleaved(ConstComplexView input, WorkspaceLayout layout, std::size_t count,
                      float2* output, hipStream_t stream);

class PlanarCodec {
 public:
  // A native codec context bound to a device, block size and selected profile layout.
  PlanarCodec(std::size_t amplitude_count, hipStream_t stream, WorkspaceLayout workspace_layout,
              const std::string& codec = compression::kCodecNative, std::size_t batch_width = 0);
  ~PlanarCodec();
  PlanarCodec(const PlanarCodec&) = delete;
  PlanarCodec& operator=(const PlanarCodec&) = delete;

  static std::uint64_t estimate_device_bytes(std::size_t amplitude_count, WorkspaceLayout workspace_layout,
                                              const std::string& codec = compression::kCodecNative, std::size_t batch_width = 0);
  static std::uint64_t estimate_host_bytes(std::size_t amplitude_count, WorkspaceLayout workspace_layout,
                                          const std::string& codec = compression::kCodecNative, std::size_t batch_width = 0);
  std::uint64_t workspace_bytes() const noexcept;
  std::uint64_t host_workspace_bytes() const noexcept;
  // Exact bypass for callers that already selected Raw.
  PlanarEncodeResult encode_raw(ConstComplexView input);
  static constexpr std::size_t kScanBatchBlocks = 16;
  // Plan the group layout at the base width. Double it only out of spare room.
  static constexpr std::size_t kBaseBatchBlocks = 32;
  static constexpr std::size_t kNativeBatchBlocks = 2 * kBaseBatchBlocks;
  // Start lazy HIP queues without preparing or consuming an input batch.
  void prime_batch_workers();
  // Order bandwidth-heavy clears after submitted work, without a host wait.
  void pace_refill(hipStream_t consumer);

  // Immutable views consumed in rank order; persist each borrowed result.
  // after_submit is a synchronous host callback, never retained or run on a worker.
  std::size_t prepare_budget_encode_batch(const std::vector<ConstComplexView>&,
                                          const PlanarWindowBudget& budget,
                                          void (*after_submit)(void*), void* user,
                                          const NativeInputStats* screened = nullptr,
                                          bool stagger_workers = false);
  std::size_t inspect_budget_packet_bytes(const std::vector<ConstComplexView>&,
                                          std::vector<std::size_t>& sizes);
  void configure_live_quote_screen(std::size_t real_bytes);
  bool live_quote_screen_skipped() const;
  void discard_budget_packet();
  // Outputs the final budget-window moments only on its validated last block.
  PlanarEncodeResult encode_prepared(std::size_t index,
      std::optional<compression::unified_window::Moments>* final_moments = nullptr);
  std::size_t decode_native_batch(const std::vector<NativeDecodeItem>& items);
  // Queues a bounded exact AoS packing only; no quality/native work. The
  // caller must retain input and consume the borrowed output before reuse.
  const void* pack_raw(ConstComplexView input, std::size_t count);
  void decode(const compression::BlockMeta& meta, const void* device_payload,
              ComplexView output);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
