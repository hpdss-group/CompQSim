// FP32 complex working views <-> component packets or an interleaved stream.
// encode/decode complete on return, including the measured round trip.
// Explicit packing helpers only enqueue work on the supplied stream.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <compqsim/result.hpp>

#include "backend/hip/complex_view.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"
#include "compression/unified_window_budget.hpp"

namespace compqsim::backend::hip {

struct PlanarEncodeStats {
  unsigned native_compress_calls = 0;
  bool prepared_scan = false;
  bool prepared_quality = false;
  unsigned native_planes = 0;
  unsigned native_streams = 0;  // Retained interleaved streams; not component planes.
  bool raw_fallback = false;
  bool abs_rejected = false;
  double compress_ms = 0.0;
  double validation_ms = 0.0;
  double prepare_ms = 0.0;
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

struct NativeDecodeItem {
  const compression::BlockMeta* meta;
  const void* device_payload;
  ComplexView output;
};

class PlanarCodec {
 public:
  // A native codec context bound to a device, block size and selected profile layout.
  PlanarCodec(std::size_t amplitude_count, hipStream_t stream, WorkspaceLayout workspace_layout,
              const std::string& codec = "pcodec", std::size_t batch_width = 0);
  ~PlanarCodec();
  PlanarCodec(const PlanarCodec&) = delete;
  PlanarCodec& operator=(const PlanarCodec&) = delete;

  static std::uint64_t estimate_device_bytes(std::size_t amplitude_count, WorkspaceLayout workspace_layout,
                                              const std::string& codec = "pcodec", std::size_t batch_width = 0);
  static std::uint64_t estimate_host_bytes(std::size_t amplitude_count, WorkspaceLayout workspace_layout,
                                          const std::string& codec = "pcodec", std::size_t batch_width = 0);
  std::uint64_t workspace_bytes() const noexcept;
  std::uint64_t host_workspace_bytes() const noexcept;
  // Immutable input; unsafe quantization, ABS rejection or packet growth uses exact Raw.
  PlanarEncodeResult encode(ConstComplexView input, double bound);
  PlanarEncodeResult encode_raw(ConstComplexView input);
  static constexpr std::size_t kScanBatchBlocks = 16;
  static constexpr std::size_t kPfplBatchBlocks = 32;
  static constexpr std::size_t kPcodecBatchBlocks = 64;
  // Immutable views consumed in rank order; persist each borrowed result.
  // after_submit is a synchronous host callback, never retained or run on a worker.
  std::size_t prepare_budget_encode_batch(const std::vector<ConstComplexView>&,
                                          void (*after_submit)(void*), void* user, bool prefer_safe=false);
  std::size_t prepare_encode_batch(const std::vector<ConstComplexView>& inputs, double bound,
                                  void (*after_submit)(void*) = nullptr, void* user = nullptr);
  std::size_t inspect_budget_packet_bytes(const std::vector<ConstComplexView>&,
                                          std::vector<std::size_t>& sizes);
  void configure_live_quote_screen(std::size_t real_bytes, bool allow_early=false);
  bool live_quote_early_candidate() const;
  bool live_quote_screen_skipped() const;
  void discard_budget_packet();
  // Outputs the final budget-window moments only on its validated last block.
  PlanarEncodeResult encode_prepared(std::size_t index,
      std::optional<compression::unified_window::Moments>* final_moments = nullptr);
  static bool pfpl_encode_preview_enabled();
  void configure_pfpl_direct(double target_squared, double seed_abs);
  void configure_unified_window_credit(long double credit, bool preserve_nomination, double direction,
                                       long double affine_direction, long double affine_slope,
                                       long double stage_gain_cap);
  void configure_abs_rate_stage(double energy, std::uint64_t amplitudes);
  void configure_pfpl_zero_guard(double direction, double norm_lo, double norm_hi);
  void report_block_abs_trial() noexcept;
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
