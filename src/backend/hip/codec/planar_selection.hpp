// Layout, native-packet, and batch-width selection for the planar codec.
// Header-only policy helpers; the kernels that consume them stay in the codec
// translation unit.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime.h>

#include "backend/hip/codec/planar_bound.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/planar_reduction.hpp"
#include "compression/block_format.hpp"

#include "backend/hip/codec/engine/batch_codec.hpp"

namespace compqsim::backend::hip {

inline unsigned partial_count(std::size_t n) {
  return unsigned(std::min<std::size_t>(kMaxPartials, (n + 2047) / 2048));
}

inline constexpr std::size_t kMaxNativeValues = 131072;

inline bool geometry_supported(std::size_t n) {
  return n > 0 && n <= kMaxNativeValues;
}

inline void validate_configuration(const std::string& codec, std::size_t n) {
  if (codec != compression::kCodecNative)
    throw std::invalid_argument("compqsim: unknown native codec");
  if (!n || n > std::numeric_limits<std::uint32_t>::max() / sizeof(float2))
    throw std::invalid_argument("compqsim: amplitude count exceeds packet size domain");
}

struct NativeMemory {
  std::uint64_t packet_bytes = 0, workspace_bytes = 0, host_workspace_bytes = 0;
};
inline NativeMemory native_memory(std::size_t n) {
  if (!geometry_supported(n)) return {};
  const auto memory = native_codec::BatchCodecF32::estimate(n, 1);
  return {memory.packet_stride, memory.workspace_bytes, memory.host_workspace_bytes};
}

constexpr std::size_t kWorkerSlots = 2;
constexpr std::size_t blocks_per_slot(std::size_t width) { return (width + 1) / kWorkerSlots; }

template<typename F>
auto with_batch_width(std::size_t width, F&& run) {
  if (width <= PlanarCodec::kScanBatchBlocks)
    return run(std::integral_constant<std::size_t, PlanarCodec::kScanBatchBlocks>{});
  return run(std::integral_constant<std::size_t, PlanarCodec::kNativeBatchBlocks>{});
}

// Upper bound for the shared reduction/quality scratch block used by a batch.
// It must cover the fused native-header + quality path for every legal width.
inline std::uint64_t batch_scratch_bytes(std::size_t blocks,
                                         std::size_t max_blocks = PlanarCodec::kNativeBatchBlocks) {
  const std::uint64_t scan =
      (std::uint64_t(max_blocks) * blocks + max_blocks) * sizeof(Reduction);
  const std::uint64_t quality =
      (std::uint64_t(max_blocks) * blocks + 3 * max_blocks) * sizeof(Reduction) +
      std::uint64_t(max_blocks) * sizeof(QualityReduction);
  return std::max(scan, quality);
}

// Native packets are always AoS, so each slot carries one stream per block
// regardless of the compute layout. Blocks larger than one 2^16-amplitude
// chunk are split by the multichunk path and are not batched yet.
inline std::size_t packets_per_slot(WorkspaceLayout, std::size_t width) {
  return blocks_per_slot(width);
}
inline NativeMemory batch_memory(std::size_t n, WorkspaceLayout layout, std::size_t width) {
  if (!width) return {};
  if (n > (1u << 16) || width < 2 || width > PlanarCodec::kNativeBatchBlocks)
    throw std::invalid_argument("compqsim: unsupported native batch geometry");
  (void)layout;
  const auto packets = packets_per_slot(layout, width);
  const auto values = 2 * n;
  const auto req = native_codec::BatchCodecF32::estimate(values, packets);
  return {0, kWorkerSlots * (req.workspace_bytes + packets * (req.packet_stride + 2 * req.input_stride)),
             kWorkerSlots * req.host_workspace_bytes};
}

}  // namespace compqsim::backend::hip
