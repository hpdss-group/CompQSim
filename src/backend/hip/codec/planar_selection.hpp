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

#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/planar_reduction.hpp"
#include "compression/block_format.hpp"
#include "compression/native_packet.hpp"

#include "backend/hip/codec/engine/batch_codec.hpp"
#include "backend/hip/codec/engine/rate_probe.hpp"

namespace compqsim::backend::hip {

inline unsigned partial_count(std::size_t n) {
  return unsigned(std::min<std::size_t>(kMaxPartials, (n + 2047) / 2048));
}

inline constexpr std::size_t kMaxNativeValues = 131072;

inline bool geometry_supported(std::size_t n) {
  return n > 0 && n <= kMaxNativeValues;
}

// The encoder preview (dither grid, Rice and prediction) works on whole
// 16 KiB chunks: a packet whose float count is a whole number of chunks
// (4096 floats each) can carry a preview at any width, not only the full
// 2^16-amplitude subpacket. Shorter partial-chunk packets keep the
// explicit per-packet rebuild for quality.
inline bool native_preview_supported(std::size_t values) {
  return values && values % 4096 == 0;
}

inline void validate_configuration(compression::Representation codec, std::size_t n) {
  if (codec != compqsim::compression::Representation::kQuantized)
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

// Scans need one result after the partials for each input. The fused
// certificate reuses just the partials; its reports live in PreviewReadback.
// Multichunk batches (b > 16) still use the full staged quality scratch.
inline std::uint64_t batch_scratch_bytes(std::size_t blocks, std::size_t width,
                                         bool multichunk = false) {
  if (multichunk) {
    constexpr std::size_t max_blocks = PlanarCodec::kNativeBatchBlocks;
    const std::uint64_t scan =
        (std::uint64_t(max_blocks) * blocks + max_blocks) * sizeof(Reduction);
    const std::uint64_t quality =
        (std::uint64_t(max_blocks) * blocks + 3 * max_blocks) * sizeof(Reduction) +
        std::uint64_t(max_blocks) * sizeof(QualityReduction);
    return std::max(scan, quality);
  }
  const auto scan = width * (blocks + 1) * sizeof(Reduction);
  const auto rate = native_codec::detail::RateInputWindow::capacity * sizeof(int) +
                    width * 4 * sizeof(unsigned);
  return std::max(scan, rate);
}

// Native packets are always AoS, so each slot carries one stream per
// 2^16-amplitude subpacket regardless of the compute layout. A logical
// block wider than one subpacket contributes chunk_count streams; the
// batched width is capped so the total stream count stays within the
// slot geometry (kNativeBatchBlocks streams across both workers).
inline std::size_t chunk_count_for(std::size_t n) {
  if (!n) return 0;
  const auto capped =
      std::min<std::size_t>(n, std::numeric_limits<std::uint32_t>::max());
  return compression::native_chunk_count(static_cast<std::uint32_t>(capped));
}
// Streams submitted in one batch window. A logical block may contribute
// more subpackets than one window holds (chunk_count > 32 at b>=22): with a
// logical width of one, its subpackets are processed in consecutive
// windows of at most kNativeBatchBlocks streams and the per-logical
// quality is aggregated across those windows. Wider logical batches whose
// total stream count exceeds one window remain unsupported.
inline std::size_t batch_streams_window(std::size_t width, std::size_t chunks) {
  if (!width) return 0;
  if (width > PlanarCodec::kNativeBatchBlocks ||
      (width * chunks > PlanarCodec::kNativeBatchBlocks && width != 1))
    throw std::invalid_argument("compqsim: unsupported native batch geometry");
  return std::min(width * chunks, PlanarCodec::kNativeBatchBlocks);
}
inline NativeMemory batch_memory(std::size_t n, std::size_t width) {
  if (!width) return {};
  const auto chunks = chunk_count_for(n);
  const auto packets = blocks_per_slot(batch_streams_window(width, chunks));
  const auto values = 2 * std::min<std::size_t>(n, 1u << 16);
  const auto req = native_codec::BatchCodecF32::estimate(values, packets);
  return {0, kWorkerSlots * (req.workspace_bytes + packets * (req.packet_stride + 2 * req.input_stride)),
             kWorkerSlots * req.host_workspace_bytes};
}

}  // namespace compqsim::backend::hip
