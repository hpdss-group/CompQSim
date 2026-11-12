// Layout, native-packet, and batch-width selection for the planar codec.
// Header-only policy helpers; the kernels that consume them stay in the codec
// translation unit.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime.h>

#include "backend/hip/planar_codec.hpp"
#include "backend/hip/planar_reduction.hpp"
#include "compression/block_format.hpp"

#if COMPQSIM_HIPPFPL
#include <hippfpl/batch_codec.hpp>
#include <hippfpl/codec.hpp>
#endif

namespace compqsim::backend::hip {

inline unsigned partial_count(std::size_t n) {
  return unsigned(std::min<std::size_t>(kMaxPartials, (n + 2047) / 2048));
}

inline bool geometry_supported(const std::string& codec, std::size_t n) {
  return n <= std::size_t(2147483647 - 262176) / sizeof(float) &&
      (codec != compression::kCodecPcodec || (n >= 4096 && n % 4096 == 0));
}
inline void validate_configuration(const std::string& codec, std::size_t n) {
  if (!compression::is_lossy_codec(codec))
    throw std::invalid_argument("compqsim: unknown native codec");
  if (!n || n > std::numeric_limits<std::uint32_t>::max() / sizeof(float2))
    throw std::invalid_argument("compqsim: amplitude count exceeds packet size domain");
#if !COMPQSIM_HIPPFPL
  throw std::invalid_argument("compqsim: native compression support is disabled");
#endif
}
#if COMPQSIM_HIPPFPL
inline hippfpl::CodecKind native_kind(const std::string& codec) {
  if (codec == compression::kCodecPFPLRaw) return hippfpl::CodecKind::kRaw;
  if (codec == compression::kCodecPFPLXor) return hippfpl::CodecKind::kXor;
  if (codec == compression::kCodecPcodec) return hippfpl::CodecKind::kPcodec;
  throw std::invalid_argument("compqsim: unknown native codec");
}
#endif

struct NativeMemory {
  std::uint64_t packet_bytes = 0, workspace_bytes = 0, host_workspace_bytes = 0;
};
inline NativeMemory native_memory(const std::string& codec, std::size_t n) {
  if (!geometry_supported(codec, n)) return {};
#if COMPQSIM_HIPPFPL
  const auto memory = hippfpl::Codec<float>::estimate(native_kind(codec), n);
  return {memory.packet_bytes, memory.workspace_bytes, memory.host_workspace_bytes};
#else
  return {};
#endif
}
inline bool normalize_bound(double requested, float& bound) {
  if (!(requested > 0.0) || !std::isfinite(requested) ||
      requested > double(std::numeric_limits<float>::max())) return false;
  float eb = static_cast<float>(requested);
  if (double(eb) > requested) eb = std::nextafter(eb, 0.0f);
  if (eb < std::numeric_limits<float>::min() || !std::isfinite(2.0f * eb) ||
      !std::isfinite(0.5f / eb)) return false;
  bound = eb;
  return true;
}

inline std::shared_ptr<std::mutex> native_device_mutex(int device) {
  static std::mutex registry_mutex;
  static std::map<int, std::shared_ptr<std::mutex>> registry;
  std::lock_guard<std::mutex> guard(registry_mutex);
  auto& entry = registry[device];
  if (!entry) entry = std::make_shared<std::mutex>();
  return entry;
}

#if COMPQSIM_HIPPFPL
constexpr std::size_t kWorkerSlots = 2;
constexpr std::size_t blocks_per_slot(std::size_t width) { return (width + 1) / kWorkerSlots; }

template<typename F>
auto with_batch_width(std::size_t width, F&& run) {
  if (width <= PlanarCodec::kScanBatchBlocks)
    return run(std::integral_constant<std::size_t, PlanarCodec::kScanBatchBlocks>{});
  if (width <= PlanarCodec::kPfplBatchBlocks)
    return run(std::integral_constant<std::size_t, PlanarCodec::kPfplBatchBlocks>{});
  return run(std::integral_constant<std::size_t, PlanarCodec::kPcodecBatchBlocks>{});
}

inline std::size_t packets_per_slot(WorkspaceLayout layout, std::size_t width) {
  return blocks_per_slot(width) * (layout == WorkspaceLayout::kSoA ? 2 : 1);
}
#endif

inline NativeMemory batch_memory(const std::string& codec, std::size_t n,
                          WorkspaceLayout layout, std::size_t width) {
  if (!width) return {};
#if COMPQSIM_HIPPFPL
  const auto limit = codec == compression::kCodecPcodec ? PlanarCodec::kPcodecBatchBlocks
                                                       : PlanarCodec::kPfplBatchBlocks;
  if (n != (1u << 16) || width < 2 || width > limit)
    throw std::invalid_argument("compqsim: unsupported native batch geometry");
  const auto packets = packets_per_slot(layout, width);
  const auto values = layout == WorkspaceLayout::kSoA ? n : 2 * n;
  const auto req = hippfpl::BatchCodecF32::estimate(native_kind(codec), values, packets);
  return {0, kWorkerSlots * (req.workspace_bytes + packets * (req.packet_stride + 2 * req.input_stride)),
             kWorkerSlots * req.host_workspace_bytes};
#else
  (void)codec; (void)n; (void)layout;
  throw std::invalid_argument("compqsim: native compression support is disabled");
#endif
}

}  // namespace compqsim::backend::hip
