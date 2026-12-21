// Batch-width selection for the HIP execution context (pure computation):
// geometry limit and fallback rules in one place; the feasibility
// predicate is injected by the caller (constructor: admission physical
// quantities + host capacity; public estimate: budget room). Extracted
// from context_planning.hpp so the selector is host-testable without the
// device kernels that header also defines.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

#include "compression/native_batch_limits.hpp"
#include "compression/native_packet.hpp"

namespace compqsim::context_planning {

inline std::size_t select_batch_width_for(
    bool lossy, double fidelity_budget, std::uint64_t block_amplitudes,
    std::uint64_t ws_amplitudes, const std::function<bool(std::size_t)>& fits,
    std::size_t batch_cap = 0) {
  if (!lossy || fidelity_budget == 0.0) return 0;
  // Blocks wider than one 2^16 subpacket batch by subpacket: cap the
  // logical width so width * chunk_count stays within the stream budget.
  const std::uint64_t chunk_count =
      block_amplitudes > std::numeric_limits<std::uint32_t>::max()
          ? std::numeric_limits<std::uint64_t>::max()
          : compression::native_chunk_count(
                static_cast<std::uint32_t>(block_amplitudes));
  // A single logical block wider than one 32-stream window still batches:
  // one logical block per window, its subpackets split across consecutive
  // windows (see PlanarCodec's split-stream preparation and reload).
  if (chunk_count > compression::kNativeBatchBlocks) return fits(1) ? 1 : 0;
  auto limit = std::min<std::uint64_t>(
      ws_amplitudes / block_amplitudes,
      compression::kNativeBatchBlocks / std::max<std::uint64_t>(1, chunk_count));
  if (batch_cap) limit = std::min<std::uint64_t>(limit, batch_cap);
  // Every candidate stays within the geometry limit and must pass fits():
  // halve from the limit down to 2 (never skipping 2), then 1, else the
  // serial width 0. A single-block workspace (limit 1, e.g. b=17) and a
  // budget that only fits width 1 both select 1 instead of an unchecked 2
  // that later capacity checks would reject.
  for (std::size_t width = limit; width >= 2;) {
    if (fits(width)) return width;
    if (width == 2) break;
    width = std::max<std::size_t>(2, width / 2);
  }
  if (fits(1)) return 1;
  return 0;
}

}  // namespace compqsim::context_planning
