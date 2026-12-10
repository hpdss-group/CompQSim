#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hippfpl::detail {

void set_dither_grid_scope(bool);
bool in_dither_grid_scope();
struct RateInputWindow {
  static constexpr unsigned capacity = 64;
  const float* blocks[capacity]{};
};

// Per-block input summaries from the existing template screen. The route
// sampler and screen share these records on the same device stream.
struct RealRouteInput { double norm, imag; unsigned live, viable; };
struct RealRouteChunk { unsigned bytes, valid; float half; };
struct RealRouteOffer {
  double direction, norm_lo, norm_hi, stage_energy;
  std::uint64_t stage_amplitudes;
  unsigned mass_mode;
};
inline constexpr unsigned real_route_samples = 2;
inline constexpr unsigned real_route_records = 3 * real_route_samples;
void submit_real_route(const float* values, unsigned blocks, RealRouteOffer offer,
                       const RealRouteInput*, RealRouteChunk*, hipStream_t stream);

// Four byte-count estimates are written per live 16q AoS block.
void submit_rate_probe(RateInputWindow inputs, unsigned count, float half,
                       int* topology, unsigned* sampled_bytes, hipStream_t stream);

}  // namespace hippfpl::detail
