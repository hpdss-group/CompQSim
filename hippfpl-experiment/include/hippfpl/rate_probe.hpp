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

struct RateChunkSample {
  double near_error, selected_error, uncompressed_grid_error;
  double dispersed_grid_errors[4];
  unsigned near_bytes, selected_bytes;
};

// Count is the number of live 16q AoS blocks. Four results per block are
// written to device scratch, immediately after the temporary topology array.
// Per-block input summaries from the existing template screen. The route
// sampler and screen share these records on the same device stream.
struct RealRouteInput { double norm, imag; unsigned live, viable; };
struct RealRouteChunk { unsigned bytes, valid; float half; };
struct RealRouteOffer {
  double direction, norm_lo, norm_hi, stage_energy;
  std::uint64_t stage_amplitudes;
  unsigned mass_mode;
  bool causal_grids;
};
inline constexpr unsigned real_route_samples = 2;
inline constexpr unsigned real_route_records = 3 * real_route_samples;
void submit_real_route(const float* values, unsigned blocks, RealRouteOffer offer,
                       const RealRouteInput*, RealRouteChunk*, hipStream_t stream);

void submit_rate_probe(RateInputWindow inputs, unsigned count, float half, double error_per_byte,
                       int* topology, RateChunkSample* samples, hipStream_t stream);

struct BudgetGridDecision {
  float half;
  double price;
  unsigned probes, paired, corrected;
};

std::size_t budget_grid_scratch_bytes(unsigned count);
void submit_budget_grid(RateInputWindow inputs, unsigned count, float seed, double price,
                        double energy, double target, void* scratch,
                        BudgetGridDecision* host, hipStream_t stream);

void set_rate_literals(std::uint64_t* flags);
void set_capture_bit_plane_price(double error_per_byte);
void set_capture_bit_plane_guard(bool enabled);

}  // namespace hippfpl::detail
