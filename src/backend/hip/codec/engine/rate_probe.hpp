#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace compqsim::backend::hip::native_codec::detail {

struct RateInputWindow {
  static constexpr unsigned capacity = 64;
  const float* blocks[capacity]{};
};

struct RealRouteChunk { unsigned bytes, valid; };
inline constexpr unsigned real_route_samples = 2;
inline constexpr unsigned real_route_records = 3 * real_route_samples;

// Four byte-count estimates are written per live 16q AoS block.
void submit_rate_probe(RateInputWindow inputs, unsigned count, float half,
                       int* topology, unsigned* sampled_bytes, hipStream_t stream);

}  // namespace compqsim::backend::hip::native_codec::detail
