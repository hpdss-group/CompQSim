#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace compqsim::backend::hip::native_codec::detail {

// Self-contained block view (mirrors ConstComplexView fields) so this
// header stays usable from the engine translation unit, whose include
// path does not carry the public headers.
struct RateBlockView {
  const float2* aos = nullptr;
  const float* real = nullptr;
  const float* imaginary = nullptr;
};

struct RateInputWindow {
  static constexpr unsigned capacity = 64;
  RateBlockView blocks[capacity]{};
};

// Scalar s of the interleaved (AoS) stream for one logical block, read
// through the actual compute view: AoS stores re/im interleaved, SoA
// stores the planes separately.
__host__ __device__ inline float rate_scalar_at(RateBlockView view, std::size_t s,
                                                  bool aos) {
  if (aos) return reinterpret_cast<const float*>(view.aos)[s];
  return (s & 1) ? view.imaginary[s >> 1] : view.real[s >> 1];
}

// Per-block features from the one shared scan (Scheme B): exact
// structural identification (nonzero count, constant, real) plus the
// energy/support summaries the Real route sampler consumes. The route
// sampler and the scan share these records on the same device stream.
struct BlockFeatures {
  double norm = 0.;                 // FP64 input energy of the block
  unsigned active_components = 0;   // scalar components != 0 (re + im)
  unsigned nonzero_amplitudes = 0;  // complex amplitudes != 0 (numeric)
  float first_real = 0.f;           // first amplitude (Constant packet)
  float first_imag = 0.f;
  unsigned is_constant = 0;         // every amplitude numerically == first
  unsigned is_real = 0;             // every imaginary component == 0
  unsigned finite = 0;              // every component finite
  unsigned support_flags = 0;       // bit 0: any nonzero bit; bits 1..4: zero_re, zero_im, act_re, act_im
};
struct RealRouteChunk { unsigned bytes, valid; };
inline constexpr unsigned real_route_samples = 2;
inline constexpr unsigned real_route_records = 3 * real_route_samples;

// Four stratified byte-count estimates are written per live block, sampled
// over the actual amplitude count through the compute layout's views.
void submit_rate_probe(RateInputWindow inputs, unsigned count, float half,
                       int* topology, unsigned* sampled_bytes, hipStream_t stream,
                       std::size_t amplitudes, bool aos);

}  // namespace compqsim::backend::hip::native_codec::detail
