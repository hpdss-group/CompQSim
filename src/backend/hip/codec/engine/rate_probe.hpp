#pragma once

namespace compqsim::backend::hip::native_codec::detail {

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

}  // namespace compqsim::backend::hip::native_codec::detail
