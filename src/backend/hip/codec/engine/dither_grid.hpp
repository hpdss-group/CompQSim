#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
namespace compqsim::backend::hip::native_codec::detail {
// The component modes reserve no label in the active plane.
inline constexpr unsigned dgrid_on = 0x80000000u;
inline constexpr unsigned dgrid_mixed = 0x40000000u;
inline constexpr unsigned dgrid_odd_zero = 0x20000000u;
inline constexpr unsigned dgrid_even_zero = 0x10000000u;
inline constexpr unsigned dgrid_bytes_mask = 0x0fffffffu;
struct DGrid {
  unsigned a=0,b=0;
  bool on=false,mixed=false;
  unsigned zero_component=0;
};
__device__ inline bool dgrid_zero_slot(DGrid grid,unsigned j) {
  return grid.zero_component==((j&1u) ? dgrid_odd_zero : dgrid_even_zero);
}
__device__ inline unsigned dgrid_mod(unsigned long long v) {
  constexpr unsigned p=2147483647u;
  unsigned long long s=(v&p)+(v>>31);
  s=(s&p)+(s>>31);
  return unsigned(s>=p?s-p:s);
}
__device__ inline DGrid dgrid_read(const unsigned char* data) {
  const auto* h=reinterpret_cast<const unsigned*>(data);
  if (!(h[0] & dgrid_on)) return {};
  return {h[1], h[3] & 0x7fffffffu, true, (h[0] & dgrid_mixed) != 0,
          h[0] & (dgrid_odd_zero | dgrid_even_zero)};
}
// v = a*j + b + 1/2, with a 17-bit packet-local j. The full
// half-integer stays exact below 2^49. Its quotient is within 2^18,
// at least 2^-32 from an integer. The reciprocal error is 2^-62
// relative, and one binary64 rounding cannot change floor().
__device__ inline double dgrid_phase_offset(double v) {
  const double turns = floor(v * (0x1p-31 + 0x1p-62));
  const double m = fma(-turns, 2147483647., v);
  // Three geometric terms approximate 1/(2^31-1) to 2^-93
  // relative error before the single rounding of the quotient.
  return fma(m, 0x1p-62 + 0x1p-93, m * 0x1p-31) - .5;
}
__device__ inline double dgrid_offset(DGrid d,unsigned j) {
  // Real and route probes also use window-wide coordinates. Reduce those
  // products before converting to double so the half step is never lost.
  if (j >= (1u << 17))
    return dgrid_phase_offset(double(dgrid_mod(static_cast<unsigned long long>(d.a) * j + d.b)) + .5);
  return dgrid_phase_offset(fma(double(d.a), double(j), double(d.b) + .5));
}
__device__ inline unsigned dgrid_zz(int k) {
  return (unsigned(k)<<1)^(k<0?~0u:0u);
}
__device__ inline float dgrid_value(unsigned word,float step,DGrid d,unsigned j) {
  if(word>=0x800000u)return __uint_as_float(word);
  if (dgrid_zero_slot(d,j) || (d.on && d.mixed && !word)) return 0.f;
  const unsigned z=word-unsigned(d.on && d.mixed);
  const int k=int(z>>1)^-int(z&1u);
  return d.on?float((double(k)-dgrid_offset(d,j))*double(step)):__fmul_rn(float(k),step);
}
__device__ inline unsigned dgrid_quantize(float x, float step, DGrid d, unsigned j,
                                           double offset, float* preview) {
  unsigned word = 0;
  float y = 0.f;
  if (!dgrid_zero_slot(d,j) && !(d.mixed && x == 0.f)) {
    // FP32 operands lifted to FP64. One residual correction recovers
    // the rounded quotient while the inverse is shared across samples.
    const double inv = 1. / double(step);
    const double q = double(x) * inv;
    const double scaled = fma(fma(-q, double(step), double(x)), inv, q);
    const double f = floor(scaled + offset + .5);
    // For |f| < 2^22, zigzag <= 0x7ffffe. Even the mixed-mode
    // offset fits. The validity test alone decides label and preview.
    const bool fit = fabs(f) < 4194304.;
    const unsigned encoded = dgrid_zz(int(fit ? f : 0.));
    word = fit ? encoded + unsigned(d.mixed) : __float_as_uint(x);
    if (preview) y = fit ? float((f - offset) * double(step)) : x;
  }
  if (preview) *preview = y;
  return word;
}
__device__ inline unsigned dgrid_word(float x, float step, DGrid d, unsigned j) {
  return dgrid_quantize(x, step, d, j, dgrid_offset(d, j), nullptr);
}
}
