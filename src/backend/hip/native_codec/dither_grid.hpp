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
__device__ inline double dgrid_offset(DGrid d,unsigned j) {
  return (double(dgrid_mod(static_cast<unsigned long long>(d.a)*j+d.b))+.5)/2147483647.-.5;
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
__device__ inline unsigned dgrid_word(float x,float step,DGrid d,unsigned j) {
  if (dgrid_zero_slot(d,j) || (d.mixed && x==0.f)) return 0;
  const double f=floor(double(x)/double(step)+dgrid_offset(d,j)+.5);
  if(!(fabs(f)<4194304.))return __float_as_uint(x);
  const unsigned word=dgrid_zz(int(f))+unsigned(d.mixed);
  return word>=0x800000u?__float_as_uint(x):word;
}
}
