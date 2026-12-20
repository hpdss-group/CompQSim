#pragma once

#include <hip/hip_runtime.h>

#include "batch_codec.hpp"
#include "compression/native_packet.hpp"

namespace compqsim::backend::hip::native_codec {
template <bool Exact, bool Centered, bool RebuildCross = false>
__device__ inline void add_moment(Reduction& local, float2 u, float2 v) {
  static_assert(!RebuildCross || Centered);
  const bool ok = isfinite(u.x) && isfinite(u.y) && isfinite(v.x) && isfinite(v.y);
  local.flags[0] += !ok;
  u.x = ok ? u.x : 0.f;
  u.y = ok ? u.y : 0.f;
  v.x = ok ? v.x : 0.f;
  v.y = ok ? v.y : 0.f;
  const double ar = double(u.x), ai = double(u.y), br = double(v.x), bi = double(v.y);
  const double nn = ar * ar + ai * ai;
  local.value[0] += nn;
  // Explicit exact expressions avoid contraction residue in a*b-b*a.
  local.value[1] += Exact ? nn : br * br + bi * bi;
  if constexpr (!RebuildCross) {
    local.value[2] += Exact ? nn : ar * br + ai * bi;
    local.value[3] += Exact ? 0.0 : ar * bi - ai * br;
  }
  const double re = br - ar, im = bi - ai;
  local.value[4] += re * re + im * im;
  // Accumulate <x, q-x> directly. Subtracting the two large moments
  // <x,q> and <x,x> loses the small component needed for recentering.
  if constexpr (Centered) {
    local.value[5] += ar * re + ai * im;
    local.value[6] += ar * im - ai * re;
  }
}

// One 32-lane subgroup checks the header and sums the packet's partials.
template <bool Chunked>
__device__ inline void finalize_packet(const Reduction* partial, unsigned parts, CheckedPreview* reports,
                                       const unsigned char* packets, std::size_t stride, float bound,
                                       unsigned raw_bytes) {
  const auto lane = threadIdx.x;
  const auto* packet = packets + blockIdx.y * stride;
  Reduction sum{};
  if (lane < parts) sum = partial[blockIdx.y * parts + lane];
  bool rice = false;
  constexpr unsigned bytes =
      static_cast<unsigned>(compression::kNativeSubchunkBytes);
  const auto chunks = (raw_bytes + bytes - 1) / bytes;
  // Read only the fixed header and directory inside the allocation. The host
  // compares the checked extent with the encoder length after the stream fence.
  const bool valid = compression::native_frame_valid(
      packet, stride, raw_bytes, __float_as_uint(bound), rice);
  unsigned length = 0;
  if (valid && lane < chunks)
    length = compression::native_chunk_length(packet, lane, min(bytes, raw_bytes - lane * bytes), rice);
  // Raw chunks reload x. Only the fused path reduces by directory
  // entry, so replace its estimate by the exact moments of (x, x).
  if (Chunked && length == bytes) {
    sum.value[1] = sum.value[0];
    sum.value[4] = sum.value[5] = sum.value[6] = 0.;
  }
  unsigned bad = !valid || (lane < chunks && !length);
  unsigned nonfinite = unsigned(sum.flags[0]);
#pragma unroll
  for (int d = 16; d; d >>= 1) {
#pragma unroll
    for (unsigned k = 0; k < Reduction::kCenteredFields; ++k)
      if (!Chunked || (k != 2 && k != 3)) sum.value[k] += __shfl_xor(sum.value[k], d, 32);
    nonfinite += __shfl_xor(nonfinite, d, 32);
    length += __shfl_xor(length, d, 32);
    bad |= __shfl_xor(bad, d, 32);
  }
  if (!lane) {
    // Chunked encoders accumulate D = <x, q-x> directly. Recover <x,q>
    // once, after replacing raw chunks and combining the whole packet.
    if constexpr (Chunked) {
      sum.value[2] = sum.value[0] + sum.value[5];
      sum.value[3] = sum.value[6];
    }
    sum.flags[0] = nonfinite;
    reports[blockIdx.y] = {sum, bad ? 0u : length + 16u + 2u * chunks};
  }
}

}  // namespace compqsim::backend::hip::native_codec
