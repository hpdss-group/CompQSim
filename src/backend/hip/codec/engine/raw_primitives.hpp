#pragma once

#include <hip/hip_runtime.h>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace compqsim::backend::hip::native_codec::detail {
using byte = unsigned char;
inline constexpr int CS = 16384;
inline constexpr int TPB = 512;

// The imported BIT/RZE code uses logical 32-lane warps on DCU wave64.
#pragma push_macro("WS")
#pragma push_macro("assert")
#pragma push_macro("__trap")
#undef WS
#undef assert
#define WS 32
#define assert(...) static_cast<void>(0)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
#undef __trap
#define __trap() abort()
#endif
#include "primitives/hip_warp32.h"
#include "primitives/prefix_sum.h"
#include "primitives/d_BIT_4.h"
#include "primitives/d_RZE.h"
#pragma pop_macro("__trap")
#pragma pop_macro("assert")
#pragma pop_macro("WS")

/*
This file is part of the LC framework for synthesizing high-speed parallel lossless and error-bounded lossy data compression and decompression algorithms for CPUs and GPUs.

BSD 3-Clause License

Copyright (c) 2021-2025, Noushin Azami, Alex Fallin, Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, and Martin Burtscher
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

URL: The latest version of this code is available at https://github.com/burtscher/LC-framework.

Sponsor: This code is based upon work supported by the U.S. Department of Energy, Office of Science, Office of Advanced Scientific Research (ASCR), under contract DE-SC0022223.
*/

// Used by both staged quantization and direct bit-plane transposition.
// Check the range in floating point before converting infinities or large values.
static __device__ inline unsigned qabs_label(float x, float inv, float step,
                                             float bound) {
  const float rounded = roundf(x * inv);
  if (!(fabsf(rounded) < float(1u << 22)) ||
      fabsf(x - rounded * step) > bound)
    return __float_as_uint(x);
  const int k = int(rounded);
  return (unsigned(k) << 1) ^ (k < 0 ? ~0u : 0u);
}

static __device__ inline void d_QABS_4(int csize, const byte in [CS], byte out [CS], const float errorbound)
{
  const auto* input = reinterpret_cast<const float*>(in);
  auto* words = reinterpret_cast<unsigned*>(out);
  for (int i = threadIdx.x; i < int(csize / sizeof(float)); i += TPB)
    words[i] = qabs_label(input[i], .5f / errorbound, 2 * errorbound, errorbound);
}

}  // namespace compqsim::backend::hip::native_codec::detail
