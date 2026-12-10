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
#include "primitives/d_RZE_1.h"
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

static __device__ inline void d_QABS_4(int& csize, byte in [CS], byte out [CS], const float errorbound, const float threshold)
{
  using ftype = float;
  using itype = int;
  const int size = csize / sizeof(ftype);
  const int tid = threadIdx.x;

  const int mantissabits = 23;
  const itype maxbin = 1 << (mantissabits - 1);  // leave 1 bit for sign

  const ftype eb2 = 2 * errorbound;
  const ftype inv_eb2 = 0.5f / errorbound;

  const ftype* const data_f = (ftype*)in;
  itype* const data_i = (itype*)out;

  for (int i = tid; i < size; i += TPB) {
    const ftype orig_f = data_f[i];
    const ftype scaled = orig_f * inv_eb2;
    const itype bin = (itype)roundf(scaled);
    const ftype recon = bin * eb2;

    itype val;
    if ((bin >= maxbin) || (bin <= -maxbin) || (fabsf(orig_f) >= threshold) || (fabsf(orig_f - recon) > errorbound) || (orig_f != orig_f)) {  // last check is to handle NaNs
      val = *((itype*)&orig_f);
    } else {
      val = (bin << 1) ^ (bin >> 31);  // TCMS encoding, 'sign' and 'exponent' fields are zero
    }
    data_i[i] = val;
  }
}

static __device__ inline void d_iQABS_4(int& csize, byte in [CS], byte out [CS], const float errorbound)
{
  using ftype = float;
  using itype = int;
  const int size = csize / sizeof(ftype);
  const int tid = threadIdx.x;

  const int mantissabits = 23;
  const ftype eb2 = 2 * errorbound;

  const itype* const data_i = (itype*)in;
  ftype* const data_f = (ftype*)out;

  for (int i = tid; i < size; i += TPB) {
    itype bin = data_i[i];
    ftype val;
    if ((0 <= bin) && (bin < (1 << mantissabits))) {  // is encoded value
      bin = (bin >> 1) ^ (((bin << 31) >> 31));  // TCMS decoding
      val = bin * eb2;
    } else {
      val = *((ftype*)&bin);
    }
    data_f[i] = val;
  }
}

}  // namespace compqsim::backend::hip::native_codec::detail
