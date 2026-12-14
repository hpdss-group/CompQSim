/*
This file is part of the LC framework for synthesizing high-speed parallel lossless and error-bounded lossy data compression and decompression algorithms for CPUs and GPUs.

BSD 3-Clause License

Copyright (c) 2021-2024, Noushin Azami, Alex Fallin, Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, and Martin Burtscher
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


#ifndef repetition_elimination_device
#define repetition_elimination_device


// The smaller RZE levels carry one byte symbol per active thread.
static __device__ inline bool d_REencode1wordperthread(const byte* in, int insize, byte* dataout,
                                                       int& datasize, byte* bmout, int* temp_w)
{
  static_assert(WS == 32);
  constexpr int warps = TPB / WS;
  const int tid = threadIdx.x;
  const int warp = tid / WS;
  const int lane = tid % WS;
  const bool active = tid < insize;
  const byte prev = active && tid != 0 ? in[tid - 1] : 0;
  const byte value = active ? in[tid] : 0;
  const bool changed = active && value != prev;
  const unsigned bitmap = pfpl_ballot_sync(~0u, changed);
  const int count = __popc(bitmap);
  if (active && lane % 8 == 0) bmout[tid / 8] = bitmap >> lane;
  if (lane == 0) temp_w[warp] = count;
  __syncthreads();

  int sum = 0;
  if (warp == 0) {
    if (lane < warps) sum = temp_w[lane];
    for (int stride = 1; stride < warps; stride *= 2) {
      const int prior = pfpl_shfl_up_sync(~0u, sum, stride);
      if (lane >= stride) sum += prior;
    }
    temp_w[lane] = sum;
  }
  if (__syncthreads_or(sum > datasize)) return false;

  if (changed) {
    const unsigned lower_lanes = (1u << lane) - 1;
    const int position = temp_w[warp] - count + __popc(bitmap & lower_lanes);
    dataout[position] = value;
  }
  datasize = temp_w[warps - 1];
  return true;
}

static __device__ inline bool d_REencode2048(const byte* in, byte* dataout,
                                            int& datasize, byte* bmout, int* temp_w)
{
  static_assert(TPB * 4 == 2048 && WS == 32);
  const int tid = threadIdx.x;
  const int warp = tid / WS;
  const int lane = tid % WS;
  constexpr int warps = TPB / WS;

  const int offset = tid * 4;
  const byte prev = offset == 0 ? 0 : in[offset - 1];
  const byte val1 = in[offset];
  const byte val2 = in[offset + 1];
  const byte val3 = in[offset + 2];
  const byte val4 = in[offset + 3];
  const bool changed1 = val1 != prev;
  const bool changed2 = val2 != val1;
  const bool changed3 = val3 != val2;
  const bool changed4 = val4 != val3;
  const auto bm1 = pfpl_ballot_sync(~0u, changed1);
  const auto bm2 = pfpl_ballot_sync(~0u, changed2);
  const auto bm3 = pfpl_ballot_sync(~0u, changed3);
  const auto bm4 = pfpl_ballot_sync(~0u, changed4);
  const int cnt = __popc(bm1) + __popc(bm2) + __popc(bm3) + __popc(bm4);

  // Adjacent lanes own the low and high nibbles of one bitmap byte.
  const unsigned nibble = unsigned(changed1) | (unsigned(changed2) << 1) |
                          (unsigned(changed3) << 2) | (unsigned(changed4) << 3);
  const unsigned neighbor = pfpl_shfl_xor_sync(~0u, nibble, 1);
  if ((lane & 1) == 0) bmout[tid / 2] = byte(nibble | (neighbor << 4));
  if (lane == 0) temp_w[warp] = cnt;
  __syncthreads();

  int sum = 0;
  if (warp == 0) {
    if (lane < warps) sum = temp_w[lane];
    for (int i = 1; i < warps; i *= 2) {
      const int tmp = pfpl_shfl_up_sync(~0u, sum, i);
      if (lane >= i) sum += tmp;
    }
    temp_w[lane] = sum;
  }
  if (__syncthreads_or(sum > datasize)) return false;

  const unsigned lower_lanes = (1u << lane) - 1;
  int loc = temp_w[warp] - cnt + __popc(bm1 & lower_lanes) + __popc(bm2 & lower_lanes) +
            __popc(bm3 & lower_lanes) + __popc(bm4 & lower_lanes);
  if (changed1) dataout[loc++] = val1;
  if (changed2) dataout[loc++] = val2;
  if (changed3) dataout[loc++] = val3;
  if (changed4) dataout[loc] = val4;

  datasize = temp_w[warps - 1];
  return true;
}

static __device__ inline void d_REdecode1wordperthread(int decsize, const byte* datain,
                                                       const byte* bmin, byte* out, int* temp_w)
{
  static_assert(WS == 32);
  constexpr int warps = TPB / WS;
  const int tid = threadIdx.x;
  const int warp = tid / WS;
  const int lane = tid % WS;
  const bool active = tid < decsize;
  const bool changed = active && ((bmin[tid / 8] >> (tid % 8)) & 1);
  const unsigned bitmap = pfpl_ballot_sync(~0u, changed);
  const int count = __popc(bitmap);
  if (lane == 0) temp_w[warp] = count;
  __syncthreads();

  int sum = 0;
  if (warp == 0) {
    if (lane < warps) sum = temp_w[lane];
    for (int stride = 1; stride < warps; stride *= 2) {
      const int prior = pfpl_shfl_up_sync(~0u, sum, stride);
      if (lane >= stride) sum += prior;
    }
    temp_w[lane] = sum;
  }
  __syncthreads();

  if (active) {
    const unsigned lower_lanes = (1u << lane) - 1;
    const int position = temp_w[warp] - count + __popc(bitmap & lower_lanes) - !changed;
    out[tid] = position < 0 ? 0 : datain[position];
  }
}

template <typename T>
static __device__ inline void d_REdecode4wordsperthread_from_end(const int decsize, const T* const data_end, const T* const bmin, T* const out, int* const temp_w)
{
  const byte* const bmin_b = (byte*)bmin;
  const int tid = threadIdx.x;
  const int subWS = 32;
  const int subwarps = TPB / subWS;
  const int subwarp = tid / subWS;
  const int sublane = tid % subWS;
  const int warp = tid / WS;
  const int lane = tid % WS;

  // read bitmap and count non-repeating values
  const int tid1 = tid * 4;
  const int tid2 = tid1 + 1;
  const int tid3 = tid2 + 1;
  const int tid4 = tid3 + 1;
  const bool active1 = (tid1 < decsize);
  const bool active2 = (tid2 < decsize);
  const bool active3 = (tid3 < decsize);
  const bool active4 = (tid4 < decsize);
  const byte b = active1 ? (bmin_b[tid1 / 8] >> (tid1 % 8)) : 0;
  const bool havenonrepval1 = (active1 && (b & 1));
  const bool havenonrepval2 = (active2 && (b & 2));
  const bool havenonrepval3 = (active3 && (b & 4));
  const bool havenonrepval4 = (active4 && (b & 8));
  const int bm1 = pfpl_ballot_sync(~0, havenonrepval1);
  const int bm2 = pfpl_ballot_sync(~0, havenonrepval2);
  const int bm3 = pfpl_ballot_sync(~0, havenonrepval3);
  const int bm4 = pfpl_ballot_sync(~0, havenonrepval4);
  const int cnt = __popc(bm1) + __popc(bm2) + __popc(bm3) + __popc(bm4);
  if (sublane == 0) temp_w[subwarp] = cnt;
  __syncthreads();

  // compute prefix sum
  int sum = 0;
  if (warp == 0) {
    if (lane < subwarps) sum = temp_w[lane];
    for (int i = 1; i < subwarps; i *= 2) {
      const int tmp = pfpl_shfl_up_sync(~0, sum, i);
      if (lane >= i) sum += tmp;
    }
    temp_w[lane] = sum;
  }
  __syncthreads();

  // The last inclusive prefix is the length of the packed literals.
  const T* const datain = data_end - temp_w[subwarps - 1];
  const unsigned lower_lanes = (1u << sublane) - 1;
  const int common = temp_w[subwarp] - cnt + __popc(bm1 & lower_lanes) + __popc(bm2 & lower_lanes) +
                     __popc(bm3 & lower_lanes) + __popc(bm4 & lower_lanes);
  const int loc1 = common - (havenonrepval1 ^ 1);
  const int loc2 = common + havenonrepval1 - (havenonrepval2 ^ 1);
  const int loc3 = common + havenonrepval1 + havenonrepval2 - (havenonrepval3 ^ 1);
  const int loc4 = common + havenonrepval1 + havenonrepval2 + havenonrepval3 - (havenonrepval4 ^ 1);
  if (active1) out[tid1] = (loc1 < 0) ? 0 : datain[loc1];
  if (active2) out[tid2] = (loc2 < 0) ? 0 : datain[loc2];
  if (active3) out[tid3] = (loc3 < 0) ? 0 : datain[loc3];
  if (active4) out[tid4] = (loc4 < 0) ? 0 : datain[loc4];
}

#endif
