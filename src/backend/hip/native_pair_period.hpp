#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

#include "compression/native_packet.hpp"

namespace compq_pair {
namespace detail {

constexpr unsigned kPeriodThreads = 128;
constexpr unsigned kSpinors = compqsim::compression::kPairSpinors;

template <class SpinorCode>
__global__ void spinor_periods(const SpinorCode* spinors, std::uint16_t* periods) {
  static_assert(sizeof(SpinorCode) == sizeof(std::uint32_t));
  __shared__ std::uint32_t words[kSpinors];
  __shared__ unsigned required[kPeriodThreads];

  const unsigned lane = threadIdx.x;
  const auto* input = spinors + std::size_t(blockIdx.x) * kSpinors;
  for (unsigned i = lane; i < kSpinors; i += kPeriodThreads) {
    const auto code = input[i];
    words[i] = std::uint32_t(code.pitch) | (std::uint32_t(code.turn) << 16);
  }
  __syncthreads();

  // A pattern has period 2^p exactly if flipping any index bit p or
  // higher preserves every word. A mismatch at a bit requires that bit
  // to be included in the stored period.
  unsigned period = 1;
  for (unsigned bit = kSpinors / 2; bit >= period; bit /= 2) {
    for (unsigned i = lane; i < kSpinors; i += kPeriodThreads) {
      if (words[i] != words[i ^ bit]) {
        period = 2 * bit;
        break;
      }
    }
  }
  required[lane] = period;
  __syncthreads();
  for (unsigned width = kPeriodThreads / 2; width; width /= 2) {
    if (lane < width && required[lane] < required[lane + width])
      required[lane] = required[lane + width];
    __syncthreads();
  }
  if (!lane) periods[blockIdx.x] = static_cast<std::uint16_t>(required[0]);
}

}  // namespace detail

template <class SpinorCode>
void launch_spinor_periods(const SpinorCode* spinors, unsigned blocks, std::uint16_t* periods,
                           hipStream_t stream) {
  if (!blocks) return;
  hipLaunchKernelGGL(detail::spinor_periods<SpinorCode>, dim3(blocks), dim3(detail::kPeriodThreads),
                     0, stream, spinors, periods);
}

}  // namespace compq_pair
