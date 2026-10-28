// 各模块共享的基础类型。core 只定义必要的共享类型，
// 不依赖 HIP、MPI 或具体压缩库。
#pragma once

#include <complex>
#include <cstdint>

namespace compqsim {

using QubitIndex = std::uint32_t;
using BlockId = std::uint64_t;
// Public/reference precision is independent of production state precision.
using Amplitude = std::complex<double>;
using StateAmplitude = std::complex<float>;
static_assert(sizeof(StateAmplitude) == 8, "FP32 AoS state must occupy 8 bytes");
inline Amplitude promote(StateAmplitude value) noexcept {
  return {static_cast<double>(value.real()), static_cast<double>(value.imag())};
}

}  // namespace compqsim
