// 各模块共享的基础类型。core 只定义必要的共享类型，
// 不依赖 HIP、MPI 或具体压缩库。
#pragma once

#include <complex>
#include <cstdint>

namespace compqsim {

using QubitIndex = std::uint32_t;
using BlockId = std::uint64_t;
using Amplitude = std::complex<double>;

}  // namespace compqsim
