#pragma once

#include <cstddef>

namespace compqsim::test {

// FP32 状态的独立执行预算；FP64 reference/oracle 仍使用上面的严格默认值。
// 阈值在设备验证前固定，不依据观测误差放宽。
struct Fp32Tolerance {
  double atol;
  double rtol;
  double l2;
};
inline constexpr Fp32Tolerance kFp32Short{1e-6, 1e-5, 1e-5};
inline constexpr Fp32Tolerance kFp32Long{1e-5, 1e-4, 1e-4};

inline constexpr Fp32Tolerance fp32_tolerance(std::size_t gate_count) {
  return gate_count <= 32 ? kFp32Short : kFp32Long;
}

}  // namespace compqsim::test
