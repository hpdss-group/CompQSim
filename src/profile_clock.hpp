// 计时工具(ADR 0009):执行路径的全部主机时钟读取经此文件。正式构建
//(!kProfiling)中两个函数都不含时钟调用 —— 起点恒为 epoch、耗时恒为 0,
//提交路径零计时开销(计时起点与累计同样受开关控制,不以 [[maybe_unused]]
// 冒充关闭)。
#pragma once

#include <chrono>

#include "build_config.hpp"

namespace compqsim {

inline std::chrono::steady_clock::time_point profile_now() {
  if constexpr (kProfiling) {
    return std::chrono::steady_clock::now();
  }
  return {};
}

inline double ms_since(std::chrono::steady_clock::time_point t0) {
  if constexpr (kProfiling) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  }
  return 0.0;
}

}  // namespace compqsim
