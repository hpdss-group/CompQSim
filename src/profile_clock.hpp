// 计时工具(三类计时,不得混用):
//   1. 常驻统计:RunStats 中恒记录字段(codec 编解码耗时、阶段时长等)——
//      直接 steady_clock,不经本文件(本文件关时恒 0 会改变正式构建结果);
//   2. 可关闭诊断计时:本文件的 profile_now/ms_since,profiling 关时零
//      时钟读取、零累积(诊断字段在关时保持未采集,不以 0 冒充实测);
//   3. CLI 墙钟:仅 apps/ 进程计时,不进库内统计。
// 正式构建(!kProfiling)中本文件两函数都不含时钟调用 —— 起点恒为 epoch、
// 耗时恒为 0,提交路径零计时开销(计时起点与累计同样受开关控制,不以
// [[maybe_unused]] 冒充关闭)。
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
