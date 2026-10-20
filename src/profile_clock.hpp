// 计时工具:执行路径的全部主机时钟读取经此文件。正式构建
//(!kProfiling)中两个函数都不含时钟调用 —— 起点恒为 epoch、耗时恒为 0,
//提交路径零计时开销(计时起点与累计同样受开关控制,不以 [[maybe_unused]]
// 冒充关闭)。
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>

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

namespace compqsim {

// 单次提交区间计时的合理性上界:合法提交段(含 staging 的 16MiB 级
// host memcpy)远低于此。本机统计构建曾观测到环境性时钟异常 —— 整函
// 数计时在无逐点观测时膨胀 4 个量级、加观测点后恢复正常,机理未定
//(单核绑核与最小 HIP 复现均排除常见假说);超界值按异常截断并计数,
// 不让它静默污染 host_submit_ms。
// 复查条件(临时防线,不是常设机制):任何构建若出现截断日志(计数
// 非零),必须在该环境定位时钟异常根因后修复或上报,不得依赖截断长
// 期运行;根因消除后移除本截断与 kSubmitSpanClampMs。
inline constexpr double kSubmitSpanClampMs = 50.0;

inline double submit_span_ms(std::chrono::steady_clock::time_point t0) {
  if constexpr (kProfiling) {
    const double d = ms_since(t0);
    if (d <= kSubmitSpanClampMs) {
      return d;
    }
    static std::atomic<unsigned> anomalies{0};
    const unsigned n = anomalies.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1 || n == 1000 || n == 1000000) {
      std::fprintf(stderr,
                   "[profile] submit 计时超界截断(时钟异常): 第 %u 次, 值 %.1f ms\n",
                   n, d);
    }
    return kSubmitSpanClampMs;
  }
  return 0.0;
}

}  // namespace compqsim
