// 运行时档测试共享的 Options 工厂:统一显式 device_id=0(驱动级组合
// 不含装配层解析;simulate 路径在 singleton 下等价)。此前三个文件各持
// 一份工厂(make_options/raw_options/hipsz_options),device_id 设置时机
// 已发生漂移。codec 非 raw 时同步设置误差界。
#pragma once

#include <cstddef>
#include <string>

#include "compqsim/options.hpp"

namespace compqsim::test {

inline Options runtime_options(std::size_t b, std::size_t g,
                               const std::string& codec = "raw",
                               double abs_error_bound = 0.0) {
  Options options;
  options.device_id = 0;
  options.codec = codec;
  options.error_control = ErrorControl::kAbsolute;
  options.block_qubits = b;
  options.group_qubits = g;
  if (codec != "raw") {
    options.abs_error_bound = abs_error_bound;
  }
  return options;
}

}  // namespace compqsim::test
