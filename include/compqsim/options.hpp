// Options：运行配置。第一阶段只固定后端选择；
// block_qubits、codec 等字段待第二阶段有真实语义后再加入。
#pragma once

#include <string>

namespace compqsim {

struct Options {
  std::string backend = "cpu";  // "cpu" 或 "hip"
  int device_id = 0;

  // 校验配置；非法时抛 std::invalid_argument。
  void validate() const;
};

}  // namespace compqsim
