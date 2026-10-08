// 构建期检查的一部分：每个公开头文件必须能独立包含编译。
#include <compqsim/qasm.hpp>

namespace {
void touch() {
  auto* fn = &compqsim::parse_qasm2;
  static_cast<void>(fn);
}
}  // namespace
