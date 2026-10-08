// 构建期检查的一部分：每个公开头文件必须能独立包含编译。
#include <compqsim/circuit_validation.hpp>

namespace {
void touch() {
  auto* fn = &compqsim::validate_circuit;
  static_cast<void>(fn);
}
}  // namespace
