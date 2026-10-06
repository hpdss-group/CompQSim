// 构建期检查的一部分：每个公开头文件必须能独立包含编译。
#include <compqsim/circuit.hpp>

namespace {
void touch() { static_cast<void>(sizeof(compqsim::Circuit)); }
}  // namespace
