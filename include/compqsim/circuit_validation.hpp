// 公共电路校验：覆盖 Builder、QASM 读取器与用户直接构造的 Circuit，
// 也在未来 simulate 入口复用。逐门检查复用内部 gate_catalog 的单操作
// 检查（追加时已逐门调用过），本函数补充电路级元数据规则，只在最终
// 边界运行一次，避免大电路构建退化为平方复杂度。
//
// 非法值抛 std::invalid_argument，消息前缀 "compqsim: "。
#pragma once

#include "compqsim/circuit.hpp"

namespace compqsim {

void validate_circuit(const Circuit& circuit);

}  // namespace compqsim
