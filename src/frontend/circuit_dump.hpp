// 电路可读化辅助（src/frontend/ 内部）：CLI 与测试共用的 summary 与
// dump 明细格式化。门用枚举规范名（不是 QASM 源名），参数用 %.17g 的
// double 足够精度；输入须是已通过 validate_circuit 的电路。
#pragma once

#include <string>

#include "compqsim/circuit.hpp"

namespace compqsim::frontend {

// 摘要块：qubits/clbits/global_phase/ops/门分类计数/barriers/readouts。
std::string format_circuit_summary(const Circuit& circuit);

// 明细块：逐 op（索引、规范名、qubits、params）、按位置插入的 barrier、
// 末尾 readout 映射。--dump-circuit = 摘要 + 明细。
std::string format_circuit_dump_detail(const Circuit& circuit);

}  // namespace compqsim::frontend
