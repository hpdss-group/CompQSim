// Circuit：前端的统一输出。只记录“对哪些 qubit 做了什么操作”，
// 不包含设备、压缩或调度信息；压缩态引擎只依赖本类型。
//
// 两个前端都产出 Circuit：
//   - 程序化构造：compqsim::CircuitBuilder（compqsim/circuit_builder.hpp）
//   - 文件读取：OpenQASM 2 子集读取器（第二阶段提供）
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace compqsim {

// 已确认的门集合。执行语义（矩阵定义与作用规则）在第二阶段实现；
// RX/RY/RZ 使用 params[0] 为旋转角（弧度），其余门不使用参数。
enum class GateType : std::uint8_t {
  X,
  Y,
  Z,
  H,
  S,
  T,
  RX,
  RY,
  RZ,
  CX,    // qubits = {control, target}
  CZ,    // qubits = {control, target}
  SWAP,  // qubits = {a, b}；构建期分解为三个 CX（第二阶段实现）
};

// 单个已记录的操作。
struct GateOp {
  GateType type{};
  std::vector<std::uint32_t> qubits;  // 涉及的 qubit，语义按门类型解释
  double params[3] = {0.0, 0.0, 0.0};
};

// 量子电路 = qubit 数 + 有序操作序列。
struct Circuit {
  std::size_t num_qubits = 0;
  std::vector<GateOp> ops;
};

}  // namespace compqsim
