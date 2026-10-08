// Circuit：前端的统一输出。只记录“对哪些 qubit 做了什么操作”，
// 不包含设备、压缩或调度信息；压缩态引擎只依赖本类型。
//
// 两个前端都产出 Circuit：
//   - 程序化构造：compqsim::CircuitBuilder（compqsim/circuit_builder.hpp）
//   - 文件读取：OpenQASM 2 子集读取器（compqsim/qasm.hpp）
//
// 语义契约（17 门集合、相位、位序、barrier、readout）固定在
// docs/decisions/0001-frontend-circuit-contract.md。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace compqsim {

// 17 门规范集。RX/RY/RZ 使用 params[0] 为旋转角（弧度），
// P 使用 params[0] 为相位（弧度），U3 使用 params[0..2] = (theta, phi, lambda)，
// 其余门不使用参数（未用参数槽保持 0）。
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
  SWAP,  // qubits = {a, b}；语义门，分解为 CX 或映射处理属后续 lowering
  I,
  SDG,
  TDG,
  P,
  U3,
};

// 单个已记录的操作。
struct GateOp {
  GateType type{};
  std::vector<std::uint32_t> qubits;  // 涉及的 qubit，语义按门类型解释
  double params[3] = {0.0, 0.0, 0.0};
};

// barrier：作用在某条门序列位置之前的重排边界。
// before_op_index ∈ [0, ops.size()]，含义是“该索引处的门执行之前”，
// ops.size() 表示电路末尾。barriers 按 before_op_index 非递减排列，
// qubits 为严格递增的规范化形式（去重后升序）。
// barrier 不进入 GateOp，不交给 gate kernel，不触发物化或压缩。
struct Barrier {
  std::size_t before_op_index = 0;
  std::vector<std::uint32_t> qubits;
};

// 末尾测量的一条有序赋值：把 qubit 读到 clbit。
// readout 是有序赋值序列：同一 qubit 可读到多个经典位，同一经典位也可被
// 后续赋值覆盖，均按出现顺序保留，不得排序或去重。
struct Readout {
  std::uint32_t qubit = 0;
  std::uint32_t clbit = 0;
};

// 量子电路 = qubit 数 + 有序操作序列 + 经典位与读出元数据。
// num_clbits 来自 creg 声明总和，不由测量次数推断；global_phase 仅由
// 程序化构造或适配器设置（OpenQASM 2 无法表达整条电路的全局相位）。
struct Circuit {
  std::size_t num_qubits = 0;
  std::vector<GateOp> ops;
  std::size_t num_clbits = 0;
  double global_phase = 0.0;
  std::vector<Barrier> barriers;
  std::vector<Readout> readout;
};

}  // namespace compqsim
