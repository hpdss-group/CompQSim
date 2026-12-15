// Executor 契约：稠密门执行的 Host 预处理（GPU-only 生产 + CPU-only 参考）。
//
// 分工：
//   - CPU 只承担 Host 职责：门参数预计算（prepare_gates / PreparedGate）、
//     kernel 提交调度与内存管理；不提供生产级 CPU 态模拟路径。
//   - HIP 执行入口在 src/backend/hip/gate/executor.hpp（HIP 类型不离开该目录）。
//   - 数值正确性由 tests/support/reference_sim.hpp 独立解释器与 MQT 金值保证，
//     与 kernel 不共享索引逻辑。
//
// 执行契约（CPU/HIP 共用）：
//   - PreparedGate 仅由 GatePreparer 和 prepare_scale 生成，调用方不得修改；
//   - check_apply_args 在提交任何 kernel 之前完成整段校验：非法参数不得
//     导致前段门已执行；提交或运行失败后状态可能部分更新，不提供回滚；
//   - count == 0 时直接返回，不做 dim/指针校验；
//   - 位号检查先于一切移位；单比特门未用的 q1/mask1/coeff 槽保持 0，不校验。
//
// 伙伴封闭性：传入的稠密工作集必须对每个门所需的振幅伙伴封闭
// （如 H(local3) 的两半振幅必须同时物化）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compqsim/circuit.hpp"

namespace compqsim {

// 固定大小 POD：门类型、作用位（CX/CZ: q0=control, q1=target；SWAP: q0=a,
// q1=b；单比特门只用 q0）与预计算系数。coeff 布局由下方具名访问器唯一定义，
// CPU/HIP 两端禁止裸下标解释。参数预计算保留 double，写入 coeff 时
// 舍入为 FP32；设备门系数与门算术均为 float。
struct PreparedGate {
  GateType type = GateType::I;
  // An outer selector can specialize an operation to a scalar times I.
  // In this case coeff[0:2] is the FP32 factor and there is no target.
  bool workspace_scale = false;
  std::uint32_t q0 = 0;
  std::uint32_t q1 = 0;
  std::uint64_t mask0 = 0;  // 1 << q0
  std::uint64_t mask1 = 0;  // 1 << q1（单比特门保持 0）
  float coeff[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

// U3 通用 2x2 复矩阵（re/im 交错：coeff[2*(2*r+c)] 为实部、+1 为虚部）。
inline float coeff_matrix_re(const PreparedGate& g, unsigned r, unsigned c) {
  return g.coeff[2 * (2 * r + c)];
}
inline float coeff_matrix_im(const PreparedGate& g, unsigned r, unsigned c) {
  return g.coeff[2 * (2 * r + c) + 1];
}
// H/RX/RY 半角系数：half_c = cos(θ/2)，half_s = sin(θ/2)（H 固定 half_c = 1/√2，
// half_s 未用为 0）。
inline float coeff_half_c(const PreparedGate& g) { return g.coeff[0]; }
inline float coeff_half_s(const PreparedGate& g) { return g.coeff[1]; }
// 相位族（Z/S/SDG/T/TDG/P）乘性因子，作用于目标位为 1 的振幅。
inline float coeff_phase_re(const PreparedGate& g) { return g.coeff[0]; }
inline float coeff_phase_im(const PreparedGate& g) { return g.coeff[1]; }
// RZ 两分支因子：bit=0 乘 lo，bit=1 乘 hi。
inline float coeff_phase_lo_re(const PreparedGate& g) { return g.coeff[0]; }
inline float coeff_phase_lo_im(const PreparedGate& g) { return g.coeff[1]; }
inline float coeff_phase_hi_re(const PreparedGate& g) { return g.coeff[2]; }
inline float coeff_phase_hi_im(const PreparedGate& g) { return g.coeff[3]; }

inline PreparedGate prepare_scale(double real, double imag) {
  PreparedGate result;
  result.workspace_scale = true;
  result.coeff[0] = static_cast<float>(real);
  result.coeff[1] = static_cast<float>(imag);
  return result;
}

// Host 预计算：每个 op 先经 frontend::check_gate_op（枚举/arity/参数/位号/
// 双位互异的唯一规则来源），再预计算掩码与系数；I 门剔除。
// num_local_qubits >= 64 抛 std::invalid_argument（掩码移位安全前提）。
class GatePreparer {
 public:
  explicit GatePreparer(std::uint32_t width);
  void append(std::vector<PreparedGate>& out, const GateOp& op) const;

 private:
  std::uint32_t width_;
};

std::vector<PreparedGate> prepare_gates(const std::vector<GateOp>& gates,
                                        std::uint32_t num_local_qubits);

// apply 前置校验（HIP 执行入口在提交任何 kernel 之前整体调用）。
// count == 0 直接返回；否则要求 amps/gates 非空、dim 为 2 的幂且
// dim * sizeof(float2) 不溢出，并逐门校验（仅该门使用的字段）：
// q < 64、mask == (1 << q)、mask < dim，双位门另验 q0 != q1；除工作区缩放外，含 I 判非法。
// 违例抛 std::invalid_argument。
void check_apply_args(const void* amps, std::size_t dim, const PreparedGate* gates,
                      std::size_t count);

}  // namespace compqsim
