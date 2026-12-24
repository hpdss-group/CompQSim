// 门语义分析(planner 内部):把每个门的操作位分为两类——
//   mixing_qubits:执行该门需要共同访问伙伴振幅的位(必须被工作集覆盖);
//   condition_qubits:仅用于控制条件或对角相位选择的位(可留在工作集内,
//                    也可留作 Outer 条件位由块组取值解释)。
// 表(QuEST localiser 语义):
//   H/X/Y/RX/RY/U3   目标位 mixing;
//   CX               目标位 mixing,控制位 condition;
//   Z/S/SDG/T/TDG/RZ/P/CZ  对角门,无 mixing(全部触位为 condition);
//   SWAP             两位均 mixing(保守:涉及数据搬移,不放宽);
//   I                无触位。
// 输入 op 先经 frontend::check_gate_op(arity/位号规则唯一来源)。
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "compqsim/circuit.hpp"

namespace compqsim {

// 升序去重的 mixing 位集合(全局位号)。
std::vector<std::uint32_t> mixing_qubits(const GateOp& op);

// 升序去重的 condition 位集合(全局位号)。
std::vector<std::uint32_t> condition_qubits(const GateOp& op);

// 触位(mixing ∪ condition),升序去重。
std::vector<std::uint32_t> touched_qubits(const GateOp& op);

// 两个升序去重位集合的并(升序去重);计划生成与生成期验证共用。
std::vector<std::uint32_t> union_sorted(const std::vector<std::uint32_t>& a,
                                        const std::vector<std::uint32_t>& b);

// 单比特对角门在条件位取 0/1 分支时的乘性相位因子(FP64 定义唯一来源,
// 计划生成与生成期验证共用;backend 系数打包仍在 FP32 边界独立转换)。
// lo:RZ 为 e^{-iθ/2},其余对角门为 1;hi:Z/S/SDG/T/TDG/P/RZ 各自的 bit=1 相位。
std::complex<double> diagonal_factor_lo(const GateOp& op);
std::complex<double> diagonal_factor_hi(const GateOp& op);

}  // namespace compqsim
