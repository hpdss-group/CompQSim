// 电路语义化简(planner 内部):利用初始计算基状态 |0...0> 与门代数关系,
// 在不改变输出复振幅(含全局相位)的前提下消除冗余门。
#pragma once

#include <optional>

#include "compqsim/circuit.hpp"

namespace compqsim {

// 返回化简后的电路;未发生有效化简时返回 std::nullopt,调用方直接复用
// 原电路。化简保持 ops 长度与位置:被消除的门替换为同位置的合法 I 门,
// CX→X / CZ→Z 的转换同样原位替换,因此 barriers/readout/
// orig_index/global_phase 与原电路逐项一致,Planner 的 I 跳过机制直接适用。
//
// 两类规则(均要求可严格证明,无法证明时保留原门):
//   1. 已知状态传播:逐位维护 Zero/One/Unknown,据此消除作用在 |0> 上的
//      对角门、控制位为 0 的 CX、控制位为 1 的 CX(→X)等确定性冗余。
//      RZ 不在此列:其在 |0> 上仍产生全局相位,保留执行。
//   2. P/CX 连续段的异或表达式符号传播:段内每位的当前值表示为段入口
//      基态变量的异或表达式,P 的贡献按表达式收集;仅当出口表达式与入口
//      完全一致且相位贡献按“同一表达式、角度严格相反”逐对抵消时整段消除。
//      禁止浮点容差判断抵消;常量表达式的相位同样须严格抵消。
//
// 前提(内部接口契约):电路已完整通过 validate_circuit()(门参数、全局
// 相位、barrier、readout 均由公共校验负责,本函数不重复校验),且量子比特
// 数在 Planner 可接受范围 [1, 63](core/layout.hpp 的 kMaxQubits;表达式
// 掩码为单机器字正覆盖该范围)。生产入口在调用前以 resolve_plan_config()
// 复用同一位宽检查:validate_circuit() 允许声明远超 63 位的电路,超宽
// 电路由此先返回原规划配置错误,不会进入本函数。位宽不满足前提时本函数
// 返回 nullopt 且不做任何与位宽成正比的分配;其余前提违反行为未定义。
// 本函数是纯 CPU 确定性函数:无设备查询、无通信,各 rank 对相同输入
// 必然得到相同结果。
std::optional<Circuit> simplify_circuit(const Circuit& circuit);

}  // namespace compqsim
