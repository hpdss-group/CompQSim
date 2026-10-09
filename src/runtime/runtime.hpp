// Runtime:执行主线的组织者——资源生命周期、初始化协调、执行顺序、
// 失败边界与统计。不负责门索引算法(Executor)与压缩算法(Codec)。
//
// simulate() 主流程(先规划后分配,单上下文贯穿):
//   校验并解析配置 → 规划(生成期验证;单门不可容纳此时报错)
//   → 创建上下文并检查预算 → 流式初始化 → 执行 → 构造结果。
#pragma once

#include "backend/execution_context.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

// 逐块流式初始化:纯数据块(块 0 = |0..0>,其余全零)→ 统一 Codec 编码
// → 插入 CompressedState。Raw 恒等编码零设备操作(Host 直接构造字节);
// hipSZ 编码经上下文设备路径(与执行共用同一上下文,单一资源流程)。
// 任何时刻 Host 都不持有完整稠密态(每块临时缓冲 ≤ 单块)。
CompressedState initialize_state(const StateLayout& layout, const Options& options,
                                 ExecutionContext& context);

// 执行计划:逐 Stage(逻辑执行边界,首版每组计算后立即编码写回)逐块组
// 完成统一流程。新载荷就绪并校验之前不覆盖旧载荷;任一步失败 ⇒ 本次
// 模拟抛出,不返回貌似完整的结果;已完成块组可能已写回,不承诺回滚。
// 入口先做执行前验证(validate_plan_for_execute)。
void execute(const ExecutionPlan& plan, CompressedState& state, const Options& options,
             ExecutionContext& context);

}  // namespace compqsim
