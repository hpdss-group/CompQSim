// SimulationResult：运行结果边界。
//
// 第一阶段只声明边界，不提供查询能力。第二阶段按已确认的契约填充：
//   - 计算基概率（单个 / 区间）
//   - Pauli-Z 串期望值
//   - 振幅读取
//   - 运行统计（物化块数、编码字节数、搬运字节数、耗时等）
#pragma once

namespace compqsim {

struct SimulationResult {
  // 第二阶段填充。
};

}  // namespace compqsim
