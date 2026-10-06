// ExecutionPlan：Planner 的输出、Runtime 的输入。
//
// Segment 的初步形态（块集合 + 操作序列）为第二阶段的分段策略预留；
// 块布局、操作在工作集内的局部表示与枚举方式届时确定，允许修订。
#pragma once

#include <vector>

#include "compqsim/circuit.hpp"
#include "core/types.hpp"

namespace compqsim {

// 物化为一个 WorkingSet 的块 + 在该工作集内执行的操作。
struct Segment {
  std::vector<BlockId> blocks;
  std::vector<GateOp> gates;
};

struct ExecutionPlan {
  std::vector<Segment> segments;
};

}  // namespace compqsim
