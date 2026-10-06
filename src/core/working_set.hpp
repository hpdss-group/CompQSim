// WorkingSet：从压缩块临时物化出的计算数据，与持久压缩态分离。
//
// 生命周期由 Runtime 管理（物化 → 计算 → 编码写回，第二阶段实现）。
// 缓冲布局、块顺序与局部索引规则届时按执行需求定义，允许修订本结构。
#pragma once

#include <vector>

#include "core/types.hpp"

namespace compqsim {

struct WorkingSet {
  std::vector<BlockId> blocks;    // 参与物化的块身份（顺序语义第二阶段定义）
  std::vector<Amplitude> buffer;  // 物化出的稠密振幅
};

}  // namespace compqsim
