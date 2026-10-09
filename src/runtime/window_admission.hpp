// 窗口准入纯逻辑(ADR 0008 §6)。local_max 的定义:当前候选组序列中,
// 本 rank 能容纳的最长前缀长度 —— “容纳”指该前缀内所有组对本 rank 的
// 最坏 Host 字节需求(发送打包 + 接收 + 新输出暂存)累计 ≤ 预算;
// 是“容纳”而非“执行”:窗口内的组不论由谁执行,本 rank 作为 owner 都要
// 出发送/接收/暂存对价。全局窗口大小 = Allreduce(MIN)(驱动层完成)。
// 纯函数、可单测;返回 0 表示单组都放不下(驱动在安全点全体报错)。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace compqsim {

// 单个候选组对本 rank 的最坏 Host 字节需求(上界;由驱动按容量上界公式
// 与本 rank 在该组中的角色计算)。
struct GroupFootprint {
  std::uint64_t local_io_bytes = 0;
};

// 返回前缀长度 prefix ∈ [0, cand.size()],使 Σ_{i<prefix} 需求 ≤ 预算
// 的最大值(budget == 0 视为不限,cand 为空返回 0)。
std::size_t longest_admissible_prefix(const std::vector<GroupFootprint>& cand,
                                      std::uint64_t budget_bytes);

}  // namespace compqsim
