// Codec：压缩表示与编解码的最小边界（压缩优化方向的扩展位置）。
//
// 第一阶段只声明边界；不设工厂或注册机制，编码选择策略第二阶段引入。
#pragma once

#include <vector>

#include "core/block.hpp"
#include "core/types.hpp"

namespace compqsim {

// 将物化振幅编码进块载荷 / 从块载荷解码回振幅缓冲。
// 块大小、合法 codec 标记与缓冲布局在第二阶段定义；
// 当前调用即抛 std::logic_error。
void encode(const std::vector<Amplitude>& amplitudes, CompressedBlock& block);
void decode(const CompressedBlock& block, std::vector<Amplitude>& amplitudes);

}  // namespace compqsim
