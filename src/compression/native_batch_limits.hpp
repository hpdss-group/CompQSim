// Native 批次宽度上限(HIP-free 共享常量):PlanarCodec 的批次几何与
// 纯主机批宽选择共用同一数值,选择器不再为一个常量拉入 HIP 编解码头。
#pragma once

#include <cstddef>

namespace compqsim::compression {

// Plan the group layout at the base width. Double it only out of spare room.
inline constexpr std::size_t kBaseBatchBlocks = 32;
inline constexpr std::size_t kNativeBatchBlocks = 2 * kBaseBatchBlocks;

}  // namespace compqsim::compression
