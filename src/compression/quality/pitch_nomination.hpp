// Dither pitch 提名的共享二阶矩公式(唯一定义):
// 理想连续抖动下半步 h 的二阶矩上界 sum(e_i^2) 期望 K*h^2/3、方差
// 4*K*h^4/45;提名含单侧 5% 二阶矩余量,归一到 support 后为
// support/3 + sqrt(19*4*support/45)。此前 PlanarCodec 提名两处、
// NativeStructureCodec Real 提名、Real 路由 pitch 四处逐行复制。
#pragma once

#include <cmath>

namespace compqsim::compression {

inline long double dither_second_moment(long double support) {
  return support / 3.L + std::sqrt(19.L * 4.L * support / 45.L);
}

}  // namespace compqsim::compression
