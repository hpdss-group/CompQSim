// FNV-1a 稳定哈希(单一定义;计划指纹、设备物理标识、查询参数摘要、
// 启动环境摘要共用)。数值按小端字节序逐字节哈希,与机器端序无关,
// 跨 rank 比较摘要在任何平台一致。NaN 统一(合法配置不含 NaN)。
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace compqsim {
namespace detail {

struct Fnv1a {
  std::uint64_t state = 0xCBF29CE484222325ULL;
  void byte(std::uint8_t b) {
    state ^= b;
    state *= 0x100000001B3ULL;
  }
  void bytes(const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) byte(p[i]);
  }
  void u32(std::uint32_t v) {
    for (int i = 0; i < 4; ++i)
      byte(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
  }
  void u64(std::uint64_t v) {
    for (int i = 0; i < 8; ++i)
      byte(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
  }
  void f64(double v) {
    if (v == 0.0) v = 0.0;  // -0.0 归一为 +0.0
    if (std::isnan(v)) v = std::nan("");
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    u64(bits);
  }
};

}  // namespace detail
}  // namespace compqsim
