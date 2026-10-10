// FNV-1a 稳定哈希(单一定义;计划指纹、设备物理标识、查询参数摘要共用)。
// 数值按规范位模式哈希:-0.0 归一为 +0.0,NaN 统一(合法配置不含 NaN)。
// 哈希输入只来自进程内确定性数据,不跨进程比对中间状态。
#pragma once

#include <cmath>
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
  void u32(std::uint32_t v) { bytes(&v, sizeof(v)); }
  void u64(std::uint64_t v) { bytes(&v, sizeof(v)); }
  void f64(double v) {
    if (v == 0.0) v = 0.0;  // -0.0 归一
    if (std::isnan(v)) v = std::nan("");
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    u64(bits);
  }
};

}  // namespace detail
}  // namespace compqsim
