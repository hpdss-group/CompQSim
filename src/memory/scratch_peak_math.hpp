// HipDeviceAllocator 工作区扩容峰值的纯主机数学(HIP-free):
// meta 环容量公式与 staging 峰值公式的唯一定义,供设备实现与 CPU
// 单测共用(此前藏于 HIP TU 匿名命名空间,紧预算分片路径无单测覆盖)。
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "memory/device_allocator.hpp"

namespace compqsim::memory {

inline constexpr std::size_t kMetaMaxCapBytes = std::size_t{16} << 20;  // 16 MiB

inline std::size_t scratch_align16(std::size_t n) { return (n + 15) & ~std::size_t{15}; }

// 扩容与峰值查询的唯一计算公式:返回 0 表示无需新分配(含回绕到环首复用)。
// Rewind-aware:分配侧在切片装不下尾部时先同步回绕,故能装入空环的
// 切片恒不需要扩容——报价须同式,否则高估增长并与分配分叉。
inline std::size_t next_meta_capacity_for(std::size_t cap_bytes, std::size_t meta_bytes) {
  if (meta_bytes == 0) return 0;
  const std::size_t aligned = scratch_align16(meta_bytes);
  if (aligned <= cap_bytes) return 0;
  const std::size_t desired =
      std::min(kMetaMaxCapBytes, std::max({aligned, cap_bytes * 2, std::size_t{16384}}));
  return std::max({desired, aligned, std::size_t{4096}});
}

// staging 工作区增长峰值:按需容量计价,设备/ pinned 两侧独立增长。
inline ScratchPeak staging_growth_peak_for(std::uint64_t bytes, std::uint64_t device_cap,
                                           std::uint64_t host_cap, std::uint64_t staging_cap) {
  const std::uint64_t effective = std::min(bytes, staging_cap);
  ScratchPeak peak;
  if (effective > device_cap) {
    peak.device = std::min(staging_cap, std::max(effective, device_cap * 2));
  }
  if (effective > host_cap) {
    peak.host_pinned = std::min(staging_cap, std::max(effective, host_cap * 2));
  }
  return peak;
}

}  // namespace compqsim::memory
