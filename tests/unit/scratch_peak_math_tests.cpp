// HipDeviceAllocator 工作区峰值公式的纯主机回归(Phase 2 提取):
// meta 环回绕感知、翻倍增长与 16 MiB 上限、staging 双侧独立增长。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>

#include "memory/scratch_peak_math.hpp"

namespace mem = compqsim::memory;

TEST_CASE("meta capacity: slice fitting an empty ring needs no growth", "[memory][scratch]") {
  // 回绕语义:16 KiB 环可容纳 14400B 切片(尾部不足也先回绕)。
  CHECK(mem::next_meta_capacity_for(16384, 14400) == 0);
  CHECK(mem::next_meta_capacity_for(16384, 16384) == 0);
  CHECK(mem::next_meta_capacity_for(16384, 0) == 0);
  CHECK(mem::next_meta_capacity_for(0, 0) == 0);
}

TEST_CASE("meta capacity: growth doubles toward the 16 MiB ceiling", "[memory][scratch]") {
  // 首扩:至少 16 KiB。
  CHECK(mem::next_meta_capacity_for(0, 2400) == 16384);
  // 超环切片:翻倍至 32 KiB。
  CHECK(mem::next_meta_capacity_for(16384, 20000) == 32768);
  // 超上限切片按对齐后实际返回(分配器据此直分)。
  CHECK(mem::next_meta_capacity_for(mem::kMetaMaxCapBytes,
                                    mem::kMetaMaxCapBytes + 4096) ==
        mem::kMetaMaxCapBytes + 4096);
  // 翻倍不越上限:min(max(aligned, 2*cap), cap_max) 后再与 aligned 取_max。
  CHECK(mem::next_meta_capacity_for(mem::kMetaMaxCapBytes / 2, mem::kMetaMaxCapBytes) ==
        mem::kMetaMaxCapBytes);
  // Non-16B-aligned slice rounds up before comparing/growing.
  CHECK(mem::next_meta_capacity_for(16384, 16385) == 32768);
  CHECK(mem::scratch_align16(1) == 16);
  CHECK(mem::scratch_align16(17) == 32);
  // One-sided wrapping/reuse and growth are symmetric across both sides.
  CHECK(mem::next_meta_capacity_for(16384, 16368) == 0);
  CHECK(mem::next_meta_capacity_for(16384, 16400) == 32768);
}

TEST_CASE("staging growth peak prices device and pinned sides independently",
          "[memory][scratch]") {
  constexpr std::uint64_t kCap = std::uint64_t{16} << 20;
  // 已满足:零峰值。
  const auto none = mem::staging_growth_peak_for(1024, 4096, 4096, kCap);
  CHECK(none.device == 0);
  CHECK(none.host_pinned == 0);
  // 双侧增长:按 max(需求, 2*现容量) 计价。
  const auto both = mem::staging_growth_peak_for(8192, 4096, 2048, kCap);
  CHECK(both.device == 8192);
  CHECK(both.host_pinned == 8192);
  // 仅设备侧欠缺。
  const auto dev_only = mem::staging_growth_peak_for(8192, 4096, 16384, kCap);
  CHECK(dev_only.device == 8192);
  CHECK(dev_only.host_pinned == 0);
  // 超上限需求截断至上限。
  const auto capped = mem::staging_growth_peak_for(kCap * 4, 0, 0, kCap);
  CHECK(capped.device == kCap);
  CHECK(capped.host_pinned == kCap);
  // 仅 pinned 侧欠缺(与 dev_only 对称),以及回绕/零需求复用。
  const auto host_only = mem::staging_growth_peak_for(8192, 16384, 4096, kCap);
  CHECK(host_only.device == 0);
  CHECK(host_only.host_pinned == 8192);
  const auto reused = mem::staging_growth_peak_for(2048, 4096, 4096, kCap);
  CHECK(reused.device == 0);
  CHECK(reused.host_pinned == 0);
}
