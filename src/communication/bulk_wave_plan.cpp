// 全局波数 W 纯算术实现(计划 C1/C6)。
#include "communication/bulk_wave_plan.hpp"

#include <algorithm>
#include <limits>

namespace compqsim {
namespace communication {
namespace {

constexpr std::uint64_t kMaxU64 = (std::numeric_limits<std::uint64_t>::max)();

std::uint64_t ceil_div(std::uint64_t value, std::uint64_t unit) noexcept {
  return value / unit + (value % unit != 0 ? 1 : 0);
}

std::uint64_t align16_down(std::uint64_t value) noexcept {
  return value & ~std::uint64_t{15};
}

// 饱和累加:溢出返回 UINT64_MAX(不可行判定自然失败)。
std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
  return b > kMaxU64 - a ? kMaxU64 : a + b;
}

std::uint64_t bound_sum(const std::uint64_t* lens, std::size_t count,
                        std::uint64_t waves) noexcept {
  std::uint64_t total = 0;
  for (std::size_t i = 0; i < count; ++i) {
    total = sat_add(total, wave_bound(lens[i], waves));
    if (total == kMaxU64) break;
  }
  return total;
}

}  // namespace

std::uint64_t wave_bound(std::uint64_t len, std::uint64_t waves) noexcept {
  if (len == 0) return 0;
  if (waves == 0) return kMaxU64;  // 调用方契约:W>=1(0 波无定义,饱和表示不可行)
  const std::uint64_t units = ceil_div(len, kWaveAlign);
  const std::uint64_t per_wave_units = ceil_div(units, waves);
  // align16(per_wave_units) == 16*per_wave_units(W 单位已是 16B)。
  return per_wave_units > kMaxU64 / kWaveAlign ? kMaxU64 : per_wave_units * kWaveAlign;
}

bool waves_fit(const std::uint64_t* out_lens, std::size_t out_count,
               const std::uint64_t* in_lens, std::size_t in_count, std::uint64_t waves,
               std::uint64_t capacity) noexcept {
  if (waves == 0) {
    // 无流量时调用方以 W=0 表示完成;此处仅当双向皆空才可行。
    bool any = false;
    for (std::size_t i = 0; i < out_count; ++i) any = any || out_lens[i] != 0;
    for (std::size_t i = 0; i < in_count; ++i) any = any || in_lens[i] != 0;
    return !any;
  }
  return bound_sum(out_lens, out_count, waves) <= capacity &&
         bound_sum(in_lens, in_count, waves) <= capacity;
}

std::optional<std::uint64_t> minimum_waves(const std::uint64_t* out_lens,
                                           std::size_t out_count,
                                           const std::uint64_t* in_lens,
                                           std::size_t in_count,
                                           std::uint64_t capacity) noexcept {
  bool any = false;
  for (std::size_t i = 0; i < out_count; ++i) any = any || out_lens[i] != 0;
  for (std::size_t i = 0; i < in_count; ++i) any = any || in_lens[i] != 0;
  if (!any) return std::uint64_t{0};
  if (waves_fit(out_lens, out_count, in_lens, in_count, 1, capacity)) {
    return std::uint64_t{1};  // 常见单波场景直接判定,免二分
  }
  if (!waves_fit(out_lens, out_count, in_lens, in_count, kMaxWaves, capacity)) {
    return std::nullopt;
  }
  std::uint64_t lo = 1, hi = kMaxWaves;  // hi 可行(已验),求最小可行
  while (lo < hi) {
    const std::uint64_t mid = lo + (hi - lo) / 2;
    if (waves_fit(out_lens, out_count, in_lens, in_count, mid, capacity)) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

std::optional<std::uint64_t> arena_capacity(std::uint64_t available,
                                            std::uint64_t fixed_context,
                                            std::uint64_t min_workspace,
                                            int world_size) noexcept {
  const std::uint64_t reserve = sat_add(fixed_context, min_workspace);
  const std::uint64_t remaining = available > reserve ? available - reserve : 0;
  // 双向各 C 必须同时容纳于 remaining:上限向下对齐(向上取整会突破总量)。
  const std::uint64_t limit = align16_down(remaining / 2);
  constexpr std::uint64_t kTargetMin = std::uint64_t{32} << 20;
  constexpr std::uint64_t kTargetMax = std::uint64_t{128} << 20;
  std::uint64_t target = available / 16;
  target = std::max(kTargetMin, std::min(kTargetMax, target));
  target = align16_down(target);
  const std::uint64_t capacity = std::min(target, limit);
  if (world_size > 1) {
    const std::uint64_t floor = kWaveAlign * static_cast<std::uint64_t>(world_size - 1);
    if (capacity < floor) return std::nullopt;
  }
  return capacity;
}

}  // namespace communication
}  // namespace compqsim
