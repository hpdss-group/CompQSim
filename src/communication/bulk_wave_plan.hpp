// 全局波数 W 切片计划(纯算术,无设备/通信依赖;计划 C1)。
//
// 唯一生产算法:目录每条非空有向边长度 L_e;单边波界
//   b_e(W) = 16 * ceil(ceil(L_e/16) / W)
// 每 rank 单调二分求最小 W_i 使双向槽和 ≤ C_i,全体 W = max_i W_i
// (一次标量 allreduce_max)。发送/接收两端由同一 (L_e, W) 独立推导
// 出逐波切片 (游标累加,避免 w*b_e 大乘积溢出),接收端按源索引组装。
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace compqsim {
namespace communication {

inline constexpr std::uint64_t kMaxWaves = std::uint64_t{1} << 20;
inline constexpr std::uint64_t kWaveAlign = 16;

// b_e(W):W>=1;len==0 返回 0。饱和到 UINT64_MAX(防溢出回绕)。
std::uint64_t wave_bound(std::uint64_t len, std::uint64_t waves) noexcept;

// 给定双向边长表与单方向容量 C,判定 W 是否可行(双向槽和 ≤ C)。
// 边长为 0 的条目忽略。饱和加法防溢出(超界即不可行)。
bool waves_fit(const std::uint64_t* out_lens, std::size_t out_count,
               const std::uint64_t* in_lens, std::size_t in_count, std::uint64_t waves,
               std::uint64_t capacity) noexcept;

// 最小 W_i:无流量返回 0;在 kMaxWaves 内不可行返回 nullopt。
std::optional<std::uint64_t> minimum_waves(const std::uint64_t* out_lens,
                                           std::size_t out_count,
                                           const std::uint64_t* in_lens,
                                           std::size_t in_count,
                                           std::uint64_t capacity) noexcept;

// 一条有向边的波次游标:发送与接收两端独立构造、独立推进,
// take() 序列必须逐字节一致(本类型即该契约的唯一实现)。
struct WaveSlicer {
  std::uint64_t len = 0;     // L_e
  std::uint64_t bound = 0;   // b_e(W)
  std::uint64_t cursor = 0;  // 已规划字节(游标累加)
  bool done() const noexcept { return cursor >= len; }
  std::uint64_t remaining() const noexcept { return len - cursor; }
  // 本波字节数并推进游标;done 后返回 0。
  std::uint64_t take() noexcept {
    if (done()) return 0;
    const std::uint64_t chunk = bound < remaining() ? bound : remaining();
    cursor += chunk;
    return chunk;
  }
};

inline WaveSlicer make_wave_slicer(std::uint64_t len, std::uint64_t waves) noexcept {
  return WaveSlicer{len, wave_bound(len, waves), 0};
}

// C6 容量公式(纯函数):
//   remaining = available > fixed+min_ws ? available-fixed-min_ws : 0
//   C_limit   = align16(remaining/2)      (双 arena 必须同时容纳)
//   C_target  = clamp(available/16, 32MiB, 128MiB)
//   C         = align16(min(C_target, C_limit))
// world_size>1 时强制 C ≥ 16*(R-1)(每窗口每边至少 16B 可容纳),不满足返回 nullopt。
std::optional<std::uint64_t> arena_capacity(std::uint64_t available,
                                            std::uint64_t fixed_context,
                                            std::uint64_t min_workspace,
                                            int world_size) noexcept;

}  // namespace communication
}  // namespace compqsim
