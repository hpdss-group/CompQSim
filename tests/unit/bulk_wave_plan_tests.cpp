// 全局波数 W 纯函数模型回归(计划 C1/C6,Step 1 闸门):
// b_e(W) 公式、最小波数二分(与独立暴力扫描对照)、双端独立切片逐字节
// 恰覆盖一次、容量公式 2C 表、kMaxWaves 显式拒绝。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <random>
#include <vector>

#include "communication/bulk_wave_plan.hpp"

namespace comm = compqsim::communication;

namespace {

// 独立参照实现(不复用被测 inline 公式之外的代码路径):
// b_e(W) = 16 * ceil(ceil(L/16)/W)。
std::uint64_t ref_bound(std::uint64_t len, std::uint64_t waves) {
  if (len == 0) return 0;
  const auto units = (len + 15) / 16;
  return 16 * ((units + waves - 1) / waves);
}

std::uint64_t ref_fit_sum(const std::vector<std::uint64_t>& lens, std::uint64_t waves) {
  __uint128_t sum = 0;
  for (auto len : lens) sum += ref_bound(len, waves);
  return sum > UINT64_MAX ? UINT64_MAX : static_cast<std::uint64_t>(sum);
}

bool ref_fit(const std::vector<std::uint64_t>& out, const std::vector<std::uint64_t>& in,
             std::uint64_t waves, std::uint64_t capacity) {
  if (waves == 0) {
    for (auto v : out) if (v) return false;
    for (auto v : in) if (v) return false;
    return true;
  }
  return ref_fit_sum(out, waves) <= capacity && ref_fit_sum(in, waves) <= capacity;
}

std::vector<std::uint64_t> drain(comm::WaveSlicer slicer) {
  std::vector<std::uint64_t> chunks;
  while (!slicer.done()) chunks.push_back(slicer.take());
  return chunks;
}

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;

}  // namespace

TEST_CASE("wave_bound matches the frozen formula", "[comm][wave]") {
  CHECK(comm::wave_bound(0, 1) == 0);
  CHECK(comm::wave_bound(0, 7) == 0);
  CHECK(comm::wave_bound(16, 1) == 16);
  CHECK(comm::wave_bound(17, 1) == 32);
  CHECK(comm::wave_bound(1, 1) == 16);
  CHECK(comm::wave_bound(100, 3) == 48);        // units=7, ceil(7/3)=3 -> 48
  CHECK(comm::wave_bound(100, 7) == 16);        // ceil(7/7)=1
  // 2 GiB 边界:b=28 单块载荷。
  CHECK(comm::wave_bound(std::uint64_t{2} << 30, 1) == (std::uint64_t{2} << 30));
  CHECK(comm::wave_bound(std::uint64_t{2} << 30, 3) == 715827888ULL);
  // 16B 最小粒:任意非空边在任意 W 下界 ≥16。
  CHECK(comm::wave_bound(1, comm::kMaxWaves) == 16);
}

TEST_CASE("wave slicer partitions every length exactly once", "[comm][wave]") {
  const std::uint64_t lens[] = {0, 1, 15, 16, 17, 31, 32, 33, 100, 1000, 65536,
                                16 * kMiB, 256 * kMiB, std::uint64_t{2} << 30};
  const std::uint64_t waves[] = {1, 2, 3, 5, 17, 1024, comm::kMaxWaves};
  for (const auto len : lens) {
    for (const auto w : waves) {
      // 发送端与接收端各自独立构造(同一合同两个实例)。
      auto sender = drain(comm::make_wave_slicer(len, w));
      auto receiver = drain(comm::make_wave_slicer(len, w));
      REQUIRE(sender == receiver);
      std::uint64_t sum = 0;
      const auto bound = ref_bound(len, w);
      for (const auto chunk : sender) {
        CHECK(chunk <= bound);
        CHECK(chunk > 0);
        sum += chunk;
      }
      CHECK(sum == len);
      if (len > 0) CHECK(sender.size() <= w);
    }
  }
}

TEST_CASE("minimum_waves agrees with brute-force scan", "[comm][wave]") {
  std::mt19937_64 rng(0xC0FFEE);
  const std::uint64_t caps[] = {16, 48, 100, 1024, 64 * kMiB, 128 * kMiB};
  for (int iter = 0; iter < 800; ++iter) {
    const auto n_out = static_cast<std::size_t>(rng() % 5);
    const auto n_in = static_cast<std::size_t>(rng() % 5);
    std::vector<std::uint64_t> out(n_out), in(n_in);
    for (auto& v : out) v = (rng() % 4 == 0) ? 0 : (rng() % (300 * kMiB) + 1);
    for (auto& v : in) v = (rng() % 4 == 0) ? 0 : (rng() % (300 * kMiB) + 1);
    // 注入极端长度(2 GiB)与零边。
    if (iter % 251 == 0 && !out.empty()) out[0] = std::uint64_t{2} << 30;
    const auto cap = caps[rng() % 6];
    const auto got = comm::minimum_waves(out.data(), out.size(), in.data(), in.size(), cap);
    // 暴力:扫 W=1..4096 找首个可行;扫不到则与 kMaxWaves 可行性比对。
    std::optional<std::uint64_t> brute;
    bool any = false;
    for (auto v : out) any = any || v != 0;
    for (auto v : in) any = any || v != 0;
    if (!any) {
      brute = 0;
    } else {
      for (std::uint64_t w = 1; w <= 4096; ++w) {
        if (ref_fit(out, in, w, cap)) { brute = w; break; }
      }
      if (!brute && ref_fit(out, in, comm::kMaxWaves, cap)) {
        brute = comm::kMaxWaves;  // 区间内无更小可行(4096 外),仅验算 got>=4096 的存在性
      }
    }
    if (!brute) {
      CHECK_FALSE(got.has_value());
      CHECK_FALSE(ref_fit(out, in, comm::kMaxWaves, cap));
    } else if (*brute == comm::kMaxWaves && !ref_fit(out, in, 4096, cap)) {
      REQUIRE(got.has_value());
      CHECK(*got > 4096);
      CHECK(ref_fit(out, in, *got, cap));
    } else {
      REQUIRE(got.has_value());
      CHECK(*got == *brute);
    }
    if (got && *got > 0) {
      // 两端独立切片:逐边恰覆盖且每波槽和 ≤ C。
      std::vector<comm::WaveSlicer> out_slicers, in_slicers;
      for (auto len : out) out_slicers.push_back(comm::make_wave_slicer(len, *got));
      for (auto len : in) in_slicers.push_back(comm::make_wave_slicer(len, *got));
      std::uint64_t wave = 0;
      while (true) {
        std::uint64_t out_sum = 0, in_sum = 0;
        bool more = false;
        for (auto& s : out_slicers) { out_sum += s.take(); more = more || !s.done(); }
        for (auto& s : in_slicers) { in_sum += s.take(); more = more || !s.done(); }
        CHECK(out_sum <= cap);
        CHECK(in_sum <= cap);
        if (!more) break;
        ++wave;
        REQUIRE(wave <= *got);
      }
      CHECK(wave < *got);
    }
  }
}

TEST_CASE("minimum_waves edge cases", "[comm][wave]") {
  // 无流量 -> 0(不提交 RCCL)。
  const std::uint64_t zeros[] = {0, 0};
  CHECK(comm::minimum_waves(zeros, 2, zeros, 2, 16) == std::optional<std::uint64_t>{0});
  CHECK(comm::minimum_waves(nullptr, 0, nullptr, 0, 16) == std::optional<std::uint64_t>{0});
  // 容量 < 16 且有流量 -> 在 kMaxWaves 内不可行(nullopt 显式拒绝)。
  const std::uint64_t one[] = {100};
  CHECK_FALSE(comm::minimum_waves(one, 1, nullptr, 0, 8).has_value());
  // 异容量(C 小的 rank 波数大;全局 W 由 allreduce_max 统一)。
  CHECK(comm::minimum_waves(one, 1, nullptr, 0, 112) == std::optional<std::uint64_t>{1});
  CHECK(comm::minimum_waves(one, 1, nullptr, 0, 64) == std::optional<std::uint64_t>{2});
  CHECK(comm::minimum_waves(one, 1, nullptr, 0, 32) == std::optional<std::uint64_t>{4});
  CHECK(comm::waves_fit(one, 1, nullptr, 0, 0, 1024) == false);
  CHECK(comm::waves_fit(zeros, 2, zeros, 2, 0, 0) == true);
}

TEST_CASE("arena_capacity never exceeds available/2 (enumeration)", "[comm][wave]") {
  // 审阅复现:available=34 时旧向上对齐给出 C=32(双 arena 需 64>34)。
  // 属性:任何返回的 C 必须满足 2C + fixed + min_ws ≤ available。
  const auto check = [](std::uint64_t avail, std::uint64_t fixed, std::uint64_t minws,
                        int world) {
    const auto c = comm::arena_capacity(avail, fixed, minws, world);
    if (!c) return;
    __uint128_t need = static_cast<__uint128_t>(*c) * 2 + fixed + minws;
    CHECK(need <= avail);
  };
  for (std::uint64_t avail = 0; avail <= 65535; ++avail) {
    check(avail, 0, 0, 2);
    check(avail, 7, 3, 2);
    check(avail, 1, 0, 8);
  }
  for (std::uint64_t avail : {std::uint64_t{1} << 40, (std::uint64_t{1} << 40) + 34,
                              (std::uint64_t{64} << 30) - 1, (std::uint64_t{64} << 30)}) {
    check(avail, 100, 50, 4);
  }
  CHECK(comm::arena_capacity(34, 0, 0, 2) == std::optional<std::uint64_t>{16});
}

TEST_CASE("arena_capacity formula table (2C must fit)", "[comm][wave]") {
  // available=1GiB, fixed=100MiB, min=50MiB: limit=437MiB, target=64MiB -> C=64MiB。
  CHECK(comm::arena_capacity(std::uint64_t{1} << 30, 100 * kMiB, 50 * kMiB, 8) ==
        std::optional<std::uint64_t>{64 * kMiB});
  // available=100MiB, fixed=90MiB: remaining=10MiB, limit=5MiB < target 下限 -> C=5MiB。
  CHECK(comm::arena_capacity(100 * kMiB, 90 * kMiB, 0, 2) ==
        std::optional<std::uint64_t>{5 * kMiB});
  // 大 available:target 上限 128MiB 生效(2C=256MiB 同时容纳)。
  CHECK(comm::arena_capacity(std::uint64_t{64} << 30, 0, 0, 2) ==
        std::optional<std::uint64_t>{128 * kMiB});
  // C < 16*(R-1) -> 创建阶段拒绝。
  CHECK_FALSE(comm::arena_capacity(40 * kMiB, 39 * kMiB, 0, 40000).has_value());
  // 预算不足以覆盖 fixed+min -> remaining=0 -> C=0 < 16*(R-1)(R>1)拒绝;
  // R==1 时返回 0(无 arena 需求,交换层本地路径)。
  CHECK_FALSE(comm::arena_capacity(10 * kMiB, 20 * kMiB, 0, 2).has_value());
  CHECK(comm::arena_capacity(10 * kMiB, 20 * kMiB, 0, 1) == std::optional<std::uint64_t>{0});
}
