// hipSZ 数值与缓冲契约测试(仅 COMPQSIM_WITH_HIPSZ=ON 构建注册)。
// 覆盖:专用 f64 接口严格绝对误差界(非示例的 1.1×)、容量上界实例验证、
// 解压清零契约(rate-0 阳性)、交错复振幅逐分量、量化守护拒绝、
// 小块 Raw 回退必要性(nbEle=4 起)、开销与同步语义记录。
// 溢出实证(eb=1e-12)不入正式套件——正式断言是“守护在进入 hipSZ 前拒绝”。
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "hip/support/hipsz_probe.hpp"

namespace probe = compqsim::test::hipsz;

namespace {

std::vector<double> make_data(const std::string& kind, std::size_t n, unsigned seed) {
  std::vector<double> data(n);
  std::mt19937_64 rng(seed);
  if (kind == "ramp") {
    for (std::size_t i = 0; i < n; ++i) {
      data[i] = static_cast<double>(i) / static_cast<double>(n);
    }
  } else if (kind == "sine") {
    for (std::size_t i = 0; i < n; ++i) {
      data[i] = std::sin(static_cast<double>(i) * 0.01);
    }
  } else if (kind == "random") {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (double& v : data) {
      v = dist(rng);
    }
  } else if (kind == "small_amp") {  // 振幅状小量级
    std::uniform_real_distribution<double> dist(-1e-3, 1e-3);
    for (double& v : data) {
      v = dist(rng);
    }
  } else if (kind == "zeros") {
    // 全零(rate-0 块)。
  }
  return data;
}

}  // namespace

TEST_CASE("hipsz roundtrip holds the strict absolute bound", "[hipsz][contract]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  const std::vector<std::size_t> lengths = {4, 8, 64, 1000, 1024, 32768, 131072};
  const std::vector<double> ebs = {1e-3, 1e-6, 1e-9};
  const std::vector<std::string> kinds = {"ramp", "sine", "random", "small_amp"};
  std::size_t cases = 0;
  double worst = 0.0;
  for (const std::size_t n : lengths) {
    for (const double eb : ebs) {
      for (const std::string& kind : kinds) {
        const unsigned seed = 7u + static_cast<unsigned>(n);
        const probe::RoundtripResult r = probe::roundtrip(make_data(kind, n, seed), eb, stream);
        INFO("n=" << n << " eb=" << eb << " kind=" << kind << " max_err=" << r.max_err
                  << " note=" << r.note);
        REQUIRE(r.encoded);
        REQUIRE(r.strict_bound_held);
        worst = std::max(worst, r.max_err / eb);  // 记录相对界占用
        ++cases;
      }
    }
  }
  CHECK(cases == lengths.size() * ebs.size() * kinds.size());
  // 记录口径:最坏相对占用(= max_err / eb)≤ 1 + 单 ulp 余量。
  CHECK(worst <= 1.0 + 1e-9);
  static_cast<void>(hipStreamDestroy(stream));
}

TEST_CASE("hipsz capacity bound holds for tested lengths", "[hipsz][contract]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  for (const std::size_t n : {std::size_t{4}, std::size_t{8}, std::size_t{64},
                              std::size_t{1000}, std::size_t{1024}, std::size_t{32768},
                              std::size_t{131072}}) {
    const probe::RoundtripResult r = probe::roundtrip(make_data("random", n, 11u), 1e-6, stream);
    INFO("n=" << n << " cmp=" << r.cmp_bytes << " bound=" << probe::capacity_bound(n));
    REQUIRE(r.encoded);
    REQUIRE(r.cmp_bytes <= probe::capacity_bound(n));
    std::printf("[hipsz-capacity] n=%zu cmp=%llu bound=%llu\n", n,
                static_cast<unsigned long long>(r.cmp_bytes),
                static_cast<unsigned long long>(probe::capacity_bound(n)));
  }
  static_cast<void>(hipStreamDestroy(stream));
}

TEST_CASE("hipsz decode requires zero-initialized output (rate-0 blocks)", "[hipsz][contract]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  // 半零半随机:零半区产生 rate-0 块。
  std::vector<double> data = make_data("random", 1024, 5u);
  for (std::size_t i = 0; i < 512; ++i) {
    data[i] = 0.0;
  }

  const probe::RoundtripResult clean = probe::roundtrip(data, 1e-6, stream, true);
  REQUIRE(clean.encoded);
  REQUIRE(clean.strict_bound_held);

  // 阳性:不清零(rate-0 块保留毒化值)→ 违反严格界。
  const probe::RoundtripResult poisoned = probe::roundtrip(data, 1e-6, stream, false);
  REQUIRE(poisoned.encoded);
  CHECK(!poisoned.strict_bound_held);
  CHECK(poisoned.note.find("zero-initialized") != std::string::npos);
  static_cast<void>(hipStreamDestroy(stream));
}

TEST_CASE("hipsz interleaved complex amplitudes roundtrip per component", "[hipsz][contract]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  // 交错 re/im:nbEle = 2 × 振幅数;32B 对齐与非 4 倍数长度都覆盖。
  for (const std::size_t amps : {std::size_t{2}, std::size_t{32}, std::size_t{517}}) {
    std::vector<double> interleaved(2 * amps);
    std::mt19937_64 rng(19u + amps);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (double& v : interleaved) {
      v = dist(rng);
    }
    const double eb = 1e-6;
    const probe::RoundtripResult r = probe::roundtrip(interleaved, eb, stream);
    INFO("amps=" << amps << " max_err=" << r.max_err);
    REQUIRE(r.encoded);
    REQUIRE(r.strict_bound_held);
  }
  static_cast<void>(hipStreamDestroy(stream));
}

TEST_CASE("hipsz guard rejects unsafe configurations before the library", "[hipsz][contract]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  // 非有限输入:进入 hipSZ 前拒绝。
  std::vector<double> with_nan = make_data("ramp", 64, 1u);
  with_nan[17] = std::nan("");
  const probe::RoundtripResult r_nan = probe::roundtrip(with_nan, 1e-6, stream);
  CHECK(!r_nan.encoded);
  CHECK(r_nan.note.find("non-finite") != std::string::npos);

  // 量化不安全:|x|~1 且 eb=1e-12 → maxQuant ~5e11 超 int 范围,守护拒绝。
  const probe::RoundtripResult r_unsafe =
      probe::roundtrip(make_data("random", 64, 2u), 1e-12, stream);
  CHECK(!r_unsafe.encoded);
  CHECK(r_unsafe.note.find("guard") != std::string::npos);

  // 安全边界内(振幅 ≤2 的归一化态):eb ≥ 1e-8 通过守护。
  const probe::RoundtripResult r_safe =
      probe::roundtrip(make_data("random", 64, 3u), 1e-8, stream);
  REQUIRE(r_safe.encoded);
  REQUIRE(r_safe.strict_bound_held);
  static_cast<void>(hipStreamDestroy(stream));
}

TEST_CASE("hipsz tiny blocks can exceed raw size (fallback is necessary)", "[hipsz][contract]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  // b=1 → nbEle=4:元数据区 1024B 恒大于 raw 16B×4=32B? 实测记录;
  // 断言:回退判定(cmpSize >= raw 字节)对小块为真。
  std::size_t raw_fallback_cases = 0;
  for (const std::size_t n : {std::size_t{4}, std::size_t{8}}) {
    for (const std::string& kind : {"random", "zeros"}) {
      const probe::RoundtripResult r = probe::roundtrip(make_data(kind, n, 23u), 1e-6, stream);
      REQUIRE(r.encoded);
      std::printf("[hipsz-smallblock] n=%zu kind=%s cmp=%llu raw=%llu fallback=%d\n", n,
                  kind.c_str(), static_cast<unsigned long long>(r.cmp_bytes),
                  static_cast<unsigned long long>(n * 8),
                  r.fell_back ? 1 : 0);
      if (r.fell_back) {
        ++raw_fallback_cases;
      }
    }
  }
  CHECK(raw_fallback_cases >= 1);  // 小块至少一例必须回退
  static_cast<void>(hipStreamDestroy(stream));
}

TEST_CASE("hipsz call cost and sync behavior are recorded", "[hipsz][contract]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  // 记录口径(不做绝对值断言):compress 内部同步 + 1–2 次阻塞 D2H 取长度,
  // 因此无法“入队即忘”;单次往返墙钟如实记录进测试日志。
  const std::size_t n = 131072;
  const std::vector<double> data = make_data("random", n, 31u);
  const auto t0 = std::chrono::steady_clock::now();
  const probe::RoundtripResult r = probe::roundtrip(data, 1e-6, stream);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  REQUIRE(r.encoded);
  std::printf("[hipsz-cost] n=%zu roundtrip_ms=%.3f cmp=%llu ratio=%.3f\n", n, ms,
              static_cast<unsigned long long>(r.cmp_bytes),
              static_cast<double>(r.cmp_bytes) / static_cast<double>(n * 8));
  static_cast<void>(hipStreamDestroy(stream));
}
