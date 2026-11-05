// 测试侧振幅比较辅助：|got - want| <= atol + rtol * |want|，逐项报告索引。
// 不做任何相位对齐或比值修正——固定相位契约下的差异必须如实暴露。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

#include "support/fp32_tolerance.hpp"

namespace compqsim::test {

inline void require_amplitudes_close(const std::vector<std::complex<double>>& got,
                                     const std::vector<std::complex<double>>& want,
                                     double atol = 1e-12, double rtol = 1e-10) {
  REQUIRE(got.size() == want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    CAPTURE(i);
    CHECK(std::abs(got[i] - want[i]) <= atol + rtol * std::abs(want[i]));
  }
}

inline double l2_error(const std::vector<std::complex<double>>& got,
                       const std::vector<std::complex<double>>& want) {
  double sum = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double dre = got[i].real() - want[i].real();
    const double dim = got[i].imag() - want[i].imag();
    sum += dre * dre + dim * dim;
  }
  return std::sqrt(sum);
}

inline void require_fp32_amplitudes_close(
    const std::vector<std::complex<double>>& got,
    const std::vector<std::complex<double>>& want,
    Fp32Tolerance tolerance = kFp32Short) {
  REQUIRE(got.size() == want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    CAPTURE(i);
    REQUIRE(std::isfinite(got[i].real()));
    REQUIRE(std::isfinite(got[i].imag()));
    REQUIRE(std::isfinite(want[i].real()));
    REQUIRE(std::isfinite(want[i].imag()));
    CHECK(std::abs(got[i] - want[i]) <=
          tolerance.atol + tolerance.rtol * std::abs(want[i]));
  }
  CHECK(l2_error(got, want) <= tolerance.l2);
}

}  // namespace compqsim::test
