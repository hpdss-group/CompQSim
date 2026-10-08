// 测试侧振幅比较辅助：|got - want| <= atol + rtol * |want|，逐项报告索引。
// 不做任何相位对齐或比值修正——固定相位契约下的差异必须如实暴露。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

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

}  // namespace compqsim::test
