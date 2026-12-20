// 共享二阶矩公式回归:代入 support=0/1/45 的闭式值与单调性。
// 四个提名站点(Planar x2、Native Real、路由 pitch)共用同一式,
// 任一站点公式漂移须先在此暴露。
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "compression/quality/pitch_nomination.hpp"

namespace cf = compqsim::compression;

TEST_CASE("dither second moment matches closed forms", "[pitch]") {
  CHECK(cf::dither_second_moment(0.L) == 0.L);
  // support=45:45/3 + sqrt(19*4*45/45)=15+sqrt(76)。
  const long double expected45 = 15.L + std::sqrt(76.L);
  CHECK(std::abs(cf::dither_second_moment(45.L) - expected45) < 1e-18L);
  // support=1:1/3 + sqrt(76/45)。
  const long double expected1 = 1.L / 3.L + std::sqrt(76.L / 45.L);
  CHECK(std::abs(cf::dither_second_moment(1.L) - expected1) < 1e-18L);
}

TEST_CASE("dither second moment is positive and increasing on support", "[pitch]") {
  long double previous = cf::dither_second_moment(0.L);
  for (long double support = 1.L; support <= 10000.L; support *= 3.L) {
    const long double value = cf::dither_second_moment(support);
    CHECK(value > previous);
    CHECK(value > support / 3.L);  // 余量项恒正
    previous = value;
  }
}
