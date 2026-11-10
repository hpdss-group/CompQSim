#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/norm_gain.hpp"
#include "compression/terminal_gain_target.hpp"

#include <cmath>
#include <complex>
#include <limits>

namespace ec=compqsim::compression;

TEST_CASE("explicit actual gain recomputes quality rather than restoring input norm",
          "[unit][terminal-gain-target]") {
  const std::complex<float> input{1,0},output{.75f,0};
  const auto block=ec::measure_block_quality(&input,&output,1);
  const auto raw=ec::finish_quality(block.moments,block.residual);
  REQUIRE(raw.valid);
  const auto quality=ec::make_norm_gain_quality_for_gain(raw,1,1.25f);
  REQUIRE(quality.valid);
  // Independent dyadic vector oracle: 1.25*.75=.9375, squared error=1/256.
  CHECK(quality.gain==1.25f);
  CHECK(quality.nominal.moments.o==.87890625);
  CHECK(quality.nominal.moments.d_re==.9375);
  CHECK(quality.nominal.moments.e==.00390625);
  CHECK(quality.nominal.relative_l2==.0625);
  CHECK(quality.nominal.residual==0);
  CHECK(quality.log_norm_lower<=2*std::log(.9375));
  CHECK(quality.log_norm_upper>=2*std::log(.9375));
  const auto identity=ec::make_norm_gain_quality_for_gain(raw,1,1);
  REQUIRE(identity.valid);
  CHECK(identity.nominal.moments.e==raw.moments.e);
  CHECK(identity.alpha_roundoff==0);
  CHECK(identity.log_norm_lower==raw.log_norm);
  CHECK(identity.log_norm_upper==raw.log_norm);
}

TEST_CASE("terminal raw H model centers using the actually rounded float gain",
          "[unit][terminal-gain-target]") {
  const auto target=ec::terminal_gain_target(1.0059807300567627f,
      .9990761071935389,1.000000296227087);
  REQUIRE(target.available);
  CHECK(target.gain==1.0062130689620972f);
  CHECK(target.predicted_min_H_after>target.predicted_min_H_before);
  CHECK(target.predicted_min_H_after>.9995);
  // Independent exact-center case: S=1/4, k=2 and total gain1.
  const auto exact=ec::terminal_gain_target(.5f,.25,.25);
  REQUIRE(exact.available);CHECK(exact.gain==1);
  CHECK(exact.predicted_min_H_after==1);
}

TEST_CASE("terminal target and explicit gain reject unavailable arithmetic inputs",
          "[unit][terminal-gain-target]") {
  const auto inf=std::numeric_limits<double>::infinity();
  const auto nan=std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(ec::terminal_gain_target(1,0,0).available);
  CHECK_FALSE(ec::terminal_gain_target(1,1,.5).available);
  CHECK_FALSE(ec::terminal_gain_target(1,-1,1).available);
  CHECK_FALSE(ec::terminal_gain_target(1,nan,1).available);
  CHECK_FALSE(ec::terminal_gain_target(1,1,inf).available);
  CHECK_FALSE(ec::terminal_gain_target(0,1,1).available);
  CHECK_FALSE(ec::terminal_gain_target(std::numeric_limits<float>::max(),
                                     .125,.125).available);
  const std::complex<float> x{1,0},y{.75f,0};
  const auto block=ec::measure_block_quality(&x,&y,1);
  const auto raw=ec::finish_quality(block.moments,block.residual);
  for(float gain:{0.0f,-1.0f,std::numeric_limits<float>::denorm_min(),
                  std::numeric_limits<float>::infinity()})
    CHECK_FALSE(ec::make_norm_gain_quality_for_gain(raw,1,gain).valid);
  CHECK_FALSE(ec::make_norm_gain_quality_for_gain(raw,0,1).valid);
}
