#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"
#include "compression/norm_gain.hpp"
#include "compression/terminal_gain_target.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace {
namespace ec = compqsim::compression;
using C = std::complex<float>;

ec::StageQuality quality(const std::vector<C>& input, const std::vector<C>& output) {
  return ec::summarize_quality({ec::measure_block_quality(input.data(), output.data(), input.size())});
}

std::vector<C> multiply(const std::vector<C>& values, float gain, bool flush = false) {
  if (gain == 1) return values;
  const auto scalar = [=](float value) {
    if (flush && std::abs(value) < std::numeric_limits<float>::min()) value = 0;
    float result = value*gain;
    if (flush && std::abs(result) < std::numeric_limits<float>::min()) result = 0;
    return result;
  };
  std::vector<C> result;
  for (auto value : values) result.emplace_back(scalar(value.real()), scalar(value.imag()));
  return result;
}
}

TEST_CASE("norm gain preserves identity and models the actual FP32 gain",
          "[compression][norm_gain]") {
  const std::vector<C> identity{{1,0}, {0,std::numeric_limits<float>::denorm_min()}};
  const auto unchanged = ec::make_norm_gain_quality(quality(identity, identity), identity.size());
  REQUIRE(unchanged.valid);
  CHECK(unchanged.gain == 1);
  CHECK(unchanged.alpha_roundoff == 0);
  CHECK(multiply(identity, unchanged.gain, true) == identity);
  const auto rounded = ec::make_norm_gain_quality(quality({{1,0}}, {{1.1f,0}}), 1);
  REQUIRE(rounded.valid);
  CHECK(rounded.gain == float(1/double(1.1f)));
  CHECK(rounded.nominal.log_norm != 0);
  const auto actual = quality({{1,0}}, multiply({{1.1f,0}}, rounded.gain));
  CHECK(actual.log_norm >= rounded.log_norm_lower);
  CHECK(actual.log_norm <= rounded.log_norm_upper);
  const auto explicit_gain = ec::make_norm_gain_quality_for_gain(quality({{1,0}}, {{.75f,0}}), 1, 1.25f);
  REQUIRE(explicit_gain.valid);
  CHECK(explicit_gain.nominal.moments.o == .87890625);
  CHECK(explicit_gain.nominal.moments.e == .00390625);
  const auto phase = ec::make_norm_gain_quality(quality({{1,0}}, {{0,2}}), 1);
  REQUIRE(phase.valid);
  CHECK(phase.nominal.alpha == 0);
  CHECK(phase.nominal.moments.e == 2);
}

TEST_CASE("gain bounds actual float multiplication including subnormal flushing",
          "[compression][norm_gain]") {
  for (bool flush : {false, true}) {
    const float tiny = std::numeric_limits<float>::min();
    const std::vector<C> output = flush
        ? std::vector<C>{{8*tiny,0}, {.75f*tiny,.25f*tiny}}
        : std::vector<C>{{.251f,.498f}, {-.752f,.128f}, {.373f,-.499f}};
    const std::vector<C> input = flush ? multiply(output, 2)
        : std::vector<C>{{.25f,.5f}, {-.75f,.125f}, {.375f,-.5f}};
    const auto raw = quality(input, output);
    const auto gained = ec::make_norm_gain_quality(raw, input.size());
    REQUIRE(gained.valid);
    const auto actual = quality(input, multiply(output, gained.gain, flush));
    REQUIRE(actual.valid);
    CHECK(actual.log_norm >= gained.log_norm_lower);
    CHECK(actual.log_norm <= gained.log_norm_upper);
    CHECK(actual.alpha <= gained.nominal.alpha+gained.alpha_roundoff);
    CHECK(actual.relative_l2 <= gained.relative_l2_upper);
  }
  auto inconsistent = quality({{1,0}}, {{2,0}});
  inconsistent.moments.e = 0;
  CHECK_FALSE(ec::make_norm_gain_quality(inconsistent, 1).valid);
  inconsistent = quality({{1,0}}, {{2,0}});
  inconsistent.moments.e = std::nextafter(inconsistent.moments.e, 0.);
  REQUIRE(ec::make_norm_gain_quality(inconsistent, 1).valid);
  const float subnormal = std::numeric_limits<float>::denorm_min();
  CHECK_FALSE(ec::make_norm_gain_quality(quality({{2*subnormal,0}}, {{subnormal,0}}), 1).valid);
}

TEST_CASE("terminal target rechecks actual rounded gain against the raw H interval",
          "[compression][norm_gain]") {
  const auto regression = ec::terminal_gain_target(1.0059807300567627f,
      .9990761071935389, 1.000000296227087);
  REQUIRE(regression.available);
  CHECK(regression.gain == 1.0062130689620972f);
  CHECK(regression.predicted_min_H_after > regression.predicted_min_H_before);
  const std::vector<C> input{{1,0}, {0,0}};
  const std::vector<C> output{{float(1.0002*std::cos(.015)),0},
                              {float(1.0002*std::sin(.015)),0}};
  const auto raw = quality(input, output);
  const auto target = ec::terminal_gain_target(1,
      std::exp(raw.log_norm)*std::pow(std::cos(raw.alpha/.98), 2), std::exp(raw.log_norm));
  REQUIRE(target.available);
  const auto gain = ec::make_norm_gain_quality_for_gain(raw, input.size(), target.gain);
  REQUIRE(gain.valid);
  auto corrected = gain.nominal;
  corrected.alpha += gain.alpha_roundoff;
  corrected.norm_interval = true;
  corrected.log_norm_lower = gain.log_norm_lower;
  corrected.log_norm_upper = gain.log_norm_upper;
  ec::ErrorController c(.001, 1);
  REQUIRE(c.accepts(corrected));
  c.commit(corrected);
  const auto actual = multiply(output, target.gain);
  const double actual_h = 1-std::abs(std::norm(std::complex<double>(actual[0]))-1);
  const double lower = std::exp(c.used_log_norm_lower())
      * std::pow(std::cos(c.budget_angle(c.used_angle())), 2);
  const double upper = std::exp(c.used_log_norm_upper());
  CHECK(actual_h >= std::min(lower, 2-upper)-1e-12);
  CHECK(actual_h >= .999);
  CHECK_FALSE(ec::terminal_gain_target(1, 1, .5).available);
  CHECK_FALSE(ec::terminal_gain_target(1, 0, 0).available);
  CHECK_FALSE(ec::make_norm_gain_quality_for_gain(raw, 0, 1).valid);
  CHECK_FALSE(ec::make_norm_gain_quality_for_gain(raw, input.size(), 0).valid);
}
