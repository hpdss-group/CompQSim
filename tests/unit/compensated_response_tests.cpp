#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/compensated_response.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

namespace {
namespace ec = compqsim::compression;
ec::StageQuality quality(double angle, double scale = 1) {
  const std::complex<double> input[] = {{1,0}, {0,0}};
  const std::complex<double> output[] = {{scale*std::cos(angle),0}, {scale*std::sin(angle),0}};
  auto q = ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
  q.alpha = angle;
  q.log_norm = 2*std::log(scale);
  return q;
}
ec::StageQuality corrected(double angle, double norm_pad = 1e-7) {
  auto q = quality(angle);
  q.norm_interval = true;
  q.log_norm_lower = -norm_pad;
  q.log_norm_upper = norm_pad;
  return q;
}
}

TEST_CASE("compensated response separates direction from rounding and only replaces a shrinking raw proposal",
          "[compression][compensated_response]") {
  const auto raw = quality(.02, .97);
  const auto response = ec::make_compensated_response(raw, 2);
  REQUIRE(response.valid);
  CHECK(response.gain.alpha_roundoff > 0);
  CHECK(std::abs(response.energy-std::pow(std::sin(raw.alpha), 2)) < 1e-14);
  CHECK(response.quality.alpha > raw.alpha);
  CHECK(response.quality.norm_interval);
  CHECK(response.quality.log_norm_lower <= response.quality.log_norm);
  CHECK(response.quality.log_norm_upper >= response.quality.log_norm);
  CHECK_FALSE(ec::make_compensated_response(raw, 0).valid);
  // Forward-product regression: 0.16% gain must not redirect a growing raw path.
  CHECK_FALSE(ec::select_response_factor(12.45686429160102,
      12.477100447939698, 9.034316881694199).compensated);
  const auto selected = ec::select_response_factor(2, 8, 3);
  CHECK(selected.compensated);
  CHECK(selected.factor == 8);
  CHECK_FALSE(ec::select_response_factor(2, 2.0000001, 3).compensated);
  for (double invalid : {0., std::numeric_limits<double>::quiet_NaN()}) {
    CHECK(ec::select_response_factor(invalid, 4, 3).factor == 4);
    CHECK(ec::select_response_factor(2, invalid, 3).factor == 2);
    CHECK(ec::select_response_factor(invalid, invalid, 3).factor == 3);
    CHECK_FALSE(ec::select_response_factor(2, 4, invalid).compensated);
  }
  CHECK(ec::supported_absolute_response_factor(2, .001, 1e-6) == 2);
  CHECK(ec::supported_absolute_response_factor(2, .001, 1e-100) == 0);
  CHECK(ec::supported_absolute_response_factor(2, .001, 1e100) == 0);
}

TEST_CASE("compensated retry preserves history and fixed rounding then falls back after six failures",
          "[compression][compensated_response]") {
  ec::ErrorController c(.001, 3, compqsim::FidelityStrategy::kRss);
  c.commit(corrected(.005, 2e-5));
  const double angle = c.used_angle(), lower = c.used_log_norm_lower();
  const double upper = c.used_log_norm_upper();
  const auto before = c.proposal();
  constexpr double measured = .03, rounding = .003;
  auto q = corrected(measured);
  q.alpha += rounding;
  REQUIRE(c.reject_compensated(q, rounding));
  const double cap = .98*std::acos(std::sqrt((1-before.delta)*std::exp(-lower+1e-7)));
  const double allowance = std::sqrt(cap*cap-angle*angle);
  const double expected = .9*std::sin(allowance-rounding)/std::sin(measured);
  CHECK(std::abs(c.proposal().factor/before.factor-expected) < 2e-11);
  auto predicted = corrected(std::asin(expected*std::sin(measured)));
  predicted.alpha += rounding;
  CHECK(c.accepts(predicted));
  for (unsigned attempt = 1; attempt < 6; ++attempt) {
    REQUIRE_FALSE(c.proposal().exact);
    REQUIRE(c.reject_compensated(corrected(.08)));
    CHECK(c.proposal().attempt == attempt+1);
    CHECK(c.used_angle() == angle);
    CHECK(c.used_log_norm_lower() == lower);
    CHECK(c.used_log_norm_upper() == upper);
  }
  REQUIRE(c.proposal().exact);
  CHECK_FALSE(c.reject_compensated(corrected(.08)));
  c.commit(quality(0));
  CHECK(c.completed_stages() == 2);
  CHECK(c.used_angle() == angle);
  CHECK(c.used_log_norm_lower() == lower);
}

TEST_CASE("triangle terminal first compensated retry uses the boundary while RSS reserves retry90",
          "[compression][compensated_response]") {
  ec::ErrorController triangle(.001, 1, compqsim::FidelityStrategy::kTriangle);
  ec::ErrorController rss(.001, 1, compqsim::FidelityStrategy::kRss);
  const auto q = corrected(.08);
  REQUIRE(triangle.reject_compensated(q));
  REQUIRE(rss.reject_compensated(q));
  CHECK(std::abs(rss.proposal().factor-.9*triangle.proposal().factor) < 1e-14);
  const double first = triangle.proposal().factor, rss_first = rss.proposal().factor;
  REQUIRE(triangle.reject_compensated(q));
  REQUIRE(rss.reject_compensated(q));
  CHECK(std::abs(triangle.proposal().factor/first-rss.proposal().factor/rss_first) < 1e-14);
}

TEST_CASE("compensated forecast takes the tighter next-stage or terminal angular limit",
          "[compression][compensated_response]") {
  constexpr double loss = .99*(1-.999);
  for (double angle : {.01, .012}) {
    ec::ErrorController c(.001, 4, compqsim::FidelityStrategy::kRss);
    const auto q = corrected(angle, 0);
    const auto accepted = c.proposal();
    c.commit(q);
    const double factor = c.predict_compensated_factor(q, accepted);
    const double cap = .98*std::acos(std::sqrt(1-loss));
    const double terminal = std::sqrt((cap*cap-angle*angle)/3);
    const double local_overlap = std::pow(std::pow(std::cos(angle/.98), 2), .2)
                               * std::pow(1-loss/2, .8);
    const double local_cap = .98*std::acos(std::sqrt(local_overlap));
    const double local = std::sqrt(local_cap*local_cap-angle*angle);
    CHECK((local < terminal) == (angle == .012));
    CHECK(std::abs(factor-accepted.factor*std::sin(std::min(local, terminal))/std::sin(angle)) < 2e-11);
    CHECK(c.used_angle() == angle);
    CHECK(c.proposal().factor == accepted.factor);
    auto unavailable = q;
    unavailable.norm_interval = false;
    CHECK(c.predict_compensated_factor(unavailable, accepted) == 0);
    CHECK_FALSE(c.reject_compensated(unavailable));
    CHECK(c.proposal().attempt == 0);
  }
}

TEST_CASE("compensated shadow prediction does not replace the measured raw norm ledger",
          "[compression][compensated_response]") {
  ec::ErrorController c(.001, 6, compqsim::FidelityStrategy::kRss);
  for (unsigned i = 0; i < 3; ++i) c.commit(quality(0));
  const auto raw = quality(.003, std::exp(.000266/2));
  const auto accepted = c.proposal();
  c.commit(raw);
  const auto response = ec::make_compensated_response(raw, 2);
  REQUIRE(response.valid);
  const double raw_factor = c.predict_next_factor(raw, accepted);
  CHECK(c.predict_compensated_factor(response.quality, accepted,
        response.gain.alpha_roundoff) > 2*raw_factor);
  CHECK(c.used_log_norm() == raw.log_norm);
  CHECK(c.used_log_norm_lower() == raw.log_norm);
  CHECK(c.used_log_norm_upper() == raw.log_norm);
  CHECK(c.predict_next_factor(raw, accepted) == raw_factor);
}
