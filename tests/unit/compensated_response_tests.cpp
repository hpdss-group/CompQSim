#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"
#include "compression/norm_gain.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

#ifndef COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT
#define COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT 98
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT
#define COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT 100
#endif

namespace {
namespace ec = compqsim::compression;
constexpr double kRetryFraction = COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT / 100.0;
constexpr double kUsage = COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT / 100.0;
constexpr double kLoss = .99 * (1 - .999);

ec::StageQuality rotation(double angle, double log_norm = 0.0,
                          std::complex<double> phase = {1, 0}) {
  const std::complex<double> input[] = {{1, 0}, {0, 0}};
  const double scale = std::exp(log_norm / 2);
  const std::complex<double> output[] = {
      phase * (scale * std::cos(angle)), phase * (scale * std::sin(angle))};
  auto quality = ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
  quality.alpha = angle;
  quality.log_norm = log_norm;
  return quality;
}

ec::StageQuality corrected(double angle, double norm_pad = 1e-7,
                           double angle_pad = 0.0,
                           std::complex<double> phase = {1, 0}) {
  auto quality = rotation(angle, 0, phase);
  quality.alpha += angle_pad;
  quality.norm_interval = true;
  quality.log_norm_lower = -norm_pad;
  quality.log_norm_upper = norm_pad;
  return quality;
}

ec::StageQuality corrected_gain(const ec::NormGainQuality& gain) {
  auto quality = gain.nominal;
  quality.alpha += gain.alpha_roundoff;
  quality.norm_interval = true;
  quality.log_norm_lower = gain.log_norm_lower;
  quality.log_norm_upper = gain.log_norm_upper;
  return quality;
}

bool close(double a, double b, double tolerance = 2e-11) {
  return std::abs(a - b) <= tolerance;
}
}  // namespace

TEST_CASE("compensated slight angular excess retries without mandatory halving",
          "[research][compensated_response][compensated_retry_margin]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 1);
  const double angle = 1.03 * kUsage * std::acos(std::sqrt(1 - kLoss));
  const auto quality = corrected(angle);
  REQUIRE_FALSE(controller.accepts(quality));
  const auto before = controller.proposal();
  REQUIRE(controller.reject_compensated(quality));
  const double scale = controller.proposal().factor / before.factor;
  // Independent overlap geometry with the actual negative norm endpoint.
  const double allowance = kUsage * std::acos(std::sqrt((1 - kLoss) * std::exp(1e-7)));
  CHECK(close(scale, kRetryFraction * std::sin(allowance) / std::sin(angle)));
  CHECK(scale > .95 * kRetryFraction);
  CHECK(scale < kRetryFraction);
  CHECK(controller.proposal().attempt == 1);
  CHECK(controller.used_angle() == 0);
  CHECK(controller.used_log_norm_lower() == 0);
  CHECK(controller.used_log_norm_upper() == 0);
  const double predicted = std::asin(scale * std::sin(angle));
  CHECK(controller.accepts(corrected(predicted)));
}

TEST_CASE("compensated retries retain fixed gain roundoff instead of shrinking it",
          "[research][compensated_response][compensated_retry_margin]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 1);
  constexpr double measured_angle = .04, angle_pad = .003;
  const auto quality = corrected(measured_angle, 0, angle_pad);
  const double before = controller.proposal().factor;
  REQUIRE(controller.reject_compensated(quality, angle_pad));
  const double allowance = kUsage * std::acos(std::sqrt(1 - kLoss));
  const double expected = kRetryFraction * std::sin(allowance - angle_pad) / std::sin(measured_angle);
  const double scale = controller.proposal().factor / before;
  CHECK(close(scale, expected));
  CHECK(controller.accepts(corrected(std::asin(scale * std::sin(measured_angle)), 0, angle_pad)));
}

TEST_CASE("opposite original radial errors give the same compensated angular response",
          "[research][compensated_response]") {
  // Power-of-two gains are exactly representable. Both raw states have the
  // same direction, despite a factor sixteen difference in squared norm.
  const auto high_gain = ec::make_norm_gain_quality(rotation(.04, std::log(4.0)), 2);
  const auto low_gain = ec::make_norm_gain_quality(rotation(.04, std::log(.25)), 2);
  REQUIRE(high_gain.valid);
  REQUIRE(low_gain.valid);
  CHECK(high_gain.gain == .5f);
  CHECK(low_gain.gain == 2.0f);
  ec::ErrorController high(ec::ControlMode::kFidelityModel, .001, .999, 1);
  ec::ErrorController low(ec::ControlMode::kFidelityModel, .001, .999, 1);
  REQUIRE(high.reject_compensated(corrected_gain(high_gain), high_gain.alpha_roundoff));
  REQUIRE(low.reject_compensated(corrected_gain(low_gain), low_gain.alpha_roundoff));
  CHECK(close(high.proposal().factor, low.proposal().factor));
}

TEST_CASE("compensated retry preserves prior angular and norm interval history",
          "[research][compensated_response][compensated_retry_margin]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 3);
  controller.commit(corrected(.005, 2e-5));
  const double angle = controller.used_angle();
  const double lower = controller.used_log_norm_lower(), upper = controller.used_log_norm_upper();
  const auto quality = corrected(.03);
  const auto before = controller.proposal();
  REQUIRE(controller.reject_compensated(quality));
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm_lower() == lower);
  CHECK(controller.used_log_norm_upper() == upper);
  CHECK(controller.completed_stages() == 1);
  const double cap = kUsage * std::acos(std::sqrt((1 - before.delta) * std::exp(-lower + 1e-7)));
  const double allowed = std::sqrt(cap * cap - angle * angle);
  const double scale = controller.proposal().factor / before.factor;
  CHECK(close(scale, kRetryFraction * std::sin(allowed) / std::sin(.03)));
  const auto next = corrected(std::asin(scale * std::sin(.03)));
  REQUIRE(controller.accepts(next));
  controller.commit(next);
  CHECK(close(controller.used_angle(), std::hypot(angle, next.alpha)));
  CHECK(close(controller.used_log_norm_lower(), lower - 1e-7));
  CHECK(close(controller.used_log_norm_upper(), upper + 1e-7));
}

TEST_CASE("unavailable compensated retries leave the entire controller untouched",
          "[research][compensated_response]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 2);
  controller.commit(corrected(.001));
  auto quality = corrected(.04);
  double angle_pad = 0;
  SECTION("invalid quality") { quality.valid = false; }
  SECTION("missing gain interval") { quality.norm_interval = false; }
  SECTION("nonfinite roundoff") { angle_pad = std::numeric_limits<double>::quiet_NaN(); }
  SECTION("negative roundoff") { angle_pad = -1e-7; }
  SECTION("zero measured response") { angle_pad = quality.alpha; }
  SECTION("norm endpoint alone exhausts budget") { quality.log_norm_upper = .01; }
  SECTION("already accepted candidate") { quality = corrected(.001); }
  const auto before = controller.proposal();
  const double angle = controller.used_angle(), lower = controller.used_log_norm_lower();
  const double upper = controller.used_log_norm_upper();
  CHECK_FALSE(controller.reject_compensated(quality, angle_pad));
  CHECK(controller.proposal().factor == before.factor);
  CHECK(controller.proposal().attempt == before.attempt);
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm_lower() == lower);
  CHECK(controller.used_log_norm_upper() == upper);
}

TEST_CASE("six compensated rejections still terminate in the original exact fallback",
          "[research][compensated_response]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 2);
  controller.commit(corrected(.001));
  const double angle = controller.used_angle(), lower = controller.used_log_norm_lower();
  for (unsigned attempt = 0; attempt < 6; ++attempt) {
    REQUIRE_FALSE(controller.proposal().exact);
    REQUIRE(controller.reject_compensated(corrected(.08)));
    CHECK(controller.proposal().attempt == attempt + 1);
  }
  REQUIRE(controller.proposal().exact);
  CHECK_FALSE(controller.reject_compensated(corrected(.08)));
  controller.commit(rotation(0));
  CHECK(controller.complete());
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm_lower() == lower);
}

TEST_CASE("compensated forecasting honors both next-stage and terminal angular limits",
          "[research][compensated_response]") {
  for (double angle : {.01, .012}) {
    CAPTURE(angle, kUsage);
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 4);
    const auto quality = corrected(angle, 0);
    const auto accepted = controller.proposal();
    controller.commit(quality);
    const auto before = controller.proposal();
    const double factor = controller.predict_compensated_factor(quality, accepted);
    REQUIRE(factor > 0);
    const double cap = kUsage * std::acos(std::sqrt(1 - kLoss));
    const double terminal_share = std::sqrt((cap * cap - angle * angle) / 3);
    const double old_overlap = std::pow(std::cos(angle / kUsage), 2);
    const double local_overlap = std::pow(old_overlap, .2) * std::pow(1 - kLoss / 2, .8);
    const double local_cap = kUsage * std::acos(std::sqrt(local_overlap));
    const double local_share = std::sqrt(local_cap * local_cap - angle * angle);
    CHECK((local_share < terminal_share) == (angle == .012));
    const double allowed = std::min(local_share, terminal_share);
    CHECK(close(factor, accepted.factor * std::sin(allowed) / std::sin(angle)));
    CHECK(controller.used_angle() == angle);
    CHECK(controller.proposal().factor == before.factor);
    CHECK(controller.proposal().attempt == before.attempt);
  }
}

TEST_CASE("compensated forecasting is phase invariant and reserves multiplication roundoff",
          "[research][compensated_response]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 4);
  const auto real = corrected(.01, 0), imaginary = corrected(.01, 0, 0, {0, 1});
  REQUIRE(imaginary.relative_l2 > 1);
  REQUIRE(real.relative_l2 < .02);
  const auto accepted = controller.proposal();
  controller.commit(real);
  const double factor = controller.predict_compensated_factor(real, accepted);
  CHECK(close(factor, controller.predict_compensated_factor(imaginary, accepted)));
  auto padded = real;
  constexpr double angle_pad = .002;
  padded.alpha += angle_pad;
  const double padded_factor = controller.predict_compensated_factor(padded, accepted, angle_pad);
  REQUIRE(padded_factor > 0);
  CHECK(padded_factor < factor);
  const double budget_angle = std::asin(factor / accepted.factor * std::sin(.01));
  CHECK(close(padded_factor, accepted.factor * std::sin(budget_angle - angle_pad) / std::sin(.01)));
}

TEST_CASE("shadow compensated forecast preserves the actual raw norm ledger and old predictor",
          "[research][compensated_response]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 6);
  for (unsigned i = 0; i < 3; ++i) controller.commit(rotation(0));
  const auto raw = rotation(.003, .000266);
  const auto accepted = controller.proposal();
  controller.commit(raw);
  const auto gain = ec::make_norm_gain_quality(raw, 2);
  REQUIRE(gain.valid);
  const double raw_before = controller.predict_next_factor(raw, accepted, true, true);
  const double predicted = controller.predict_compensated_factor(
      corrected_gain(gain), accepted, gain.alpha_roundoff);
  CHECK(predicted > raw_before * 2);
  CHECK(controller.used_log_norm() == raw.log_norm);
  CHECK(controller.used_log_norm_lower() == raw.log_norm);
  CHECK(controller.used_log_norm_upper() == raw.log_norm);
  CHECK(controller.predict_next_factor(raw, accepted, true, true) == raw_before);
}

TEST_CASE("compensated forecasts explicitly decline stale zero or unusable responses",
          "[research][compensated_response]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 3);
  auto quality = corrected(.002);
  auto accepted = controller.proposal();
  CHECK(controller.predict_compensated_factor(quality, accepted) == 0);
  controller.commit(quality);
  SECTION("zero response") { quality = corrected(0); }
  SECTION("missing gain interval") { quality.norm_interval = false; }
  SECTION("stale proposal") { ++accepted.stage; }
  SECTION("exact accepted proposal") { accepted.exact = true; }
  SECTION("unusable future norm interval") { quality.log_norm_upper = .1; }
  CHECK(controller.predict_compensated_factor(quality, accepted) == 0);
  CHECK(controller.completed_stages() == 1);
  CHECK(controller.proposal().attempt == 0);
}

TEST_CASE("participation forecast rescales raw and compensated physical ABS", "[research][compensated_response][participation]") {
  for (unsigned stages : {2u, 5u}) {
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, stages);
    const auto raw = rotation(.002, 1e-6);
    const auto accepted = controller.proposal();
    controller.commit(raw);
    const auto gain = ec::make_norm_gain_quality(raw, 2);
    REQUIRE(gain.valid);
    const auto compensated = corrected_gain(gain);
    const double raw_base = controller.predict_next_factor(raw, accepted, true, true);
    const double comp_base = controller.predict_compensated_factor(compensated, accepted, gain.alpha_roundoff);
    REQUIRE(raw_base > 0);
    REQUIRE(comp_base > 0);
    // Unknown next participation is bounded by the full 4096 scalars. Both
    // proposal branches must pay the 64->4096 factor, not just train lambda.
    const double scale = std::sqrt(4096. / 64.);
    CHECK(close(controller.predict_next_factor(raw, accepted, true, true, scale), raw_base / scale));
    CHECK(close(controller.predict_compensated_factor(compensated, accepted,
        gain.alpha_roundoff, scale), comp_base / scale));
    CHECK(controller.predict_next_factor(raw, accepted, true, true, 1) == raw_base);
    CHECK(controller.predict_compensated_factor(compensated, accepted,
        gain.alpha_roundoff, 1) == comp_base);
    CHECK(controller.used_angle() == raw.alpha);
    CHECK(controller.used_log_norm() == raw.log_norm);
    CHECK(controller.predict_next_factor(raw, accepted, true, true, 0) == controller.proposal().factor);
    CHECK(controller.predict_compensated_factor(compensated, accepted, gain.alpha_roundoff, 0) == 0);
  }
}
