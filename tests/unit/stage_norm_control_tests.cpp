#include <catch2/catch_test_macros.hpp>

#include "compression/dynamic_lambda.hpp"
#include "compression/error_control.hpp"
#include "compression/norm_gain.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace {
namespace ec = compqsim::compression;

ec::StageQuality rotation(double angle, double log_norm = 0.0, bool imaginary = false) {
  const std::complex<double> input[] = {{1.0, 0.0}, {0.0, 0.0}};
  const double scale = std::exp(log_norm / 2.0);
  const std::complex<double> phase = imaginary ? std::complex<double>(0.0, 1.0)
                                              : std::complex<double>(1.0, 0.0);
  const std::complex<double> output[] = {
      phase * (scale * std::cos(angle)), phase * (scale * std::sin(angle))};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
}

ec::StageQuality interval(ec::StageQuality quality, double lower_pad, double upper_pad) {
  quality.norm_interval = true;
  quality.log_norm_lower = quality.log_norm - lower_pad;
  quality.log_norm_upper = quality.log_norm + upper_pad;
  return quality;
}

double angle_after(double used, double local, unsigned repetitions = 1) {
#if COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
  return std::hypot(used, std::sqrt(double(repetitions)) * local);
#else
  return used + repetitions * local;
#endif
}

bool close(double actual, double expected, double tolerance = 2e-14) {
  return std::abs(actual - expected) <= tolerance;
}
}  // namespace

TEST_CASE("stage norm endpoints can reject a candidate whose center passes",
          "[research][stage_norm]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2);
  const auto center = rotation(0.0);
  REQUIRE(controller.accepts(center));
  // First-stage allowance is .000495. Either endpoint independently fails.
  CHECK_FALSE(controller.accepts(interval(center, 0.0, .0006)));
  CHECK_FALSE(controller.accepts(interval(center, .0006, 0.0)));
  CHECK(controller.completed_stages() == 0);
  CHECK(controller.used_log_norm_lower() == 0);
  CHECK(controller.used_log_norm_upper() == 0);
}

TEST_CASE("opposite norm centers cancel while uncertainty widths accumulate",
          "[research][stage_norm]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 3);
  const auto first = interval(rotation(.001, .0001), .00002, .00003);
  const auto second = interval(rotation(.001, -.0001), .00004, .00005);
  REQUIRE(controller.accepts(first));
  controller.commit(first);
  REQUIRE(controller.accepts(second));
  controller.commit(second);
  CHECK(close(controller.used_log_norm(), first.log_norm + second.log_norm));
  CHECK(close(controller.used_log_norm_lower(),
              first.log_norm_lower + second.log_norm_lower));
  CHECK(close(controller.used_log_norm_upper(),
              first.log_norm_upper + second.log_norm_upper));
  CHECK(std::abs(controller.used_log_norm()) < 1e-14);
  CHECK(controller.used_log_norm_lower() < -.000059999);
  CHECK(controller.used_log_norm_upper() > .000079999);
}

TEST_CASE("earlier gain uncertainty is included in a later stage acceptance",
          "[research][stage_norm]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2);
  const auto first = interval(rotation(0.0), .0004, .0004);
  REQUIRE(controller.accepts(first));
  controller.commit(first);
  REQUIRE(controller.accepts(rotation(0.0)));
  const auto second = interval(rotation(0.0), .0007, .0007);
  // The new uncertainty alone fits the final .00099 allowance; its sum with
  // the already committed .0004 does not. Resetting the ledger would accept it.
  ec::ErrorController fresh(ec::ControlMode::kFidelityModel, 1e-3, .999, 1);
  REQUIRE(fresh.accepts(second));
  CHECK_FALSE(controller.accepts(second));
  CHECK_THROWS_AS(controller.commit(second), std::invalid_argument);
  CHECK(close(controller.used_log_norm_lower(), first.log_norm_lower));
  CHECK(close(controller.used_log_norm_upper(), first.log_norm_upper));
}

TEST_CASE("rejections and exact fallback preserve cumulative gain uncertainty",
          "[research][stage_norm]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2,
                                 false, true);
  const auto first = interval(rotation(.001), .00002, .00003);
  REQUIRE(controller.accepts(first));
  controller.commit(first);
  const double angle = controller.used_angle(), center = controller.used_log_norm();
  const double lower = controller.used_log_norm_lower(), upper = controller.used_log_norm_upper();
  const auto bad = interval(rotation(.5), .00001, .00001);
  for (unsigned attempt = 0; attempt != 6; ++attempt) {
    REQUIRE_FALSE(controller.proposal().exact);
    REQUIRE_FALSE(controller.accepts(bad));
    controller.reject(bad);
    CHECK(controller.used_angle() == angle);
    CHECK(controller.used_log_norm() == center);
    CHECK(controller.used_log_norm_lower() == lower);
    CHECK(controller.used_log_norm_upper() == upper);
  }
  REQUIRE(controller.proposal().exact);
  REQUIRE(controller.accepts(rotation(0.0)));
  controller.commit(rotation(0.0));
  CHECK(controller.complete());
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm() == center);
  CHECK(controller.used_log_norm_lower() == lower);
  CHECK(controller.used_log_norm_upper() == upper);
}

TEST_CASE("active norm intervals must be finite and enclose their center",
          "[research][stage_norm]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1);
  auto candidate = interval(rotation(0.0), 1e-7, 1e-7);
  REQUIRE(controller.accepts(candidate));
  SECTION("lower exceeds center") { candidate.log_norm_lower = candidate.log_norm + 1e-8; }
  SECTION("upper precedes center") { candidate.log_norm_upper = candidate.log_norm - 1e-8; }
  SECTION("NaN lower") { candidate.log_norm_lower = std::numeric_limits<double>::quiet_NaN(); }
  SECTION("infinite upper") { candidate.log_norm_upper = std::numeric_limits<double>::infinity(); }
  CHECK_FALSE(controller.accepts(candidate));
  CHECK_THROWS_AS(controller.commit(candidate), std::invalid_argument);
  CHECK(controller.completed_stages() == 0);
}

TEST_CASE("normalized proposal uses the unit norm angular allowance",
          "[research][stage_norm]") {
  constexpr double loss = .99 * (1.0 - .999);
  const double cap = std::acos(std::sqrt(1.0 - loss));
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4,
                                 false, true);
#if COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
  const double share = cap / 2;
#else
  const double share = cap / 4;
#endif
  CHECK(close(controller.proposal().tau, std::sin(share)));
  // A unit-norm candidate beyond this cap cannot borrow positive norm drift.
  ec::ErrorController one(ec::ControlMode::kFidelityModel, 1e-3, .999, 1,
                          false, true);
  CHECK(one.accepts(rotation(.999 * cap)));
  CHECK_FALSE(one.accepts(rotation(1.001 * cap)));
}

TEST_CASE("normalized forecast respects remaining angular budget and is read only",
          "[research][stage_norm]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4,
                                 false, true);
  const auto quality = interval(rotation(.002), 1e-7, 1e-7);
  const auto accepted = controller.proposal();
  REQUIRE(controller.accepts(quality));
  controller.commit(quality);
  const auto next = controller.proposal();
  const double old_angle = controller.used_angle();
  const double old_lower = controller.used_log_norm_lower(), old_upper = controller.used_log_norm_upper();
  const double predicted = controller.predict_next_factor(quality, accepted, true, true);
  REQUIRE(std::isfinite(predicted));
  REQUIRE(predicted > accepted.factor);
  const double scaled_sine = (predicted / accepted.factor) * std::sin(quality.alpha);
  REQUIRE(scaled_sine < 1);
  const double predicted_angle = std::asin(scaled_sine);
  const double next_angle = angle_after(old_angle, predicted_angle);
  const double terminal_angle = angle_after(old_angle, predicted_angle, 3);
  CHECK(old_lower + 2 * std::log(std::cos(next_angle)) >= std::log1p(-next.delta) - 1e-12);
  CHECK(old_lower + 2 * std::log(std::cos(terminal_angle)) >= std::log1p(-.99 * (1-.999)) - 1e-12);
  CHECK(controller.used_angle() == old_angle);
  CHECK(controller.used_log_norm_lower() == old_lower);
  CHECK(controller.used_log_norm_upper() == old_upper);
  CHECK(controller.completed_stages() == 1);
}

TEST_CASE("normalized forecast uses direction rather than global phase L2 distance",
          "[research][stage_norm]") {
  ec::ErrorController real(ec::ControlMode::kFidelityModel, 1e-3, .999, 4, false, true);
  ec::ErrorController imaginary(ec::ControlMode::kFidelityModel, 1e-3, .999, 4, false, true);
  const auto qr = rotation(.002), qi = rotation(.002, 0.0, true);
  REQUIRE(qi.relative_l2 > 1);
  REQUIRE(qr.relative_l2 < .003);
  REQUIRE(close(qr.alpha, qi.alpha));
  const auto ar = real.proposal(), ai = imaginary.proposal();
  real.commit(qr);
  imaginary.commit(qi);
  const double pr = real.predict_next_factor(qr, ar, true, true);
  const double pi = imaginary.predict_next_factor(qi, ai, true, true);
  CHECK(std::abs(pr / pi - 1) < 1e-10);
  ec::ErrorController zero(ec::ControlMode::kFidelityModel, 1e-3, .999, 4, false, true);
  const auto qzero = rotation(0.0, 0.0, true);
  const auto azero = zero.proposal();
  zero.commit(qzero);
  CHECK(zero.predict_next_factor(qzero, azero, true, true) == azero.factor);
}

TEST_CASE("projective lambda does not invent a norm penalty during growth",
          "[research][stage_norm]") {
  ec::DynamicLambda dynamic(0.0, true, true, true);
  dynamic.projective_response = true;
  constexpr double current = 2, budget = 8, energy = 1e-6;
  const double proposed = dynamic.propose(current, budget, energy, 0.0);
  REQUIRE(proposed > current);
  const double scale = proposed / current;
  const auto trace = dynamic.observe(proposed, energy * scale * scale, 0.0, true,
                                     .0001, .0001, true);
  REQUIRE(trace.model_valid);
  CHECK(trace.predicted_log_norm == 0.0);
  CHECK(trace.norm_budget_error == 0.0);
  CHECK(trace.energy_log_error < 1e-12);
  CHECK(std::abs(trace.lambda_after - 1.0) < 1e-12);
}
