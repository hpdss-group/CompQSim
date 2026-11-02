#include <catch2/catch_test_macros.hpp>

#include "compression/compensated_response.hpp"
#include "compression/dynamic_lambda.hpp"

#include <cmath>
#include <complex>
#include <limits>

namespace {
namespace ec = compqsim::compression;
ec::StageQuality measured_rotation(double angle, double scale) {
  const std::complex<double> input[] = {{1, 0}, {0, 0}};
  const std::complex<double> output[] = {
      {scale * std::cos(angle), 0}, {scale * std::sin(angle), 0}};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
}
}

TEST_CASE("compensated response separates physical direction and fixed gain rounding",
          "[research][compensated_response]") {
  const auto raw = measured_rotation(.02, .97);
  const auto response = ec::make_compensated_response(raw, 2);
  REQUIRE(response.valid);
  REQUIRE(response.gain.gain != 1.0f);
  REQUIRE(response.gain.alpha_roundoff > 0);
  CHECK(std::abs(response.energy - std::pow(std::sin(raw.alpha), 2)) < 1e-14);
  CHECK(response.quality.alpha > raw.alpha);
  CHECK(response.quality.norm_interval);
  CHECK(response.quality.log_norm_lower <= response.quality.log_norm);
  CHECK(response.quality.log_norm_upper >= response.quality.log_norm);
  CHECK(std::abs(response.quality.log_norm) < 2e-7);
  CHECK(raw.log_norm < -.01);
}

TEST_CASE("identity and invalid gain responses do not invent rounding or direction",
          "[research][compensated_response]") {
  const auto identity = ec::make_compensated_response(measured_rotation(0, 1), 2);
  REQUIRE(identity.valid);
  CHECK(identity.energy == 0);
  CHECK(identity.gain.gain == 1);
  CHECK(identity.gain.alpha_roundoff == 0);
  CHECK_FALSE(ec::make_compensated_response(measured_rotation(.02, .97), 0).valid);
  auto invalid = measured_rotation(.02, .97);
  invalid.valid = false;
  CHECK_FALSE(ec::make_compensated_response(invalid, 2).valid);
}

TEST_CASE("response selection releases a shrinking raw forecast with a useful supported gain",
          "[research][compensated_response]") {
  // A larger compensated bound alone is insufficient: raw is still growing
  // from its accepted anchor, so it must keep the measured raw trajectory.
  const auto growing = ec::select_response_factor(2, 3, 1);
  CHECK(growing.factor == 2);
  CHECK_FALSE(growing.compensated);

  // With the same forecasts and a larger accepted anchor, raw is shrinking.
  const auto larger = ec::select_response_factor(2, 3, 3);
  CHECK(larger.factor == 3);
  CHECK(larger.compensated);
  for (double comp : {2.0, 2.0 * (1 + 5e-7), 0.0,
                      std::numeric_limits<double>::quiet_NaN()}) {
    const auto choice = ec::select_response_factor(2, comp, 3);
    CHECK(choice.factor == 2);
    CHECK_FALSE(choice.compensated);
  }
  const auto only = ec::select_response_factor(0, 3, 1);
  CHECK(only.factor == 3);
  CHECK(only.compensated);
  const auto neither = ec::select_response_factor(0, 0, 1);
  CHECK(neither.factor == 1);
  CHECK_FALSE(neither.compensated);
}

TEST_CASE("unsupported ABS predictions cannot select a response path",
          "[research][compensated_response]") {
  CHECK(ec::supported_absolute_response_factor(2, .001, 1e-6) == 2);
  CHECK(ec::supported_absolute_response_factor(0, .001, 1e-6) == 0);
  CHECK(ec::supported_absolute_response_factor(2, 0, 1e-6) == 0);
  CHECK(ec::supported_absolute_response_factor(2, .001, 1e-100) == 0);
  CHECK(ec::supported_absolute_response_factor(2, .001, 1e100) == 0);
  CHECK(ec::supported_absolute_response_factor(
      std::numeric_limits<double>::infinity(), .001, 1e-6) == 0);
}

TEST_CASE("projective lambda response never invents radial drift on extrapolation",
          "[research][compensated_response]") {
  ec::DynamicLambda raw(0, true, true, false), corrected(0, true, true, false);
  corrected.projective_response = true;
  raw.lambda = corrected.lambda = 1;
  constexpr double energy = 1e-5;
  REQUIRE(raw.propose(1, 3, energy, 0) == 3);
  REQUIRE(corrected.propose(1, 3, energy, 0) == 3);
  const auto projected = corrected.observe(3, 9 * energy, 0, true, .001, .001);
  const auto radial = raw.observe(3, 9 * energy, 0, true, .001, .001);
  REQUIRE(projected.model_valid);
  REQUIRE(radial.model_valid);
  CHECK(projected.predicted_log_norm == 0);
  CHECK(projected.norm_budget_error == 0);
  CHECK(std::abs(projected.lambda_after - 1) < 1e-12);
  CHECK(radial.predicted_log_norm > 0);
  CHECK(radial.lambda_after < projected.lambda_after);
}

TEST_CASE("independent lambda banks preserve signed raw observations",
          "[research][compensated_response]") {
  ec::DynamicLambda raw(0, true, true, false), corrected(0, true, true, false);
  corrected.projective_response = true;
  raw.propose(1, 2, 1e-4, -.001);
  corrected.propose(1, 2, 2e-5, 0);
  const auto c = corrected.observe(1, 2e-5, 0, true, .002, .002);
  const auto r = raw.observe(1, 1e-4, -.001, true, .002, .002);
  REQUIRE(c.model_valid);
  REQUIRE(r.model_valid);
  CHECK(c.predicted_log_norm == 0);
  CHECK(std::abs(r.predicted_log_norm + .001) < 1e-15);
  CHECK(raw.energy == 1e-4);
  CHECK(corrected.energy == 2e-5);
}

TEST_CASE("exact fallback clears stale response while preserving learned confidence",
          "[research][compensated_response]") {
  ec::DynamicLambda bank(2, true, true, false);
  bank.projective_response = true;
  bank.lambda = .75;
  bank.first_growth_consumed = true;
  bank.propose(1, 4, 1e-4, 0);
  REQUIRE(bank.model);
  bank.clear_response();
  CHECK_FALSE(bank.model);
  CHECK(bank.a == 0);
  CHECK(bank.p == 0);
  CHECK(bank.energy == 0);
  CHECK(bank.pending_growth_factor == 0);
  CHECK(bank.first_growth_consumed);
  CHECK(bank.projective_response);
  const auto next = bank.observe(1.5, 1e-4, 0, true, .001, .001);
  CHECK_FALSE(next.model_valid);
  CHECK(next.lambda_after == .75);
  CHECK(next.reason == 0);
}
