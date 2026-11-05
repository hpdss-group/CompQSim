#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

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

bool close(double actual, double expected, double tolerance = 2e-14) {
  return std::abs(actual - expected) <= tolerance;
}
}  // namespace

TEST_CASE("stage norm endpoints can reject a candidate whose center passes",
          "[compression][stage_norm]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2, strategy);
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
          "[compression][stage_norm]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 3, strategy);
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
          "[compression][stage_norm]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2, strategy);
  const auto first = interval(rotation(0.0), .0004, .0004);
  REQUIRE(controller.accepts(first));
  controller.commit(first);
  REQUIRE(controller.accepts(rotation(0.0)));
  const auto second = interval(rotation(0.0), .0007, .0007);
  // The new uncertainty alone fits the final .00099 allowance; its sum with
  // the already committed .0004 does not. Resetting the ledger would accept it.
  ec::ErrorController fresh(ec::ControlMode::kFidelityModel, 1e-3, .999, 1, strategy);
  REQUIRE(fresh.accepts(second));
  CHECK_FALSE(controller.accepts(second));
  CHECK_THROWS_AS(controller.commit(second), std::invalid_argument);
  CHECK(close(controller.used_log_norm_lower(), first.log_norm_lower));
  CHECK(close(controller.used_log_norm_upper(), first.log_norm_upper));
}

TEST_CASE("rejections and exact fallback preserve cumulative gain uncertainty",
          "[compression][stage_norm]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2,
                                 strategy);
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
          "[compression][stage_norm]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1, strategy);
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

TEST_CASE("projective lambda does not invent a norm penalty during growth",
          "[compression][stage_norm]") {
  ec::DynamicLambda dynamic;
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
