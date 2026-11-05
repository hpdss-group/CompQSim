#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>


namespace {
namespace ec = compqsim::compression;
constexpr double kUsage = .98;
constexpr double kLoss = .99 * (1.0 - .999);

// An independently specified two-dimensional unit-state rotation, optionally
// scaled. Exact analytic angle/log-norm telemetry removes trig norm roundoff
// from tests of strict acceptance boundaries.
ec::StageQuality rotation(double angle, double log_norm = 0.0) {
  const std::complex<double> input[] = {{1, 0}, {0, 0}};
  const double scale = std::exp(log_norm / 2);
  const std::complex<double> output[] = {
      {scale * std::cos(angle), 0}, {scale * std::sin(angle), 0}};
  auto q = ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
  q.alpha = angle;
  q.log_norm = log_norm;
  return q;
}

double norm_one_cap() { return std::acos(std::sqrt(1 - kLoss)); }

bool close(double actual, double expected, double tolerance = 3e-13) {
  return std::abs(actual - expected) <= tolerance;
}
}  // namespace

TEST_CASE("fixed angular margin rejects rotations beyond 98 percent of the bound",
          "[compression][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1, compqsim::FidelityStrategy::kRss);
  // Independent physical rotations exercise the fixed policy margin.
  CHECK(controller.accepts(rotation(.985 * norm_one_cap())) == (kUsage > .985));
  CHECK(controller.accepts(rotation(.995 * norm_one_cap())) == (kUsage > .995));
  CHECK(controller.accepts(rotation(.97 * norm_one_cap())));
  CHECK_FALSE(controller.accepts(rotation(1.01 * norm_one_cap())));
  CHECK(controller.used_angle() == 0);
}

TEST_CASE("limited angular usage makes the lower bound strict but preserves norm upper bound",
          "[compression][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1, compqsim::FidelityStrategy::kRss);
  const double delta = controller.proposal().delta;
  const auto lower_equality = rotation(0, std::log1p(-delta));
  CHECK(controller.accepts(lower_equality) == (kUsage == 1));
  // Angular utilization must not silently scale the independent norm budget.
  CHECK(controller.accepts(rotation(0, std::log1p(delta))));
  CHECK_FALSE(controller.accepts(rotation(0, std::log1p(delta) + 1e-8)));
  CHECK(controller.accepts(rotation(0, std::log1p(-delta) + 1e-8)));
}

TEST_CASE("angular usage keeps the measured RSS history unscaled across commits and retries",
          "[compression][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4, compqsim::FidelityStrategy::kRss);
  for (unsigned stage = 1; stage <= 3; ++stage) {
    const auto quality = rotation(.004);
    REQUIRE(controller.accepts(quality));
    controller.commit(quality);
    CHECK(close(controller.used_angle(), .004 * std::sqrt(double(stage))));
  }
  const double used = controller.used_angle();
  const auto bad = rotation(.5);
  for (unsigned attempt = 0; attempt < 6; ++attempt) {
    REQUIRE_FALSE(controller.accepts(bad));
    controller.reject(bad);
    CHECK(controller.used_angle() == used);
    CHECK(controller.completed_stages() == 3);
  }
  REQUIRE(controller.proposal().exact);
  controller.commit(rotation(0));
  CHECK(controller.complete());
  CHECK(controller.used_angle() == used);
}

TEST_CASE("initial and remaining RSS proposal shares use physical angular allowance",
          "[compression][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4,
                                 compqsim::FidelityStrategy::kRss);
  const double cap = .98 * std::acos(std::sqrt((1-kLoss)/(1+kLoss)));
  CHECK(close(controller.proposal().tau, std::sin(cap/2)));
  controller.commit(rotation(.004));
  const double share = std::sqrt((cap-.004)*(cap+.004)/3);
  CHECK(close(controller.proposal().tau, std::sin(share)));
}

TEST_CASE("unnormalized budget search obeys angular usage while retaining its norm model",
          "[compression][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4, compqsim::FidelityStrategy::kRss);
  const auto quality = rotation(.012);
  const auto accepted = controller.proposal();
  controller.commit(quality);
  const double predicted = controller.predict_next_factor(quality, accepted, true, true);
  // Independent geometry of v(s)=(1+s*(cos(a)-1), s*sin(a)). Its angle is
  // atan2(v_y,v_x); solve that equation at the remaining RSS angular allowance.
  const double local_cap = std::sqrt(
      (std::pow(kUsage * norm_one_cap(), 2) - .012 * .012) / 3);
  const double tangent = std::tan(local_cap);
  const double expected_scale = tangent /
      (std::sin(.012) + tangent * (1 - std::cos(.012)));
  CHECK(close(predicted / accepted.factor, expected_scale, 2e-11));
  CHECK(predicted > accepted.factor);
  CHECK(controller.used_angle() == .012);
}

TEST_CASE("angular usage respects norm interval endpoints rather than their center",
          "[compression][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2, compqsim::FidelityStrategy::kRss);
  auto first = rotation(.001);
  first.norm_interval = true;
  first.log_norm_lower = -.0002;
  first.log_norm_upper = .0002;
  controller.commit(first);
  auto second = rotation(.001);
  second.norm_interval = true;
  second.log_norm_lower = -.00085;
  second.log_norm_upper = .0003;
  REQUIRE(controller.accepts(rotation(.001)));
  CHECK_FALSE(controller.accepts(second));
  CHECK_THROWS_AS(controller.commit(second), std::invalid_argument);
  CHECK(controller.used_log_norm_lower() == -.0002);
  CHECK(controller.used_log_norm_upper() == .0002);
}

TEST_CASE("angular usage leaves RMS and exact control and zero H budgets operational",
          "[compression][angle_usage]") {
  ec::ErrorController rms(ec::ControlMode::kRms, .02, .999, 1);
  CHECK(rms.proposal().tau == .02);
  CHECK(rms.angle_usage_ratio() == 1);
  CHECK(rms.budget_angle(.123) == .123);
  CHECK(rms.accepts(rotation(.019)));
  CHECK_FALSE(rms.accepts(rotation(.021)));
  ec::ErrorController exact(ec::ControlMode::kExact, 0, .999, 1);
  REQUIRE(exact.proposal().exact);
  CHECK(exact.budget_angle(.123) == .123);
  CHECK(exact.accepts(rotation(0)));
  ec::ErrorController no_loss(ec::ControlMode::kFidelityModel, 1e-3, 1, 1, compqsim::FidelityStrategy::kRss);
  REQUIRE(no_loss.proposal().exact);
  CHECK(no_loss.accepts(rotation(0)));
  no_loss.commit(rotation(0));
  CHECK(no_loss.complete());
}
