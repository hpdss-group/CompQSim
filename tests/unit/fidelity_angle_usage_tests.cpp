#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

#ifndef COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT
#define COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT 100
#endif

namespace {
namespace ec = compqsim::compression;
constexpr double kUsage = COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT / 100.0;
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

TEST_CASE("angular usage distinguishes 100 99 and 98 percent at the actual boundary",
          "[research][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1);
  // These physical rotations distinguish all three separately built arms.
  CHECK(controller.accepts(rotation(.985 * norm_one_cap())) == (kUsage > .985));
  CHECK(controller.accepts(rotation(.995 * norm_one_cap())) == (kUsage > .995));
  CHECK(controller.accepts(rotation(.97 * norm_one_cap())));
  CHECK_FALSE(controller.accepts(rotation(1.01 * norm_one_cap())));
  CHECK(controller.used_angle() == 0);
}

TEST_CASE("limited angular usage makes the lower bound strict but preserves norm upper bound",
          "[research][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1);
  const double delta = controller.proposal().delta;
  const auto lower_equality = rotation(0, std::log1p(-delta));
  CHECK(controller.accepts(lower_equality) == (kUsage == 1));
  // Angular utilization must not silently scale the independent norm budget.
  CHECK(controller.accepts(rotation(0, std::log1p(delta))));
  CHECK_FALSE(controller.accepts(rotation(0, std::log1p(delta) + 1e-8)));
  CHECK(controller.accepts(rotation(0, std::log1p(-delta) + 1e-8)));
}

TEST_CASE("angular usage keeps the measured RSS history unscaled across commits and retries",
          "[research][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4);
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

TEST_CASE("initial and remaining proposal shares use physical angular allowance",
          "[research][angle_usage]") {
  for (const bool normalized : {false, true}) {
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4,
                                   false, normalized);
    const double cap = kUsage * (normalized ? norm_one_cap()
        : std::acos(std::sqrt((1 - kLoss) / (1 + kLoss))));
    CHECK(close(controller.proposal().tau, std::sin(cap / 2)));
    controller.commit(rotation(.004));
    const double next_share = std::sqrt((cap * cap - .004 * .004) / 3);
    CHECK(close(controller.proposal().tau, std::sin(next_share)));
  }
}

TEST_CASE("normalized rejection scaling responds before the next round trip",
          "[research][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1,
                                 true, true);
  const auto bad = rotation(.04);
  REQUIRE_FALSE(controller.accepts(bad));
  const double before = controller.proposal().factor;
  controller.reject(bad);
  // The measured sin(alpha) response permits this analytic scale. A controller
  // that applies q only at acceptance keeps the old, over-large retry factor.
  const double expected_scale = .9 * std::sin(kUsage * norm_one_cap()) / std::sin(.04);
  CHECK(close(controller.proposal().factor / before, expected_scale));
  CHECK(controller.used_angle() == 0);
}

TEST_CASE("normalized forecast respects local and terminal budgets without mutating history",
          "[research][angle_usage]") {
  for (const double angle : {.01, .012}) {
    CAPTURE(angle, kUsage);
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4,
                                   false, true);
    const auto quality = rotation(angle);
    const auto accepted = controller.proposal();
    controller.commit(quality);
    const auto before = controller.proposal();
    const double factor = controller.predict_next_factor(quality, accepted, true, true);
    const double terminal_share = std::sqrt(
        (std::pow(kUsage * norm_one_cap(), 2) - angle * angle) / 3);
    // Spending 80% of the next-stage log-overlap slack means a weighted
    // geometric mean in overlap-squared units. Derive the physical angular
    // allowance independently in that domain, including both active limits.
    const double old_overlap = std::pow(std::cos(angle / kUsage), 2);
    const double local_overlap = std::pow(old_overlap, .2) * std::pow(1 - kLoss / 2, .8);
    const double local_cap = kUsage * std::acos(std::sqrt(local_overlap));
    const double local_share = std::sqrt(local_cap * local_cap - angle * angle);
    CHECK((local_share < terminal_share) == (angle == .012));
    const double allowed = std::min(local_share, terminal_share);
    const double expected = accepted.factor * std::sin(allowed) / std::sin(angle);
    CHECK(close(factor, expected, 2e-11));
    CHECK(factor > accepted.factor);
    CHECK(controller.used_angle() == angle);
    CHECK(controller.proposal().factor == before.factor);
    CHECK(controller.proposal().tau == before.tau);
    // Exercise the forecast against a fresh real candidate, not only an equation.
    const double predicted_angle = std::asin(std::sin(angle) * factor / accepted.factor);
    CHECK(controller.accepts(rotation(predicted_angle)));
  }
}

TEST_CASE("unnormalized budget search obeys angular usage while retaining its norm model",
          "[research][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4);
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
          "[research][angle_usage]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2);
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
          "[research][angle_usage]") {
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
  ec::ErrorController no_loss(ec::ControlMode::kFidelityModel, 1e-3, 1, 1);
  REQUIRE(no_loss.proposal().exact);
  CHECK(no_loss.accepts(rotation(0)));
  no_loss.commit(rotation(0));
  CHECK(no_loss.complete());
}
