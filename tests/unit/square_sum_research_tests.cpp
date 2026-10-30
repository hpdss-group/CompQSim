#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <stdexcept>

#include "compression/error_control.hpp"

namespace {
namespace ec = compqsim::compression;

ec::StageQuality rotation(double angle, double scale = 1.0) {
  const std::complex<double> input[] = {{1.0, 0.0}, {0.0, 0.0}};
  const std::complex<double> output[] = {
      {scale * std::cos(angle), 0.0}, {scale * std::sin(angle), 0.0}};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
}
}  // namespace

TEST_CASE("research H accumulates a three-four-five angle pair", "[research][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .997, 2);
  const auto first = rotation(.03), second = rotation(.04);
  REQUIRE(controller.accepts(first));
  controller.commit(first);
  REQUIRE(controller.accepts(second));
  controller.commit(second);
  CHECK(std::abs(controller.used_angle() - .05) < 2e-15);
  CHECK(std::abs(controller.used_log_norm()) < 2e-15);
  CHECK(controller.complete());
}

TEST_CASE("research growth cap changes ordinary calibrated proposals but not terminal cap",
          "[research][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 4);
  const auto tiny = rotation(1e-6);
  for (unsigned stage = 0; stage < 3; ++stage) {
    const auto accepted = controller.proposal();
    REQUIRE(controller.accepts(tiny));
    controller.commit(tiny);
    const double predicted = controller.predict_next_factor(tiny, accepted, true, true);
    const double expected = stage == 2 ? 4.0 : COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP;
    CHECK(std::abs(predicted / accepted.factor - expected) < 1e-12);
    // The ordinary (noncalibrated) predictor must retain its existing cap.
    CHECK(std::abs(controller.predict_next_factor(tiny, accepted, true, false) /
                   accepted.factor - 2.0) < 1e-12);
    controller.set_trial_factor(predicted);
  }
}

TEST_CASE("research acceptance is an empirical estimate not a coherent-error guarantee",
          "[research][control]") {
  constexpr double target = .997;
  constexpr double loss = .99 * (1.0 - target);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, target, 2);
  controller.commit(rotation(.03));
  REQUIRE(controller.accepts(rotation(.04)));
  // Same-sign rotations can really add to .07. The old triangle certificate
  // rejects this pair and its true final fidelity is below the target.
  CHECK(2 * std::log(std::cos(.07)) < std::log1p(-loss));
  CHECK(std::pow(std::cos(.07), 2) < target);
}

TEST_CASE("research H proposal divides remaining squared angular budget",
          "[research][control]") {
  constexpr double target = .99;
  constexpr double loss = .99 * (1.0 - target);
  const double cap = std::acos(std::sqrt((1-loss)/(1+loss)));
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, target, 4);
  CHECK(std::abs(controller.proposal().tau - std::sin(cap/2)) < 2e-15);
  controller.commit(rotation(.03));
  const double expected = std::sin(std::sqrt((cap*cap-.03*.03)/3));
  CHECK(std::abs(controller.proposal().tau - expected) < 2e-15);
}

TEST_CASE("research H still rejects excessive positive and negative norm drift",
          "[research][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .997, 2);
  CHECK_FALSE(controller.accepts(rotation(0.0, 1.01)));
  CHECK_FALSE(controller.accepts(rotation(0.0, .99)));
  CHECK(controller.completed_stages() == 0);
}

TEST_CASE("research calibrated forecast retains the remaining norm budget",
          "[research][control]") {
  constexpr double target = .999, error = .008;
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, target, 8);
  const std::complex<double> input[] = {{1.0, 0.0}, {0.0, 0.0}};
  const std::complex<double> output[] = {{1.0, 0.0}, {error, 0.0}};
  const auto measured = ec::summarize_quality(
      {ec::measure_block_quality(input, output, 2)});
  const auto accepted = controller.proposal();
  REQUIRE(controller.accepts(measured));
  controller.commit(measured);
  const double before_angle = controller.used_angle();
  const double before_norm = controller.used_log_norm();
  const double predicted = controller.predict_next_factor(measured, accepted, true, true);
  // The independent analytic limit is seven equal factors 1+(s*error)^2
  // multiplying the already observed norm. At this fixture the angular and
  // next-stage limits are looser. Linear angle forecasting would be too tight.
  const double norm_allowance = std::log1p(.99*(1-target))-std::log1p(error*error);
  const double scale = std::sqrt(std::expm1(norm_allowance/7))/error;
  REQUIRE(scale > 1.0);
  REQUIRE(scale < 2.0);
  CHECK(std::abs(predicted/accepted.factor-scale) < 2e-10);
  CHECK(controller.used_angle() == before_angle);
  CHECK(controller.used_log_norm() == before_norm);
  CHECK(controller.completed_stages() == 1);
}

TEST_CASE("research rejection and exact fallback retain accepted history",
          "[research][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .997, 2);
  controller.commit(rotation(.03));
  const double angle = controller.used_angle(), norm = controller.used_log_norm();
  const auto bad = rotation(1.0);
  for (unsigned attempt = 0; attempt != 6; ++attempt) {
    REQUIRE_FALSE(controller.proposal().exact);
    REQUIRE_FALSE(controller.accepts(bad));
    CHECK_THROWS_AS(controller.commit(bad), std::invalid_argument);
    controller.reject(bad);
    CHECK(controller.completed_stages() == 1);
    CHECK(controller.used_angle() == angle);
    CHECK(controller.used_log_norm() == norm);
  }
  REQUIRE(controller.proposal().exact);
  CHECK_FALSE(controller.accepts(rotation(1e-6)));
  controller.commit(rotation(0.0));
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm() == norm);
  CHECK(controller.complete());
}

TEST_CASE("research switch leaves RMS and exact control semantics unchanged",
          "[research][control]") {
  ec::ErrorController rms(ec::ControlMode::kRms, .1, .997, 2);
  CHECK(rms.proposal().tau == .1);
  rms.commit(rotation(.03));
  rms.commit(rotation(.04));
  CHECK(std::abs(rms.used_angle()-.07) < 2e-15);
  ec::ErrorController exact(ec::ControlMode::kExact, .1, .997, 1);
  CHECK(exact.proposal().exact);
  CHECK_FALSE(exact.accepts(rotation(.001)));
  exact.commit(rotation(0.0));
  CHECK(exact.used_angle() == 0.0);
}
