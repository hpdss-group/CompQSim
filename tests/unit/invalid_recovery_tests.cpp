#include <catch2/catch_test_macros.hpp>

#include "compression/invalid_recovery.hpp"
#include "compression/dynamic_lambda.hpp"

namespace ec = compqsim::compression;

namespace {
ec::StageQuality measured(double angle, double scale = 1.0) {
  const std::complex<double> input[] = {{1, 0}, {0, 0}};
  const std::complex<double> output[] = {{scale * std::cos(angle), 0},
                                        {scale * std::sin(angle), 0}};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
}
}

TEST_CASE("invalid recovery distinguishes collapse, nonfinite, geometry and gain", "[invalid_recovery]") {
  auto raw = measured(.001);
  REQUIRE(raw.valid);
  CHECK(ec::invalid_quality_reason(raw, false, false) == ec::InvalidQualityReason::kNone);
  CHECK(ec::invalid_quality_reason(raw, true, false) == ec::InvalidQualityReason::kGain);
  CHECK(ec::invalid_quality_reason(raw, true, true) == ec::InvalidQualityReason::kNone);
  raw = measured(0, 0);
  CHECK(ec::invalid_quality_reason(raw, true, false) == ec::InvalidQualityReason::kZeroOutput);
  raw.moments.nonfinite = 1;
  CHECK(ec::invalid_quality_reason(raw, true, false) == ec::InvalidQualityReason::kNonfiniteMoments);
  raw.moments.n = std::numeric_limits<double>::quiet_NaN();
  CHECK(ec::invalid_quality_reason(raw, true, false) == ec::InvalidQualityReason::kInputNorm);
  raw = measured(.001);
  raw.valid = false;
  CHECK(ec::invalid_quality_reason(raw, false, true) == ec::InvalidQualityReason::kGeometry);
}

TEST_CASE("half-million-fold invalid extrapolation returns to measured parameter scale", "[invalid_recovery]") {
  constexpr double epsilon = 0x1p-20;
  ec::InvalidCandidateRecovery recovery;
  recovery.accepted(epsilon, false);
  recovery.begin_stage();
  auto next = recovery.recover(530000 * epsilon, 0x1p-26);
  CHECK(next.absolute_bound == epsilon);
  CHECK(next.origin == 1);
  // History does not become a current-stage valid anchor. If it also fails,
  // try the configured initial scale once, then shrink without repeating it.
  next = recovery.recover(epsilon, 0x1p-26);
  CHECK(next.absolute_bound == 0x1p-26);
  CHECK(next.origin == 2);
  next = recovery.recover(0x1p-26, 0x1p-26);
  CHECK(next.absolute_bound == 0x1p-27);
  CHECK(next.origin == 4);
  recovery.observe_valid(0x1p-27);
  next = recovery.recover(0x1p-28, 0x1p-26);
  CHECK(next.origin == 3);
  CHECK(next.anchor_absolute_bound == 0x1p-27);
  CHECK(next.absolute_bound == 0x1p-29);
  recovery.begin_stage();
  CHECK(recovery.recover(530000 * epsilon, 0x1p-26).origin == 1);
  recovery.accepted(0, true);
  CHECK(recovery.historical_absolute_bound() == epsilon);
}

TEST_CASE("invalid recovery has bounded attempts and only a measured commit debits ledger", "[invalid_recovery]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 2);
  ec::InvalidCandidateRecovery recovery;
  recovery.accepted(0x1p-20, false);
  recovery.begin_stage();
  controller.set_trial_factor(530000 * 1.5);
  const auto invalid = measured(0, 0);
  for (unsigned attempt = 0; attempt < 6; ++attempt) {
    auto before = controller.proposal();
    REQUIRE_FALSE(before.exact);
    REQUIRE(before.attempt == attempt);
    CHECK_FALSE(controller.accepts(invalid));
    const auto next = recovery.recover(0x1p-20 * before.factor / 1.5, 0x1p-26);
    controller.reject(invalid);
    if (!controller.proposal().exact) controller.set_trial_factor(next.absolute_bound / 0x1p-20 * 1.5);
    CHECK(controller.completed_stages() == 0);
    CHECK(controller.used_angle() == 0);
    CHECK(controller.used_log_norm() == 0);
  }
  REQUIRE(controller.proposal().exact);
  CHECK(controller.proposal().attempt == 6);
  CHECK_THROWS(controller.reject(invalid));
  const auto exact = measured(0);
  REQUIRE(controller.accepts(exact));
  controller.commit(exact);
  CHECK(controller.completed_stages() == 1);
  CHECK(controller.proposal().attempt == 0);
}

TEST_CASE("historical ABS cannot certify new input and valid overshoot retains 90 percent retry", "[invalid_recovery]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 2);
  auto response = ec::make_compensated_response(measured(.08, .97), 2);
  REQUIRE(response.valid);
  REQUIRE_FALSE(controller.accepts(response.quality));
  ec::InvalidCandidateRecovery recovery;
  recovery.accepted(0x1p-20, false);
  recovery.begin_stage();
  auto next = recovery.recover(530000 * 0x1p-20, 0x1p-26);
  controller.set_trial_factor(next.absolute_bound / 0x1p-20 * 1.5);
  // A previous-stage accepted ABS is merely a new proposal, not acceptance.
  REQUIRE_FALSE(controller.accepts(response.quality));
  CHECK(controller.angle_usage_ratio() == .98);
  const auto before = controller.proposal();
  REQUIRE(controller.reject_compensated(response.quality, response.gain.alpha_roundoff));
  CHECK(controller.proposal().attempt == before.attempt + 1);
  CHECK(controller.proposal().factor < before.factor * .9);
  CHECK(controller.completed_stages() == 0);
  CHECK(controller.used_angle() == 0);
}

TEST_CASE("unresolved directional response probes without limiting reliable response", "[invalid_recovery]") {
  const auto tiny = ec::make_compensated_response(measured(1e-10, .97), 2);
  const auto normal = ec::make_compensated_response(measured(.001, .97), 2);
  REQUIRE(tiny.valid);
  REQUIRE(normal.valid);
  CHECK(ec::unresolved_directional_response(tiny));
  CHECK_FALSE(ec::unresolved_directional_response(normal));
  CHECK(ec::low_response_probe_factor(1.5) == 3.0);
  CHECK(ec::unresolved_raw_response(measured(0)));
  CHECK_FALSE(ec::unresolved_raw_response(measured(.001)));
  // A finite but tiny response formerly fed an arbitrarily large inverse.
  CHECK(std::sin(.03) / std::sqrt(tiny.energy) > 530000);
  ec::DynamicLambda model(0, true, true, true);
  model.propose(1.5, 100, .01, .001);
  const double confidence = model.lambda;
  const auto invalid = model.invalidate_response();
  CHECK_FALSE(model.model);
  CHECK(model.a == 0);
  CHECK(model.lambda == confidence);
  CHECK(invalid.reason == 4);
  CHECK_FALSE(invalid.model_valid);
}

TEST_CASE("unrepresentable smaller ABS requests exact without a ledger debit", "[invalid_recovery]") {
  ec::InvalidCandidateRecovery recovery;
  const auto next = recovery.recover(std::numeric_limits<float>::min(), 0x1p-26);
  CHECK(next.absolute_bound == 0);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 1);
  controller.require_exact_fallback();
  CHECK(controller.proposal().exact);
  CHECK(controller.completed_stages() == 0);
  CHECK(controller.used_log_norm() == 0);
}

TEST_CASE("invalid compensation switches to independently measured raw acceptance or rejection", "[invalid_recovery]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 1);
  const auto raw = measured(.001);
  const auto unavailable = ec::make_compensated_response(raw, 0);
  REQUIRE_FALSE(unavailable.valid);
  REQUIRE(ec::can_use_raw_after_invalid_compensation(raw, unavailable, true));
  CHECK_FALSE(ec::can_use_raw_after_invalid_compensation(raw, unavailable, false));
  CHECK_FALSE(ec::can_use_raw_after_invalid_compensation(measured(0, 0), unavailable, true));
  auto overshoot = measured(.2);
  REQUIRE(ec::can_use_raw_after_invalid_compensation(overshoot, unavailable, true));
  REQUIRE_FALSE(controller.accepts(overshoot));
  const auto old_factor = controller.proposal().factor;
  controller.reject(overshoot);
  CHECK(controller.proposal().factor < old_factor * .5);
  CHECK(controller.completed_stages() == 0);
  ec::DynamicLambda raw_model, compensated_model;
  raw_model.propose(1.5, 3, .000001, 0);
  compensated_model.propose(1.5, 3, .000001, 0);
  compensated_model.invalidate_response();
  CHECK(raw_model.model);
  CHECK_FALSE(compensated_model.model);
  REQUIRE(controller.completed_stages() == 0);
  controller.commit(raw);
  CHECK(controller.complete());
  CHECK(controller.used_angle() == raw.alpha);
}
