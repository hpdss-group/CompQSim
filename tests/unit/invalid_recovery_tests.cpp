#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/invalid_recovery.hpp"
#include <cmath>
#include <complex>
#include <limits>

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
}

TEST_CASE("invalid compensation uses independently measured raw or exact fallback",
          "[invalid_recovery]") {
  ec::ErrorController c(.001, 1);
  const auto raw = measured(.001);
  const auto unavailable = ec::make_compensated_response(raw, 0);
  REQUIRE_FALSE(unavailable.valid);
  CHECK(ec::can_use_raw_after_invalid_compensation(raw, unavailable, true));
  CHECK_FALSE(ec::can_use_raw_after_invalid_compensation(raw, unavailable, false));
  CHECK_FALSE(ec::can_use_raw_after_invalid_compensation(measured(0, 0), unavailable, true));
  const auto overshoot = measured(.2);
  REQUIRE(ec::can_use_raw_after_invalid_compensation(overshoot, unavailable, true));
  CHECK_FALSE(c.accepts(overshoot));
  c.reject(overshoot);
  CHECK(c.completed_stages() == 0);
  c.commit(raw);
  CHECK(c.complete());
  ec::InvalidCandidateRecovery recovery;
  CHECK(recovery.recover(std::numeric_limits<float>::min(), 0x1p-26).absolute_bound == 0);
  ec::ErrorController exact(.001, 1);
  exact.require_exact_fallback();
  CHECK(exact.proposal().exact);
  CHECK(exact.used_angle() == 0);
}
