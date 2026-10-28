#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include "compression/error_control.hpp"

namespace {
namespace ec = compqsim::compression;
using C = std::complex<double>;

ec::StageQuality perturbation(double angle, double scale = 1.0) {
  const C input[] = {{1.0, 0.0}, {0.0, 0.0}};
  const C output[] = {{scale * std::cos(angle), 0.0}, {scale * std::sin(angle), 0.0}};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
}

void close(double actual, double expected, double tolerance = 2e-8) {
  CAPTURE(actual, expected);
  CHECK(std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected)));
}
}  // namespace

TEST_CASE("feedback prediction uses cumulative angle and norm slack at the same stage",
          "[compression][prediction]") {
  for (const bool norm_history : {false, true}) {
    CAPTURE(norm_history);
    ec::ErrorController loose(ec::ControlMode::kFidelityModel, .001, .999, 4);
    ec::ErrorController tight(ec::ControlMode::kFidelityModel, .001, .999, 4);
    loose.commit(perturbation(0.0));
    tight.commit(norm_history ? perturbation(0.0, 1.00012) : perturbation(.014));
    const auto same_last = norm_history ? perturbation(0.0, 1.00011) : perturbation(.006);
    const auto previous_loose = loose.proposal(), previous_tight = tight.proposal();
    REQUIRE(loose.accepts(same_last));
    REQUIRE(tight.accepts(same_last));
    loose.commit(same_last);
    tight.commit(same_last);
    REQUIRE(loose.completed_stages() == tight.completed_stages());
    const auto loose_factor = loose.predict_next_factor(same_last, previous_loose, true);
    const auto tight_factor = tight.predict_next_factor(same_last, previous_tight, true);
    CHECK(std::isfinite(loose_factor));
    CHECK(std::isfinite(tight_factor));
    CHECK(tight_factor > 0.0);
    CHECK(tight_factor < loose_factor);  // Position and last error alone cannot pass.
    if (norm_history) CHECK(tight.used_log_norm() > loose.used_log_norm());
    else CHECK(tight.used_angle() > loose.used_angle());
    // Prediction alone neither updates the ledger nor changes a live proposal.
    CHECK(loose.proposal().factor == previous_loose.factor);
    CHECK(tight.proposal().factor == previous_tight.factor);
    CHECK(loose.proposal().attempt == 0);
    CHECK(tight.proposal().attempt == 0);
  }
}

TEST_CASE("feedback prediction obeys independent closed form upper and lower norm boundaries",
          "[compression][prediction]") {
  for (const double scale : {1.0001, .9999}) {
    CAPTURE(scale);
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 4);
    const auto previous = controller.proposal();
    const auto measured = perturbation(0.0, scale);
    REQUIRE(controller.accepts(measured));
    controller.commit(measured);
    const auto next = controller.proposal();
    const double ledger = controller.used_log_norm();
    const double slack = scale > 1.0 ? std::log1p(next.delta) - ledger
                                    : ledger - std::log1p(-next.delta);
    // Pure scale errors have alpha=0. Their exact next norm is
    // (1+(scale-1)*s)^2, giving an analytic root independent of model search.
    const double root = scale > 1.0 ? std::expm1(.4 * slack) / (scale - 1.0)
                                   : -std::expm1(-.4 * slack) / (1.0 - scale);
    REQUIRE(root > 0.0);
    REQUIRE(root < 2.0);  // This fixture is bound-limited, not growth-clamped.
    const double predicted = controller.predict_next_factor(measured, previous, true);
    close(predicted / previous.factor, root);
    const double increment = 2.0 * std::log1p((scale - 1.0) * predicted / previous.factor);
    CHECK(std::abs(increment) <= .8 * slack + 1e-12);
    CHECK(controller.used_angle() == 0.0);
    CHECK(controller.used_log_norm() == ledger);
    CHECK(controller.completed_stages() == 1);
    const bool rejected_before = controller.accepts(perturbation(0.0, 1.002));
    controller.set_trial_factor(predicted);
    CHECK(controller.accepts(perturbation(0.0, 1.002)) == rejected_before);
    CHECK_FALSE(rejected_before);  // Prediction cannot relax H acceptance.
  }
}

TEST_CASE("feedback RMS factors cancel the change in next stage tau",
          "[compression][prediction]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 4);
  const auto previous = controller.proposal();
  const auto measured = perturbation(.006);
  controller.commit(measured);
  const auto next = controller.proposal();
  REQUIRE(next.tau != previous.tau);
  const double absolute = controller.predict_next_factor(measured, previous, true);
  const double rms = controller.predict_next_factor(measured, previous, false);
  REQUIRE(absolute > 0.0);
  REQUIRE(rms > 0.0);
  close(rms * next.tau, absolute * previous.tau, 2e-13);
  CHECK(rms != absolute);
  CHECK(absolute <= 2.0 * previous.factor);
  CHECK(controller.proposal().factor == previous.factor);
}

TEST_CASE("feedback prediction reserves an independent angular share for every remaining stage",
          "[compression][prediction]") {
  constexpr double target = .999, observed_angle = .001;
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, target, 100);
  const auto previous = controller.proposal();
  const auto measured = perturbation(observed_angle);
  REQUIRE(controller.accepts(measured));
  controller.commit(measured);
  const double loss = .99 * (1.0 - target);
  const double total_angle = std::acos(std::sqrt((1.0 - loss) / (1.0 + loss)));
  const double tangent = std::tan((total_angle - controller.used_angle()) / 99.0);
  // Exact geometry of (1+s*(cos(a)-1), s*sin(a)), without using the
  // predictor's moments or numerical feasible-region search.
  const double root = tangent /
      (std::sin(observed_angle) - tangent * (std::cos(observed_angle) - 1.0));
  REQUIRE(root > 0.0);
  REQUIRE(root < 1.0);
  const double factor = controller.predict_next_factor(measured, previous, true);
  close(factor / previous.factor, root);
  CHECK(factor < previous.factor);
}

TEST_CASE("feedback model search can cross an infeasible gap without missing the later phase interval",
          "[compression][prediction]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 4);
  const auto previous = controller.proposal();
  const auto phase_flip = perturbation(0.0, -1.0);
  REQUIRE(phase_flip.alpha == 0.0);
  REQUIRE(phase_flip.log_norm == 0.0);
  controller.commit(phase_flip);
  // u+s*(-u-u) has squared norm (1-2s)^2. It vanishes at s=.5,
  // yet the second admissible interval surrounds s=1 (the accepted phase).
  const double upper_slack = std::log1p(controller.proposal().delta);
  const double later_root = (1.0 + std::exp(.4 * upper_slack)) / 2.0;
  const double predicted = controller.predict_next_factor(phase_flip, previous, true);
  close(predicted / previous.factor, later_root);
  CHECK(predicted > previous.factor);
}

TEST_CASE("feedback prediction preserves zero exact unsupported and completed behavior",
          "[compression][prediction]") {
  const auto identity = perturbation(0.0);
  for (const auto mode : {ec::ControlMode::kFidelityModel, ec::ControlMode::kRms,
                          ec::ControlMode::kExact}) {
    ec::ErrorController controller(mode, .001, .999, 3);
    const auto previous = controller.proposal();
    controller.commit(identity);
    CHECK(controller.predict_next_factor(identity, previous, true) == controller.proposal().factor);
    CHECK(controller.predict_next_factor(identity, previous, false) == controller.proposal().factor);
  }
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 3);
  controller.commit(perturbation(.005));
  const auto angle = controller.used_angle(), norm = controller.used_log_norm();
  for (unsigned attempt = 0; attempt < 6; ++attempt) controller.reject(perturbation(0.0, 2.0));
  const auto exact = controller.proposal();
  REQUIRE(exact.exact);
  controller.commit(identity);
  CHECK(controller.predict_next_factor(identity, exact, true) == 1.5);
  CHECK(controller.predict_next_factor(identity, exact, false) == 1.5);
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm() == norm);
  CHECK(controller.proposal().attempt == 0);

  ec::ErrorController completed(ec::ControlMode::kFidelityModel, .001, .999, 1);
  const auto last = completed.proposal();
  const auto measured = perturbation(.006);
  completed.commit(measured);
  REQUIRE(completed.complete());
  CHECK(completed.predict_next_factor(measured, last, true) == last.factor);
  CHECK(completed.predict_next_factor(measured, last, false) == last.factor);
}

TEST_CASE("feedback prediction fails closed for invalid stale or overflowing model data",
          "[compression][prediction]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 4);
  const auto previous = controller.proposal();
  const auto measured = perturbation(.006);
  CHECK(controller.predict_next_factor(measured, previous, true) == previous.factor);
  controller.commit(measured);
  const auto baseline = controller.proposal().factor;
  std::vector<ec::StageQuality> invalid(5, measured);
  invalid[0].valid = false;
  invalid[1].alpha = std::numeric_limits<double>::quiet_NaN();
  invalid[2].log_norm = std::numeric_limits<double>::infinity();
  invalid[3].moments.n = std::numeric_limits<double>::denorm_min();
  invalid[3].moments.e = std::numeric_limits<double>::max();
  invalid[4].moments.nonfinite = 1;
  for (const auto& bad : invalid)
    for (const bool absolute : {false, true})
      CHECK(controller.predict_next_factor(bad, previous, absolute) == baseline);
  for (const double bad_factor : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::max()}) {
    auto stale = previous;
    stale.factor = bad_factor;
    CHECK(controller.predict_next_factor(measured, stale, true) == baseline);
  }
  auto stale = previous;
  ++stale.stage;
  CHECK(controller.predict_next_factor(measured, stale, false) == baseline);
  controller.reject(perturbation(0.0, 2.0));
  CHECK(controller.predict_next_factor(measured, previous, true) == controller.proposal().factor);

  ec::ErrorController large(ec::ControlMode::kFidelityModel, .001, .999, 4);
  large.set_trial_factor(std::numeric_limits<double>::max());
  const auto large_previous = large.proposal();
  const auto tiny = perturbation(.0001);
  large.commit(tiny);
  for (const bool absolute : {false, true}) {
    const double factor = large.predict_next_factor(tiny, large_previous, absolute);
    CHECK(std::isfinite(factor));
    CHECK(factor == large_previous.factor);  // Would overflow when multiplied by growth.
  }
}
