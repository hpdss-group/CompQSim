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

ec::StageQuality orthogonal_step(double error) {
  const C input[] = {{1.0, 0.0}, {0.0, 0.0}};
  const C output[] = {{1.0, 0.0}, {error, 0.0}};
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

TEST_CASE("calibrated ABS reserves the terminal angle without spending future norm gains",
          "[compression][prediction][calibrated]") {
  constexpr std::size_t stages = 8;
  constexpr double error = .005;
  constexpr double loss = .99 * (1.0 - .999);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, stages);
  const auto previous = controller.proposal();
  const auto measured = orthogonal_step(error);
  REQUIRE(controller.accepts(measured));
  controller.commit(measured);
  const double a = controller.used_angle(), l = controller.used_log_norm();
  // v(s)=(1,s*error): alpha(s)=atan(s*error), norm(s)=1+(s*error)^2.
  // With no future positive-norm credit, the terminal angle has this closed root.
  const double terminal_cap = std::acos(std::sqrt((1.0 - loss) * std::exp(-l)));
  const double root = std::tan((terminal_cap - a) / double(stages - 1)) / error;
  REQUIRE(root > 0.0);
  REQUIRE(root < 2.0);
  const double calibrated = controller.predict_next_factor(measured, previous, true, true);
  const double ordinary = controller.predict_next_factor(measured, previous, true);
  close(calibrated / previous.factor, root);
  CHECK(calibrated < ordinary);
  const double alpha = std::atan(error * calibrated / previous.factor);
  const double reserved_lower = std::exp(l) *
      std::pow(std::cos(a + double(stages - 1) * alpha), 2);
  CHECK(reserved_lower >= 1.0 - loss - 1e-14);
  close(reserved_lower, 1.0 - loss, 2e-13);
  CHECK(controller.used_angle() == a);
  CHECK(controller.used_log_norm() == l);
  CHECK(controller.proposal().factor == previous.factor);
  const auto bad = perturbation(.04);
  CHECK_FALSE(controller.accepts(bad));
  controller.set_trial_factor(calibrated);
  CHECK_FALSE(controller.accepts(bad));  // The real certificate was not relaxed.
}

TEST_CASE("calibrated ABS reserves cumulative terminal norm growth and loss",
          "[compression][prediction][calibrated]") {
  constexpr std::size_t stages = 10;
  constexpr double loss = .99 * (1.0 - .999);
  for (const double scale : {1.00003, .99997}) {
    CAPTURE(scale);
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, stages);
    const auto previous = controller.proposal();
    const auto measured = perturbation(0.0, scale);
    REQUIRE(controller.accepts(measured));
    controller.commit(measured);
    const double l = controller.used_log_norm();
    const double terminal_log = scale > 1.0 ? std::log1p(loss) : std::log1p(-loss);
    // For scalar norm drift, m equal remaining steps multiply the squared norm
    // by (1+(scale-1)*s)^(2m). Solve this directly, without the predictor's model.
    const double root = std::expm1((terminal_log - l) / (2.0 * double(stages - 1))) /
                        (scale - 1.0);
    REQUIRE(root > 0.0);
    REQUIRE(root < 2.0);
    const double factor = controller.predict_next_factor(measured, previous, true, true);
    close(factor / previous.factor, root);
    const double terminal = l + 2.0 * double(stages - 1) *
        std::log1p((scale - 1.0) * factor / previous.factor);
    close(terminal, terminal_log, 2e-12);
    if (scale > 1.0) CHECK(terminal <= terminal_log + 1e-12);
    else CHECK(terminal >= terminal_log - 1e-12);
    CHECK(controller.predict_next_factor(measured, previous, true) > factor);
  }
}

TEST_CASE("calibrated ABS permits fourfold growth only at a qualified final stage",
          "[compression][prediction][calibrated]") {
  const auto measured = orthogonal_step(.0001);
  for (const std::size_t stages : {std::size_t{3}, std::size_t{4}}) {
    CAPTURE(stages);
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, stages);
    controller.commit(measured);
    const auto previous = controller.proposal();
    controller.commit(measured);
    const double factor = controller.predict_next_factor(measured, previous, true, true);
    CHECK(factor == (stages == 3 ? 4.0 : 2.0) * previous.factor);
    CHECK(controller.predict_next_factor(measured, previous, true) == 2.0 * previous.factor);
  }
  SECTION("one accepted sample does not qualify even when the next stage is final") {
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 2);
    const auto previous = controller.proposal();
    controller.commit(measured);
    CHECK(controller.predict_next_factor(measured, previous, true, true) == 2.0 * previous.factor);
  }
  SECTION("a preceding rejected attempt retains the twofold growth cap") {
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 3);
    controller.commit(measured);
    controller.reject(perturbation(0.0, 2.0));
    const auto previous = controller.proposal();
    REQUIRE(previous.attempt == 1);
    controller.commit(measured);
    CHECK(controller.predict_next_factor(measured, previous, true, true) == 2.0 * previous.factor);
  }
}

TEST_CASE("calibrated ABS retains zero exact completed and unsupported-mode behavior",
          "[compression][prediction][calibrated]") {
  const auto identity = perturbation(0.0);
  const auto measured = orthogonal_step(.0001);
  ec::ErrorController zero(ec::ControlMode::kFidelityModel, .001, .999, 3);
  const auto zero_previous = zero.proposal();
  zero.commit(identity);
  CHECK(zero.predict_next_factor(identity, zero_previous, true, true) == zero.proposal().factor);

  ec::ErrorController exact(ec::ControlMode::kFidelityModel, .001, 1.0, 3);
  const auto exact_previous = exact.proposal();
  REQUIRE(exact_previous.exact);
  exact.commit(identity);
  CHECK(exact.predict_next_factor(identity, exact_previous, true, true) == 1.5);

  ec::ErrorController completed(ec::ControlMode::kFidelityModel, .001, .999, 1);
  const auto last = completed.proposal();
  completed.commit(measured);
  CHECK(completed.predict_next_factor(measured, last, true, true) == last.factor);

  ec::ErrorController relative(ec::ControlMode::kFidelityModel, .001, .999, 3);
  const auto previous = relative.proposal();
  relative.commit(measured);
  CHECK(relative.predict_next_factor(measured, previous, false, true) == relative.proposal().factor);
  auto invalid = measured;
  invalid.valid = false;
  CHECK(relative.predict_next_factor(invalid, previous, true, true) == relative.proposal().factor);
}
