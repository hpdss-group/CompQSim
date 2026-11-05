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

TEST_CASE("feedback prediction fails closed for invalid stale or overflowing model data",
          "[compression][prediction]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, 4);
  const auto previous = controller.proposal();
  const auto measured = perturbation(.006);
  CHECK(controller.predict_next_factor(measured, previous) == previous.factor);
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
    CHECK(controller.predict_next_factor(bad, previous) == baseline);
  for (const double bad_factor : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::max()}) {
    auto stale = previous;
    stale.factor = bad_factor;
    CHECK(controller.predict_next_factor(measured, stale) == baseline);
  }
  auto stale = previous;
  ++stale.stage;
  CHECK(controller.predict_next_factor(measured, stale) == baseline);
  controller.reject(perturbation(0.0, 2.0));
  CHECK(controller.predict_next_factor(measured, previous) == controller.proposal().factor);

  ec::ErrorController large(ec::ControlMode::kFidelityModel, .001, 4);
  large.set_trial_factor(std::numeric_limits<double>::max());
  const auto large_previous = large.proposal();
  const auto tiny = perturbation(.0001);
  large.commit(tiny);
  const double factor = large.predict_next_factor(tiny, large_previous);
  CHECK(std::isfinite(factor));
  CHECK(factor == large_previous.factor);  // Growth would overflow.
}

TEST_CASE("calibrated ABS reserves the terminal angle without spending future norm gains",
          "[compression][prediction][calibrated]") {
  constexpr std::size_t stages = 8;
  constexpr double error = .005;
  constexpr double loss = .99 * (1.0 - .999);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, stages);
  const auto previous = controller.proposal();
  const auto measured = orthogonal_step(error);
  REQUIRE(controller.accepts(measured));
  controller.commit(measured);
  const double a = controller.used_angle(), l = controller.used_log_norm();
  // v(s)=(1,s*error): alpha(s)=atan(s*error), norm(s)=1+(s*error)^2.
  // With no future positive-norm credit, the terminal angle has this closed root.
  const double terminal_cap = .98 * std::acos(std::sqrt((1.0 - loss) * std::exp(-l)));
  const double root = std::tan((terminal_cap - a) / double(stages - 1)) / error;
  REQUIRE(root > 0.0);
  REQUIRE(root < 2.0);
  const double calibrated = controller.predict_next_factor(measured, previous);
  close(calibrated / previous.factor, root);
  const double alpha = std::atan(error * calibrated / previous.factor);
  const double reserved_lower = std::exp(l) *
      std::pow(std::cos((a + double(stages - 1) * alpha) / .98), 2);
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
    ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, stages);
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
    const double factor = controller.predict_next_factor(measured, previous);
    close(factor / previous.factor, root);
    const double terminal = l + 2.0 * double(stages - 1) *
        std::log1p((scale - 1.0) * factor / previous.factor);
    close(terminal, terminal_log, 2e-12);
    if (scale > 1.0) CHECK(terminal <= terminal_log + 1e-12);
    else CHECK(terminal >= terminal_log - 1e-12);
  }
}

TEST_CASE("ABS prediction retains zero exact completed and invalid-response behavior",
          "[compression][prediction][calibrated]") {
  const auto identity = perturbation(0.0);
  const auto measured = orthogonal_step(.0001);
  ec::ErrorController zero(ec::ControlMode::kFidelityModel, .001, 3);
  const auto zero_previous = zero.proposal();
  zero.commit(identity);
  CHECK(zero.predict_next_factor(identity, zero_previous) == zero.proposal().factor);

  ec::ErrorController exact(ec::ControlMode::kFidelityModel, 0.0, 3);
  const auto exact_previous = exact.proposal();
  REQUIRE(exact_previous.exact);
  exact.commit(identity);
  CHECK(exact.predict_next_factor(identity, exact_previous) == 1.5);

  ec::ErrorController completed(ec::ControlMode::kFidelityModel, .001, 1);
  const auto last = completed.proposal();
  completed.commit(measured);
  CHECK(completed.predict_next_factor(measured, last) == last.factor);

  ec::ErrorController relative(ec::ControlMode::kFidelityModel, .001, 3);
  const auto previous = relative.proposal();
  relative.commit(measured);
  auto invalid = measured;
  invalid.valid = false;
  CHECK(relative.predict_next_factor(invalid, previous) == relative.proposal().factor);
}
