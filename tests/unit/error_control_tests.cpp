#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

#include "compression/error_control.hpp"

namespace {

namespace ec = compqsim::compression;
using C = std::complex<double>;

ec::StageQuality quality(const std::vector<C>& input, const std::vector<C>& output) {
  REQUIRE(input.size() == output.size());
  return ec::summarize_quality(
      {ec::measure_block_quality(input.data(), output.data(), input.size())});
}

ec::StageQuality scale_quality(double scale) {
  return quality({C(1.0, 0.0)}, {C(scale, 0.0)});
}

ec::StageQuality rotation_quality(double angle, double scale = 1.0) {
  return quality({C(1.0, 0.0), C(0.0, 0.0)},
                 {C(scale * std::cos(angle), 0.0),
                  C(scale * std::sin(angle), 0.0)});
}

}  // namespace

TEST_CASE("quality uses FP64 products for FP32 state and accepts zero blocks",
          "[compression][control]") {
  // Squaring these FP32 components in float would overflow before reduction.
  const std::complex<float> input[] = {{1e20f, -1e20f}};
  const auto large = ec::measure_block_quality(input, input, 1);
  const std::complex<float> zero[] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  const auto empty = ec::measure_block_quality(zero, zero, 2);
  CHECK(empty.moments.n == 0.0);
  CHECK(empty.residual == 0.0);
  const auto q = ec::summarize_quality({empty, large});
  REQUIRE(q.valid);
  CHECK(q.moments.n > 1e40);
  CHECK(q.relative_l2 == 0.0);
  CHECK(q.alpha == 0.0);
  CHECK(q.log_norm == 0.0);
  CHECK_FALSE(ec::summarize_quality({empty}).valid);
  CHECK_FALSE(ec::summarize_quality({}).valid);
}

TEST_CASE("stable quality retains tiny orthogonal error across zero-input blocks",
          "[compression][control]") {
  const C input[] = {C(1.0, 0.0), C(0.0, 0.0)};
  const C output[] = {C(1.0, 0.0), C(0.0, 1e-12)};
  const auto q = ec::summarize_quality(
      {ec::measure_block_quality(input, output, 1),
       ec::measure_block_quality(input + 1, output + 1, 1)});
  REQUIRE(q.valid);
  // The two norms round equal; a norm-subtraction implementation returns zero.
  CHECK(q.moments.n == q.moments.o);
  CHECK(std::abs(q.residual - 1e-24) < 1e-38);
  CHECK(std::abs(q.alpha - 1e-12) < 1e-26);
  CHECK(std::abs(q.relative_l2 - 1e-12) < 1e-26);
}

TEST_CASE("global projection detects opposite block phases", "[compression][control]") {
  const C input[] = {C(1.0, 0.0), C(1.0, 0.0)};
  const C output[] = {C(1.0, 0.0), C(-1.0, 0.0)};
  const auto a = ec::measure_block_quality(input, output, 1);
  const auto b = ec::measure_block_quality(input + 1, output + 1, 1);
  CHECK(a.residual == 0.0);
  CHECK(b.residual == 0.0);
  const auto q = ec::summarize_quality({a, b});
  REQUIRE(q.valid);
  CHECK(q.moments.d_re == 0.0);
  CHECK(q.residual == 2.0);
  CHECK(q.alpha > 1.57);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 1);
  CHECK_FALSE(controller.accepts(q));

  // One common phase rotates the entire state and has no direction error.
  const auto common_phase = quality({C(1.0, 0.0), C(0.0, 1.0)},
                                    {C(0.0, 1.0), C(-1.0, 0.0)});
  CHECK(controller.accepts(common_phase));
  CHECK(common_phase.alpha == 0.0);
}

TEST_CASE("residual correction retains complex overlap cross term",
          "[compression][control]") {
  // A deliberately approximate local projection leaves r=(.25,.25).
  // Correcting to the true global projection must recover a zero residual.
  ec::BlockQuality block;
  block.moments = {1.0, 1.625, 1.25, 0.25, 0.125, 0};
  block.projection = C(1.0, 0.0);
  block.residual = 0.125;
  block.residual_overlap = C(0.25, 0.25);
  CHECK(ec::corrected_residual(block, C(1.25, 0.25)) == 0.0);
  // Wrong residual data must not be hidden by unconditional max(0,residual).
  block.residual = 0.0;
  CHECK(std::isnan(ec::corrected_residual(block, C(1.25, 0.25))));
}

TEST_CASE("quality rejects zero stage norm and nonfinite data", "[compression][control]") {
  ec::ErrorController controller(ec::ControlMode::kRms, 1e-3, 0.999, 1);
  CHECK_FALSE(controller.accepts(quality({C(0.0, 0.0)}, {C(0.0, 0.0)})));
  CHECK_FALSE(controller.accepts(quality({C(1.0, 0.0)}, {C(0.0, 0.0)})));
  for (const double bad : {std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::max()}) {
    const auto q = quality({C(1.0, 0.0)}, {C(bad, 0.0)});
    CHECK_FALSE(q.valid);
    CHECK_FALSE(controller.accepts(q));
    CHECK_THROWS_AS(controller.commit(q), std::invalid_argument);
    CHECK(controller.completed_stages() == 0);
  }
  CHECK_THROWS_AS(ec::measure_block_quality(static_cast<const C*>(nullptr),
                                            static_cast<const C*>(nullptr), 1),
                  std::invalid_argument);
}

TEST_CASE("rms scales by input norm and differs from fidelity H", "[compression][control]") {
  ec::ErrorController rms(ec::ControlMode::kRms, 1e-3, 0.999, 1);
  CHECK(rms.accepts(quality({C(2.0, 0.0)}, {C(2.0018, 0.0)})));
  CHECK_FALSE(rms.accepts(quality({C(2.0, 0.0)}, {C(2.0022, 0.0)})));

  // Documented counterexample: normalized fidelity is 1, G=1.001,
  // H=1-|G²-1|=.997999. Local RMS .001 cannot imply H>=.999.
  const auto q = scale_quality(1.001);
  REQUIRE(q.valid);
  CHECK(q.alpha == 0.0);
  CHECK(rms.accepts(q));
  ec::ErrorController h(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 1);
  CHECK_FALSE(h.accepts(q));
  CHECK_FALSE(h.accepts(scale_quality(0.999)));  // lower norm bound also matters
}

TEST_CASE("stage progress matches the documented three-stage example",
          "[compression][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 3);
  const auto first = controller.proposal();
  CHECK(first.stage == 0);
  CHECK(first.attempt == 0);
  CHECK(first.factor == 1.5);
  CHECK_FALSE(first.exact);
  CHECK(std::abs(first.delta - 0.00033) < 1e-16);
  CHECK(std::abs(first.tau - 0.0148294086) < 5e-11);
  CHECK(std::abs(first.native_tolerance(1e-6, 1) - 2.20216718e-5) < 5e-14);
  CHECK(first.native_tolerance(0.0, 16) == 0.0);
  CHECK_FALSE(controller.accepts(rotation_quality(0.02)));

  const auto good = rotation_quality(0.01);
  REQUIRE(controller.accepts(good));
  CHECK(controller.used_angle() == 0.0);  // measurement/acceptance is read only
  controller.commit(good);
  CHECK(std::abs(controller.used_angle() - 0.01) < 1e-15);
  const auto second = controller.proposal();
  CHECK(second.stage == 1);
  CHECK(std::abs(second.delta - 0.00066) < 1e-16);
  CHECK(second.factor == first.factor);
  CHECK(second.tau > first.tau);  // unused angular budget carries forward
}

TEST_CASE("model proposals match a closed-form scaling boundary and clamp",
          "[compression][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 2);
  const auto before = controller.proposal();
  const auto bad = scale_quality(1.002);
  REQUIRE_FALSE(controller.accepts(bad));
  controller.reject(bad);
  // For this scalar perturbation, v(s)=(1+.002*s)u. The upper norm
  // endpoint gives an analytic root independent of the bisection algorithm.
  const double root = (std::sqrt(1.000495) - 1.0) / 0.002;
  CHECK(std::abs(controller.proposal().factor / before.factor - 0.8 * root) < 3e-10);
  CHECK(controller.proposal().attempt == 1);
  CHECK(controller.used_angle() == 0.0);
  CHECK(controller.used_log_norm() == 0.0);
  CHECK(controller.completed_stages() == 0);
  controller.commit(scale_quality(1.0001));
  CHECK(controller.proposal().factor < 1.5);  // accepted reduced factor inherited

  ec::ErrorController low(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 1);
  low.reject(scale_quality(2.0));
  CHECK(low.proposal().factor == 1.5 * 0.0625);
  ec::ErrorController high(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 1);
  high.reject(scale_quality(1.0006));
  CHECK(high.proposal().factor == 1.5 * 0.5);
}

TEST_CASE("six lossy failures fall back to exact without erasing earlier ledger",
          "[compression][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 2);
  controller.commit(rotation_quality(0.01, 1.0001));
  const double angle = controller.used_angle();
  const double log_norm = controller.used_log_norm();
  REQUIRE(angle > 0.0);
  REQUIRE(log_norm > 0.0);
  const auto bad = scale_quality(2.0);
  for (unsigned attempt = 0; attempt < 6; ++attempt) {
    CHECK(controller.proposal().attempt == attempt);
    CHECK_FALSE(controller.proposal().exact);
    CHECK_THROWS_AS(controller.commit(bad), std::invalid_argument);
    controller.reject(bad);
    CHECK(controller.used_angle() == angle);
    CHECK(controller.used_log_norm() == log_norm);
    CHECK(controller.completed_stages() == 1);
  }
  CHECK(controller.proposal().exact);
  CHECK(controller.proposal().attempt == 6);
  CHECK(controller.proposal().native_tolerance(1.0, 1) == 0.0);
  CHECK_FALSE(controller.accepts(scale_quality(1.0000001)));  // raw must be exact
  CHECK_THROWS_AS(controller.reject(bad), std::runtime_error);
  REQUIRE(controller.accepts(scale_quality(1.0)));
  controller.commit(scale_quality(1.0));
  CHECK(controller.complete());
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm() == log_norm);
}

TEST_CASE("gentle H rejection retains a wider candidate under the same acceptance bound",
          "[compression][control]") {
  ec::ErrorController baseline(ec::ControlMode::kFidelityModel, 1e-3, .999, 1);
  ec::ErrorController gentle(ec::ControlMode::kFidelityModel, 1e-3, .999, 1, true);
  const auto bad = scale_quality(1.0006);
  REQUIRE_FALSE(baseline.accepts(bad));
  REQUIRE_FALSE(gentle.accepts(bad));
  baseline.reject(bad);
  gentle.reject(bad);
  // Independent scalar boundary: (1 + .0006*s)^2 <= 1 + .00099.
  const double boundary = (std::sqrt(1.00099) - 1.0) / .0006;
  const double baseline_scale = baseline.proposal().factor / 1.5;
  const double gentle_scale = gentle.proposal().factor / 1.5;
  CHECK(baseline_scale == .5);
  CHECK(std::abs(gentle_scale - .9 * boundary) < 3e-10);
  CHECK(gentle_scale > baseline_scale);
  const auto candidate = scale_quality(1.0 + .0006 * gentle_scale);
  CHECK(baseline.accepts(candidate));
  CHECK(gentle.accepts(candidate));
  CHECK_FALSE(gentle.accepts(bad));  // A wider proposal never relaxes acceptance.
  CHECK(gentle.used_angle() == 0.0);
  CHECK(gentle.used_log_norm() == 0.0);
  CHECK(gentle.completed_stages() == 0);

  ec::ErrorController low(ec::ControlMode::kFidelityModel, 1e-3, .999, 1, true);
  low.reject(scale_quality(2.0));
  CHECK(low.proposal().factor == 1.5 * .0625);
  for (unsigned i = 1; i < 6; ++i) low.reject(scale_quality(2.0));
  CHECK(low.proposal().exact);
  CHECK(low.proposal().attempt == 6);

  ec::ErrorController rms(ec::ControlMode::kRms, 1e-3, .999, 1, true);
  rms.reject(scale_quality(1.01));
  CHECK(rms.proposal().factor == .5);
}

TEST_CASE("H factor exploration preserves the ledger and rejection count",
          "[compression][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 2);
  controller.commit(rotation_quality(.01, 1.0001));
  const auto bad = scale_quality(1.002);
  REQUIRE_FALSE(controller.accepts(bad));
  controller.reject(bad);
  const auto before = controller.proposal();
  const double angle = controller.used_angle(), norm = controller.used_log_norm();
  controller.set_trial_factor(before.factor * 1.25);
  const auto after = controller.proposal();
  CHECK(after.factor == before.factor * 1.25);
  CHECK(after.stage == before.stage);
  CHECK(after.attempt == before.attempt);
  CHECK(after.tau == before.tau);
  CHECK(after.delta == before.delta);
  CHECK_FALSE(after.exact);
  CHECK(controller.completed_stages() == 1);
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm() == norm);
  CHECK_FALSE(controller.accepts(bad));
  CHECK_THROWS_AS(controller.commit(bad), std::invalid_argument);
  controller.commit(scale_quality(1.0));
  CHECK(controller.complete());
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm() == norm);
  CHECK_THROWS_AS(controller.set_trial_factor(1.5), std::logic_error);
}

TEST_CASE("H factor exploration rejects invalid factors and exact proposals",
          "[compression][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, .999, 1);
  for (const double factor : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::denorm_min()}) {
    CHECK_THROWS_AS(controller.set_trial_factor(factor), std::invalid_argument);
    CHECK(controller.proposal().factor == 1.5);
    CHECK(controller.proposal().attempt == 0);
    CHECK(controller.completed_stages() == 0);
  }
  for (const auto mode : {ec::ControlMode::kExact, ec::ControlMode::kRms}) {
    ec::ErrorController other(mode, 1e-3, .999, 1);
    CHECK_THROWS_AS(other.set_trial_factor(2.0), std::logic_error);
  }
  ec::ErrorController no_loss(ec::ControlMode::kFidelityModel, 1e-3, 1.0, 1);
  CHECK_THROWS_AS(no_loss.set_trial_factor(2.0), std::logic_error);
  for (unsigned i = 0; i < 6; ++i) controller.reject(scale_quality(2.0));
  CHECK_THROWS_AS(controller.set_trial_factor(2.0), std::logic_error);
  CHECK(controller.proposal().exact);
  CHECK(controller.proposal().attempt == 6);
}

TEST_CASE("signed norm changes can cancel without resetting the ledger",
          "[compression][control]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 2);
  controller.commit(scale_quality(0.9999));
  REQUIRE(controller.used_log_norm() < 0.0);
  controller.commit(scale_quality(1.0 / 0.9999));
  CHECK(controller.complete());
  CHECK(std::abs(controller.used_log_norm()) < 5e-16);
}

TEST_CASE("empty plans and zero loss budgets use exact behavior", "[compression][control]") {
  ec::ErrorController empty(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 0);
  CHECK(empty.complete());
  CHECK(empty.used_angle() == 0.0);
  CHECK(empty.used_log_norm() == 0.0);
  CHECK_THROWS_AS(empty.proposal(), std::logic_error);
  CHECK_FALSE(empty.accepts(scale_quality(1.0)));

  for (const auto mode : {ec::ControlMode::kExact, ec::ControlMode::kRms,
                          ec::ControlMode::kFidelityModel}) {
    ec::ErrorController controller(mode, 0.0, 1.0, 1);
    CHECK(controller.proposal().exact);
    CHECK_FALSE(controller.accepts(scale_quality(1.00001)));
    controller.commit(scale_quality(1.0));
    CHECK(controller.complete());
    CHECK_THROWS_AS(controller.proposal(), std::logic_error);
    CHECK_THROWS_AS(controller.commit(scale_quality(1.0)), std::invalid_argument);
  }
}

TEST_CASE("controller rejects invalid configuration", "[compression][control]") {
  const auto mode = ec::ControlMode::kFidelityModel;
  CHECK_THROWS_AS(ec::ErrorController(mode, -1.0, 0.999, 1), std::invalid_argument);
  CHECK_THROWS_AS(ec::ErrorController(mode, 1e-3, 0.0, 1), std::invalid_argument);
  CHECK_THROWS_AS(ec::ErrorController(mode, 1e-3, 1.1, 1), std::invalid_argument);
  CHECK_THROWS_AS(ec::ErrorController(mode, std::nan(""), 0.999, 1), std::invalid_argument);
  CHECK_THROWS_AS(ec::ErrorController(mode, 1e-3, std::nan(""), 1), std::invalid_argument);
  CHECK_THROWS_AS(ec::ErrorController(static_cast<ec::ControlMode>(99), 1e-3, 0.999, 1),
                  std::invalid_argument);
}

TEST_CASE("quality preserves retained response participation and unknown blocks", "[compression][control][participation]") {
  const C input[] = {{1, 0}, {0, 0}}, output[] = {{1, 0}, {.001, 0}};
  auto native = ec::measure_block_quality(input, output, 2);
  native.response_scalars = 3;
  native.response_scalars_known = true;
  auto exact = ec::measure_block_quality(input, input, 2);
  exact.response_scalars_known = true;
  const auto known = ec::summarize_quality({native, exact});
  REQUIRE(known.valid);
  CHECK(known.response_scalars_known);
  CHECK(known.response_scalars == 3);
  CHECK(known.moments.e == native.moments.e);
  exact.response_scalars_known = false;
  const auto mixed = ec::summarize_quality({native, exact});
  CHECK_FALSE(mixed.response_scalars_known);
  CHECK(mixed.moments.e == known.moments.e);
  const auto zero = ec::summarize_quality({exact});
  CHECK_FALSE(zero.response_scalars_known);
  CHECK(zero.response_scalars == 0);
}
