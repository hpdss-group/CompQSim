#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"
#include "compression/norm_gain.hpp"
#include "compression/terminal_gain_target.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace ec = compqsim::compression;
namespace {
using State = std::array<std::complex<double>, 2>;

State rotation(double angle) {
  return {{{std::cos(angle), 0.0}, {std::sin(angle), 0.0}}};
}

ec::StageQuality quality(const State& input, const State& output) {
  const auto block = ec::measure_block_quality(input.data(), output.data(), input.size());
  return ec::finish_quality(block.moments, block.residual);
}

double basic_h(const State& reference, const State& result) {
  std::complex<double> overlap{};
  for (std::size_t i = 0; i < result.size(); ++i)
    overlap += std::conj(reference[i]) * result[i];
  return 1.0 - std::abs(std::norm(overlap) - 1.0);
}
}  // namespace

TEST_CASE("aligned local rotations cannot spend an RSS budget in the linear controller",
          "[unit][linear_angle][linear_angle_aligned]") {
  // Independent two-dimensional oracle: errors rotate in the SAME direction.
  // RSS would accept these two local .018-radian increments although their
  // actual final raw H = cos(.036)^2 is below .999.
  const auto x0 = rotation(0.0), x1 = rotation(.018), x2 = rotation(.036);
  const auto first = quality(x0, x1), second = quality(x1, x2);
  REQUIRE(first.valid);
  REQUIRE(second.valid);
  CHECK(basic_h(x0, x2) < .999);
  CHECK(std::pow(std::cos(std::sqrt(2.0) * .018 / .98), 2) > .999);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 2);
  REQUIRE(controller.accepts(first));
  controller.commit(first);
  const double angle = controller.used_angle();
  const double lower = controller.used_log_norm_lower();
  const double upper = controller.used_log_norm_upper();
  REQUIRE_FALSE(controller.accepts(second));
  CHECK_THROWS_AS(controller.commit(second), std::invalid_argument);
  CHECK(controller.used_angle() == angle);
  CHECK(controller.used_log_norm_lower() == lower);
  CHECK(controller.used_log_norm_upper() == upper);
  controller.reject(second);
  CHECK(controller.used_angle() == angle);
  controller.require_exact_fallback();
  REQUIRE(controller.proposal().exact);
  const auto exact = quality(x1, x1);
  REQUIRE(controller.accepts(exact));
  controller.commit(exact);
  CHECK(controller.complete());
  CHECK(controller.used_angle() == angle);
  CHECK(basic_h(x0, x1) >= .999);
}

TEST_CASE("linear remaining stage tolerance uses the remaining angle divided by stage count",
          "[unit][linear_angle]") {
  constexpr double loss = .99 * (1.0 - .999);
  const double cap = .98 * std::acos(std::sqrt((1.0 - loss) / (1.0 + loss)));
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 3);
  CHECK(controller.proposal().tau == Catch::Approx(std::sin(cap / 3.0)).margin(1e-14));
  const auto first = quality(rotation(0.0), rotation(.005));
  REQUIRE(first.valid);
  REQUIRE(controller.accepts(first));
  controller.commit(first);
  CHECK(controller.used_angle() == Catch::Approx(.005).margin(1e-14));
  CHECK(controller.proposal().tau == Catch::Approx(std::sin((cap - .005) / 2.0)).margin(1e-14));
  auto invalid = first;
  invalid.alpha = std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(controller.accepts(invalid));
  CHECK(controller.used_angle() == Catch::Approx(.005).margin(1e-14));
}

TEST_CASE("linear raw H interval is rechecked for the actual rounded terminal gain",
          "[unit][linear_angle]") {
  const std::array<std::complex<float>, 2> input{{{1.0f, 0.0f}, {0.0f, 0.0f}}};
  const std::array<std::complex<float>, 2> output{{
      {float(1.0002 * std::cos(.015)), 0.0f},
      {float(1.0002 * std::sin(.015)), 0.0f}}};
  const auto block = ec::measure_block_quality(input.data(), output.data(), input.size());
  const auto raw = ec::finish_quality(block.moments, block.residual);
  REQUIRE(raw.valid);
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, .001, .999, 1);
  const double lower = std::exp(raw.log_norm) * std::pow(std::cos(raw.alpha / .98), 2);
  const double upper = std::exp(raw.log_norm);
  const auto target = ec::terminal_gain_target(1.0f, lower, upper);
  REQUIRE(target.available);
  const auto gained = ec::make_norm_gain_quality_for_gain(raw, input.size(), target.gain);
  REQUIRE(gained.valid);
  auto corrected = gained.nominal;
  corrected.alpha += gained.alpha_roundoff;
  corrected.norm_interval = true;
  corrected.log_norm_lower = gained.log_norm_lower;
  corrected.log_norm_upper = gained.log_norm_upper;
  REQUIRE(controller.accepts(corrected));
  controller.commit(corrected);
  const double model_lower = std::exp(controller.used_log_norm_lower()) *
      std::pow(std::cos(controller.budget_angle(controller.used_angle())), 2);
  const double model_upper = std::exp(controller.used_log_norm_upper());
  State actual{};
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const float re = output[i].real() * target.gain;
    const float im = output[i].imag() * target.gain;
    actual[i] = {re, im};
  }
  const double actual_h = basic_h(rotation(0.0), actual);
  CHECK(actual_h >= std::min(model_lower, 2.0 - model_upper) - 1e-12);
  CHECK(actual_h >= .999);
  // Conditional compression geometry, not a proof about FP32 gate arithmetic
  // or the conservativeness of all GPU quality reductions.
}
TEST_CASE("single-stage ABS seed follows the selected H budget and amplitude count",
          "[compression][control][initial_seed]") {
  for (auto strategy : {compqsim::FidelityStrategy::kTriangle,compqsim::FidelityStrategy::kRss}) {
    for (std::uint64_t amplitudes : {std::uint64_t{16},std::uint64_t{1}<<20,std::uint64_t{1}<<28}) {
      ec::ErrorController c(ec::ControlMode::kFidelityModel,.001,.999,1,strategy);
      const double cap=.98*std::asin(std::sqrt(.99*(1-.999)));
      const double expected=.99*std::sin(cap)/std::sqrt(2.*double(amplitudes));
      CHECK(c.initial_budget_abs_seed(amplitudes)==Catch::Approx(expected).epsilon(1e-14));
      CHECK(c.initial_budget_abs_seed(0)==0);
      CHECK(c.used_angle()==0);
      CHECK(c.completed_stages()==0);
      c.reject(quality(rotation(0),rotation(.1)));
      CHECK(c.initial_budget_abs_seed(amplitudes)==0);
    }
  }
  for(auto mode:{ec::ControlMode::kExact,ec::ControlMode::kRms}) {
    ec::ErrorController c(mode,.001,.999,1);
    CHECK(c.initial_budget_abs_seed(16)==0);
  }
  ec::ErrorController no_loss(ec::ControlMode::kFidelityModel,.001,1,1);
  ec::ErrorController empty(ec::ControlMode::kFidelityModel,.001,.999,0);
  CHECK(no_loss.initial_budget_abs_seed(16)==0);
  CHECK(empty.initial_budget_abs_seed(16)==0);
}
