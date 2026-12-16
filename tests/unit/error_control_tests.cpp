#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"
#include "compression/numeric_bound.hpp"

#include <cmath>
#include <complex>
#include <stdexcept>

namespace {
namespace ec = compqsim::compression;
using Strategy = compqsim::FidelityStrategy;
using C = std::complex<double>;
using compqsim::compression::test_detail::test_bound;

ec::StageQuality rotation(double angle, double scale = 1) {
  const C input[] = {{1,0}, {0,0}};
  const C output[] = {{scale*std::cos(angle),0}, {scale*std::sin(angle),0}};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)}, test_bound());
}
}

TEST_CASE("stage quality retains tiny residuals and uses one global complex projection",
          "[compression][control]") {
  const C input[] = {{1,0}, {0,0}}, output[] = {{1,0}, {0,1e-12}};
  const auto tiny = ec::summarize_quality({
      ec::measure_block_quality(input, output, 1),
      ec::measure_block_quality(input+1, output+1, 1)}, test_bound());
  REQUIRE(tiny.valid);
  CHECK(tiny.moments.n == tiny.moments.o);
  CHECK(std::abs(tiny.residual-1e-24) < 1e-38);
  CHECK(std::abs(tiny.alpha-1e-12) < 1e-26);
  const C source[] = {{1,0}, {1,0}}, opposite[] = {{1,0}, {-1,0}};
  const auto q = ec::summarize_quality({
      ec::measure_block_quality(source, opposite, 1),
      ec::measure_block_quality(source+1, opposite+1, 1)}, test_bound());
  CHECK(q.residual == 2);
  CHECK_FALSE(ec::ErrorController(.001, 1).accepts(q));
  ec::BlockQuality block;
  block.moments = {1, 1.625, 1.25, .25, .125, 0};
  block.projection = C(1,0);
  block.residual = .125;
  block.residual_overlap = C(.25,.25);
  CHECK(ec::corrected_residual(block, C(1.25,.25), test_bound()) == 0);
  block.residual = 0;
  CHECK(std::isnan(ec::corrected_residual(block, C(1.25,.25), test_bound())));
}

TEST_CASE("the same stage limit drives the window and the prefix check",
          "[compression][control]") {
  constexpr double loss = .99 * .001;
  for (auto strategy : {Strategy::kTriangle, Strategy::kRss}) {
    ec::ErrorController c(.001, 4, strategy);
    const auto initial = c.proposal();
    c.commit(rotation(0));
    const auto after = c.proposal();
    // No loss spent: redistribute over three stages, not the original four.
    CHECK(after.window.direction > initial.window.direction);
    CHECK(std::abs(after.log_norm_ceiling - std::log1p(loss)/3) < 1e-14);
    CHECK_FALSE(c.accepts(rotation(0, std::sqrt(1 + .4*loss))));

    c.commit(rotation(.005));
    const auto limit = c.proposal();
    const double local = std::asin(std::sqrt(limit.window.direction)) / .995;
    const double next = strategy == Strategy::kRss ? std::hypot(.005, local) : .005 + local;
    const double floor = std::log(limit.window.norm_lo) + 2*std::log(std::cos(next));
    CHECK(std::abs(limit.log_overlap_floor - floor) < 1e-14);
    CHECK(c.accepts(rotation(.99*local, std::sqrt(limit.window.norm_lo))));
    CHECK_FALSE(c.accepts(rotation(1.01*local, std::sqrt(limit.window.norm_lo))));
    c.commit(rotation(0));
    CHECK(std::abs(c.proposal().log_overlap_floor - std::log1p(-loss)) < 1e-14);
    CHECK(std::abs(c.proposal().log_norm_ceiling - std::log1p(loss)) < 1e-14);
  }
}

TEST_CASE("triangle and RSS account for coherent increments differently",
          "[compression][control]") {
  for (auto strategy : {Strategy::kTriangle, Strategy::kRss}) {
    ec::ErrorController c(.001, 2, strategy);
    // These increments violate the terminal target when aligned. Only
    // the RSS model treats their directions as uncorrelated.
    CHECK(std::pow(std::cos(.013 + .020), 2) < .999);
    c.commit(rotation(.013));
    if (strategy == Strategy::kRss) {
      c.commit(rotation(.020));
      CHECK(std::abs(c.used_angle()-std::hypot(.013, .020)) < 1e-14);
    } else {
      CHECK_THROWS_AS(c.commit(rotation(.020)), std::invalid_argument);
      CHECK(c.completed_stages() == 1);
      c.commit(rotation(0));
      CHECK(std::abs(c.used_angle()-.013) < 1e-14);
    }
    CHECK(c.complete());
  }
}

TEST_CASE("raw H checks the angular margin and cumulative norm interval endpoints",
          "[compression][control]") {
  for (auto strategy : {Strategy::kTriangle, Strategy::kRss}) {
    ec::ErrorController c(.001, 1, strategy);
    const double cap = std::acos(std::sqrt(1-.99*(1-.999)));
    CHECK(c.accepts(rotation(.99*cap)));
    CHECK_FALSE(c.accepts(rotation(1.01*cap)));
    CHECK_FALSE(c.accepts(rotation(0, 1.001)));
    CHECK_FALSE(c.accepts(rotation(0, .999)));
    ec::ErrorController intervals(.001, 2, strategy);
    auto q = rotation(.001);
    q.norm_interval = true;
    q.log_norm_lower = -.0002;
    q.log_norm_upper = .0002;
    intervals.commit(q);
    REQUIRE(intervals.accepts(rotation(.001)));
    q.log_norm_lower = -.00085;
    CHECK_FALSE(intervals.accepts(q));
    CHECK_THROWS_AS(intervals.commit(q), std::invalid_argument);
    CHECK(intervals.completed_stages() == 1);
    CHECK(intervals.used_angle() == q.alpha);
    CHECK(intervals.used_log_norm_lower() == -.0002);
    CHECK(intervals.used_log_norm_upper() == .0002);
  }
}

TEST_CASE("invalid quality empty plans and zero budget cannot spend fidelity",
          "[compression][control]") {
  ec::ErrorController c(.001, 1), empty(.001, 0), exact(0, 1);
  auto bad = rotation(0);
  bad.moments.nonfinite = 1;
  bad.valid = false;
  CHECK_FALSE(c.accepts(bad));
  CHECK_FALSE(c.accepts(rotation(0, 0)));
  CHECK_THROWS_AS(c.commit(bad), std::invalid_argument);
  CHECK(c.completed_stages() == 0);
  CHECK(empty.complete());
  CHECK_THROWS_AS(empty.proposal(), std::logic_error);
  CHECK(exact.proposal().exact);
  CHECK(exact.proposal().window.direction == 0.0);
  CHECK_FALSE(exact.accepts(rotation(0, 1.00001)));
  CHECK_FALSE(exact.accepts(rotation(1e-6)));
  exact.commit(rotation(0));
  CHECK(exact.complete());
  CHECK_THROWS_AS(ec::ErrorController(-1, 1), std::invalid_argument);
}
