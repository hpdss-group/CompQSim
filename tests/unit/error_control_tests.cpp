#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"

#include <cmath>
#include <cstdint>
#include <complex>
#include <stdexcept>

namespace {
namespace ec = compqsim::compression;
using Strategy = compqsim::FidelityStrategy;
using C = std::complex<double>;

ec::StageQuality rotation(double angle, double scale = 1) {
  const C input[] = {{1,0}, {0,0}};
  const C output[] = {{scale*std::cos(angle),0}, {scale*std::sin(angle),0}};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
}
}

TEST_CASE("stage quality retains tiny residuals and uses one global complex projection",
          "[compression][control]") {
  const C input[] = {{1,0}, {0,0}}, output[] = {{1,0}, {0,1e-12}};
  const auto tiny = ec::summarize_quality({
      ec::measure_block_quality(input, output, 1),
      ec::measure_block_quality(input+1, output+1, 1)});
  REQUIRE(tiny.valid);
  CHECK(tiny.moments.n == tiny.moments.o);
  CHECK(std::abs(tiny.residual-1e-24) < 1e-38);
  CHECK(std::abs(tiny.alpha-1e-12) < 1e-26);
  const C source[] = {{1,0}, {1,0}}, opposite[] = {{1,0}, {-1,0}};
  const auto q = ec::summarize_quality({
      ec::measure_block_quality(source, opposite, 1),
      ec::measure_block_quality(source+1, opposite+1, 1)});
  CHECK(q.residual == 2);
  CHECK_FALSE(ec::ErrorController(.001, 1).accepts(q));
  ec::BlockQuality block;
  block.moments = {1, 1.625, 1.25, .25, .125, 0};
  block.projection = C(1,0);
  block.residual = .125;
  block.residual_overlap = C(.25,.25);
  CHECK(ec::corrected_residual(block, C(1.25,.25)) == 0);
  block.residual = 0;
  CHECK(std::isnan(ec::corrected_residual(block, C(1.25,.25))));
}

TEST_CASE("triangle and RSS differ in accumulation and remaining angular shares",
          "[compression][control]") {
  // Coherent errors are the counterexample to a strict RSS fidelity guarantee.
  CHECK(std::pow(std::cos(.036), 2) < .999);
  for (auto strategy : {Strategy::kTriangle, Strategy::kRss}) {
    ec::ErrorController c(.001, 2, strategy);
    const auto first = rotation(.018);
    c.commit(first);
    CHECK(c.accepts(first) == (strategy == Strategy::kRss));
    if (strategy == Strategy::kRss) {
      c.commit(first);
      CHECK(std::abs(c.used_angle()-std::hypot(first.alpha, first.alpha)) < 1e-14);
    } else {
      CHECK_THROWS_AS(c.commit(first), std::invalid_argument);
      c.require_exact_fallback();
      c.commit(rotation(0));
      CHECK(c.used_angle() == first.alpha);
    }
    CHECK(c.complete());
    ec::ErrorController shares(.001, 3, strategy);
    const double cap = .98*std::acos(std::sqrt((1-.99*.001)/(1+.99*.001)));
    const double initial = strategy == Strategy::kTriangle ? cap/3 : cap/std::sqrt(3.);
    CHECK(std::abs(shares.proposal().tau-std::sin(initial)) < 1e-14);
    shares.commit(rotation(.005));
    const double angle = shares.used_angle();
    const double remaining = strategy == Strategy::kTriangle
        ? (cap-angle)/2 : std::sqrt((cap-angle)*(cap+angle)/2);
    CHECK(std::abs(shares.proposal().tau-std::sin(remaining)) < 1e-14);
  }
}

TEST_CASE("raw H checks the angular margin and cumulative norm interval endpoints",
          "[compression][control]") {
  for (auto strategy : {Strategy::kTriangle, Strategy::kRss}) {
    ec::ErrorController c(.001, 1, strategy);
    const double cap = std::acos(std::sqrt(1-.99*(1-.999)));
    CHECK(c.accepts(rotation(.97*cap)));
    CHECK_FALSE(c.accepts(rotation(.985*cap)));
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
    CHECK(intervals.used_log_norm_lower() == -.0002);
    CHECK(intervals.used_log_norm_upper() == .0002);
  }
}

TEST_CASE("ordinary retries preserve ledger and require exact after six failures",
          "[compression][control]") {
  for (auto strategy : {Strategy::kTriangle, Strategy::kRss}) {
    ec::ErrorController c(.001, 2, strategy);
    auto first = rotation(.005, 1.00001);
    first.norm_interval = true;
    first.log_norm_lower = first.log_norm-1e-6;
    first.log_norm_upper = first.log_norm+2e-6;
    c.commit(first);
    const auto bad = rotation(0, 2);
    for (unsigned attempt = 0; attempt != 6; ++attempt) {
      CHECK(c.proposal().attempt == attempt);
      CHECK_FALSE(c.proposal().exact);
      CHECK_THROWS_AS(c.commit(bad), std::invalid_argument);
      c.reject(bad);
      CHECK(c.completed_stages() == 1);
      CHECK(c.used_angle() == first.alpha);
      CHECK(c.used_log_norm() == first.log_norm);
      CHECK(c.used_log_norm_lower() == first.log_norm_lower);
      CHECK(c.used_log_norm_upper() == first.log_norm_upper);
    }
    CHECK(c.proposal().exact);
    CHECK_FALSE(c.accepts(rotation(0, 1.0000001)));
    CHECK_FALSE(c.accepts(rotation(1e-6)));
    CHECK_THROWS_AS(c.reject(bad), std::runtime_error);
    c.commit(rotation(0));
    CHECK(c.complete());
    CHECK(c.used_angle() == first.alpha);
  }
}

TEST_CASE("ABS retry solves the norm boundary and factor changes do not certify a candidate",
          "[compression][control]") {
  ec::ErrorController c(.001, 2);
  const auto before = c.proposal();
  const auto bad = rotation(0, 1.002);
  c.reject(bad);
  const double root = (std::sqrt(1.000495)-1)/.002;
  CHECK(std::abs(c.proposal().factor/before.factor-.8*root) < 3e-10);
  const auto rejected = c.proposal();
  c.set_trial_factor(rejected.factor*1.25);
  CHECK(c.proposal().attempt == rejected.attempt);
  CHECK(c.proposal().delta == rejected.delta);
  CHECK(c.used_angle() == 0);
  CHECK(c.used_log_norm() == 0);
  CHECK_FALSE(c.accepts(bad));
  CHECK_THROWS_AS(c.set_trial_factor(0), std::invalid_argument);
  ec::ErrorController low(.001, 1), high(.001, 1);
  low.reject(rotation(0, 2));
  high.reject(rotation(0, 1.0006));
  CHECK(low.proposal().factor == 1.5*.0625);
  CHECK(high.proposal().factor == 1.5*.5);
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
  CHECK_FALSE(exact.accepts(rotation(0, 1.00001)));
  CHECK_THROWS_AS(exact.set_trial_factor(2), std::logic_error);
  exact.commit(rotation(0));
  CHECK(exact.complete());
  CHECK_THROWS_AS(ec::ErrorController(-1, 1), std::invalid_argument);
}

TEST_CASE("single-stage ABS seed scales with size and expires after retry",
          "[compression][control][initial_seed]") {
  for (auto strategy : {Strategy::kTriangle, Strategy::kRss}) {
    ec::ErrorController c(.001, 1, strategy);
    const double numerator = .99*std::sin(.98*std::asin(std::sqrt(.99*(1-.999))));
    for (std::uint64_t count : {std::uint64_t{16}, std::uint64_t{1}<<28})
      CHECK(std::abs(c.initial_budget_abs_seed(count)*std::sqrt(2.*double(count))/numerator-1) < 1e-14);
    CHECK(c.initial_budget_abs_seed(0) == 0);
    c.reject(rotation(.1));
    CHECK(c.initial_budget_abs_seed(16) == 0);
  }
  CHECK(ec::ErrorController(0, 1).initial_budget_abs_seed(16) == 0);
}
