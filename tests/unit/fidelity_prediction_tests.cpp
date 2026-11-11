#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/error_control.hpp"

#include <algorithm>
#include <cmath>
#include <complex>

namespace {
namespace ec = compqsim::compression;
ec::StageQuality response(double x, double y) {
  const std::complex<double> input[] = {{1,0}, {0,0}}, output[] = {{x,0}, {y,0}};
  return ec::summarize_quality({ec::measure_block_quality(input, output, 2)});
}
}

TEST_CASE("ABS prediction reserves future angle for triangle and RSS",
          "[compression][prediction]") {
  constexpr double loss = .99*(1-.999);
  ec::ErrorController triangle(.001, 8);
  const auto previous = triangle.proposal();
  const auto q = response(1, .005);
  triangle.commit(q);
  const double cap = .98*std::acos(std::sqrt((1-loss)*std::exp(-q.log_norm)));
  const double root = std::tan((cap-q.alpha)/7)/.005;
  CHECK(std::abs(triangle.predict_next_factor(q, previous)/previous.factor-root) < 2e-8);

  ec::ErrorController rss(.001, 4, compqsim::FidelityStrategy::kRss);
  const auto accepted = rss.proposal();
  auto rotation = response(std::cos(.012), std::sin(.012));
  rotation.alpha = .012;
  rotation.log_norm = 0;
  rss.commit(rotation);
  const double share = std::sqrt((std::pow(.98*std::acos(std::sqrt(1-loss)), 2)-.012*.012)/3);
  const double tangent = std::tan(share);
  const double expected = tangent/(std::sin(.012)+tangent*(1-std::cos(.012)));
  CHECK(std::abs(rss.predict_next_factor(rotation, accepted)/accepted.factor-expected) < 2e-11);
  CHECK(rss.used_angle() == .012);
  CHECK(rss.proposal().factor == accepted.factor);
}

TEST_CASE("ABS prediction respects signed future norm limits and the connected growth branch",
          "[compression][prediction]") {
  constexpr double loss = .99*(1-.999);
  for (auto strategy : {compqsim::FidelityStrategy::kTriangle,
                        compqsim::FidelityStrategy::kRss})
    for (double epsilon : {1e-6, -1e-6, 3e-5, -3e-5}) {
      const unsigned stages = std::abs(epsilon) < 1e-5 ? 4 : 10;
      ec::ErrorController c(.001, stages, strategy);
      const double scale = 1+epsilon;
      const auto q = response(scale, 0);
      const auto accepted = c.proposal();
      c.commit(q);
      const double local = .8*(std::log1p(epsilon > 0 ? c.proposal().delta : -c.proposal().delta)-q.log_norm);
      const double terminal = (std::log1p(epsilon > 0 ? loss : -loss)-q.log_norm)/(stages-1);
      const double root = std::expm1((epsilon > 0 ? std::min(local, terminal) : std::max(local, terminal))/2)/(scale-1);
      const double factor = c.predict_next_factor(q, accepted);
      CHECK(std::abs(factor/accepted.factor-root) < 2e-8*std::max(1., root));
      if (stages == 4) CHECK(factor/accepted.factor > 4);
      CHECK(factor/accepted.factor < 1000);
      CHECK(c.used_log_norm() == q.log_norm);
    }
}

TEST_CASE("prediction leaves invalid stale zero and exact responses unchanged",
          "[compression][prediction]") {
  ec::ErrorController c(.001, 4);
  const auto previous = c.proposal();
  const auto q = response(1, .001);
  CHECK(c.predict_next_factor(q, previous) == previous.factor);
  c.commit(q);
  auto invalid = q;
  invalid.valid = false;
  CHECK(c.predict_next_factor(invalid, previous) == c.proposal().factor);
  auto stale = previous;
  ++stale.stage;
  CHECK(c.predict_next_factor(q, stale) == c.proposal().factor);
  c.reject(response(2, 0));
  CHECK(c.predict_next_factor(q, previous) == c.proposal().factor);
  for (double budget : {0., .001}) {
    ec::ErrorController identity(budget, 2);
    const auto accepted = identity.proposal();
    identity.commit(response(1, 0));
    CHECK(identity.predict_next_factor(response(1, 0), accepted) == accepted.factor);
  }
}
