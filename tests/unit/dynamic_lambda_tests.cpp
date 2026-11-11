#include <catch2/catch_test_macros.hpp>

#include "compression/dynamic_lambda.hpp"

#include <cmath>

using compqsim::compression::DynamicLambda;

TEST_CASE("dynamic lambda interpolates growth and preserves its early response policy",
          "[compression][lambda]") {
  using compqsim::compression::interpolate_growth;
  CHECK(interpolate_growth(2, 200, 0) == 2);
  CHECK(interpolate_growth(2, 200, 1) == 200);
  CHECK(std::abs(interpolate_growth(2, 200, .5)-20) < 1e-13);
  DynamicLambda d;
  CHECK(d.observe(1.5, 1e-8, 1e-7, true).lambda_after == .25);
  CHECK(std::abs(d.propose(2, 42, 1e-8, 1e-7)-2*std::pow(21., .25)) < 1e-13);
  CHECK(d.propose(2, 1, 0, 0) == 1);
  DynamicLambda good, opposite;
  good.propose(2, 6, 1e-6, 1e-4);
  opposite.propose(2, 6, 1e-6, 1e-4);
  CHECK(good.observe(2, 1e-6, 1e-4, true).mismatch < 1e-12);
  CHECK(opposite.observe(2, 1e-6, -1e-4, true).mismatch > 1.99);
  CHECK(good.lambda > .6);
  CHECK(opposite.lambda < .25);
  d.lambda = .8;
  d.propose(2, 6, 1e-6, 0);
  CHECK(d.observe(2, 1e-6, 0, false).lambda_after == .4);
}

TEST_CASE("terminal feedback uses signed norm slack and its own rejection policy",
          "[compression][lambda]") {
  for (double drift : {1e-4, -1e-4}) {
    DynamicLambda d;
    d.propose(2, 6, 1e-6, 0);
    const auto trace = d.observe(2, 1e-6, drift, true, 1e-4, 4e-4, true);
    CHECK(std::abs(trace.lambda_after-(drift > 0 ? .8 : .5)) < 1e-12);
  }
  for (double energy : {1e-6, 1e-2}) {
    DynamicLambda d;
    d.lambda = .7;
    d.propose(2, 6, 1e-6, 0);
    const auto trace = d.observe(2, energy, 0, false, 1e-3, 1e-3, true);
    CHECK(std::abs(trace.lambda_after-(energy == 1e-6 ? .7 : .01)) < 1e-15);
    CHECK(trace.reason == 2);
  }
  for (bool terminal : {false, true}) {
    DynamicLambda d;
    d.lambda = .001;
    d.propose(2, 6, 1e-6, 0);
    CHECK(d.observe(2, 0, 0, true, 1e-3, 1e-3, terminal).lambda_after
          == (terminal ? .0005 : .05));
  }
  DynamicLambda missing;
  missing.propose(2, 6, 1e-6, 0);
  CHECK_FALSE(missing.observe(2, 1e-6, 0, true, 0, 1e-3, true).model_valid);
}

TEST_CASE("projective prediction omits radial drift and reset retains learned confidence",
          "[compression][lambda]") {
  DynamicLambda projective, raw;
  projective.projective_response = true;
  projective.lambda = raw.lambda = 1;
  projective.propose(1, 3, 1e-5, 0);
  raw.propose(1, 3, 1e-5, 0);
  const auto trace = projective.observe(3, 9e-5, 0, true, 1e-3, 1e-3, true);
  CHECK(trace.predicted_log_norm == 0);
  CHECK(trace.norm_budget_error == 0);
  CHECK(std::abs(projective.lambda-1) < 1e-12);
  raw.observe(3, 9e-5, 0, true, 1e-3, 1e-3, true);
  CHECK(raw.lambda < projective.lambda);
  projective.lambda = .4;
  CHECK(projective.invalidate_response().reason == 4);
  CHECK(projective.lambda == .4);
  CHECK(projective.projective_response);
  CHECK_FALSE(projective.model);
  CHECK(projective.propose(2, 200, 0, 0) == 2);
}
