#include <catch2/catch_test_macros.hpp>

#include "compression/compensated_response.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace ec = compqsim::compression;

namespace {
constexpr auto kConstrained = ec::ResponseSelectionPolicy::kNormBottleneckOnly;
constexpr auto kFrozen = ec::ResponseSelectionPolicy::kLargestBound;
}

TEST_CASE("norm-bottleneck selection preserves the frozen growing-raw control arm",
          "[research][compensated_response][response_selection]") {
  // Original forward-product stage 2: a 0.16% compensated advantage used to
  // force a new trajectory although the raw proposal was already growing.
  const double accepted = 9.034316881694199;
  const double raw = 12.45686429160102;
  const double compensated = 12.477100447939698;
  const auto original = ec::select_response_factor(raw, compensated, accepted);
  const auto explicit_frozen = ec::select_response_factor(raw, compensated, accepted, kFrozen);
  REQUIRE(original.compensated);
  CHECK(original.factor == compensated);
  CHECK(explicit_frozen.factor == original.factor);
  CHECK(explicit_frozen.compensated == original.compensated);

  const auto selected = ec::select_response_factor(raw, compensated, accepted, kConstrained);
  CHECK_FALSE(selected.compensated);
  CHECK(selected.factor == raw);
}

TEST_CASE("norm-bottleneck selection waits for a strictly shrinking raw proposal",
          "[research][compensated_response][response_selection]") {
  for (double raw : {3.0, 3.5}) {
    const auto selected = ec::select_response_factor(raw, 8.0, 3.0, kConstrained);
    CHECK_FALSE(selected.compensated);
    CHECK(selected.factor == raw);
  }
  // A smaller raw response exposes the intended use: compensation can release
  // a real norm limitation, but a smaller compensated proposal is not a win.
  const auto released = ec::select_response_factor(2.0, 8.0, 3.0, kConstrained);
  CHECK(released.compensated);
  CHECK(released.factor == 8.0);
  const auto smaller = ec::select_response_factor(2.0, 1.0, 3.0, kConstrained);
  CHECK_FALSE(smaller.compensated);
  CHECK(smaller.factor == 2.0);
  const auto negligible = ec::select_response_factor(2.0, 2.0000001, 3.0, kConstrained);
  CHECK_FALSE(negligible.compensated);
  CHECK(negligible.factor == 2.0);
}

TEST_CASE("norm-bottleneck selection handles unavailable and invalid forecasts",
          "[research][compensated_response][response_selection]") {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double unavailable : {0.0, -1.0, inf, -inf, nan}) {
    const auto recovered = ec::select_response_factor(unavailable, 4.0, 3.0, kConstrained);
    CHECK(recovered.compensated);
    CHECK(recovered.factor == 4.0);

    const auto raw = ec::select_response_factor(2.0, unavailable, 3.0, kConstrained);
    CHECK_FALSE(raw.compensated);
    CHECK(raw.factor == 2.0);

    const auto unchanged = ec::select_response_factor(unavailable, unavailable, 3.0, kConstrained);
    CHECK_FALSE(unchanged.compensated);
    CHECK(unchanged.factor == 3.0);
  }
  // Without a usable accepted anchor, a valid raw forecast must not be
  // classified as shrinking merely by comparing against NaN or infinity.
  for (double unavailable : {0.0, -1.0, inf, nan}) {
    const auto selected = ec::select_response_factor(2.0, 4.0, unavailable, kConstrained);
    CHECK_FALSE(selected.compensated);
    CHECK(selected.factor == 2.0);
  }
}

TEST_CASE("compensated response selection cannot accept an unmeasured candidate",
          "[research][compensated_response][response_selection]") {
  ec::ErrorController controller(ec::ControlMode::kFidelityModel, 1e-3, 0.999, 1);
  const auto before = controller.proposal();
  const auto selected = ec::select_response_factor(1.0, 8.0, before.factor, kConstrained);
  REQUIRE(selected.compensated);
  controller.set_trial_factor(selected.factor);
  CHECK(controller.completed_stages() == 0);
  CHECK(controller.used_angle() == 0.0);
  CHECK(controller.used_log_norm() == 0.0);

  // Independent counterexample: a 1% radial error has perfect normalized
  // fidelity but fails the project's raw-H requirement. Selection must not
  // debit the ledger or bypass the subsequently measured rejection.
  const std::complex<double> input[] = {{1.0, 0.0}};
  const std::complex<double> bad_output[] = {{1.01, 0.0}};
  const auto bad = ec::summarize_quality({ec::measure_block_quality(input, bad_output, 1)});
  REQUIRE(bad.valid);
  REQUIRE_FALSE(controller.accepts(bad));
  CHECK_THROWS_AS(controller.commit(bad), std::invalid_argument);
  CHECK(controller.completed_stages() == 0);
  CHECK(controller.used_angle() == 0.0);
  CHECK(controller.used_log_norm() == 0.0);

  controller.reject(bad);
  CHECK(controller.proposal().attempt == before.attempt + 1);
  const auto exact = ec::summarize_quality({ec::measure_block_quality(input, input, 1)});
  REQUIRE(controller.accepts(exact));
  controller.commit(exact);
  CHECK(controller.complete());
}
