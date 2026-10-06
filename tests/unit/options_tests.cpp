#include <catch2/catch_test_macros.hpp>

#include <compqsim/options.hpp>
#include <stdexcept>

using compqsim::Options;

TEST_CASE("options defaults are valid", "[options]") {
  Options options;
  REQUIRE(options.backend == "cpu");
  REQUIRE(options.device_id == 0);
  REQUIRE_NOTHROW(options.validate());
}

TEST_CASE("options accepts hip backend with explicit device", "[options]") {
  Options options;
  options.backend = "hip";
  options.device_id = 3;
  REQUIRE_NOTHROW(options.validate());
}

TEST_CASE("options rejects unknown backend", "[options]") {
  Options options;
  options.backend = "cuda";
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("options rejects negative device id", "[options]") {
  Options options;
  options.device_id = -1;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}
