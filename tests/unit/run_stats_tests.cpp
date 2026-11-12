#include <catch2/catch_test_macros.hpp>

#include "compqsim/result.hpp"

TEST_CASE("RunStats summary exposes the stable run-level fields",
          "[runtime][stats]") {
  compqsim::RunStats stats;
  stats.stages = 3;
  stats.groups = 11;
  stats.attempted_groups = 13;
  stats.blocks_materialized = 17;
  stats.blocks_encoded = 19;
  stats.bytes_h2d = 23;
  stats.bytes_d2h = 29;
  stats.persistent_payload_bytes = 31;
  stats.persistent_reserved_bytes = 37;
  stats.device_resident_bytes = 41;
  stats.init_wall_ms = 1.5;
  stats.execute_wall_ms = 2.5;
  stats.host_submit_ms = .5;
  stats.device_ms = 3.5;
  stats.compression_trials.resize(5);
  stats.encode_round_error_bounds.resize(2);
  stats.performance_collected = true;

  const auto summary = stats.summary();
  CHECK(summary.stages == 3);
  CHECK(summary.groups == 11);
  CHECK(summary.attempted_groups == 13);
  CHECK(summary.blocks_materialized == 17);
  CHECK(summary.blocks_encoded == 19);
  CHECK(summary.bytes_h2d == 23);
  CHECK(summary.bytes_d2h == 29);
  CHECK(summary.persistent_payload_bytes == 31);
  CHECK(summary.persistent_reserved_bytes == 37);
  CHECK(summary.device_resident_bytes == 41);
  CHECK(summary.init_wall_ms == 1.5);
  CHECK(summary.execute_wall_ms == 2.5);
  CHECK(summary.host_submit_ms == .5);
  CHECK(summary.device_ms == 3.5);
  CHECK(summary.compression_trials == 5);
  CHECK(summary.error_bounds == 2);
  CHECK(summary.performance_collected);
}
