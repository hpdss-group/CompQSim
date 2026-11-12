#include <catch2/catch_test_macros.hpp>

#include <limits>

#include "runtime/tail_search.hpp"

using compqsim::enters_tail_search;
using compqsim::next_tail_probe;

TEST_CASE("tail search requires a lossy probe and an incumbent or room",
          "[runtime][tail-search]") {
  CHECK(enters_tail_search(false, true, true, false));
  CHECK_FALSE(enters_tail_search(true, true, true, true));
  CHECK_FALSE(enters_tail_search(false, false, true, true));
  CHECK_FALSE(enters_tail_search(false, true, false, false));
  CHECK(enters_tail_search(false, true, false, true));
}

TEST_CASE("first accepted candidate becomes the incumbent before the next probe",
          "[runtime][tail-search]") {
  constexpr std::uint64_t raw_bytes = 1ULL << 31;
  // Entry with no incumbent but room for a probe.
  REQUIRE(enters_tail_search(false, true, false, true));
  // Selecting the next probe before consider() sees no incumbent and stops.
  const auto before = next_tail_probe(0, 0, raw_bytes, 0.0, 0.0, 1e-3);
  CHECK_FALSE(before.continue_search);
  // After consider(), this same attempt is a feasible 32 MiB incumbent.
  const auto after = next_tail_probe(0, 32ULL << 20, raw_bytes, 0.0, 1.0, 1e-3);
  CHECK(after.continue_search);
  CHECK(after.next_factor == 1.18);
}

TEST_CASE("tail search keeps one probe and stays below a measured rejection",
          "[runtime][tail-search]") {
  constexpr std::uint64_t raw_bytes = 2000;
  auto out = next_tail_probe(0, 100, raw_bytes, 0.0, 1.0, 1e-3);
  CHECK(out.continue_search);
  CHECK(out.next_factor == 1.18);

  out = next_tail_probe(1, 100, raw_bytes, 0.0, 1.0, 1e-3);
  CHECK_FALSE(out.continue_search);

  out = next_tail_probe(0, 100, raw_bytes, 1.1, 1.0, 1e-3);
  CHECK(out.next_factor == 1.05);
  CHECK(out.continue_search);

  out = next_tail_probe(0, 100, raw_bytes, 1.0, 1.0, 1e-3);
  CHECK(out.next_factor == 1.0);
  CHECK_FALSE(out.continue_search);

  out = next_tail_probe(0, 100, raw_bytes, 2.0, 1.0, 1e-3);
  CHECK(out.next_factor == 1.18);
  CHECK(out.continue_search);

  out = next_tail_probe(0, 1, raw_bytes, 0.0, 1.0, 1e-3);
  CHECK_FALSE(out.continue_search);  // below the 0.5% packet floor

  out = next_tail_probe(0, 100, raw_bytes, 0.0, 1.0,
                        std::numeric_limits<double>::infinity());
  CHECK_FALSE(out.continue_search);
}
