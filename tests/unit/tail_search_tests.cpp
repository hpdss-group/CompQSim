#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <memory>

#include "runtime/stage_transaction.hpp"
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

TEST_CASE("StageTransaction consider_probe decides after installing the incumbent",
          "[runtime][tail-search]") {
  constexpr std::uint64_t raw_bytes = 1ULL << 31;
  compqsim::StageTransaction transaction;
  // Entry with no incumbent but room for a probe is evaluated before the
  // attempt, against the transaction's current (empty) state.
  REQUIRE(enters_tail_search(false, true, transaction.has_best(), true));
  // Before any accepted attempt there is no incumbent, so the pure decision
  // cannot advance. The production step below cannot observe this order.
  CHECK_FALSE(next_tail_probe(transaction.search_probe(), transaction.best_bytes(),
                              raw_bytes, transaction.rejected_tail_factor(),
                              transaction.base_factor(), 1e-3)
                  .continue_search);
  // One call both installs the 32 MiB incumbent and chooses the next probe.
  auto candidate =
      std::make_unique<compqsim::CompressedState>(compqsim::StateLayout(4, 4));
  const auto next = transaction.consider_probe(
      true, candidate, {}, 1.0, 1e-6, 32ULL << 20, 0, raw_bytes, 1e-3);
  CHECK(transaction.has_best());
  CHECK(transaction.best_bytes() == (32ULL << 20));
  CHECK(next.continue_search);
  CHECK(next.next_factor == 1.18);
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
