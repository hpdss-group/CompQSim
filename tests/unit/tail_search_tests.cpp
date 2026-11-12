#include <catch2/catch_test_macros.hpp>

#include <limits>

#include "runtime/tail_search.hpp"

using compqsim::TailSearchInputs;
using compqsim::decide_tail_search;

namespace {
TailSearchInputs base() {
  TailSearchInputs in;
  in.proposal_exact = false;
  in.probe_tail = true;
  in.accepted = true;
  in.has_best = true;
  in.best_bytes = 100;
  in.raw_bytes = 2000;
  in.base_factor = 1.0;
  in.initial_abs_bound = 1e-3;
  return in;
}
}  // namespace

TEST_CASE("tail search requires a lossy probe and an incumbent or room",
          "[runtime][tail-search]") {
  auto in = base();
  CHECK(decide_tail_search(in).searching);
  in.proposal_exact = true;
  CHECK_FALSE(decide_tail_search(in).searching);
  in = base();
  in.probe_tail = false;
  CHECK_FALSE(decide_tail_search(in).searching);
  in = base();
  in.has_best = false;
  in.room_for_probe = false;
  CHECK_FALSE(decide_tail_search(in).searching);
}

TEST_CASE("tail search keeps one probe and stays below a measured rejection",
          "[runtime][tail-search]") {
  auto in = base();
  auto out = decide_tail_search(in);
  REQUIRE(out.searching);
  CHECK(out.continue_search);
  CHECK(out.next_factor == 1.18);

  in.search_probe = 1;
  out = decide_tail_search(in);
  CHECK_FALSE(out.continue_search);

  in = base();
  in.rejected_tail_factor = 1.1;
  out = decide_tail_search(in);
  CHECK(out.searching);
  CHECK(out.next_factor == 1.05);
  CHECK(out.continue_search);

  in = base();
  in.rejected_tail_factor = 1.0;
  out = decide_tail_search(in);
  CHECK(out.next_factor == 1.0);
  CHECK_FALSE(out.continue_search);

  in = base();
  in.rejected_tail_factor = 2.0;
  out = decide_tail_search(in);
  CHECK(out.next_factor == 1.18);
  CHECK(out.continue_search);

  in = base();
  in.best_bytes = 1;  // below the 0.5% packet floor
  CHECK_FALSE(decide_tail_search(in).continue_search);

  in = base();
  in.initial_abs_bound = std::numeric_limits<double>::infinity();
  CHECK_FALSE(decide_tail_search(in).continue_search);
}
