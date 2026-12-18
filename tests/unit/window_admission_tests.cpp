// 窗口准入纯逻辑:local_max = 候选组序列的最长可容纳前缀。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

#include "runtime/window_admission.hpp"

namespace {

std::vector<std::uint64_t> bytes(std::initializer_list<std::uint64_t> in) {
  return std::vector<std::uint64_t>(in);
}

}  // namespace

using compqsim::longest_admissible_prefix;

TEST_CASE("zero budget means unlimited admission", "[admission]") {
  CHECK(longest_admissible_prefix(bytes({100, 200, 300}), 0) == 3);
  CHECK(longest_admissible_prefix({}, 0) == 0);
}

TEST_CASE("prefix stops where cumulative demand exceeds budget", "[admission]") {
  CHECK(longest_admissible_prefix(bytes({100, 200, 300}), 600) == 3);
  CHECK(longest_admissible_prefix(bytes({100, 200, 300}), 300) == 2);
  CHECK(longest_admissible_prefix(bytes({100, 200, 300}), 299) == 1);
  CHECK(longest_admissible_prefix(bytes({100, 200, 300}), 100) == 1);
  CHECK(longest_admissible_prefix(bytes({100, 200, 300}), 99) == 0);  // 单组放不下
}

TEST_CASE("boundary: exact fit admits the prefix", "[admission]") {
  CHECK(longest_admissible_prefix(bytes({50, 50}), 100) == 2);
  CHECK(longest_admissible_prefix(bytes({50, 50}), 50) == 1);
  CHECK(longest_admissible_prefix(bytes({0, 0, 7}), 6) == 2);
}

TEST_CASE("empty candidates yield zero", "[admission]") {
  CHECK(longest_admissible_prefix({}, 1000) == 0);
}

TEST_CASE("huge demand cannot wrap uint64 cumulative sum", "[admission]") {
  constexpr auto max_u64 = ~std::uint64_t{0};
  CHECK(longest_admissible_prefix(bytes({100, max_u64}), 500) == 1);
  CHECK(longest_admissible_prefix(bytes({max_u64, 1}), max_u64) == 1);
}

TEST_CASE("admission participation is the OR of both budgets and contract builds",
          "[admission]") {
  using compqsim::admission_participates;
  // Contract off: any nonzero budget opts the rank into the collectives.
  CHECK_FALSE(admission_participates(0, 0, false));
  CHECK(admission_participates(1, 0, false));
  CHECK(admission_participates(0, 1, false));
  CHECK(admission_participates(8, 4096, false));
  // Contract on: always participates, even with no budgets configured.
  CHECK(admission_participates(0, 0, true));
  CHECK(admission_participates(0, 5, true));
  // The amounts themselves do not distinguish participation.
  CHECK(admission_participates(1, 0, false) == admission_participates(0, 4096, false));
}
