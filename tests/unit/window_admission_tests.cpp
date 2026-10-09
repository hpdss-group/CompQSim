// 窗口准入纯逻辑(ADR 0008 §6):local_max = 候选组序列的最长可容纳前缀。
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

#include "runtime/window_admission.hpp"

using compqsim::GroupFootprint;
using compqsim::longest_admissible_prefix;

namespace {

std::vector<GroupFootprint> footprints(std::vector<std::uint64_t> bytes) {
  std::vector<GroupFootprint> out(bytes.size());
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    out[i].local_io_bytes = bytes[i];
  }
  return out;
}

}  // namespace

TEST_CASE("zero budget means unlimited admission", "[admission]") {
  CHECK(longest_admissible_prefix(footprints({100, 200, 300}), 0) == 3);
  CHECK(longest_admissible_prefix({}, 0) == 0);
}

TEST_CASE("prefix stops where cumulative demand exceeds budget", "[admission]") {
  CHECK(longest_admissible_prefix(footprints({100, 200, 300}), 600) == 3);
  CHECK(longest_admissible_prefix(footprints({100, 200, 300}), 300) == 2);
  CHECK(longest_admissible_prefix(footprints({100, 200, 300}), 299) == 1);
  CHECK(longest_admissible_prefix(footprints({100, 200, 300}), 100) == 1);
  CHECK(longest_admissible_prefix(footprints({100, 200, 300}), 99) == 0);  // 单组放不下
}

TEST_CASE("boundary: exact fit admits the prefix", "[admission]") {
  CHECK(longest_admissible_prefix(footprints({50, 50}), 100) == 2);
  CHECK(longest_admissible_prefix(footprints({50, 50}), 50) == 1);
  CHECK(longest_admissible_prefix(footprints({0, 0, 7}), 6) == 2);
}

TEST_CASE("empty candidates yield zero", "[admission]") {
  CHECK(longest_admissible_prefix({}, 1000) == 0);
}
