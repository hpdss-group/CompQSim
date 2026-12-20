// CPU contract tests for the extracted HipExecutionContext quality state.
// The HIP context tests cover device integration; these cases pin the pure
// slice geometry, written-marker and retained-capacity rules without a device.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "compression/quality/stage_quality_state.hpp"

namespace {

using compqsim::StageQualityState;
using compqsim::compression::BlockQuality;

StageQualityState::StageConfig config(std::size_t held, std::uint64_t bpg,
                                      int ranks, bool exact) {
  return {held, bpg, ranks, exact};
}

void begin_stage(StageQualityState& state, std::size_t held, std::uint64_t bpg,
                 int ranks, bool exact) {
  state.begin_stage(config(held, bpg, ranks, exact), [](std::uint64_t) {});
}

BlockQuality quality(double n, double o, double e) {
  BlockQuality result;
  result.moments.n = n;
  result.moments.o = o;
  result.moments.e = e;
  return result;
}

}  // namespace

TEST_CASE("stage quality slices are group-local and missing writes are visible",
          "[stage-quality-state]") {
  StageQualityState state;
  begin_stage(state, 8, 2, 2, false);

  REQUIRE(state.begin_group(0));
  state.write_bound(0, quality(10.0, 0.0, 0.0));
  // The second slot is still unwritten: preallocated zeros must not mask it.
  CHECK_THROWS_AS(state.require_bound_slice_written("incomplete"), std::logic_error);
  CHECK_THROWS_AS(state.write_bound(0, quality(99.0, 0.0, 0.0)), std::logic_error);
  state.write_bound(1, quality(20.0, 0.0, 0.0));
  REQUIRE_NOTHROW(state.require_finalize_slice(0, 2));
  state.clear_group_binding();

  // For R=2, local ordinals are group/2: group 2 owns slots 2..3 and group 6
  // owns slots 6..7. A global-group offset would land outside the held range.
  state.write_zero(2, 2);
  state.write_zero(4, 2);
  state.write_zero(6, 2);

  const auto taken = state.take();
  REQUIRE(taken.size() == 8);
  CHECK(taken[0].moments.n == 10.0);
  CHECK(taken[1].moments.n == 20.0);
  for (std::size_t i = 2; i < taken.size(); ++i) CHECK(taken[i].moments.n == 0.0);
}

TEST_CASE("stage quality take rejects active and incomplete stages without consuming them",
          "[stage-quality-state]") {
  StageQualityState state;
  begin_stage(state, 2, 2, 1, false);

  REQUIRE(state.begin_group(0));
  CHECK_THROWS_AS(state.take(), std::logic_error);
  CHECK(state.bound());

  state.clear_group_binding();
  CHECK_THROWS_AS(state.take(), std::logic_error);
  CHECK(state.collecting());
  CHECK_FALSE(state.bound());

  REQUIRE(state.begin_group(0));
  state.write_bound(0, quality(1.0, 1.0, 1.0));
  state.write_bound(1, quality(2.0, 2.0, 2.0));
  state.clear_group_binding();
  const auto taken = state.take();
  REQUIRE(taken.size() == 2);
  CHECK(taken[0].moments.n == 1.0);
  CHECK(taken[1].moments.n == 2.0);
  CHECK_FALSE(state.collecting());
}

TEST_CASE("stage quality zero writes and finalize contracts reject the wrong trial",
          "[stage-quality-state]") {
  StageQualityState inactive;
  CHECK_THROWS_AS(inactive.write_zero(0, 1), std::logic_error);

  StageQualityState exact;
  begin_stage(exact, 2, 2, 1, true);
  CHECK_THROWS_AS(exact.write_zero(0, 1), std::logic_error);
  CHECK_THROWS_AS(exact.require_certified("certified only"), std::logic_error);

  StageQualityState state;
  begin_stage(state, 4, 2, 1, false);
  CHECK_THROWS_AS(state.write_zero(3, 1), std::logic_error);
  state.write_zero(1, 2);
  CHECK_THROWS_AS(state.write_zero(1, 1), std::logic_error);

  REQUIRE(state.begin_group(0));
  CHECK_THROWS_AS(state.require_finalize_slice(1, 2), std::logic_error);
  CHECK_THROWS_AS(state.require_finalize_slice(0, 1), std::logic_error);
  state.write_bound(0, quality(3.0, 0.0, 0.0));
  const auto* slice = state.bound_slice_data();
  REQUIRE(slice != nullptr);
  CHECK(slice[0].moments.n == 3.0);
  CHECK(slice[1].moments.n == 0.0);
  state.write_bound(1, quality(4.0, 0.0, 0.0));
  REQUIRE_NOTHROW(state.require_finalize_slice(0, 2));
}

TEST_CASE("stage quality encode gate checks collection binding and group range",
          "[stage-quality-state]") {
  StageQualityState state;
  REQUIRE_NOTHROW(state.require_encode_slot(100));

  begin_stage(state, 4, 2, 1, false);
  CHECK_THROWS_AS(state.require_encode_slot(0), std::logic_error);
  REQUIRE(state.begin_group(0));
  REQUIRE_NOTHROW(state.require_encode_slot(1));
  CHECK_THROWS_AS(state.require_encode_slot(2), std::logic_error);
}

TEST_CASE("stage quality bound moments sum only the requested bound subrange",
          "[stage-quality-state]") {
  StageQualityState state;
  begin_stage(state, 4, 2, 1, false);
  REQUIRE(state.begin_group(1));

  state.write_bound(0, quality(1.0, 2.0, 3.0));
  state.write_bound(1, quality(4.0, 5.0, 6.0));
  const auto both = state.bound_moments(0, 2);
  CHECK(both.n == 5.0L);
  CHECK(both.q == 7.0L);
  CHECK(both.error == 9.0L);
  CHECK(both.valid);

  const auto second = state.bound_moments(1, 1);
  CHECK(second.n == 4.0L);
  CHECK(second.q == 5.0L);
  CHECK(second.error == 6.0L);
  CHECK_THROWS_AS(state.bound_moments(1, 2), std::logic_error);

  state.clear_group_binding();
  CHECK_THROWS_AS(state.bound_moments(0, 1), std::logic_error);
}

TEST_CASE("stage quality begin charges retained buffers and full growth buffers",
          "[stage-quality-state]") {
  StageQualityState state;
  std::vector<std::uint64_t> amounts;
  const auto record = [&](std::uint64_t amount) { amounts.push_back(amount); };

  state.begin_stage(config(128, 2, 1, false), record);
  REQUIRE(amounts.size() == 1);
  CHECK(amounts[0] == std::uint64_t{128} * sizeof(BlockQuality) + 128);
  const std::uint64_t retained = state.host_bytes();
  CHECK(retained == std::uint64_t{128} * sizeof(BlockQuality) + 128);

  amounts.clear();
  state.begin_stage(config(128, 2, 1, false), record);
  CHECK(amounts.empty());

  for (std::uint64_t group = 0; group < 64; ++group) state.write_zero(group, 2);
  const auto first = state.take();
  REQUIRE(first.size() == 128);
  // take() moves the quality buffer out but retains marker capacity. The next
  // same-size stage therefore charges only the quality buffer.
  CHECK(state.host_bytes() == 128);
  amounts.clear();
  state.begin_stage(config(128, 2, 1, false), record);
  REQUIRE(amounts.size() == 1);
  CHECK(amounts[0] == std::uint64_t{128} * sizeof(BlockQuality));

  for (std::uint64_t group = 0; group < 64; ++group) state.write_zero(group, 2);
  REQUIRE(state.take().size() == 128);

  amounts.clear();
  state.begin_stage(config(256, 2, 1, false), record);
  REQUIRE(amounts.size() == 1);
  // Growth charges the complete new marker buffer (256), not the 128 gap.
  CHECK(amounts[0] == std::uint64_t{256} * sizeof(BlockQuality) + 256);
}

TEST_CASE("stage quality admission runs before buffer assignment", "[stage-quality-state]") {
  StageQualityState state;
  bool called = false;
  CHECK_THROWS_AS(
      state.begin_stage(config(64, 2, 1, false), [&](std::uint64_t amount) {
        called = true;
        CHECK(amount == std::uint64_t{64} * sizeof(BlockQuality) + 64);
        throw std::invalid_argument("budget");
      }),
      std::invalid_argument);
  CHECK(called);
  CHECK_FALSE(state.collecting());
  CHECK(state.host_bytes() == 0);
}

TEST_CASE("stage quality empty held stage takes empty and binds no slice",
          "[stage-quality-state]") {
  StageQualityState state;
  begin_stage(state, 0, 2, 2, true);
  CHECK(state.collecting());
  CHECK(state.exact());
  CHECK_THROWS_AS(state.begin_group(0), std::logic_error);
  CHECK_FALSE(state.bound());
  CHECK(state.take().empty());
  CHECK_FALSE(state.collecting());
}

TEST_CASE("stage quality failed group binds leave the state reusable",
          "[stage-quality-state]") {
  StageQualityState state;
  begin_stage(state, 2, 2, 1, false);
  REQUIRE(state.begin_group(0));
  CHECK_THROWS_AS(state.begin_group(0), std::logic_error);
  state.clear_group_binding();

  CHECK_THROWS_AS(state.begin_group(1), std::logic_error);
  CHECK_FALSE(state.bound());

  REQUIRE(state.begin_group(0));
  state.write_bound(0, quality(1.0, 0.0, 0.0));
  state.write_bound(1, quality(2.0, 0.0, 0.0));
  state.clear_group_binding();
  CHECK(state.take().size() == 2);
}
