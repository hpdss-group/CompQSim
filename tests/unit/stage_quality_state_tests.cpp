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
  // take() transfers the whole stage and releases retained marker capacity,
  // so the next stage starts empty and charges both buffers again.
  CHECK(state.host_bytes() == 0);
  amounts.clear();
  state.begin_stage(config(128, 2, 1, false), record);
  REQUIRE(amounts.size() == 1);
  CHECK(amounts[0] == std::uint64_t{128} * sizeof(BlockQuality) + 128);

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

TEST_CASE("sparse stage quality skips only confirmed complete groups in logical order",
          "[stage-quality-state]") {
  constexpr std::size_t width = 64;
  constexpr std::size_t held = 16 * width;
  auto cfg = config(held, width, 2, false);
  cfg.allow_sparse = true;
  StageQualityState state;
  state.begin_stage(cfg, [](std::uint64_t) {});
  const auto empty = state.host_bytes();
  CHECK(empty < held * sizeof(BlockQuality) / 16);
  for (unsigned ordinal = 0; ordinal < 16; ++ordinal) {
    if (ordinal != 1 && ordinal != 5 && ordinal != 15)
      state.write_zero(2 * ordinal, width);
  }
  CHECK(state.host_bytes() == empty);
  CHECK_THROWS_AS(state.write_zero(0, width), std::logic_error);
  CHECK_THROWS_AS(state.write_zero(0, 1), std::logic_error);
  CHECK_THROWS_AS(state.begin_group(0), std::logic_error);
  CHECK_THROWS_AS(state.take_for_reduction(), std::logic_error);

  // Inject the groups in reverse order, including an alias update after encode.
  // Logical addition (2^54 - 2^54) + 1 gives 1; arrival order gives 0.
  for (unsigned ordinal : {15u, 5u, 1u}) {
    const auto group = ordinal * 2;
    REQUIRE(state.begin_group(group));
    for (std::size_t i = 0; i < width; ++i) state.write_bound(i, quality(1., 1., 0.));
    state.require_finalize_slice(group, width);
    auto* slice = state.bound_slice_data();
    REQUIRE(slice != nullptr);
    slice[0].moments.d_re = ordinal == 15 ? 1. : (ordinal == 5 ? -0x1p54 : 0x1p54);
    slice[1].residual = static_cast<double>(ordinal);
    state.clear_group_binding();
  }
  const auto bytes = state.host_bytes();
  CHECK(bytes < held * sizeof(BlockQuality) / 4);
  auto records = state.take_for_reduction();
  CHECK(records.size() == held);
  CHECK(records.host_bytes() == bytes);
  std::size_t stored = 0;
  double dot = 0.;
  records.for_each_stored([&](const BlockQuality& b) {
    ++stored;
    dot += b.moments.d_re;
  });
  CHECK(stored == 3 * width);
  CHECK(dot == 1.);
  double residual = 0.;
  records.for_each_stored([&](const BlockQuality& b) { residual += b.residual; });
  CHECK(residual == 21.);
  auto flat = std::move(records).materialize();
  REQUIRE(flat.size() == held);
  CHECK(flat[0].moments.n == 0.);
  CHECK(flat[width + 1].residual == 1.);
  CHECK(flat[5 * width + 1].residual == 5.);
  CHECK(flat[15 * width + 1].residual == 15.);
}

TEST_CASE("sparse stage quality checks partial writes and preserves exact admission",
          "[stage-quality-state]") {
  auto cfg = config(256, 64, 1, false);
  cfg.allow_sparse = true;
  StageQualityState state;
  state.begin_stage(cfg, [](std::uint64_t) {});
  state.write_zero(2, 63);
  for (unsigned g : {0u, 1u, 3u}) state.write_zero(g, 64);
  CHECK_THROWS_AS(state.take_for_reduction(), std::logic_error);
  REQUIRE(state.begin_group(2));
  CHECK_THROWS_AS(state.write_bound(0, quality(1., 1., 0.)), std::logic_error);
  CHECK_THROWS_AS(state.require_finalize_slice(2, 64), std::logic_error);
  state.write_bound(63, quality(2., 1., 0.));
  CHECK_THROWS_AS(state.take_for_reduction(), std::logic_error);
  CHECK(state.bound_moments(62, 2).n == 2.);
  state.clear_group_binding();
  const auto dense = state.take();
  REQUIRE(dense.size() == 256);
  CHECK(dense[191].moments.n == 2.);
  CHECK(dense[192].moments.n == 0.);

  state.begin_stage(cfg, [](std::uint64_t) {});
  for (unsigned g = 0; g < 4; ++g) state.write_zero(g, 64);
  auto skipped = state.take_for_reduction();
  CHECK(skipped.size() == 256);
  skipped.for_each_stored([](const BlockQuality&) { FAIL("all groups were skipped"); });
  cfg.exact = true;
  std::uint64_t charged = 0;
  state.begin_stage(cfg, [&](std::uint64_t bytes) { charged = bytes; });
  CHECK(charged == 256 * (sizeof(BlockQuality) + 1));
  CHECK_THROWS_AS(state.write_zero(0, 64), std::logic_error);
}

TEST_CASE("compact quality retains post-alias order and detects invalid moments",
          "[stage-quality-state]") {
  auto build = [](bool invalid) {
    StageQualityState state;
    auto conf = config(64 * 12, 64, 1, false);
    conf.allow_sparse = true;
    conf.reduce_only = true;
    state.begin_stage(conf, [](std::uint64_t) {});
    for (int group = 0; group < 12; ++group) {
      if (group == 2) {
        state.write_zero(2, 64);
        continue;
      }
      REQUIRE(state.begin_group(group));
      for (int slot = 0; slot < 64; ++slot) {
        auto q = quality(1., 1., 0.);
        q.moments.d_re = 1.;
        q.projection = {1., 0.};
        state.write_bound(slot, q);
      }
      if (invalid && group == 0) state.bound_slice_data()[0].moments.o = -1.;
      state.bound_slice_data()[5].moments.e = 0.25;
      state.finish_group();
    }
    auto result = state.take_for_reduction();
    return result;
  };
  SECTION("normal") {
    auto result = build(false);
    REQUIRE(result.size() == 64 * 12);
    REQUIRE(result.local_sums()[0] == 11 * 64 * 1.);
    REQUIRE(result.local_sums()[4] == 11 * 0.25);
    REQUIRE(result.local_sums()[6] == 64 * 12.);
    REQUIRE(result.residual_sum({1., 0.}, compqsim::compression::numeric_bound(16, 768, 1)) == 0.);
    REQUIRE(result.host_bytes() < (11 * 64 * 60));
  }
  SECTION("invalid moment") {
    auto result = build(true);
    REQUIRE(result.local_sums()[0] > 0.);
    REQUIRE(std::isnan(
        result.residual_sum({1., 0.}, compqsim::compression::numeric_bound(16, 768, 1))));
  }
}

TEST_CASE("sealed prefix plus out-of-order suffix retain FP64 order", "[stage-quality-state]") {
  StageQualityState state;
  auto conf = config(64 * 6, 64, 1, false);
  conf.allow_sparse = true;
  conf.reduce_only = true;
  state.begin_stage(conf, [](std::uint64_t) {});
  for (int group : {0, 3, 2, 1}) {
    REQUIRE(state.begin_group(group));
    for (int slot = 0; slot < 64; ++slot) {
      auto q = quality(1., 1., 0.);
      state.write_bound(slot, q);
    }
    state.bound_slice_data()[0].moments.d_re =
        group == 0 ? 0x1p54 : group == 1 ? -0x1p54 : group == 3 ? 1. : 0.;
    state.finish_group();
  }
  for (int group = 4; group < 6; ++group) state.write_zero(group, 64);
  REQUIRE_THROWS_AS(state.begin_group(0), std::logic_error);
  REQUIRE_THROWS_AS(state.write_zero(0, 64), std::logic_error);
  auto result = state.take_for_reduction();
  REQUIRE(result.local_sums()[2] == 1.);
  REQUIRE(result.local_sums()[6] == 384.);
  REQUIRE_THROWS_AS(std::move(result).materialize(), std::logic_error);
}

TEST_CASE("sparse stage quality covers narrow groups and reserves the simultaneous bound",
          "[stage-quality-state]") {
  for (const std::uint64_t width : {8u, 16u, 32u}) {
    CAPTURE(width);
    const std::size_t groups = 8;
    const std::size_t held = static_cast<std::size_t>(width * groups);
    auto cfg = config(held, width, 1, false);
    cfg.allow_sparse = true;
    cfg.reduce_only = true;

    StageQualityState state;
    std::uint64_t charged = 0;
    state.begin_stage(cfg, [&](std::uint64_t amount) { charged += amount; });
    CHECK(charged > held * 48);
    CHECK(charged <= groups * 256 + held * (sizeof(BlockQuality) + 1) + width * 48);

    REQUIRE(state.begin_group(0));
    for (std::uint64_t slot = 0; slot < width; ++slot)
      state.write_bound(slot, quality(1., 1., slot == 0 ? 0.25 : 0.));
    state.finish_group();
    for (std::uint64_t group = 1; group < groups; ++group) state.write_zero(group, width);
    auto records = state.take_for_reduction();
    CHECK(records.size() == held);
    CHECK(records.local_sums()[0] == double(width));
    CHECK(records.local_sums()[4] == 0.25);

    StageQualityState limited;
    bool called = false;
    CHECK_THROWS_AS(limited.begin_stage(cfg, [&](std::uint64_t amount) {
                      called = true;
                      CHECK(amount == charged);
                      throw std::invalid_argument("budget");
                    }),
                    std::invalid_argument);
    CHECK(called);
    CHECK_FALSE(limited.collecting());
  }
}

TEST_CASE("seal peak hook observes conversion while both arrays are live",
          "[stage-quality-state]") {
  auto cfg = config(256, 64, 1, false);
  cfg.allow_sparse = true;
  cfg.reduce_only = true;
  StageQualityState state;
  std::uint64_t peak = 0;
  state.set_seal_peak_hook([&] { peak = std::max(peak, state.host_bytes()); });
  state.begin_stage(cfg, [](std::uint64_t) {});
  REQUIRE(state.begin_group(0));
  for (unsigned slot = 0; slot < 64; ++slot) state.write_bound(slot, quality(1., 1., 0.));
  const auto before = state.host_bytes();
  state.finish_group();
  CHECK(peak == before + 64 * 48);
  CHECK(state.host_bytes() == before - 64 * (sizeof(BlockQuality) + 1) + 64 * 48);
}

TEST_CASE("stage quality transitions do not retain capacity outside the reserve",
          "[stage-quality-state]") {
  StageQualityState state;
  const auto run_reverse = [&](const StageQualityState::StageConfig& cfg) {
    std::uint64_t charged = 0;
    state.begin_stage(cfg, [&](std::uint64_t amount) { charged += amount; });
    const auto groups = cfg.held_blocks / cfg.blocks_per_group;
    for (std::size_t step = 0; step < groups; ++step) {
      const auto group = groups - 1 - step;
      REQUIRE(state.begin_group(group));
      for (std::uint64_t slot = 0; slot < cfg.blocks_per_group; ++slot) state.write_bound(slot, {});
      state.finish_group();
      CHECK(state.host_bytes() <= charged);
    }
    CHECK(state.take_for_reduction().size() == cfg.held_blocks);
    CHECK(state.host_bytes() == 0);
    return charged;
  };

  SECTION("exact then sparse") {
    auto exact = config(512, 64, 1, true);
    run_reverse(exact);
    auto sparse = config(512, 8, 1, false);
    sparse.allow_sparse = true;
    sparse.reduce_only = true;
    run_reverse(sparse);
  }
  SECTION("sparse then exact") {
    auto sparse = config(512, 8, 1, false);
    sparse.allow_sparse = true;
    sparse.reduce_only = true;
    run_reverse(sparse);
    run_reverse(config(512, 64, 1, true));
  }
  SECTION("large then small") {
    run_reverse(config(512, 64, 1, true));
    auto sparse = config(64, 8, 1, false);
    sparse.allow_sparse = true;
    sparse.reduce_only = true;
    run_reverse(sparse);
  }
}

TEST_CASE("sparse quality reservation covers out-of-order arrival", "[stage-quality-state]") {
  for (const std::uint64_t width : {8u, 16u, 32u, 64u}) {
    CAPTURE(width);
    auto cfg = config(static_cast<std::size_t>(width * 8), width, 1, false);
    cfg.allow_sparse = true;
    cfg.reduce_only = true;
    StageQualityState state;
    std::uint64_t charged = 0;
    state.begin_stage(cfg, [&](std::uint64_t amount) { charged += amount; });
    CHECK(state.reserved_bytes() == charged);
    for (unsigned step = 0; step < 8; ++step) {
      const auto group = (step + 1) % 8;
      REQUIRE(state.begin_group(group));
      for (std::uint64_t slot = 0; slot < width; ++slot) state.write_bound(slot, {});
      state.finish_group();
      CHECK(state.host_bytes() <= charged);
    }
    CHECK(state.take_for_reduction().size() == width * 8);
    CHECK(state.reserved_bytes() == 0);
  }
}

TEST_CASE("compact quality requires reduction-only, unbounded lossy stages and complete slices",
          "[stage-quality-state]") {
  for (int mode = 0; mode < 3; ++mode) {
    StageQualityState state;
    auto cfg = config(256, 64, 1, mode == 0);
    cfg.allow_sparse = mode != 1;
    cfg.reduce_only = mode != 2;
    state.begin_stage(cfg, [](std::uint64_t) {});
    for (unsigned g = 0; g < 4; ++g) {
      REQUIRE(state.begin_group(g));
      CHECK_THROWS_AS(state.finish_group(), std::logic_error);
      REQUIRE(state.bound());
      for (unsigned j = 0; j < 64; ++j) state.write_bound(j, quality(1., j, 0.));
      state.finish_group();
    }
    const auto values = state.take();
    REQUIRE(values.size() == 256);
    CHECK(values.back().moments.o == 63.);
  }
}
