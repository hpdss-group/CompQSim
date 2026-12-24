#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <map>
#include <vector>

#include "runtime/stage_route.hpp"

namespace {
using namespace compqsim;

void verify_group(const StageDistribution& source, const BlockGroupIterator& target,
                  const StageRoute& route, std::uint64_t g, int ranks) {
  using Slots = std::vector<std::uint64_t>;
  std::map<int, Slots> truth;
  for (std::uint64_t s = 0; s < target.blocks_per_group(); ++s)
    truth[static_cast<int>(source.holder(target.block_id(g, s)))].push_back(s);
  std::map<int, std::uint64_t> counts;
  bool valid = true;
  route.for_sources(g, [&](int rank, std::uint64_t count) {
    valid = counts.emplace(rank, count).second && count > 0 && valid;
  });
  REQUIRE(valid);
  REQUIRE(counts.size() == truth.size());
  for (const auto& [rank, slots] : truth) {
    const auto it = counts.find(rank);
    REQUIRE(it != counts.end());
    REQUIRE(it->second == static_cast<std::uint64_t>(slots.size()));
    REQUIRE(route.blocks_per_source() == it->second);
  }
  for (int rank = 0; rank < ranks; ++rank) {
    Slots got;
    std::vector<BlockId> got_ids;
    route.for_ids(target, g, rank, [&](BlockId id) {
      got.push_back(target.locate(id).slot);
      got_ids.push_back(id);
    });
    const auto it = truth.find(rank);
    const Slots expected = it == truth.end() ? Slots{} : it->second;
    REQUIRE(got == expected);
    REQUIRE(route.blocks_from(g, rank) == expected.size());
    std::vector<BlockId> expected_ids;
    expected_ids.reserve(expected.size());
    for (std::uint64_t slot : expected)
      expected_ids.push_back(target.block_id(g, slot));
    REQUIRE(got_ids == expected_ids);
  }
}

TEST_CASE("Compiled routes match explicit block enumeration", "[stage_route]") {
  StateLayout layout(11, 3);
  BlockGroupIterator target(layout, std::vector<std::uint32_t>{3, 5, 8});
  for (int ranks : {2, 4, 8}) {
    const auto source = StageDistribution::initial(layout, ranks);
    const auto route = StageRoute::compile(source, target);
    REQUIRE(route.has_value());
    for (std::uint64_t g = 0; g < target.group_count(); ++g)
      verify_group(source, target, *route, g, ranks);
  }
  for (int ranks : {3, 5}) {
    const auto source = StageDistribution::initial(layout, ranks);
    const auto route = StageRoute::compile(source, target);
    REQUIRE_FALSE(route.has_value());
  }
  const std::vector<std::vector<std::uint32_t>> inners{{},        {3},        {5, 8},
                                                       {3, 5, 8}, {6, 7, 10}, {3, 4, 5, 7, 8, 10}};
  for (const auto& inner : inners)
    for (int ranks : {2, 4, 8})
      for (int shift : {0, 1}) {
        auto schedule =
            ordinary_stage_schedule(1ull << (8 - inner.size()), ranks, ExecutorPolicy::kRoundRobin);
        schedule.shift = shift;
        const StageDistribution source(layout, inner, schedule);
        const auto route = StageRoute::compile(source, target);
        REQUIRE(route.has_value());
        for (std::uint64_t g = 0; g < target.group_count(); ++g)
          verify_group(source, target, *route, g, ranks);
      }
}

TEST_CASE("Compiled routes cover empty, fully constrained and free slot sets", "[stage_route]") {
  const StateLayout layout(9, 3);
  const auto source = StageDistribution::initial(layout, 4);
  // Initial rank uses the two low block bits. The last target varies only higher bits.
  const std::vector<std::vector<std::uint32_t>> targets{{}, {3, 4}, {5, 6, 7}};
  for (const auto& inner : targets) {
    const BlockGroupIterator target(layout, inner);
    const auto route = StageRoute::compile(source, target);
    REQUIRE(route.has_value());
    for (std::uint64_t g = 0; g < target.group_count(); ++g)
      verify_group(source, target, *route, g, 4);
  }
}

TEST_CASE("A route does not materialize a table of all block ids", "[stage_route]") {
  StateLayout layout(54, 4);
  BlockGroupIterator target(layout, std::vector<std::uint32_t>{4, 5, 7, 9, 10, 11, 12, 23, 24, 53});
  const auto source = StageDistribution::initial(layout, 8);
  const auto route = StageRoute::compile(source, target);
  REQUIRE(route.has_value());
  const std::uint64_t g = target.group_count() / 2 + 12345;
  REQUIRE(g > (1ULL << 32));
  REQUIRE(g < target.group_count());
  verify_group(source, target, *route, g, 8);
}

TEST_CASE("Compiled routes preserve pair pivots, placement and physical rank order",
          "[stage_route]") {
  StateLayout layout(12, 3);
  BlockGroupIterator target(layout, {4, 6, 9, 11});
  auto topo = std::make_shared<ClusterTopology>();
  topo->ranks = 4;
  topo->node_count = 2;
  topo->node_offsets = {0, 2, 4};
  topo->slot_to_rank = {0, 2, 1, 3};
  topo->rank_to_slot = topo->slot_to_rank;
  REQUIRE(topo->valid());
  for (auto mode :
       {PlacementMode::kNodeContiguous, PlacementMode::kRankContiguous, PlacementMode::kFlat}) {
    for (auto shift : {0, 1}) {
      auto s = ordinary_stage_schedule(64, 4, ExecutorPolicy::kRoundRobin);
      s.topology = topo;
      s.shift = shift;
      s.placement = mode;
      s.pair = true;
      s.pivot = 32;
      s.group_xor = 45;
      s.placement_bit_count = 5;
      s.placement_bits = {2, 4, 1, 0, 3};
      StageDistribution source(layout, {3, 7, 10}, s);
      auto route = StageRoute::compile(source, target);
      REQUIRE(route);
      for (std::uint64_t g = 0; g < target.group_count(); ++g)
        verify_group(source, target, *route, g, 4);
    }
  }
  topo->node_offsets = {0, 1, 4};
  auto s = ordinary_stage_schedule(64, 4, ExecutorPolicy::kRoundRobin);
  s.topology = topo;
  s.placement = PlacementMode::kNodeContiguous;
  StageDistribution irregular(layout, {3, 7, 10}, s);
  REQUIRE_FALSE(StageRoute::compile(irregular, target));
}

}  // namespace
