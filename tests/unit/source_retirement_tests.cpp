// SourceRetirement: per-shard lifecycle, strict duplicate/missing detection and
// local orbit-alias owner reads.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "planner/pauli_orbit_plan.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"
#include "runtime/distribution.hpp"
#include "runtime/source_retirement.hpp"
#include "state/compressed_state.hpp"

using compqsim::BlockId;
using compqsim::CompressedState;
using compqsim::SourceRetirement;
using compqsim::StageDistribution;
using compqsim::StateLayout;
namespace cf = compqsim::compression;

namespace {
using compqsim::test::raw_meta;
}  // namespace

TEST_CASE("needs_alias_ref covers all five owner/alias distribution combinations",
          "[runtime][retirement][alias]") {
  // (source, owner_dst, alias_dst)
  CHECK(compqsim::needs_alias_ref(0, 0, 0));  // all local
  CHECK(compqsim::needs_alias_ref(0, 0, 1));  // owner stays, alias remote
  CHECK(compqsim::needs_alias_ref(1, 0, 1));  // owner remote, alias stays at source
  CHECK_FALSE(compqsim::needs_alias_ref(1, 0, 0));  // owner to remote, alias follows same remote
  CHECK(compqsim::needs_alias_ref(2, 0, 1));  // all distinct ranks
}

TEST_CASE("source retirement consumes a shard once and retires local blocks",
          "[runtime][retirement]") {
  const StateLayout layout(4, 2);  // 4 blocks
  CompressedState state(layout);
  const auto meta = raw_meta(4, 32);
  for (BlockId id = 0; id < 4; ++id)
    state.publish(compqsim::memory::make_block(id, meta, std::byte{0}, meta.payload_len));
  const StageDistribution distribution = StageDistribution::initial(layout, 1);
  SourceRetirement retirement(state, distribution, 0);
  for (BlockId id = 0; id < 4; ++id) retirement.consume(id);
  CHECK_NOTHROW(retirement.finish_stage());
  CHECK(state.held_count() == 0);
}

TEST_CASE("source retirement distinguishes duplicate and missing local blocks",
          "[runtime][retirement]") {
  const StateLayout layout(4, 2);
  {
    CompressedState state(layout);
    const auto meta = raw_meta(4, 32);
    for (BlockId id = 0; id < 4; ++id)
      state.publish(compqsim::memory::make_block(id, meta, std::byte{0}, meta.payload_len));
    const StageDistribution distribution = StageDistribution::initial(layout, 1);
    SourceRetirement retirement(state, distribution, 0);
    retirement.consume(0);
    CHECK_THROWS_AS(retirement.consume(0), std::runtime_error);
    retirement.consume(1);
    retirement.consume(2);
    retirement.consume(3);
    CHECK_NOTHROW(retirement.finish_stage());
  }
  {
    CompressedState state(layout);
    const auto meta = raw_meta(4, 32);
    for (BlockId id = 0; id < 4; ++id)
      state.publish(compqsim::memory::make_block(id, meta, std::byte{0}, meta.payload_len));
    state.retract(2);
    const StageDistribution distribution = StageDistribution::initial(layout, 1);
    SourceRetirement retirement(state, distribution, 0);
    CHECK_THROWS_AS(retirement.consume(2), std::runtime_error);
  }
}

TEST_CASE("source retirement skips non-local blocks and rejects local drift",
          "[runtime][retirement]") {
  const StateLayout layout(4, 2);
  CompressedState state(layout, 1, 2);
  const auto meta = raw_meta(4, 32);
  for (BlockId id = 0; id < 4; ++id)
    if (id % 2 == 1)  // initial round-robin holder for rank 1
      state.publish(compqsim::memory::make_block(id, meta, std::byte{0}, meta.payload_len));
  const StageDistribution distribution = StageDistribution::initial(layout, 2);
  SourceRetirement retirement(state, distribution, 1);
  for (BlockId id = 0; id < 4; ++id) retirement.consume(id);
  CHECK_NOTHROW(retirement.finish_stage());
  CHECK(state.held_count() == 0);
}

TEST_CASE("source retirement counts local orbit-alias owner reads",
          "[runtime][retirement]") {
  const StateLayout layout(20, 16);  // alias metadata requires b=16
  CompressedState state(layout);
  const auto raw = raw_meta(65536, 65536 * 8);
  state.publish(compqsim::memory::make_block(0, raw, std::byte{0}, raw.payload_len));
  cf::BlockMeta alias_meta;
  alias_meta.representation = cf::Representation::kAlias;
  alias_meta.amplitude_count = 65536;
  alias_meta.payload_len = 0;
  alias_meta.params = cf::OrbitAliasParams{0, 0, 0, 0};
  cf::CompressedBlock alias;
  alias.id = 1;
  alias.meta = alias_meta;
  state.publish(std::move(alias));
  const StageDistribution distribution = StageDistribution::initial(layout, 1);
  SourceRetirement retirement(state, distribution, 0);
  retirement.consume(1);  // alias read releases one of the owner's two reads
  retirement.consume(0);  // the owner's own consumption retires it
  CHECK_NOTHROW(retirement.finish_stage());
  CHECK(state.held_count() == 0);
}

TEST_CASE("source retirement gates owners on locally served alias reads only",
          "[runtime][retirement][alias]") {
  const StateLayout layout(17, 16);  // blocks 0,1; alias 1 -> owner 0
  const StageDistribution distribution = StageDistribution::initial(layout, 2);
  const std::vector<std::pair<BlockId, BlockId>> table{{1, 0}};
  {
    // Executor is the owner holder: the read is served locally by consume(1).
    CompressedState state(layout, 0, 2);
    const auto raw = raw_meta(65536, 65536 * 8);
    state.publish(compqsim::memory::make_block(0, raw, std::byte{0}, raw.payload_len));
    SourceRetirement retirement(state, distribution, 0, &table);
    retirement.consume(0);  // own consumption leaves one local alias read
    CHECK(state.held_count() == 1);
    CHECK_THROWS_AS(retirement.finish_stage(), std::logic_error);
    retirement.consume(1);  // alias block consumed here serves the owner read
    CHECK(state.held_count() == 0);
    CHECK_NOTHROW(retirement.finish_stage());
  }
  {
    // Alias holder rank: its own block is consumed once; the read itself is
    // served on the owner rank, not counted here.
    CompressedState state(layout, 1, 2);
    cf::BlockMeta alias_meta;
    alias_meta.representation = cf::Representation::kAlias;
    alias_meta.amplitude_count = 65536;
    alias_meta.payload_len = 0;
    alias_meta.params = cf::OrbitAliasParams{0, 0, 0, 0};
    cf::CompressedBlock alias;
    alias.id = 1;
    alias.meta = alias_meta;
    state.publish(std::move(alias));
    SourceRetirement retirement(state, distribution, 1, &table);
    retirement.consume(1);
    CHECK(state.held_count() == 0);
    CHECK_NOTHROW(retirement.finish_stage());
  }
  {
    // Remote-served read (not in the local table): discharged by the
    // stage-start transfer, so own consumption retires the owner at once.
    CompressedState state(layout, 0, 2);
    const auto raw = raw_meta(65536, 65536 * 8);
    state.publish(compqsim::memory::make_block(0, raw, std::byte{0}, raw.payload_len));
    const std::vector<std::pair<BlockId, BlockId>> no_local_reads;
    SourceRetirement retirement(state, distribution, 0, &no_local_reads);
    retirement.consume(0);
    CHECK(state.held_count() == 0);
    CHECK_NOTHROW(retirement.finish_stage());
  }
}

TEST_CASE("source retirement rejects duplicate and missing consumption independently",
          "[runtime][retirement][alias]") {
  // Reviewer counterexample: rank 0 holds blocks 0 and 2, a locally served
  // alias read targets block 0. Duplicate-consume(0) must not mask the
  // missing consume(2), and vice versa.
  const StateLayout layout(18, 16);  // blocks 0..3, rank 0 holds 0 and 2
  const StageDistribution distribution = StageDistribution::initial(layout, 2);
  const std::vector<std::pair<BlockId, BlockId>> table{{1, 0}};
  const auto make_state = [&] {
    CompressedState state(layout, 0, 2);
    const auto raw = raw_meta(65536, 65536 * 8);
    state.publish(compqsim::memory::make_block(0, raw, std::byte{0}, raw.payload_len));
    state.publish(compqsim::memory::make_block(2, raw, std::byte{0}, raw.payload_len));
    return state;
  };
  {
    auto state = make_state();
    SourceRetirement retirement(state, distribution, 0, &table);
    retirement.consume(0);
    CHECK_THROWS_AS(retirement.consume(0), std::runtime_error);
  }
  {
    auto state = make_state();
    SourceRetirement retirement(state, distribution, 0, &table);
    retirement.consume(0);
    retirement.consume(1);  // serves the alias read; block 2 never consumed
    CHECK_THROWS_AS(retirement.finish_stage(), std::logic_error);
  }
  {
    auto state = make_state();
    SourceRetirement retirement(state, distribution, 0, &table);
    retirement.consume(0);
    retirement.consume(2);
    retirement.consume(1);  // first serve succeeds and retires block 0
    CHECK_THROWS_AS(retirement.consume(1), std::runtime_error);
    CHECK_NOTHROW(retirement.finish_stage());
  }
  {
    // Two aliases of one owner: serving alias 1 twice must not substitute
    // for the never-served alias 3 (per-alias read records, not just counts).
    const std::vector<std::pair<BlockId, BlockId>> two_aliases{{1, 0}, {3, 0}};
    auto state = make_state();
    SourceRetirement retirement(state, distribution, 0, &two_aliases);
    retirement.consume(0);
    retirement.consume(2);
    retirement.consume(1);
    CHECK_THROWS_AS(retirement.consume(1), std::runtime_error);
    CHECK_THROWS_AS(retirement.finish_stage(), std::logic_error);
  }
}

TEST_CASE("source retirement memory scales with locally held blocks, not global num_blocks",
          "[runtime][retirement]") {
  // 48 qubits with b=16 has 2^32 global blocks; a global vector would need 32 GiB.
  const StateLayout layout(48, 16);
  const StageDistribution distribution = StageDistribution::initial(layout, 4);
  CompressedState state(layout, 0, 4);
  cf::BlockMeta zero_meta;
  zero_meta.representation = cf::Representation::kZero;
  zero_meta.amplitude_count = 65536;
  zero_meta.payload_len = 0;
  for (BlockId id : {BlockId{0}, BlockId{4}}) {
    cf::CompressedBlock blk;
    blk.id = id;
    blk.meta = zero_meta;
    state.publish(std::move(blk));
  }
  SourceRetirement retirement(state, distribution, 0);
  retirement.consume(0);
  retirement.consume(1);  // non-local: ignored
  retirement.consume(4);
  CHECK_NOTHROW(retirement.finish_stage());
  CHECK(state.held_count() == 0);
}

TEST_CASE("source retirement under paired ranks=3 gates owner on two local aliases",
          "[runtime][retirement][alias]") {
  const StateLayout layout(16, 12);
  const std::vector<std::uint32_t> inner{12};
  const auto decision = compqsim::pauli_orbit::decide_stage_schedule(
      layout, inner,
      compqsim::pauli_orbit::Mask{std::uint64_t{1} << 13, 0, 0, true}, 3,
      compqsim::ExecutorPolicy::kRoundRobin, compqsim::AliasMode::kFull);
  REQUIRE(decision.schedule.pair);
  const StageDistribution distribution(layout, inner, decision.schedule);
  constexpr int me = 1;
  std::vector<BlockId> held;
  std::vector<BlockId> aliases;
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    if (distribution.holder(id) == me) {
      held.push_back(id);
    } else if (aliases.size() < 2) {
      aliases.push_back(id);
    }
  }
  REQUIRE(held.size() >= 2);
  REQUIRE(aliases.size() == 2);
  REQUIRE(distribution.held_count(me) == held.size());
  const BlockId owner = held.front();
  const BlockId spare = held.back();
  REQUIRE(spare != owner);
  // Deliberately unordered: the constructor sorts by alias.
  const std::vector<std::pair<BlockId, BlockId>> table{{aliases[1], owner}, {aliases[0], owner}};
  const auto meta = raw_meta(layout);
  const auto make_state = [&] {
    CompressedState state(layout, me, 3);
    for (BlockId id : held)
      state.publish(compqsim::memory::make_block(id, meta, std::byte{0}, meta.payload_len));
    return state;
  };
  {
    auto state = make_state();
    SourceRetirement retirement(state, distribution, me, &table);
    retirement.consume(owner);
    CHECK(state.is_held(owner));  // both local alias reads still outstanding
    retirement.consume(aliases[0]);
    CHECK(state.is_held(owner));  // one local alias read still outstanding
    CHECK_THROWS_WITH(
        retirement.consume(aliases[0]),
        "compqsim: protocol: source retirement: alias block " + std::to_string(aliases[0]) +
            " read served twice");
    CHECK(state.is_held(owner));
    retirement.consume(aliases[1]);
    CHECK_FALSE(state.is_held(owner));  // owner and both aliases now consumed
    for (BlockId id : held)
      if (id != owner) retirement.consume(id);
    CHECK_NOTHROW(retirement.finish_stage());
    CHECK(state.held_count() == 0);
  }
  {
    auto state = make_state();
    state.retract(spare);
    SourceRetirement retirement(state, distribution, me, &table);
    CHECK_THROWS_WITH(retirement.consume(spare),
                      "compqsim: protocol: source retirement: local source block " +
                          std::to_string(spare) + " is missing");
  }
  {
    auto state = make_state();
    SourceRetirement retirement(state, distribution, me, &table);
    retirement.consume(owner);
    retirement.consume(aliases[0]);
    retirement.consume(aliases[1]);
    for (BlockId id : held)
      if (id != owner && id != spare) retirement.consume(id);
    CHECK(state.is_held(spare));
    CHECK_THROWS_WITH(retirement.finish_stage(),
                      "source retirement: local block " + std::to_string(spare) +
                          " was never consumed");
  }
}
