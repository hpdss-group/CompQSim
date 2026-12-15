// SourceRetirement: per-shard lifecycle, strict duplicate/missing detection and
// local orbit-alias owner reads.
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <stdexcept>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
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
cf::BlockMeta raw_meta(std::uint32_t amps, std::uint32_t payload_len) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecRaw;
  meta.amplitude_count = amps;
  meta.payload_len = payload_len;
  meta.params = cf::RawParams{};
  return meta;
}
}  // namespace

TEST_CASE("source retirement consumes a shard once and retires local blocks",
          "[runtime][retirement]") {
  const StateLayout layout(4, 2);  // 4 blocks
  CompressedState state(layout);
  const auto meta = raw_meta(4, 32);
  for (BlockId id = 0; id < 4; ++id)
    state.publish(compqsim::memory::make_block(id, meta, std::byte{0}, meta.payload_len));
  const StageDistribution distribution = StageDistribution::initial(layout, 1);
  SourceRetirement retirement(state, distribution, 0);
  for (BlockId id = 0; id < 4; ++id) {
    retirement.consume(id);
    retirement.finish_window(false);
  }
  CHECK_NOTHROW(retirement.finish_stage(0));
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
    CHECK_NOTHROW(retirement.finish_stage(0));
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
  CHECK_NOTHROW(retirement.finish_stage(0));
  CHECK(state.held_count() == 0);
}

TEST_CASE("source retirement counts local orbit-alias owner reads",
          "[runtime][retirement]") {
  const StateLayout layout(20, 16);  // alias metadata requires b=16
  CompressedState state(layout);
  const auto raw = raw_meta(65536, 65536 * 8);
  state.publish(compqsim::memory::make_block(0, raw, std::byte{0}, raw.payload_len));
  cf::BlockMeta alias_meta;
  alias_meta.codec = cf::kCodecOrbitAlias;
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
  CHECK_NOTHROW(retirement.finish_stage(0));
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
    CHECK_THROWS_AS(retirement.finish_stage(0), std::logic_error);
    retirement.consume(1);  // alias block consumed here serves the owner read
    CHECK(state.held_count() == 0);
    CHECK_NOTHROW(retirement.finish_stage(0));
  }
  {
    // Alias holder rank: its own block is consumed once; the read itself is
    // served on the owner rank, not counted here.
    CompressedState state(layout, 1, 2);
    cf::BlockMeta alias_meta;
    alias_meta.codec = cf::kCodecOrbitAlias;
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
    CHECK_NOTHROW(retirement.finish_stage(0));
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
    CHECK_NOTHROW(retirement.finish_stage(0));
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
    CHECK_THROWS_AS(retirement.finish_stage(0), std::logic_error);
  }
  {
    auto state = make_state();
    SourceRetirement retirement(state, distribution, 0, &table);
    retirement.consume(0);
    retirement.consume(2);
    retirement.consume(1);  // first serve succeeds and retires block 0
    CHECK_THROWS_AS(retirement.consume(1), std::runtime_error);
    CHECK_NOTHROW(retirement.finish_stage(0));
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
    CHECK_THROWS_AS(retirement.finish_stage(0), std::logic_error);
  }
}
