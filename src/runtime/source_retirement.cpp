#include "runtime/source_retirement.hpp"

#include <cstdio>
#include <limits>
#include <stdexcept>

#include "compression/block_format.hpp"
#include "runtime/distribution.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {
namespace {

[[noreturn]] void protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

}  // namespace

SourceRetirement::SourceRetirement(CompressedState& state, const StageDistribution& source,
                                   int me,
                                   const std::vector<std::pair<BlockId, BlockId>>* alias_table)
    : state_(state), source_(source), me_(me),
      lifetimes_(state.layout().num_blocks()),
      held_(state.layout().num_blocks(), 0) {
  state_.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
    if (source_.holder(id) != me_)
      protocol("source retirement: held block " + std::to_string(id) +
               " is not owned by this rank");
    held_.at(id) = 1;
    ++initial_blocks_;
    // Without a global table (single rank), locally held alias blocks whose
    // owner is also held locally are locally served reads.
    if (!alias_table && block.meta.codec == compression::kCodecOrbitAlias) {
      const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params);
      if (!alias) protocol("source retirement: alias block has no alias parameters");
      if (alias->owner == id || alias->owner >= lifetimes_.size())
        protocol("source retirement: invalid orbit alias owner");
      if (state_.is_held(alias->owner)) {
        alias_owner_.emplace(id, alias->owner);
        auto& reads = lifetimes_.at(alias->owner).alias_reads;
        if (reads == std::numeric_limits<std::uint32_t>::max())
          protocol("source retirement: orbit read count overflow");
        ++reads;
        ++expected_alias_reads_;
      }
    }
  });
  if (alias_table) {
    for (const auto& [alias_id, owner] : *alias_table) {
      if (alias_id >= lifetimes_.size() || owner >= lifetimes_.size() || alias_id == owner)
        protocol("source retirement: alias table entry out of range");
      // Only reads served by this rank (owner holder == alias executor) gate
      // retirement here; remote reads were discharged by the stage-start
      // owner transfer.
      if (source_.holder(owner) != me_) continue;
      if (!state_.is_held(owner))
        protocol("source retirement: locally served alias owner is not held");
      if (!alias_owner_.emplace(alias_id, owner).second)
        protocol("source retirement: duplicate alias table entry");
      auto& reads = lifetimes_.at(owner).alias_reads;
      if (reads == std::numeric_limits<std::uint32_t>::max())
        protocol("source retirement: orbit read count overflow");
      ++reads;
      ++expected_alias_reads_;
    }
  }
}

void SourceRetirement::retire_if_done(BlockId id, std::optional<std::uint32_t> payload_len) {
  const auto& life = lifetimes_.at(id);
  if (!life.consumed || life.alias_reads != 0 || !state_.is_held(id)) return;
  retired_payload_ += payload_len ? *payload_len : state_.read_held(id).meta.payload_len;
  state_.retract(id);
  ++retired_blocks_;
}

void SourceRetirement::consume(BlockId id) {
  if (id >= lifetimes_.size()) protocol("source retirement: block id out of range");
  // Snapshot before any branch marks this id consumed: for a locally served
  // alias that is not held here, lifetimes_[id].consumed records that its
  // read was already served (see the alias branch below).
  const bool served_before = lifetimes_.at(id).consumed;
  if (source_.holder(id) == me_) {
    auto& life = lifetimes_.at(id);
    if (life.consumed)
      protocol("source retirement: local source block " + std::to_string(id) +
               " consumed twice");
    if (!state_.is_held(id))
      protocol("source retirement: local source block " + std::to_string(id) + " is missing");
    const auto payload_len = state_.read_held(id).meta.payload_len;
    life.consumed = true;
    ++consumed_blocks_;
    if (life.alias_reads != 0) ++alias_owners_deferred_;
    retire_if_done(id, payload_len);
  } else if (state_.is_held(id)) {
    protocol("source retirement: block " + std::to_string(id) +
             " is held locally but the source distribution assigns it elsewhere");
  }
  // Locally served alias read: this rank (owner holder and alias executor)
  // has now consumed the alias block, serving one read of the owner packet.
  const auto alias_it = alias_owner_.find(id);
  if (alias_it != alias_owner_.end()) {
    const BlockId owner = alias_it->second;
    // Per-alias record: the same alias served twice is rejected even when
    // another alias of the same owner is still outstanding. For an alias
    // held here, the own-consumption branch above already guards duplicates;
    // otherwise lifetimes_[id].consumed carries the served mark.
    if (!held_.at(id) && served_before)
      protocol("source retirement: alias block " + std::to_string(id) +
               " read served twice");
    if (!held_.at(id)) lifetimes_.at(id).consumed = true;
    auto& life = lifetimes_.at(owner);
    if (life.alias_reads == 0)
      protocol("source retirement: alias read of block " + std::to_string(owner) +
               " served twice");
    --life.alias_reads;
    ++alias_reads_;
    retire_if_done(owner, std::nullopt);
  }
}

void SourceRetirement::finish_window(bool prefetched) {
  if (prefetched) ++prefetched_windows_;
  if (++windows_ == 1) first_window_blocks_ = retired_blocks_;
}

void SourceRetirement::finish_stage(std::size_t stage) {
  for (std::size_t id = 0; id < lifetimes_.size(); ++id) {
    if (!held_[id]) continue;
    if (!lifetimes_[id].consumed)
      throw std::logic_error("source retirement: local block " + std::to_string(id) +
                             " was never consumed");
    if (lifetimes_[id].alias_reads != 0)
      throw std::logic_error("source retirement: alias reads of block " +
                             std::to_string(id) + " were never served");
  }
  if (state_.held_count() != 0 || retired_blocks_ != initial_blocks_ ||
      consumed_blocks_ != initial_blocks_ || alias_reads_ != expected_alias_reads_)
    throw std::logic_error("source retirement left unconsumed packets");
  std::fprintf(stderr, "UNIFIED_SOURCE_RETIRED stage=%zu windows=%llu blocks=%llu "
                       "payload_bytes=%llu first_window_blocks=%llu old_blocks=0 "
                       "alias_reads=%llu alias_owners_deferred=%llu prefetched_windows=%llu\n",
               stage, static_cast<unsigned long long>(windows_),
               static_cast<unsigned long long>(retired_blocks_),
               static_cast<unsigned long long>(retired_payload_),
               static_cast<unsigned long long>(first_window_blocks_),
               static_cast<unsigned long long>(alias_reads_),
               static_cast<unsigned long long>(alias_owners_deferred_),
               static_cast<unsigned long long>(prefetched_windows_));
}

}  // namespace compqsim
