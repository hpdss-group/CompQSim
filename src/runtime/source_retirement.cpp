#include "runtime/source_retirement.hpp"

#include <limits>
#include <stdexcept>

#include "compression/block_format.hpp"
#include "runtime/distribution.hpp"
#include "state/compressed_state.hpp"

#include "core/errors.hpp"

namespace compqsim {

SourceRetirement::SourceRetirement(CompressedState& state, const StageDistribution& source,
                                   int me,
                                   const std::vector<std::pair<BlockId, BlockId>>* alias_table)
    : state_(state), source_(source), me_(me),
      lifetimes_(state.layout().num_blocks()) {
  const auto note_alias_read = [this](BlockId owner) {
    auto& reads = lifetimes_.at(owner).alias_reads;
    if (reads == std::numeric_limits<std::uint32_t>::max())
      throw_protocol("source retirement: orbit read count overflow");
    ++reads;
  };
  state_.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
    if (source_.holder(id) != me_)
      throw_protocol("source retirement: held block " + std::to_string(id) +
               " is not owned by this rank");
    lifetimes_.at(id).held = true;
    // Without a global table (single rank), locally held alias blocks whose
    // owner is also held locally are locally served reads.
    if (!alias_table && block.meta.codec == compression::kCodecOrbitAlias) {
      const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params);
      if (!alias) throw_protocol("source retirement: alias block has no alias parameters");
      if (alias->owner == id || alias->owner >= lifetimes_.size())
        throw_protocol("source retirement: invalid orbit alias owner");
      if (state_.is_held(alias->owner)) {
        alias_owner_.emplace(id, alias->owner);
        note_alias_read(alias->owner);
      }
    }
  });
  if (alias_table) {
    for (const auto& [alias_id, owner] : *alias_table) {
      if (alias_id >= lifetimes_.size() || owner >= lifetimes_.size() || alias_id == owner)
        throw_protocol("source retirement: alias table entry out of range");
      // Only reads served by this rank (owner holder == alias executor) gate
      // retirement here; remote reads were discharged by the stage-start
      // owner transfer.
      if (source_.holder(owner) != me_) continue;
      if (!state_.is_held(owner))
        throw_protocol("source retirement: locally served alias owner is not held");
      if (!alias_owner_.emplace(alias_id, owner).second)
        throw_protocol("source retirement: duplicate alias table entry");
      note_alias_read(owner);
    }
  }
}

void SourceRetirement::retire_if_done(BlockId id) {
  const auto& life = lifetimes_.at(id);
  if (!life.consumed || life.alias_reads != 0) return;
  state_.retract(id);
}

void SourceRetirement::consume(BlockId id) {
  if (id >= lifetimes_.size()) throw_protocol("source retirement: block id out of range");
  // The source is immutable apart from retirement. Check its initial
  // membership here; retract() checks the live entry when erasing it.
  auto& life = lifetimes_[id];
  if (source_.holder(id) == me_) {
    if (life.consumed)
      throw_protocol("source retirement: local source block " + std::to_string(id) +
               " consumed twice");
    if (!life.held)
      throw_protocol("source retirement: local source block " + std::to_string(id) + " is missing");
    life.consumed = true;
    retire_if_done(id);
  } else if (state_.is_held(id)) {
    throw_protocol("source retirement: block " + std::to_string(id) +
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
    if (!life.held && life.consumed)
      throw_protocol("source retirement: alias block " + std::to_string(id) +
               " read served twice");
    life.consumed = true;
    auto& reads = lifetimes_.at(owner).alias_reads;
    if (reads == 0)
      throw_protocol("source retirement: alias read of block " + std::to_string(owner) +
               " served twice");
    --reads;
    retire_if_done(owner);
  }
}

void SourceRetirement::finish_stage() {
  for (std::size_t id = 0; id < lifetimes_.size(); ++id) {
    if (!lifetimes_[id].held) continue;
    if (!lifetimes_[id].consumed)
      throw std::logic_error("source retirement: local block " + std::to_string(id) +
                             " was never consumed");
    if (lifetimes_[id].alias_reads != 0)
      throw std::logic_error("source retirement: alias reads of block " +
                             std::to_string(id) + " were never served");
  }
  if (state_.held_count() != 0)
    throw std::logic_error("source retirement left unconsumed packets");
}

}  // namespace compqsim
