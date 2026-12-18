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
      total_blocks_(state.layout().num_blocks()) {
  lifetimes_.reserve(state_.held_count());
  std::vector<std::pair<BlockId, BlockId>> local_aliases;
  state_.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
    if (source_.holder(id) != me_)
      throw_protocol("source retirement: held block " + std::to_string(id) +
               " is not owned by this rank");
    lifetimes_.emplace(id, BlockLifetime{});
    // Without a global table (single rank), locally held alias blocks whose
    // owner is also held locally are locally served reads.
    if (!alias_table && block.meta.representation == compression::Representation::kAlias) {
      const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params);
      if (!alias) throw_protocol("source retirement: alias block has no alias parameters");
      if (alias->owner == id || alias->owner >= total_blocks_)
        throw_protocol("source retirement: invalid orbit alias owner");
      if (state_.is_held(alias->owner)) {
        local_aliases.emplace_back(id, alias->owner);
      }
    }
  });
  const auto note_alias_read = [this](BlockId owner) {
    auto it = lifetimes_.find(owner);
    if (it == lifetimes_.end())
      throw_protocol("source retirement: locally served alias owner is not held");
    if (it->second.alias_reads == std::numeric_limits<std::uint32_t>::max())
      throw_protocol("source retirement: orbit read count overflow");
    ++it->second.alias_reads;
  };
  for (const auto& [alias_id, owner] : local_aliases) {
    alias_reads_.emplace(alias_id, AliasRead{owner, false});
    note_alias_read(owner);
  }
  if (alias_table) {
    for (const auto& [alias_id, owner] : *alias_table) {
      if (alias_id >= total_blocks_ || owner >= total_blocks_ || alias_id == owner)
        throw_protocol("source retirement: alias table entry out of range");
      // Only reads served by this rank (owner holder == alias executor) gate
      // retirement here; remote reads were discharged by the stage-start
      // owner transfer.
      if (source_.holder(owner) != me_) continue;
      if (!state_.is_held(owner))
        throw_protocol("source retirement: locally served alias owner is not held");
      if (!alias_reads_.emplace(alias_id, AliasRead{owner, false}).second)
        throw_protocol("source retirement: duplicate alias table entry");
      note_alias_read(owner);
    }
  }
}

void SourceRetirement::retire_if_done(BlockId id, const BlockLifetime& life) {
  if (!life.consumed || life.alias_reads != 0) return;
  state_.retract(id);
}

void SourceRetirement::consume(BlockId id) {
  if (id >= total_blocks_) throw_protocol("source retirement: block id out of range");
  // The source is immutable apart from retirement. Check its initial
  // membership here; retract() checks the live entry when erasing it.
  if (source_.holder(id) == me_) {
    const auto it = lifetimes_.find(id);
    if (it == lifetimes_.end())
      throw_protocol("source retirement: local source block " + std::to_string(id) + " is missing");
    if (it->second.consumed)
      throw_protocol("source retirement: local source block " + std::to_string(id) +
               " consumed twice");
    it->second.consumed = true;
    retire_if_done(id, it->second);
  } else if (state_.is_held(id)) {
    throw_protocol("source retirement: block " + std::to_string(id) +
             " is held locally but the source distribution assigns it elsewhere");
  }
  if (alias_reads_.empty()) return;
  // Locally served alias read: this rank (owner holder and alias executor)
  // has now consumed the alias block, serving one read of the owner packet.
  const auto alias_it = alias_reads_.find(id);
  if (alias_it != alias_reads_.end()) {
    // Per-alias record: the same alias served twice is rejected even when
    // another alias of the same owner is still outstanding.
    if (alias_it->second.served)
      throw_protocol("source retirement: alias block " + std::to_string(id) +
               " read served twice");
    alias_it->second.served = true;
    const BlockId owner = alias_it->second.owner;
    const auto owner_it = lifetimes_.find(owner);
    if (owner_it == lifetimes_.end() || owner_it->second.alias_reads == 0)
      throw_protocol("source retirement: alias read of block " + std::to_string(owner) +
               " served twice");
    --owner_it->second.alias_reads;
    retire_if_done(owner, owner_it->second);
  }
}

void SourceRetirement::finish_stage() {
  for (const auto& [id, life] : lifetimes_) {
    if (!life.consumed)
      throw std::logic_error("source retirement: local block " + std::to_string(id) +
                             " was never consumed");
    if (life.alias_reads != 0)
      throw std::logic_error("source retirement: alias reads of block " +
                             std::to_string(id) + " were never served");
  }
  if (state_.held_count() != 0)
    throw std::logic_error("source retirement left unconsumed packets");
}

}  // namespace compqsim
