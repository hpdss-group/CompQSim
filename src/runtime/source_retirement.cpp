#include "runtime/source_retirement.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "compression/block_format.hpp"
#include "runtime/distribution.hpp"
#include "runtime/stage_route.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"

#include "core/errors.hpp"

namespace compqsim {

std::uint64_t SourceRetirement::local_index(BlockId id) const {
  const auto loc = source_.iterator().locate(id);
  return source_.schedule().local_ordinal(loc.group) * bpg_ + loc.slot;
}

bool SourceRetirement::is_present(std::uint64_t idx) const noexcept {
  if ((idx >> 2) >= block_flags_.size()) return false;
  return (block_flags_[idx >> 2] >> (2 * (idx & 3))) & 1u;
}

bool SourceRetirement::is_consumed(std::uint64_t idx) const noexcept {
  if ((idx >> 2) >= block_flags_.size()) return false;
  return (block_flags_[idx >> 2] >> (2 * (idx & 3) + 1)) & 1u;
}

void SourceRetirement::set_present(std::uint64_t idx) noexcept {
  if ((idx >> 2) >= block_flags_.size()) return;
  block_flags_[idx >> 2] |= static_cast<std::uint8_t>(1u << (2 * (idx & 3)));
}

void SourceRetirement::set_consumed(std::uint64_t idx) noexcept {
  if ((idx >> 2) >= block_flags_.size()) return;
  block_flags_[idx >> 2] |= static_cast<std::uint8_t>(2u << (2 * (idx & 3)));
}

SourceRetirement::SourceRetirement(CompressedState& state, const StageDistribution& source,
                                   int me,
                                   const std::vector<std::pair<BlockId, BlockId>>* alias_table,
                                   ZeroGroupCoverage* coverage)
    : state_(state),
      source_(source),
      me_(me),
      total_blocks_(state.layout().num_blocks()),
      held_capacity_(source_.held_count(me_)),
      bpg_(source_.iterator().blocks_per_group()),
      coverage_(coverage),
      group_retirement_(coverage ? coverage->target().group_count() : 0),
      block_flags_((held_capacity_ + 3) / 4, 0) {
  state_.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
    const auto loc = source_.iterator().locate(id);
    if (source_.schedule().executor(loc.group) != me_)
      throw_protocol("source retirement: held block " + std::to_string(id) +
                     " is not owned by this rank");
    const auto idx = source_.schedule().local_ordinal(loc.group) * bpg_ + loc.slot;
    if (idx >= held_capacity_)
      throw_protocol("source retirement: held block " + std::to_string(id) +
                     " is outside the local shard");
    if (!is_present(idx)) {
      set_present(idx);
      ++present_count_;
      if (coverage) coverage->observe(block);
    }
    // Without a global table (single rank), locally held alias blocks whose
    // owner is also held locally are locally served reads.
    if (!alias_table && block.meta.representation == compression::Representation::kAlias) {
      const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params);
      if (!alias) throw_protocol("source retirement: alias block has no alias parameters");
      if (alias->owner == id || alias->owner >= total_blocks_)
        throw_protocol("source retirement: invalid orbit alias owner");
      if (state_.is_held(alias->owner)) {
        alias_reads_.push_back(AliasEntry{id, alias->owner});
      }
    }
  });
  if (alias_table) {
    for (const auto& [alias_id, owner] : *alias_table) {
      if (alias_id >= total_blocks_ || owner >= total_blocks_ || alias_id == owner)
        throw_protocol("source retirement: alias table entry out of range");
      // Only reads served by this rank (owner holder == alias executor) gate
      // retirement here; remote reads were discharged by the stage-start
      // owner transfer.
      if (source_.holder(owner) != me_) continue;
      if (!state_.is_held(owner) || !is_present(local_index(owner)))
        throw_protocol("source retirement: locally served alias owner is not held");
      alias_reads_.push_back(AliasEntry{alias_id, owner});
    }
  }
  std::sort(alias_reads_.begin(), alias_reads_.end(),
            [](const AliasEntry& a, const AliasEntry& b) { return a.alias < b.alias; });
  for (std::size_t i = 1; i < alias_reads_.size(); ++i) {
    if (alias_reads_[i - 1].alias == alias_reads_[i].alias)
      throw_protocol("source retirement: duplicate alias table entry");
  }
  std::vector<std::pair<std::uint64_t, BlockId>> owners;
  owners.reserve(alias_reads_.size());
  for (const AliasEntry& entry : alias_reads_) {
    const BlockId owner = entry.owner_and_served & ~kServedBit;
    const std::uint64_t owner_idx = local_index(owner);
    if (!is_present(owner_idx))
      throw_protocol("source retirement: locally served alias owner is not held");
    owners.emplace_back(owner_idx, owner);
  }
  std::sort(owners.begin(), owners.end());
  for (const auto& [owner_idx, owner] : owners) {
    if (!owner_reads_.empty() && owner_reads_.back().local_idx == owner_idx) {
      if (owner_reads_.back().remaining == std::numeric_limits<std::uint32_t>::max())
        throw_protocol("source retirement: orbit read count overflow");
      ++owner_reads_.back().remaining;
    } else {
      owner_reads_.push_back(OwnerReads{owner_idx, owner, 1});
    }
    ++outstanding_alias_reads_;
  }
}

void SourceRetirement::retire_if_done(BlockId id, std::uint64_t idx) {
  if (!is_consumed(idx)) return;
  if (!owner_reads_.empty()) {
    const auto it = std::lower_bound(
        owner_reads_.begin(), owner_reads_.end(), idx,
        [](const OwnerReads& reads, std::uint64_t value) { return reads.local_idx < value; });
    if (it != owner_reads_.end() && it->local_idx == idx && it->remaining != 0) return;
  }
  state_.retract(id);
}

void SourceRetirement::consume(BlockId id) {
  if (id >= total_blocks_) throw_protocol("source retirement: block id out of range");
  // The source is immutable apart from retirement. Check its initial
  // membership here; retract() checks the live entry when erasing it.
  if (source_.holder(id) == me_) {
    const std::uint64_t idx = local_index(id);
    if (idx >= held_capacity_ || !is_present(idx))
      throw_protocol("source retirement: local source block " + std::to_string(id) + " is missing");
    if (is_consumed(idx))
      throw_protocol("source retirement: local source block " + std::to_string(id) +
                     " consumed twice");
    if (coverage_) {
      auto& mode = group_retirement_[coverage_->target().locate(id).group];
      if (mode == Retirement::kWhole) throw_protocol("individually reading a deferred group");
      mode = Retirement::kIndividual;
    }
    set_consumed(idx);
    ++consumed_count_;
    retire_if_done(id, idx);
  } else if (state_.is_held(id)) {
    throw_protocol("source retirement: block " + std::to_string(id) +
                   " is held locally but the source distribution assigns it elsewhere");
  }
  if (alias_reads_.empty()) return;
  // Locally served alias read: this rank (owner holder and alias executor)
  // has now consumed the alias block, serving one read of the owner packet.
  const auto alias_it = std::lower_bound(
      alias_reads_.begin(), alias_reads_.end(), id,
      [](const AliasEntry& entry, BlockId value) { return entry.alias < value; });
  if (alias_it != alias_reads_.end() && alias_it->alias == id) {
    // Per-alias record: the same alias served twice is rejected even when
    // another alias of the same owner is still outstanding.
    if ((alias_it->owner_and_served & kServedBit) != 0)
      throw_protocol("source retirement: alias block " + std::to_string(id) +
                     " read served twice");
    alias_it->owner_and_served |= kServedBit;
    const BlockId owner = alias_it->owner_and_served & ~kServedBit;
    const std::uint64_t owner_idx = local_index(owner);
    const auto owner_it = std::lower_bound(
        owner_reads_.begin(), owner_reads_.end(), owner_idx,
        [](const OwnerReads& reads, std::uint64_t value) { return reads.local_idx < value; });
    if (owner_it == owner_reads_.end() || owner_it->local_idx != owner_idx ||
        owner_it->remaining == 0)
      throw_protocol("source retirement: alias read of block " + std::to_string(owner) +
                     " served twice");
    --owner_it->remaining;
    --outstanding_alias_reads_;
    retire_if_done(owner, owner_idx);
  }
}

void SourceRetirement::retire_zero_groups(const WindowSchedule& window,
                                          const StageRoute& route, bool bulk) {
  if (!coverage_) return;
  for (std::uint64_t i = 0; i < window.group_count(); ++i) {
    const auto g = window.group_at(i);
    if (!coverage_->complete(g)) continue;
    if (bulk) {
      defer_zero_group(g, route.blocks_from(g, me_));
    } else {
      route.for_ids(coverage_->target(), g, me_, [&](BlockId id) { consume(id); });
    }
  }
}

void SourceRetirement::defer_zero_group(std::uint64_t group, std::uint64_t local_blocks) {
  if (!coverage_ || !coverage_->complete(group) || !alias_reads_.empty() ||
      group_retirement_[group] != Retirement::kUntouched ||
      local_blocks > coverage_->target().blocks_per_group() ||
      local_blocks > present_count_ - deferred_)
    throw_protocol("unproven, overlapping or oversized deferred zero group");
  group_retirement_[group] = Retirement::kWhole;
  deferred_ += local_blocks;
}

void SourceRetirement::finish_stage() {
  if (consumed_count_ != present_count_ - deferred_) {
    bool found = false;
    BlockId first = 0;
    state_.for_each_held([&](BlockId id, const compression::CompressedBlock&) {
      if (found || (coverage_ && group_retirement_[coverage_->target().locate(id).group] ==
                                     Retirement::kWhole)) return;
      if (!is_consumed(local_index(id))) {
        found = true;
        first = id;
      }
    });
    if (found)
      throw std::logic_error("source retirement: local block " + std::to_string(first) +
                             " was never consumed");
    throw std::logic_error("source retirement: local block was never consumed");
  }
  if (outstanding_alias_reads_ != 0) {
    for (const OwnerReads& reads : owner_reads_) {
      if (reads.remaining != 0)
        throw std::logic_error("source retirement: alias reads of block " +
                               std::to_string(reads.owner) + " were never served");
    }
    throw std::logic_error("source retirement: alias reads were never served");
  }
  if (deferred_) state_.discard_zero_remainder(deferred_);
  if (state_.held_count() != 0)
    throw std::logic_error("source retirement left unconsumed packets");
}

}  // namespace compqsim
