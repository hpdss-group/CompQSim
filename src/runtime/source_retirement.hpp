// SourceRetirement: retires the previous stage's locally held compressed
// packets as their consuming windows finish. Own consumption and orbit-alias
// reads are tracked separately per block: consume() must see each locally
// held block exactly once, and only alias reads served locally (the alias's
// executor is the owner holder, reloading the owner from this rank's source
// state) keep an owner packet alive. Remote alias reads are discharged at
// stage start when the owner packet copy is transferred to the executor, so
// they never enter these counts. finish_stage() only verifies; it never
// cleans up unconsumed blocks.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "core/types.hpp"

namespace compqsim {

class CompressedState;
class StageDistribution;
class StageRoute;
class WindowSchedule;

// Unified owner-lifetime predicate across all five (source, owner_dst,
// alias_dst) combinations. When true the source registers one owner read in
// SourceRetirement (local consumption or an independent remote send releases
// it); when false (alias_dst == owner_dst != source) the first touch sends the
// owner once and the receiver caches it for reuse.
inline bool needs_alias_ref(int source, int owner_dst, int alias_dst) noexcept {
  return alias_dst == source || alias_dst != owner_dst;
}

// Count only authoritative, individually validated zeros. SourceRetirement
// checks ownership and local uniqueness before observe(). Counts must be
// summed across all ranks before complete() can certify a target group.
class ZeroGroupCoverage {
 public:
  explicit ZeroGroupCoverage(const BlockGroupIterator& target)
      : target_(target), counts_(target.group_count()) {}

  void observe(const compression::CompressedBlock& block) {
    if (!compression::is_canonical_zero(block, target_.layout().block_amplitudes())) return;
    ++counts_[target_.locate(block.id).group];
  }

  const BlockGroupIterator& target() const noexcept { return target_; }
  std::vector<std::uint64_t>& counts() noexcept { return counts_; }
  bool complete(std::uint64_t group) const noexcept {
    return group < counts_.size() && counts_[group] == target_.blocks_per_group();
  }

 private:
  const BlockGroupIterator& target_;
  std::vector<std::uint64_t> counts_;
};

class SourceRetirement {
 public:
  // alias_table, when given, lists only locally served (alias, owner) reads.
  SourceRetirement(CompressedState& state, const StageDistribution& source, int me,
                   const std::vector<std::pair<BlockId, BlockId>>* alias_table = nullptr,
                   ZeroGroupCoverage* coverage = nullptr);

  // Called for every block of a finished window on every rank. A locally held
  // block consumed twice, an alias read served twice, or a missing block is a
  // protocol error.
  void consume(BlockId id);
  // The same globally certified groups were omitted from all transfers.
  void retire_zero_groups(const WindowSchedule& window, const StageRoute& route, bool bulk);
  // A proven-zero group has no payload leases. Defer just its bitmap
  // reclamation until the final count check, not any data-bearing reads.
  void defer_zero_group(std::uint64_t group, std::uint64_t local_blocks);
  void finish_stage();

 private:
  struct OwnerReads {
    std::uint64_t local_idx = 0;
    BlockId owner = 0;
    std::uint32_t remaining = 0;
  };
  struct AliasEntry {
    BlockId alias = 0;
    std::uint64_t owner_and_served = 0;
  };
  static constexpr std::uint64_t kServedBit = std::uint64_t{1} << 63;

  std::uint64_t local_index(BlockId id) const;
  bool is_present(std::uint64_t idx) const noexcept;
  bool is_consumed(std::uint64_t idx) const noexcept;
  void set_present(std::uint64_t idx) noexcept;
  void set_consumed(std::uint64_t idx) noexcept;
  void retire_if_done(BlockId id, std::uint64_t idx);

  CompressedState& state_;
  const StageDistribution& source_;
  int me_;
  std::uint64_t total_blocks_ = 0;
  std::uint64_t held_capacity_ = 0;
  std::uint64_t bpg_ = 1;
  std::uint64_t present_count_ = 0;
  std::uint64_t consumed_count_ = 0;
  std::uint64_t outstanding_alias_reads_ = 0;
  ZeroGroupCoverage* coverage_ = nullptr;
  std::uint64_t deferred_ = 0;
  enum class Retirement : std::uint8_t { kUntouched, kIndividual, kWhole };
  std::vector<Retirement> group_retirement_;
  std::vector<std::uint8_t> block_flags_;  // 2 bits/block: bit0=present, bit1=consumed
  std::vector<OwnerReads> owner_reads_;    // sorted by local_idx
  std::vector<AliasEntry> alias_reads_;    // sorted by alias
};

}  // namespace compqsim
