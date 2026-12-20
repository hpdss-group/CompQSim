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

#include "core/types.hpp"

namespace compqsim {

class CompressedState;
class StageDistribution;

// Unified owner-lifetime predicate across all five (source, owner_dst,
// alias_dst) combinations. When true the source registers one owner read in
// SourceRetirement (local consumption or an independent remote send releases
// it); when false (alias_dst == owner_dst != source) the first touch sends the
// owner once and the receiver caches it for reuse.
inline bool needs_alias_ref(int source, int owner_dst, int alias_dst) noexcept {
  return alias_dst == source || alias_dst != owner_dst;
}

class SourceRetirement {
 public:
  // alias_table, when given, lists only locally served (alias, owner) reads.
  SourceRetirement(CompressedState& state, const StageDistribution& source, int me,
                   const std::vector<std::pair<BlockId, BlockId>>* alias_table = nullptr);

  // Called for every block of a finished window on every rank. A locally held
  // block consumed twice, an alias read served twice, or a missing block is a
  // protocol error.
  void consume(BlockId id);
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
  std::vector<std::uint8_t> block_flags_;  // 2 bits/block: bit0=present, bit1=consumed
  std::vector<OwnerReads> owner_reads_;    // sorted by local_idx
  std::vector<AliasEntry> alias_reads_;    // sorted by alias
};

}  // namespace compqsim
