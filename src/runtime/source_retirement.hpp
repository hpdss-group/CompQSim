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
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/types.hpp"

namespace compqsim {

class CompressedState;
class StageDistribution;

class SourceRetirement {
 public:
  // alias_table, when given, lists only locally served (alias, owner) reads.
  SourceRetirement(CompressedState& state, const StageDistribution& source, int me,
                   const std::vector<std::pair<BlockId, BlockId>>* alias_table = nullptr);

  // Called for every block of a finished window on every rank. A locally held
  // block consumed twice, an alias read served twice, or a missing block is a
  // protocol error.
  void consume(BlockId id);
  void finish_window(bool prefetched);
  void finish_stage(std::size_t stage);

 private:
  struct BlockLifetime {
    bool consumed = false;
    std::uint32_t alias_reads = 0;
  };
  void retire_if_done(BlockId id, std::optional<std::uint32_t> payload_len);

  CompressedState& state_;
  const StageDistribution& source_;
  int me_;
  std::vector<BlockLifetime> lifetimes_;
  std::vector<char> held_;
  std::unordered_map<BlockId, BlockId> alias_owner_;
  std::uint64_t initial_blocks_ = 0, retired_blocks_ = 0, retired_payload_ = 0;
  std::uint64_t consumed_blocks_ = 0;
  std::uint64_t windows_ = 0, first_window_blocks_ = 0;
  std::uint64_t expected_alias_reads_ = 0, alias_reads_ = 0, alias_owners_deferred_ = 0;
  std::uint64_t prefetched_windows_ = 0;
};

}  // namespace compqsim
