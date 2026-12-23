#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <array>
#include <utility>
#include <vector>

#include "backend/hip/codec/native_orbit_reload.hpp"
#include "planner/pauli_orbit_plan.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"
#include "compression/numeric_bound.hpp"
#include "compression/quality/budget_ledger.hpp"

namespace compqsim::backend::hip::orbit_alias {

// Holds a comparison workspace across consecutive groups of one stage.
// Block geometry (actual block_qubits/block_amplitudes from the layout and
// the AoS/SoA workspace view) is supplied at configure/reserve time; the
// comparison kernel and all buffers derive their sizes from it, so any
// legal block width shares this one implementation.
//
// Two storage modes share one device allocation:
//  - cross-group: the full owner group snapshot (raw amplitudes for the
//    exact comparison, then overwritten by the decoded owner packets for
//    the measured path);
//  - within-group: only a decode scratch of batch-width blocks (owners and
//    mates already coexist in the workspace; measured candidates are
//    decoded and measured in chunks).
class Trial {
 public:
  Trial() = default;
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;
  ~Trial();

  // Complete device footprint: metadata/partials for `slots` group slots
  // plus `storage_blocks` decoded-amplitude blocks.
  static std::size_t estimate_device_bytes(std::size_t slots,
                                           std::size_t storage_blocks,
                                           std::size_t block_amplitudes);
  // Pinned host comparison flags reserved for `slots` slots.
  static std::size_t estimate_host_bytes(std::size_t slots,
                                         std::size_t block_amplitudes);
  std::size_t host_bytes() const noexcept {
    return pinned_tile_capacity_ * sizeof(unsigned);
  }
  bool enabled() const;
  bool observed(std::uint64_t group) const { return observed_group_ == group; }
  bool is_cross_group_owner(std::uint64_t group) const;
  unsigned slot_xor() const noexcept { return slot_xor_; }
  unsigned owner_slot(unsigned slot) const noexcept { return slot ^ slot_xor_; }
  bool mate_slot(unsigned slot) const noexcept;
  // First host read of the comparison result materializes the deferred D2H
  // copy; the winner is only needed at alias finalize, not during observe().
  bool exact_slot(unsigned slot) const {
    wait_equal();
    return slot < host_equal_.size() && host_equal_[slot] != 0;
  }
  std::size_t storage_blocks() const noexcept { return storage_capacity_; }
  // Decoded-owner (or raw snapshot) view for one stored block index.
  ComplexView storage_view(std::size_t block_index) const;

  void configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local,
                 std::uint32_t block_qubits, std::size_t block_amplitudes,
                 WorkspaceLayout layout);
  // Pre-allocate the workspace covered by estimate_device_bytes so execution
  // never grows the allocation after budget admission.
  void reserve(std::size_t slots, std::size_t storage_blocks,
               std::size_t block_amplitudes, WorkspaceLayout layout);
  std::size_t device_bytes() const;

  void observe(std::uint64_t group, const BlockId* ids, unsigned count,
               ConstComplexView amplitudes, WorkspaceLayout layout, hipStream_t stream);
  // Measure mate slots against the decoded owners currently in storage.
  // entries: {mate_slot, owner_slot, storage block index}.
  // Fills measured_[mate_slot] and returns true if any slot was measured.
  bool measure_live(ConstComplexView mates, WorkspaceLayout mate_layout,
                    const std::vector<std::array<unsigned, 3>>& entries,
                    hipStream_t stream);
  // Returns the number of installed OrbitAlias replacements (Zero replacements
  // are applied but not counted as aliases). owner_alias marks slots whose
  // owner packet is itself an alias (never a valid owner; skipped).
  std::size_t finish_group(std::uint64_t group,
                           std::vector<compression::CompressedBlock>& outputs,
                           compression::BlockQuality* quality_slice,
                           compression::WindowBudgetLedger& ledger,
                           const std::vector<char>& owner_alias = {});

  void release() noexcept;

 private:
  static constexpr auto kNoGroup = std::numeric_limits<std::uint64_t>::max();

  ConstComplexView owners_view() const noexcept;
  void compare_live(ConstComplexView owners, ConstComplexView mates, unsigned count,
                    unsigned mate_pivot, WorkspaceLayout owner_layout,
                    WorkspaceLayout mate_layout, hipStream_t stream);
  void ensure_metadata(unsigned slots);
  void ensure_storage(unsigned blocks);
  void ensure_pinned_equal(std::size_t entries);
  void wait_equal() const;

  pauli_orbit::Mask mask_{};
  std::uint64_t group_xor_=0,pivot_=0,observed_group_=kNoGroup,owner_group_=kNoGroup;
  unsigned slot_xor_=0,slot_pivot_=0,local_xor_=0,capacity_=0;
  unsigned storage_capacity_=0;
  std::size_t storage_capacity_bytes_=0;
  std::uint32_t block_qubits_=0;
  std::size_t block_amplitudes_=0;
  WorkspaceLayout layout_ = WorkspaceLayout::kAoS;
  float2* storage_=nullptr;
  BlockId* device_ids_=nullptr;
  unsigned* equal_=nullptr;
  void* partials_=nullptr;
  void* qualities_=nullptr;
  unsigned* slot_map_=nullptr;   // (mate_slot, owner_slot, owner_offset) x3 per entry
  bool owner_ready_=false;
  std::vector<BlockId> ids_;
  mutable std::vector<unsigned> host_equal_;
  unsigned* pinned_tile_equal_=nullptr;
  std::size_t pinned_tile_capacity_=0;
  mutable bool equal_pending_=false;
  mutable unsigned equal_pending_count_=0;
  mutable unsigned equal_pending_tiles_=0;
  mutable hipStream_t equal_stream_=nullptr;
  std::vector<bool> owner_zero_;
  std::vector<compression::BlockQuality> owner_quality_;
  std::vector<compression::BlockQuality> measured_;  // by mate slot, sized count
  std::vector<char> measured_valid_;
};

}  // namespace compqsim::backend::hip::orbit_alias
