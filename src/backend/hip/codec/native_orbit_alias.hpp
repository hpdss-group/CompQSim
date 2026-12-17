#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "backend/hip/codec/native_orbit_reload.hpp"
#include "backend/pauli_orbit_plan.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"
#include "compression/numeric_bound.hpp"
#include "compression/window_budget_ledger.hpp"

namespace compqsim::backend::hip::orbit_alias {

// Holds a comparison workspace across consecutive groups of one stage.
// Precondition: block amplitudes are exactly 2^16 (kBlockAmplitudes in the
// .hip); the caller (configure_orbit_group_order) enforces layout_b_ == 16.
class Trial {
 public:
  Trial() = default;
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;
  ~Trial();

  // Complete device footprint for a maximum group of `blocks` slots.
  static std::size_t estimate_device_bytes(std::size_t blocks, std::size_t owner_blocks);
  bool enabled() const;
  bool is_cross_group_owner(std::uint64_t group) const;
  void configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local);
  // Pre-allocate the workspace covered by estimate_device_bytes so execution
  // never grows the allocation after budget admission.
  void reserve(std::size_t blocks, std::size_t owner_blocks);
  std::size_t device_bytes() const;

  void observe(std::uint64_t group, const BlockId* ids, std::size_t blocks,
               const float2* amplitudes, hipStream_t stream);
  // Returns the number of installed OrbitAlias replacements (Zero replacements
  // are applied but not counted as aliases).
  std::size_t finish_group(std::uint64_t group,
                           std::vector<compression::CompressedBlock>& outputs,
                           compression::BlockQuality* quality_slice,
                           compression::WindowBudgetLedger& ledger);

  void release() noexcept;

 private:
  static constexpr auto kNoGroup = std::numeric_limits<std::uint64_t>::max();

  void compare_live(const float2* owners, const float2* mates, unsigned count,
                    unsigned mate_pivot, hipStream_t stream);
  void ensure_metadata(unsigned count);
  void ensure_owner_snapshot(unsigned count);

  pauli_orbit::Mask mask_{};
  std::uint64_t group_xor_=0,pivot_=0,observed_group_=kNoGroup,owner_group_=kNoGroup;
  unsigned slot_xor_=0,slot_pivot_=0,local_xor_=0,capacity_=0,owner_capacity_=0;
  float2* owners_=nullptr;
  BlockId* device_ids_=nullptr;
  unsigned* equal_=nullptr;
  bool owner_ready_=false;
  std::vector<BlockId> ids_;
  std::vector<unsigned> host_equal_;
  std::vector<unsigned> host_tile_equal_;
  std::vector<bool> owner_zero_;
  std::vector<compression::BlockQuality> owner_quality_;
};

}  // namespace compqsim::backend::hip::orbit_alias
