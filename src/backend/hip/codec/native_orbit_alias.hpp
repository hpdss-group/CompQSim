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
#include "compression/quality/budget_ledger.hpp"

namespace compqsim::backend::hip::orbit_alias {

// Holds a comparison workspace across consecutive groups of one stage.
// Block geometry (actual block_qubits/block_amplitudes from the layout and
// the AoS/SoA workspace view) is supplied at configure/reserve time; the
// comparison kernel and all buffers derive their sizes from it, so any
// legal block width shares this one implementation.
class Trial {
 public:
  Trial() = default;
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;
  ~Trial();

  // Complete device footprint for a maximum group of `blocks` slots.
  static std::size_t estimate_device_bytes(std::size_t blocks, bool owner_snapshot,
                                           std::size_t block_amplitudes);
  bool enabled() const;
  bool is_cross_group_owner(std::uint64_t group) const;
  void configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local,
                 std::uint32_t block_qubits, std::size_t block_amplitudes);
  // Pre-allocate the workspace covered by estimate_device_bytes so execution
  // never grows the allocation after budget admission.
  void reserve(std::size_t blocks, bool owner_snapshot, std::size_t block_amplitudes);
  std::size_t device_bytes() const;

  void observe(std::uint64_t group, const BlockId* ids, unsigned count,
               ConstComplexView amplitudes, WorkspaceLayout layout, hipStream_t stream);
  // Returns the number of installed OrbitAlias replacements (Zero replacements
  // are applied but not counted as aliases).
  std::size_t finish_group(std::uint64_t group,
                           std::vector<compression::CompressedBlock>& outputs,
                           compression::BlockQuality* quality_slice,
                           compression::WindowBudgetLedger& ledger);

  void release() noexcept;

 private:
  static constexpr auto kNoGroup = std::numeric_limits<std::uint64_t>::max();

  void compare_live(ConstComplexView owners, ConstComplexView mates, unsigned count,
                    unsigned mate_pivot, WorkspaceLayout owner_layout,
                    WorkspaceLayout mate_layout, hipStream_t stream);
  void ensure_metadata(unsigned count);
  void ensure_owner_snapshot(unsigned count);

  pauli_orbit::Mask mask_{};
  std::uint64_t group_xor_=0,pivot_=0,observed_group_=kNoGroup,owner_group_=kNoGroup;
  unsigned slot_xor_=0,slot_pivot_=0,local_xor_=0,capacity_=0,owner_capacity_=0;
  std::uint32_t block_qubits_=0;
  std::size_t block_amplitudes_=0;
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
