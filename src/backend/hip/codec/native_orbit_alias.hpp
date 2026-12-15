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

namespace compqsim::backend::hip::orbit_alias {

// Holds a comparison workspace across consecutive groups of one stage.
class Trial {
 public:
  Trial() = default;
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;
  ~Trial();

  bool enabled() const;
  bool is_cross_group_owner(std::uint64_t group) const;
  void configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local);
  std::size_t additional_device_bytes(std::uint64_t group, std::size_t count) const;
  std::size_t device_bytes() const;

  void observe(std::uint64_t group, const BlockId* ids, unsigned count,
               const float2* amplitudes, hipStream_t stream);
  void finish_group(std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
                    std::vector<compression::BlockQuality>& quality,
                    long double& credit, long double direction, long double lo, long double hi,
                    long double norm_slope,
                    long double incoming_guarded_credit, long double stage_gain_cap,
                    const compression::NumericBound& bound);

  void report() const;
  void release() noexcept;

 private:
  static constexpr auto kNoGroup = std::numeric_limits<std::uint64_t>::max();

  void compare_live(const float2* owners, const float2* mates, unsigned count,
                    unsigned mate_pivot, hipStream_t stream);
  bool replace(compression::CompressedBlock& block, unsigned owner, bool zero);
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
  std::uint64_t compared_=0,exact_=0,aliases_=0,saved_=0;
  std::uint64_t batch_alias_kept_=0,batch_alias_packets_=0,batch_alias_missed_=0;
};

}  // namespace compqsim::backend::hip::orbit_alias
