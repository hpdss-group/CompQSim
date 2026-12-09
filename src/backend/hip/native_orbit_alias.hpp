#include "compression/unified_window_budget.hpp"
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backend/hip/hip_error.hpp"
#include "backend/hip/native_orbit_reload.hpp"
#include "backend/pauli_orbit_plan.hpp"
#include "communication/wire_format.hpp"
#include "compression/error_control.hpp"

namespace compqsim::backend::hip::orbit_alias {

constexpr unsigned kBlockAmplitudes = 1u << 16;
constexpr unsigned kThreads = 256;
constexpr auto kNoGroup = std::numeric_limits<std::uint64_t>::max();

__device__ inline bool same_scalar(float a, float b) {
  const auto wa=__float_as_uint(a), wb=__float_as_uint(b);
  return (wa==wb && (wa&0x7fffffffu)<0x7f800000u) || ((wa|wb)&0x7fffffffu)==0;
}

static __global__ void compare(const float2* owners, const float2* mates, const BlockId* owner_ids,
                               unsigned slot_xor, unsigned local_xor, std::uint64_t parity,
                               unsigned phase, unsigned mate_pivot, unsigned* equal) {
  if (mate_pivot && !(blockIdx.x & mate_pivot)) {
    if (!threadIdx.x) equal[blockIdx.x] = 0;
    return;
  }
  const auto owner = blockIdx.x ^ slot_xor;
  const auto first = std::size_t(owner) * kBlockAmplitudes;
  const auto second = std::size_t(blockIdx.x) * kBlockAmplitudes;
  const auto base = owner_ids[owner] << 16;
  unsigned mismatch = 0;
  for (unsigned i = threadIdx.x; i < kBlockAmplitudes; i += blockDim.x) {
    const auto a = orbit_reload::detail::rotate(owners[first+i], base|i, parity, phase);
    const auto b = mates[second+(i^local_xor)];
    mismatch |= !same_scalar(a.x,b.x) || !same_scalar(a.y,b.y);
  }
  const auto different = __syncthreads_or(mismatch != 0);
  if (!threadIdx.x) equal[blockIdx.x] = !different;
}

class Trial {
 public:
  Trial() = default;
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;
  ~Trial() { release(); }

  bool enabled() const { return group_xor_ != 0 || slot_xor_ != 0; }

  bool is_cross_group_owner(std::uint64_t group) const {
    return group_xor_ && observed_group_==group && !(group & pivot_);
  }

  void configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local) {
    mask_ = mask;
    group_xor_ = mask.known ? group : 0;
    slot_xor_ = slot;
    local_xor_ = local;
    pivot_ = 0;
    for (auto bits=group_xor_; bits; bits>>=1) pivot_ = pivot_ ? pivot_<<1 : 1;
    slot_pivot_ = 0;
    for (auto bits=slot_xor_; bits; bits>>=1) slot_pivot_ = slot_pivot_ ? slot_pivot_<<1 : 1;
    observed_group_ = owner_group_ = kNoGroup;
    owner_ready_ = false;
    compared_ = exact_ = aliases_ = saved_ = 0;
    batch_alias_kept_ = batch_alias_packets_ = batch_alias_missed_ = 0;
    partial_rescue_checked_ = partial_rescue_skipped_ = 0;
  }

  std::size_t additional_device_bytes(std::uint64_t group, std::size_t count) const {
    if (!count || slot_xor_>=count || (group_xor_ && (group & pivot_))) return 0;
    const auto metadata_slots=std::max<std::size_t>(capacity_,count)-capacity_;
    const auto owner_slots=group_xor_ ? std::max<std::size_t>(owner_capacity_,count)-owner_capacity_ : 0;
    return metadata_slots*kMetadataBytesPerBlock + owner_slots*kOwnerBytesPerBlock;
  }

  std::size_t device_bytes() const {
    return capacity_*kMetadataBytesPerBlock + owner_capacity_*kOwnerBytesPerBlock;
  }

  void observe(std::uint64_t group, const BlockId* ids, unsigned count,
               const float2* amplitudes, hipStream_t stream) {
    observed_group_ = kNoGroup;
    if (!enabled() || !count || slot_xor_>=count || !amplitudes) return;
    if (!group_xor_) {
      ensure_metadata(count);
      ids_.assign(ids,ids+count);
      for (unsigned i=0;i<count;++i)
        if (ids_[i^slot_xor_]!=(ids[i]^(mask_.flip>>16))) return;
      hip_check(hipMemcpyAsync(device_ids_,ids_.data(),count*sizeof(BlockId),hipMemcpyHostToDevice,stream),
                "copy orbit group IDs");
      compare_live(amplitudes,amplitudes,count,slot_pivot_,stream);
      observed_group_ = group;
      return;
    }
    if (!(group & pivot_)) {
      owner_ready_ = false;
      ensure_metadata(count);
      ensure_owner_snapshot(count);
      owner_group_ = group;
      ids_.assign(ids, ids+count);
      hip_check(hipMemcpyAsync(owners_,amplitudes,std::size_t(count)*kBlockAmplitudes*sizeof(float2),
                               hipMemcpyDeviceToDevice,stream), "stage one orbit owner group");
      hip_check(hipMemcpyAsync(device_ids_,ids_.data(),count*sizeof(BlockId),hipMemcpyHostToDevice,stream),
                "copy orbit owner IDs");
    } else {
      if (!owner_ready_ || owner_group_!=(group^group_xor_) || ids_.size()!=count) return;
      for (unsigned i=0; i<count; ++i)
        if (ids_[i^slot_xor_]!=(ids[i]^(mask_.flip>>16))) return;
      compare_live(owners_,amplitudes,count,0,stream);
    }
    observed_group_ = group;
  }

  void finish_group(std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
                    std::vector<compression::BlockQuality>& quality,
                    long double* credit=nullptr, long double direction=0., long double lo=1., long double hi=1.,
                    std::uint64_t* rejected=nullptr, long double norm_slope=0.L,
                    long double incoming_guarded_credit=0.L, long double stage_gain_cap=-1.L) {
    if (!enabled() || outputs.empty() || quality.size()<outputs.size()) return;
    const auto first = quality.size()-outputs.size();
    namespace uw = compression::unified_window;
    const bool guarded=credit && uw::guarded_requested();
    static const bool skip_rss_partial_rescue=[] {
      const auto enabled=[](const char* name) {
        const auto* value=std::getenv(name);
        return value && value[0]=='1' && value[1]=='\0';
      };
      return enabled("COMPQSIM_RSS_ALIAS_SKIP_PARTIAL_RESCUE") &&
             enabled("COMPQSIM_UNIFIED_CERTIFIED_COMMIT") &&
             !enabled("COMPQSIM_COMPARE_TRIANGLE");
    }();
    uw::Moments total;
    if (credit && !guarded)
      for (std::size_t i=first; i<quality.size(); ++i) total.add(quality[i].moments);
    const auto guarded_group_ok=[&](const uw::Moments& final,uw::GuardedCreditUpdate& update) {
      return uw::guarded_proposal_accepts(final,direction,norm_slope,lo,hi,incoming_guarded_credit,stage_gain_cap,&update);
    };
    const auto install = [&](unsigned i, unsigned owner, bool zero, const compression::BlockQuality& selected) {
      if (guarded) {
        uw::Moments final;
        for (unsigned j=0; j<outputs.size(); ++j)
          final.add(j==i ? selected.moments : quality[first+j].moments);
        uw::GuardedCreditUpdate update;
        if (!guarded_group_ok(final,update)) {
          ++*rejected;
          return false;
        }
        if (!replace(outputs[i],owner,zero)) return false;
        *credit=update.balance;
        return true;
      }
      auto next=total;
      long double delta=0.;
      if (credit) {
        const auto& old=quality[first+i].moments;
        const auto& m=selected.moments;
        if (m.n==old.n && m.o==old.o && m.e==old.e && m.nonfinite==old.nonfinite)
          return replace(outputs[i],owner,zero);
        next.n-=old.n;
        next.q-=old.o;
        next.error-=old.e;
        next.add(m);
        delta=uw::credit(direction,next,norm_slope)-uw::credit(direction,total,norm_slope);
        const auto incoming=*credit-uw::credit(direction,total,norm_slope);
        const bool use_credit=uw::uses_earned_credit();
        if (!uw::accepts(next,direction,lo,hi,direction*next.n+(use_credit ? std::max(0.L,incoming) : 0.L),norm_slope) ||
            (use_credit && *credit+delta<0.)) {
          ++*rejected;
          return false;
        }
      }
      if (!replace(outputs[i],owner,zero)) return false;
      if (credit) {
        *credit+=delta;
        total=next;
      }
      return true;
    };

    const auto install_group = [&](bool within_group) {
      const auto count=outputs.size();
      if (!credit || host_equal_.size()!=count || ids_.size()!=count ||
          (!within_group && (owner_zero_.size()!=count || owner_quality_.size()!=count))) return false;
      struct Replacement {
        unsigned output, owner;
        bool zero;
      };
      std::vector<Replacement> replacements;
      std::vector<compression::BlockQuality> proposed(quality.begin()+first,quality.end());
      replacements.reserve(count);
      for (unsigned i=0; i<count; ++i) {
        if (!host_equal_[i]) continue;
        const auto owner=i^slot_xor_;
        if (owner>=count || (within_group && owner==i)) return false;
        // The comparison marks only mates, so the owner keeps its original codec.
        const bool zero=within_group ? outputs[owner].meta.codec==compression::kCodecZero
                                     : owner_zero_[owner];
        const auto& block=outputs[i];
        const auto previous=communication::envelope_header_size(block.meta)+block.meta.payload_len;
        const auto cost=communication::kEnvelopePrefixSize+(zero ? 0 : compression::kOrbitAliasParamsBytes);
        if (previous<=cost) continue;
        proposed[i]=within_group ? proposed[owner] : owner_quality_[owner];
        replacements.push_back({i,owner,zero});
      }
      if (replacements.empty()) return true;
      uw::Moments aggregate;
      for (const auto& block : proposed) aggregate.add(block.moments);
      long double delta=0.L;
      uw::GuardedCreditUpdate update;
      if (guarded) {
        if (!guarded_group_ok(aggregate,update)) {
          ++batch_alias_missed_;
          return false;
        }
      } else {
        const auto original_group_credit=uw::credit(direction,total,norm_slope);
        delta=uw::credit(direction,aggregate,norm_slope)-original_group_credit;
        const auto incoming=*credit-original_group_credit;
        const bool use_credit=uw::uses_earned_credit();
        const auto budget=direction*aggregate.n+(use_credit ? std::max(0.L,incoming) : 0.L);
        if (!uw::accepts(aggregate,direction,lo,hi,budget,norm_slope) || (use_credit && *credit+delta<0.)) {
          ++batch_alias_missed_;
          return false;
        }
      }
      for (const auto& entry : replacements) {
        if (!replace(outputs[entry.output],entry.owner,entry.zero))
          throw std::logic_error("alias packet size disagreed with certified group quote");
        quality[first+entry.output]=proposed[entry.output];
      }
      if (guarded) *credit=update.balance;
      else {
        *credit+=delta;
        total=aggregate;
      }
      ++batch_alias_kept_;
      batch_alias_packets_+=replacements.size();
      return true;
    };
    const auto finish_with_group = [&](bool within_group) {
      if (!credit) return false;
      const bool installed=install_group(within_group);
      if (!guarded || !skip_rss_partial_rescue) return installed;
      ++partial_rescue_checked_;
      // A rejected group has not changed packets, moments or the credit balance.
      partial_rescue_skipped_+=!installed;
      return true;
    };
    if (observed_group_!=group) {
      owner_ready_ = false;
      return;
    }
    if (!group_xor_) {
      if (credit && (host_equal_.size()!=outputs.size() || ids_.size()!=outputs.size())) return;
      if (finish_with_group(true)) return;
      for (unsigned i=0; i<outputs.size(); ++i) {
        if (!host_equal_[i]) continue;
        const auto owner = i^slot_xor_;
        if (install(i,owner,outputs[owner].meta.codec==compression::kCodecZero,quality[first+owner]))
          quality[first+i] = quality[first+owner];
      }
      return;
    }
    if (!(group & pivot_)) {
      owner_quality_.assign(quality.begin()+first,quality.end());
      owner_zero_.clear();
      for (const auto& block : outputs) owner_zero_.push_back(block.meta.codec==compression::kCodecZero);
      owner_ready_ = true;
      return;
    }
    if (!owner_ready_ || host_equal_.size()!=outputs.size() || owner_quality_.size()!=outputs.size() ||
        owner_zero_.size()!=outputs.size() || ids_.size()!=outputs.size()) return;
    if (finish_with_group(false)) {
      owner_ready_=false;
      return;
    }
    for (unsigned i=0; i<outputs.size(); ++i) {
      if (!host_equal_[i]) continue;
      const auto owner = i^slot_xor_;
      if (install(i,owner,owner_zero_[owner],owner_quality_[owner])) quality[first+i] = owner_quality_[owner];
    }
    owner_ready_ = false;
  }

  void report() const {
    if (partial_rescue_checked_)
      std::fprintf(stderr,"UNIFIED_ALIAS_PARTIAL_RESCUE checked=%llu skipped=%llu\n",
          static_cast<unsigned long long>(partial_rescue_checked_),
          static_cast<unsigned long long>(partial_rescue_skipped_));
    if (batch_alias_kept_ || batch_alias_missed_)
      std::fprintf(stderr,"UNIFIED_ALIAS_BATCH kept=%llu missed=%llu packets=%llu\n",
          static_cast<unsigned long long>(batch_alias_kept_),
          static_cast<unsigned long long>(batch_alias_missed_),
          static_cast<unsigned long long>(batch_alias_packets_));
    if (compared_) std::fprintf(stderr,"ORBIT_ALIAS compared=%llu exact=%llu kept=%llu saved=%llu scratch=%zu\n",
        static_cast<unsigned long long>(compared_),static_cast<unsigned long long>(exact_),
        static_cast<unsigned long long>(aliases_),static_cast<unsigned long long>(saved_),device_bytes());
  }

  void release() noexcept {
    if (owners_) static_cast<void>(hipFree(owners_));
    if (device_ids_) static_cast<void>(hipFree(device_ids_));
    if (equal_) static_cast<void>(hipFree(equal_));
    owners_ = nullptr;
    device_ids_ = nullptr;
    equal_ = nullptr;
    capacity_ = owner_capacity_ = 0;
  }

 private:
  static constexpr std::size_t kMetadataBytesPerBlock = sizeof(BlockId) + sizeof(unsigned);
  static constexpr std::size_t kOwnerBytesPerBlock = kBlockAmplitudes * sizeof(float2);

  void compare_live(const float2* owners, const float2* mates, unsigned count,
                    unsigned mate_pivot, hipStream_t stream) {
    hipLaunchKernelGGL(compare,dim3(count),dim3(kThreads),0,stream,owners,mates,
                       device_ids_,slot_xor_,local_xor_,mask_.parity,mask_.phase,mate_pivot,equal_);
    hip_check(hipGetLastError(),"compare live orbit partners");
    host_equal_.resize(count);
    hip_check(hipMemcpyAsync(host_equal_.data(),equal_,count*sizeof(unsigned),hipMemcpyDeviceToHost,stream),
              "read orbit comparison flags");
    hip_check(hipStreamSynchronize(stream),"wait for orbit comparison flags");
    compared_ += mate_pivot ? count / 2 : count;
    exact_ += std::count(host_equal_.begin(),host_equal_.end(),1u);
  }

  bool replace(compression::CompressedBlock& block, unsigned owner, bool zero) {
    const auto previous = communication::envelope_header_size(block.meta)+block.meta.payload_len;
    const auto alias_size = communication::kEnvelopePrefixSize+(zero ? 0 : compression::kOrbitAliasParamsBytes);
    if (previous<=alias_size) return false;
    block.reset();
    block.meta.payload_len = 0;
    if (zero) {
      block.meta.codec = compression::kCodecZero;
      block.meta.params = compression::ZeroParams{};
    } else {
      block.meta.codec = compression::kCodecOrbitAlias;
      block.meta.params = compression::OrbitAliasParams{ids_[owner],mask_.parity,local_xor_,
                                                        static_cast<std::uint8_t>(mask_.phase)};
    }
    compression::validate_block_meta(block.meta);
    ++aliases_;
    saved_ += previous-alias_size;
    return true;
  }

  void ensure_metadata(unsigned count) {
    if (count<=capacity_) return;
    if (device_ids_) static_cast<void>(hipFree(device_ids_));
    if (equal_) static_cast<void>(hipFree(equal_));
    device_ids_=nullptr;
    equal_=nullptr;
    capacity_=0;
    hip_check(hipMalloc(reinterpret_cast<void**>(&device_ids_),count*sizeof(BlockId)),"allocate orbit owner IDs");
    hip_check(hipMalloc(reinterpret_cast<void**>(&equal_),count*sizeof(unsigned)),"allocate orbit comparison flags");
    capacity_ = count;
  }

  void ensure_owner_snapshot(unsigned count) {
    if (count<=owner_capacity_) return;
    if (owners_) static_cast<void>(hipFree(owners_));
    owners_=nullptr;
    owner_capacity_=0;
    hip_check(hipMalloc(reinterpret_cast<void**>(&owners_),count*kOwnerBytesPerBlock),"allocate one orbit group");
    owner_capacity_=count;
  }

  pauli_orbit::Mask mask_{};
  std::uint64_t group_xor_=0,pivot_=0,observed_group_=kNoGroup,owner_group_=kNoGroup;
  unsigned slot_xor_=0,slot_pivot_=0,local_xor_=0,capacity_=0,owner_capacity_=0;
  float2* owners_=nullptr;
  BlockId* device_ids_=nullptr;
  unsigned* equal_=nullptr;
  bool owner_ready_=false;
  std::vector<BlockId> ids_;
  std::vector<unsigned> host_equal_;
  std::vector<bool> owner_zero_;
  std::vector<compression::BlockQuality> owner_quality_;
  std::uint64_t compared_=0,exact_=0,aliases_=0,saved_=0;
  std::uint64_t batch_alias_kept_=0,batch_alias_packets_=0,batch_alias_missed_=0;
  std::uint64_t partial_rescue_checked_=0,partial_rescue_skipped_=0;
};

}  // namespace compqsim::backend::hip::orbit_alias
