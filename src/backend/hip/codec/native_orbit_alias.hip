#include "backend/hip/codec/native_orbit_alias.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "backend/hip/hip_error.hpp"
#include "communication/wire_format.hpp"
#include "compression/alias_selection.hpp"
#include "compression/unified_window_budget.hpp"

namespace compqsim::backend::hip::orbit_reload {

bool valid_batch_item(const BatchItem& item, std::size_t amplitudes) noexcept {
  const auto& view = item.destination;
  const bool aos = view.aos && !view.real && !view.imaginary;
  const bool soa = !view.aos && view.real && view.imaginary;
  return (aos || soa) && amplitudes && !(amplitudes & (amplitudes - 1)) &&
      !(item.owner_base & (amplitudes - 1)) && item.flip_low < amplitudes && item.phase <= 3;
}

namespace detail {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaxGrid = 4096;
constexpr unsigned kBatchTiles = 8;

__host__ __device__ inline std::size_t pivot_for(std::uint64_t flip) {
  return flip ? std::size_t{1} << (63 - __builtin_clzll(flip)) : 0;
}

__device__ inline float flip_sign(float value) {
  return __uint_as_float(__float_as_uint(value) ^ 0x80000000u);
}

__device__ inline float2 rotate(float2 value, std::uint64_t source,
                               std::uint64_t parity, unsigned phase) {
  const unsigned turn = (phase + 2u * __builtin_parityll(source & parity)) & 3u;
  switch (turn) {
    case 0: return value;
    case 1: return make_float2(flip_sign(value.y), value.x);
    case 2: return make_float2(flip_sign(value.x), flip_sign(value.y));
    default: return make_float2(value.y, flip_sign(value.x));
  }
}

template<WorkspaceLayout Layout>
__device__ inline void permute_tile(ComplexView destination, std::size_t pair_count,
                                   std::uint64_t owner_base, std::size_t flip,
                                   std::size_t pivot, std::uint64_t parity,
                                   unsigned phase) {
  const auto stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t k = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       k < pair_count; k += stride) {
    if (!pivot) {
      store<Layout>(destination, k, rotate(load<Layout>(destination, k), owner_base | k, parity, phase));
      continue;
    }
    const auto below = pivot - 1;
    const auto first = (k & below) | ((k & ~below) << 1);
    const auto second = first ^ flip;
    const auto a = load<Layout>(destination, first);
    const auto b = load<Layout>(destination, second);
    store<Layout>(destination, second, rotate(a, owner_base | first, parity, phase));
    store<Layout>(destination, first, rotate(b, owner_base | second, parity, phase));
  }
}

template<WorkspaceLayout Layout>
static __global__ void permute_in_place(ComplexView destination, std::size_t pair_count,
                                       std::uint64_t owner_base, std::size_t flip,
                                       std::size_t pivot, std::uint64_t parity,
                                       unsigned phase) {
  permute_tile<Layout>(destination, pair_count, owner_base, flip, pivot, parity, phase);
}

static __global__ void permute_batch(const BatchItem* items, std::size_t item_count,
                                     std::size_t amplitudes) {
  for (std::size_t index = blockIdx.y; index < item_count; index += gridDim.y) {
    const auto item = items[index];
    if (item.flip_low == 0 && item.parity == 0 && item.phase == 0) {
      continue;
    }
    const auto pivot = pivot_for(item.flip_low);
    const auto pairs = pivot ? amplitudes / 2 : amplitudes;
    if (item.destination.aos) {
      permute_tile<WorkspaceLayout::kAoS>(item.destination, pairs, item.owner_base,
          std::size_t(item.flip_low), pivot, item.parity, item.phase);
    } else {
      permute_tile<WorkspaceLayout::kSoA>(item.destination, pairs, item.owner_base,
          std::size_t(item.flip_low), pivot, item.parity, item.phase);
    }
  }
}

}  // namespace detail

hipError_t apply_in_place(ComplexView destination, std::size_t count,
                         std::uint64_t owner_base, std::uint64_t flip_low,
                         std::uint64_t parity, unsigned phase, hipStream_t stream) {
  if (!valid_batch_item({destination, owner_base, flip_low, parity, phase}, count)) {
    return hipErrorInvalidValue;
  }
  if (flip_low == 0 && parity == 0 && phase == 0) {
    return hipSuccess;
  }
  const auto pivot = detail::pivot_for(flip_low);
  const auto pairs = pivot ? count / 2 : count;
  const auto grids = (pairs - 1) / detail::kThreads + 1;
  const auto grid = dim3(unsigned(grids < detail::kMaxGrid ? grids : detail::kMaxGrid));
  const auto block = dim3(detail::kThreads);
  if (destination.aos) {
    hipLaunchKernelGGL((detail::permute_in_place<WorkspaceLayout::kAoS>), grid, block, 0,
                       stream, destination, pairs, owner_base, std::size_t(flip_low), pivot, parity, phase);
  } else {
    hipLaunchKernelGGL((detail::permute_in_place<WorkspaceLayout::kSoA>), grid, block, 0,
                       stream, destination, pairs, owner_base, std::size_t(flip_low), pivot, parity, phase);
  }
  return hipGetLastError();
}

hipError_t apply_batch_in_place(const BatchItem* device_items, std::size_t item_count,
                                std::size_t amplitudes, hipStream_t stream) {
  if (!item_count) {
    return hipSuccess;
  }
  if (!device_items || !amplitudes || (amplitudes & (amplitudes - 1))) {
    return hipErrorInvalidValue;
  }
  const auto available_tiles = (amplitudes - 1) / detail::kThreads + 1;
  const auto tiles = available_tiles < detail::kBatchTiles ? available_tiles : detail::kBatchTiles;
  const auto rows = item_count < detail::kMaxGrid ? item_count : detail::kMaxGrid;
  hipLaunchKernelGGL(detail::permute_batch, dim3(unsigned(tiles), unsigned(rows)),
                     dim3(detail::kThreads), 0, stream, device_items, item_count, amplitudes);
  return hipGetLastError();
}

}  // namespace compqsim::backend::hip::orbit_reload

namespace compqsim::backend::hip::orbit_alias {
namespace {

constexpr unsigned kBlockAmplitudes = 1u << 16;
constexpr unsigned kThreads = 256;
constexpr unsigned kSmallBatch = 16;
constexpr unsigned kSmallBatchTiles = 32;
constexpr unsigned kLargeBatchTiles = 16;
constexpr std::size_t kMetadataBytesPerBlock = sizeof(BlockId) + kSmallBatchTiles * sizeof(unsigned);
constexpr std::size_t kOwnerBytesPerBlock = kBlockAmplitudes * sizeof(float2);

__device__ inline bool same_scalar(float a, float b) {
  const auto wa=__float_as_uint(a), wb=__float_as_uint(b);
  return (wa==wb && (wa&0x7fffffffu)<0x7f800000u) || ((wa|wb)&0x7fffffffu)==0;
}

template<unsigned Tiles>
static __global__ void compare(const float2* owners, const float2* mates, const BlockId* owner_ids,
                               unsigned slot_xor, unsigned local_xor, std::uint64_t parity,
                               unsigned phase, unsigned mate_pivot, unsigned* equal) {
  static_assert(kBlockAmplitudes % (Tiles * kThreads) == 0);
  constexpr unsigned tile_amplitudes = kBlockAmplitudes / Tiles;
  const unsigned slot = blockIdx.y;
  const unsigned tile = blockIdx.x;
  const auto flag = std::size_t(slot) * Tiles + tile;
  if (mate_pivot && !(slot & mate_pivot)) {
    if (!threadIdx.x) equal[flag] = 0;
    return;
  }
  const auto owner = slot ^ slot_xor;
  const auto first = std::size_t(owner) * kBlockAmplitudes;
  const auto second = std::size_t(slot) * kBlockAmplitudes;
  const auto base = owner_ids[owner] << 16;
  const auto start = tile * tile_amplitudes;
  unsigned mismatch = 0;
  for (unsigned i = start + threadIdx.x; i < start + tile_amplitudes; i += kThreads) {
    const auto a = orbit_reload::detail::rotate(owners[first+i], base|i, parity, phase);
    const auto b = mates[second+(i^local_xor)];
    mismatch |= !same_scalar(a.x,b.x) || !same_scalar(a.y,b.y);
  }
  const auto different = __syncthreads_or(mismatch != 0);
  if (!threadIdx.x) equal[flag] = !different;
}

}  // namespace

Trial::~Trial() { release(); }

bool Trial::enabled() const { return group_xor_ != 0 || slot_xor_ != 0; }

bool Trial::is_cross_group_owner(std::uint64_t group) const {
  return group_xor_ && observed_group_==group && !(group & pivot_);
}

void Trial::configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local) {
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
}

std::size_t Trial::additional_device_bytes(std::uint64_t group, std::size_t count) const {
  if (!count || slot_xor_>=count || (group_xor_ && (group & pivot_))) return 0;
  const auto metadata_slots=std::max<std::size_t>(capacity_,count)-capacity_;
  const auto owner_slots=group_xor_ ? std::max<std::size_t>(owner_capacity_,count)-owner_capacity_ : 0;
  return metadata_slots*kMetadataBytesPerBlock + owner_slots*kOwnerBytesPerBlock;
}

std::size_t Trial::device_bytes() const {
  return capacity_*kMetadataBytesPerBlock + owner_capacity_*kOwnerBytesPerBlock;
}

void Trial::observe(std::uint64_t group, const BlockId* ids, unsigned count,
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

void Trial::finish_group(std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
                  compression::BlockQuality* quality_slice,
                  compression::WindowBudgetLedger::GroupCredit* credit,
                  const stage_fidelity::CertifiedStageLimits& limits,
                  long double stage_gain_cap) {
  if (!enabled() || outputs.empty()) return;
  // 全零跳过组未经 observe:观测未命中即失效 owner 状态,不触碰质量切片。
  if (observed_group_!=group) {
    owner_ready_ = false;
    return;
  }
  if (!quality_slice)
    throw std::logic_error("compqsim: alias finalize without bound group quality");
  if (!credit)
    throw std::logic_error("compqsim: alias finalize without group budget");
  const auto count = outputs.size();
  // 跨组 owner 先行组:快照质量供 mate 组延后生成提案,此刻不替换。
  if (group_xor_ && !(group & pivot_)) {
    owner_quality_.assign(quality_slice, quality_slice+count);
    owner_zero_.clear();
    for (const auto& block : outputs) owner_zero_.push_back(block.meta.codec==compression::kCodecZero);
    owner_ready_ = true;
    return;
  }
  const bool within_group = !group_xor_;
  if (host_equal_.size()!=count || ids_.size()!=count ||
      (!within_group && (!owner_ready_ || owner_zero_.size()!=count ||
                         owner_quality_.size()!=count))) {
    owner_ready_ = false;
    return;
  }
  // 提案生成(收益只在此判断):精确比较已证者复用 owner 质量,零 owner
  // 生成 Zero 替换,其余生成 OrbitAlias 参数;无收益候选直接跳过。
  std::vector<compression::AliasProposal> proposals;
  proposals.reserve(count);
  for (unsigned i=0; i<count; ++i) {
    if (!host_equal_[i]) continue;
    const auto owner=i^slot_xor_;
    if (owner>=count || (within_group && owner==i)) continue;
    // The comparison marks only mates, so the owner keeps its original codec.
    const bool zero=within_group ? outputs[owner].meta.codec==compression::kCodecZero
                                 : owner_zero_[owner];
    const auto& block=outputs[i];
    const auto previous=communication::envelope_header_size(block.meta)+block.meta.payload_len;
    const auto cost=communication::kEnvelopePrefixSize+(zero ? 0 : compression::kOrbitAliasParamsBytes);
    if (previous<=cost) continue;
    compression::AliasProposal proposal;
    proposal.slot = i;
    proposal.quality = within_group ? quality_slice[owner] : owner_quality_[owner];
    proposal.saved_bytes = previous - cost;
    if (zero) {
      proposal.replacement = compression::ZeroParams{};
    } else {
      proposal.replacement = compression::OrbitAliasParams{ids_[owner],mask_.parity,local_xor_,
                                                          static_cast<std::uint8_t>(mask_.phase)};
    }
    proposals.push_back(std::move(proposal));
  }
  if (!within_group) owner_ready_ = false;
  if (proposals.empty()) return;
  const auto result = compression::apply_alias_proposals(outputs, quality_slice, proposals,
                                                         limits, stage_gain_cap, *credit);
  if (result.accepted) {
    ++batch_alias_kept_;
    batch_alias_packets_ += result.applied;
    aliases_ += result.applied;
    saved_ += result.saved_bytes;
  } else if (result.missed) {
    ++batch_alias_missed_;
  }
}

void Trial::report() const {
  if (batch_alias_kept_ || batch_alias_missed_)
    std::fprintf(stderr,"UNIFIED_ALIAS_BATCH kept=%llu missed=%llu packets=%llu\n",
        static_cast<unsigned long long>(batch_alias_kept_),
        static_cast<unsigned long long>(batch_alias_missed_),
        static_cast<unsigned long long>(batch_alias_packets_));
  if (compared_) std::fprintf(stderr,"ORBIT_ALIAS compared=%llu exact=%llu kept=%llu saved=%llu scratch=%zu\n",
      static_cast<unsigned long long>(compared_),static_cast<unsigned long long>(exact_),
      static_cast<unsigned long long>(aliases_),static_cast<unsigned long long>(saved_),device_bytes());
}

void Trial::release() noexcept {
  if (owners_) static_cast<void>(hipFree(owners_));
  if (device_ids_) static_cast<void>(hipFree(device_ids_));
  if (equal_) static_cast<void>(hipFree(equal_));
  owners_ = nullptr;
  device_ids_ = nullptr;
  equal_ = nullptr;
  capacity_ = owner_capacity_ = 0;
}

void Trial::compare_live(const float2* owners, const float2* mates, unsigned count,
                  unsigned mate_pivot, hipStream_t stream) {
  // Narrow batches need more tiles per slot to fill the device.
  const unsigned tiles = count <= kSmallBatch ? kSmallBatchTiles : kLargeBatchTiles;
  const dim3 grid(tiles, count), threads(kThreads);
  if (tiles == kSmallBatchTiles) {
    hipLaunchKernelGGL((compare<kSmallBatchTiles>),grid,threads,0,stream,owners,mates,
                       device_ids_,slot_xor_,local_xor_,mask_.parity,mask_.phase,mate_pivot,equal_);
  } else {
    hipLaunchKernelGGL((compare<kLargeBatchTiles>),grid,threads,0,stream,owners,mates,
                       device_ids_,slot_xor_,local_xor_,mask_.parity,mask_.phase,mate_pivot,equal_);
  }
  hip_check(hipGetLastError(),"compare live orbit partners");
  host_equal_.resize(count);
  host_tile_equal_.resize(std::size_t(count) * tiles);
  hip_check(hipMemcpyAsync(host_tile_equal_.data(),equal_,host_tile_equal_.size()*sizeof(unsigned),hipMemcpyDeviceToHost,stream),
            "read orbit comparison flags");
  hip_check(hipStreamSynchronize(stream),"wait for orbit comparison flags");
  compared_ += mate_pivot ? count / 2 : count;
  for (unsigned slot = 0; slot < count; ++slot) {
    const auto* flags = host_tile_equal_.data() + std::size_t(slot) * tiles;
    const unsigned slot_equal = std::all_of(flags, flags + tiles, [](unsigned flag) { return flag != 0; });
    host_equal_[slot] = slot_equal;
    exact_ += slot_equal;
  }
}

void Trial::ensure_metadata(unsigned count) {
  if (count<=capacity_) return;
  if (device_ids_) static_cast<void>(hipFree(device_ids_));
  if (equal_) static_cast<void>(hipFree(equal_));
  device_ids_=nullptr;
  equal_=nullptr;
  capacity_=0;
  hip_check(hipMalloc(reinterpret_cast<void**>(&device_ids_),count*sizeof(BlockId)),"allocate orbit owner IDs");
  hip_check(hipMalloc(reinterpret_cast<void**>(&equal_),std::size_t(count)*kSmallBatchTiles*sizeof(unsigned)),
            "allocate orbit comparison flags");
  capacity_ = count;
}

void Trial::ensure_owner_snapshot(unsigned count) {
  if (count<=owner_capacity_) return;
  if (owners_) static_cast<void>(hipFree(owners_));
  owners_=nullptr;
  owner_capacity_=0;
  hip_check(hipMalloc(reinterpret_cast<void**>(&owners_),count*kOwnerBytesPerBlock),"allocate one orbit group");
  owner_capacity_=count;
}

}  // namespace compqsim::backend::hip::orbit_alias
