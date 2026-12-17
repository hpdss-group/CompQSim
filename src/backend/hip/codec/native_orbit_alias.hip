#include "backend/hip/codec/native_orbit_alias.hpp"

#include <algorithm>
#include <stdexcept>

#include "backend/hip/hip_error.hpp"
#include "compression/envelope_format.hpp"
#include "compression/quality/alias_selection.hpp"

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

constexpr unsigned kThreads = 256;
constexpr unsigned kSmallBatch = 16;
constexpr unsigned kMaxTiles = 32;
constexpr std::size_t kMetadataBytesPerBlock = sizeof(BlockId) + kMaxTiles * sizeof(unsigned);

// Number of comparison tiles per slot for the actual block length: shrink
// the shards with the block so small blocks (e.g. b=12) do not launch
// mostly-empty tiles, and cap at kMaxTiles for large blocks.
inline unsigned tiles_for(std::size_t block_amplitudes) {
  const auto desired = block_amplitudes / kThreads;
  if (!desired) return 1;
  return static_cast<unsigned>(desired < kMaxTiles ? desired : kMaxTiles);
}

__global__ void snapshot_pack_soa(ConstComplexView source, float2* destination,
                                  std::size_t total) {
  const auto stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride)
    destination[i] = load<WorkspaceLayout::kSoA>(source, i);
}

__device__ inline bool same_scalar(float a, float b) {
  const auto wa=__float_as_uint(a), wb=__float_as_uint(b);
  return (wa==wb && (wa&0x7fffffffu)<0x7f800000u) || ((wa|wb)&0x7fffffffu)==0;
}

template<WorkspaceLayout OwnerLayout, WorkspaceLayout MateLayout>
static __global__ void compare(ConstComplexView owners, ConstComplexView mates,
                               const BlockId* owner_ids,
                               unsigned slot_xor, unsigned local_xor, std::uint64_t parity,
                               unsigned phase, unsigned mate_pivot, unsigned block_qubits,
                               unsigned block_amplitudes, unsigned tiles, unsigned* equal) {
  const unsigned slot = blockIdx.y;
  const unsigned tile = blockIdx.x;
  const auto flag = std::size_t(slot) * tiles + tile;
  if (mate_pivot && !(slot & mate_pivot)) {
    if (!threadIdx.x) equal[flag] = 0;
    return;
  }
  const auto tile_amplitudes = (block_amplitudes + tiles - 1) / tiles;
  const auto begin = std::size_t(tile) * tile_amplitudes;
  const auto end = std::min(begin + tile_amplitudes, std::size_t(block_amplitudes));
  const auto owner = slot ^ slot_xor;
  const auto first = std::size_t(owner) * block_amplitudes;
  const auto second = std::size_t(slot) * block_amplitudes;
  const auto base = std::uint64_t(owner_ids[owner]) << block_qubits;
  unsigned mismatch = 0;
  for (std::size_t i = begin + threadIdx.x; i < end; i += kThreads) {
    const auto a = orbit_reload::detail::rotate(
        load<OwnerLayout>(owners, first + i), base | i, parity, phase);
    const auto b = load<MateLayout>(mates, second + (i ^ local_xor));
    mismatch |= !same_scalar(a.x,b.x) || !same_scalar(a.y,b.y);
  }
  const auto different = __syncthreads_or(mismatch != 0);
  if (!threadIdx.x) equal[flag] = !different;
}

template<WorkspaceLayout OwnerLayout, WorkspaceLayout MateLayout>
void launch_compare(ConstComplexView owners, ConstComplexView mates, const BlockId* owner_ids,
                    unsigned slot_xor, unsigned local_xor, std::uint64_t parity,
                    unsigned phase, unsigned mate_pivot, unsigned block_qubits,
                    unsigned block_amplitudes, unsigned tiles, unsigned* equal,
                    hipStream_t stream, unsigned count) {
  hipLaunchKernelGGL((compare<OwnerLayout, MateLayout>), dim3(tiles, count),
                     dim3(kThreads), 0, stream, owners, mates, owner_ids, slot_xor,
                     local_xor, parity, phase, mate_pivot, block_qubits, block_amplitudes,
                     tiles, equal);
}

}  // namespace

Trial::~Trial() { release(); }

std::size_t Trial::estimate_device_bytes(std::size_t blocks, bool owner_snapshot,
                                         std::size_t block_amplitudes) {
  return blocks * kMetadataBytesPerBlock +
         (owner_snapshot ? blocks * block_amplitudes * sizeof(float2) : 0);
}

void Trial::reserve(std::size_t blocks, bool owner_snapshot, std::size_t block_amplitudes) {
  block_amplitudes_ = block_amplitudes;
  if (!blocks) return;
  const auto count = static_cast<unsigned>(blocks);
  ensure_metadata(count);
  if (owner_snapshot) ensure_owner_snapshot(count);
}

bool Trial::enabled() const { return group_xor_ != 0 || slot_xor_ != 0; }

bool Trial::is_cross_group_owner(std::uint64_t group) const {
  return group_xor_ && observed_group_==group && !(group & pivot_);
}

void Trial::configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local,
                      std::uint32_t block_qubits, std::size_t block_amplitudes) {
  mask_ = mask;
  group_xor_ = mask.known ? group : 0;
  slot_xor_ = slot;
  local_xor_ = local;
  block_qubits_ = block_qubits;
  block_amplitudes_ = block_amplitudes;
  pivot_ = 0;
  for (auto bits=group_xor_; bits; bits>>=1) pivot_ = pivot_ ? pivot_<<1 : 1;
  slot_pivot_ = 0;
  for (auto bits=slot_xor_; bits; bits>>=1) slot_pivot_ = slot_pivot_ ? slot_pivot_<<1 : 1;
  observed_group_ = owner_group_ = kNoGroup;
  owner_ready_ = false;
}

std::size_t Trial::device_bytes() const {
  return capacity_*kMetadataBytesPerBlock +
         owner_capacity_*block_amplitudes_*sizeof(float2);
}

void Trial::observe(std::uint64_t group, const BlockId* ids, unsigned count,
             ConstComplexView amplitudes, WorkspaceLayout layout, hipStream_t stream) {
  observed_group_ = kNoGroup;
  const bool valid_view = layout == WorkspaceLayout::kAoS ? amplitudes.aos != nullptr
                                                          : amplitudes.real && amplitudes.imaginary;
  if (!enabled() || !count || slot_xor_>=count || !valid_view || !block_amplitudes_) return;
  const auto block_xor = mask_.flip >> block_qubits_;
  if (!group_xor_) {
    if (count > capacity_)
      throw std::logic_error("compqsim: orbit alias metadata workspace was not reserved");
    ids_.assign(ids,ids+count);
    for (unsigned i=0;i<count;++i)
      if (ids_[i^slot_xor_]!=(ids[i]^block_xor)) return;
    hip_check(hipMemcpyAsync(device_ids_,ids_.data(),count*sizeof(BlockId),hipMemcpyHostToDevice,stream),
              "copy orbit group IDs");
    compare_live(amplitudes,amplitudes,count,slot_pivot_,layout,layout,stream);
    observed_group_ = group;
    return;
  }
  if (!(group & pivot_)) {
    owner_ready_ = false;
    if (count > capacity_ || count > owner_capacity_)
      throw std::logic_error("compqsim: orbit alias owner workspace was not reserved");
    owner_group_ = group;
    ids_.assign(ids, ids+count);
    const auto total = std::size_t(count) * block_amplitudes_;
    if (layout == WorkspaceLayout::kAoS) {
      hip_check(hipMemcpyAsync(owners_,amplitudes.aos,total*sizeof(float2),
                               hipMemcpyDeviceToDevice,stream), "stage one orbit owner group");
    } else {
      // The snapshot is stored AoS for both layouts; pack the SoA planes once
      // here so the delayed mate comparison reads one owner view.
      const auto grids = (total - 1) / kThreads + 1;
      const auto grid = unsigned(grids < 4096 ? grids : 4096);
      hipLaunchKernelGGL(snapshot_pack_soa, dim3(grid), dim3(kThreads), 0, stream,
                         amplitudes, owners_, total);
      hip_check(hipGetLastError(), "stage one orbit owner group (SoA)");
    }
    hip_check(hipMemcpyAsync(device_ids_,ids_.data(),count*sizeof(BlockId),hipMemcpyHostToDevice,stream),
              "copy orbit owner IDs");
  } else {
    if (!owner_ready_ || owner_group_!=(group^group_xor_) || ids_.size()!=count) return;
    for (unsigned i=0; i<count; ++i)
      if (ids_[i^slot_xor_]!=(ids[i]^block_xor)) return;
    compare_live(ConstComplexView{owners_, nullptr, nullptr}, amplitudes, count, 0,
                 WorkspaceLayout::kAoS, layout, stream);
  }
  observed_group_ = group;
}

std::size_t Trial::finish_group(
    std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
    compression::BlockQuality* quality_slice,
    compression::WindowBudgetLedger& ledger) {
  if (!enabled() || outputs.empty()) return 0;
  // 全零跳过组未经 observe:观测未命中即失效 owner 状态,不触碰质量切片。
  if (observed_group_!=group) {
    owner_ready_ = false;
    return 0;
  }
  if (!quality_slice)
    throw std::logic_error("compqsim: alias finalize without bound group quality");
  if (!ledger.has_active())
    throw std::logic_error("compqsim: alias finalize without group budget");
  const auto count = outputs.size();
  // 跨组 owner 先行组:快照质量供 mate 组延后生成提案,此刻不替换。
  if (group_xor_ && !(group & pivot_)) {
    owner_quality_.assign(quality_slice, quality_slice+count);
    owner_zero_.clear();
    for (const auto& block : outputs) owner_zero_.push_back(block.meta.representation==compression::Representation::kZero);
    owner_ready_ = true;
    return 0;
  }
  const bool within_group = !group_xor_;
  if (host_equal_.size()!=count || ids_.size()!=count ||
      (!within_group && (!owner_ready_ || owner_zero_.size()!=count ||
                         owner_quality_.size()!=count))) {
    owner_ready_ = false;
    return 0;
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
    const bool zero=within_group ? outputs[owner].meta.representation==compression::Representation::kZero
                                 : owner_zero_[owner];
    const auto& block=outputs[i];
    const auto previous=compression::exact_packet_bytes(block.meta);
    compression::BlockMeta replacement_meta;
    replacement_meta.representation = zero ? compression::Representation::kZero
                                           : compression::Representation::kAlias;
    const auto cost=compression::envelope_header_size(replacement_meta);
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
  if (proposals.empty()) return 0;
  const auto frozen = compression::freeze_alias_proposal(proposals, quality_slice, outputs.size());
  return compression::apply_frozen_alias_proposal(outputs, quality_slice, frozen, ledger).aliases;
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

void Trial::compare_live(ConstComplexView owners, ConstComplexView mates, unsigned count,
                  unsigned mate_pivot, WorkspaceLayout owner_layout,
                  WorkspaceLayout mate_layout, hipStream_t stream) {
  // Tiles shrink with the actual block length (see tiles_for); narrow
  // batches use the full tile count to fill the device.
  const unsigned tiles = tiles_for(block_amplitudes_);
  const auto launch = [&](auto owner_tag, auto mate_tag) {
    launch_compare<decltype(owner_tag)::value, decltype(mate_tag)::value>(
        owners, mates, device_ids_, slot_xor_, local_xor_, mask_.parity,
        static_cast<unsigned>(mask_.phase), mate_pivot, block_qubits_,
        static_cast<unsigned>(block_amplitudes_), tiles, equal_, stream, count);
  };
  if (owner_layout == WorkspaceLayout::kAoS && mate_layout == WorkspaceLayout::kAoS)
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{});
  else if (owner_layout == WorkspaceLayout::kAoS)
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{});
  else if (mate_layout == WorkspaceLayout::kAoS)
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{});
  else
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{});
  hip_check(hipGetLastError(),"compare live orbit partners");
  host_equal_.resize(count);
  host_tile_equal_.resize(std::size_t(count) * tiles);
  hip_check(hipMemcpyAsync(host_tile_equal_.data(),equal_,host_tile_equal_.size()*sizeof(unsigned),hipMemcpyDeviceToHost,stream),
            "read orbit comparison flags");
  hip_check(hipStreamSynchronize(stream),"wait for orbit comparison flags");
  for (unsigned slot = 0; slot < count; ++slot) {
    const auto* flags = host_tile_equal_.data() + std::size_t(slot) * tiles;
    host_equal_[slot] = std::all_of(flags, flags + tiles, [](unsigned flag) { return flag != 0; });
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
  hip_check(hipMalloc(reinterpret_cast<void**>(&equal_),std::size_t(count)*kMaxTiles*sizeof(unsigned)),
            "allocate orbit comparison flags");
  capacity_ = count;
}

void Trial::ensure_owner_snapshot(unsigned count) {
  if (count<=owner_capacity_) return;
  if (owners_) static_cast<void>(hipFree(owners_));
  owners_=nullptr;
  owner_capacity_=0;
  hip_check(hipMalloc(reinterpret_cast<void**>(&owners_),
                      std::size_t(count)*block_amplitudes_*sizeof(float2)),"allocate one orbit group");
  owner_capacity_=count;
}

}  // namespace compqsim::backend::hip::orbit_alias
