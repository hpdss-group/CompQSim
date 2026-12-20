#include "backend/hip/codec/native_orbit_alias.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "backend/hip/codec/quality_reduction.hpp"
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
constexpr unsigned kMaxTiles = 32;
constexpr unsigned kMaxCompareRows = 128;
constexpr unsigned kMaxReduceRows = 256;
constexpr std::size_t kMetadataBytesPerBlock = sizeof(BlockId) + kMaxTiles * sizeof(unsigned);
// 每槽归约部分量 + 质量结果 + 槽映射三元组(slots 容量口径,见 estimate)。
constexpr std::size_t kQualityBytesPerSlot =
    kMaxTiles * sizeof(Reduction) + sizeof(QualityReduction) + 3 * sizeof(unsigned);

unsigned checked_block_count(std::size_t blocks) {
  if (blocks > std::numeric_limits<unsigned>::max())
    throw std::invalid_argument("compqsim: orbit alias group exceeds the slot count limit");
  return static_cast<unsigned>(blocks);
}

// Number of comparison tiles per slot for the actual block length: shrink
// the shards with the block so small blocks (e.g. b=12) do not launch
// mostly-empty tiles, and cap at kMaxTiles for large blocks.
inline unsigned tiles_for(std::size_t block_amplitudes) {
  const auto desired = block_amplitudes / kThreads;
  if (!desired) return 1;
  return static_cast<unsigned>(desired < kMaxTiles ? desired : kMaxTiles);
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
                               unsigned block_amplitudes, unsigned tiles, unsigned* equal,
                               unsigned count) {
  const unsigned tile = blockIdx.x;
  const auto tile_amplitudes = (block_amplitudes + tiles - 1) / tiles;
  const auto begin = std::size_t(tile) * tile_amplitudes;
  const auto end = std::min(begin + tile_amplitudes, std::size_t(block_amplitudes));
  for (std::size_t slot = blockIdx.y; slot < count; slot += gridDim.y) {
    const auto flag = slot * tiles + tile;
    if (mate_pivot && !(slot & mate_pivot)) {
      if (!threadIdx.x) equal[flag] = 0;
      continue;
    }
    const auto owner = slot ^ slot_xor;
    const auto first = owner * std::size_t(block_amplitudes);
    const auto second = slot * std::size_t(block_amplitudes);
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
}

template<WorkspaceLayout OwnerLayout, WorkspaceLayout MateLayout>
void launch_compare(ConstComplexView owners, ConstComplexView mates, const BlockId* owner_ids,
                    unsigned slot_xor, unsigned local_xor, std::uint64_t parity,
                    unsigned phase, unsigned mate_pivot, unsigned block_qubits,
                    unsigned block_amplitudes, unsigned tiles, unsigned* equal,
                    hipStream_t stream, unsigned count) {
  const unsigned rows = std::min(count, kMaxCompareRows);
  hipLaunchKernelGGL((compare<OwnerLayout, MateLayout>), dim3(tiles, rows),
                     dim3(kThreads), 0, stream, owners, mates, owner_ids, slot_xor,
                     local_xor, parity, phase, mate_pivot, block_qubits, block_amplitudes,
                     tiles, equal, count);
}

// ---- 非精确实测:多槽批量两遍归约(设备端投影与残差,一次回读) ----
// 每条目 slot_map 三元组 {mate_slot, owner_slot, storage_block}。
// 输出偏移一律以条目序号为基:partial[entry*tiles + tile]、quality[entry],
// 归约 kernel 以 grid.y=entry、blockIdx.x=0 复用 planar_reduction 的
// finish/project 辅助(其内部按 blockIdx.x 写出,此处基址已偏移)。

template<WorkspaceLayout OwnerLayout, WorkspaceLayout MateLayout>
static __global__ void measure_partial(ConstComplexView owners, ConstComplexView mates,
                                       const BlockId* owner_ids, const unsigned* slot_map,
                                       unsigned local_xor, std::uint64_t parity,
                                       unsigned phase, unsigned block_qubits,
                                       unsigned block_amplitudes, unsigned tiles,
                                       Reduction* partials, unsigned count) {
  __shared__ Reduction shared[kThreads];
  const unsigned tile = blockIdx.x;
  const auto tile_amplitudes = (block_amplitudes + tiles - 1) / tiles;
  const auto begin = std::size_t(tile) * tile_amplitudes;
  const auto end = std::min(begin + tile_amplitudes, std::size_t(block_amplitudes));
  for (std::size_t entry = blockIdx.y; entry < count; entry += gridDim.y) {
    const auto mate_slot = slot_map[3 * entry];
    const auto owner_slot = slot_map[3 * entry + 1];
    const auto owner_offset = std::size_t(slot_map[3 * entry + 2]) * block_amplitudes;
    const auto base = std::uint64_t(owner_ids[owner_slot]) << block_qubits;
    const auto mate_base = std::size_t(mate_slot) * block_amplitudes;
    Reduction local{};
    for (std::size_t i = begin + threadIdx.x; i < end; i += kThreads) {
      const auto recon = orbit_reload::detail::rotate(
          load<OwnerLayout>(owners, owner_offset + i), base | i, parity, phase);
      const auto mate = load<MateLayout>(mates, mate_base + (i ^ local_xor));
      if (!isfinite(recon.x) || !isfinite(recon.y) || !isfinite(mate.x) || !isfinite(mate.y)) {
        ++local.flags[0];
        continue;
      }
      const double ar = double(mate.x), ai = double(mate.y);
      const double br = double(recon.x), bi = double(recon.y);
      local.value[0] += ar * ar + ai * ai;
      local.value[1] += br * br + bi * bi;
      local.value[2] += ar * br + ai * bi;
      local.value[3] += ar * bi - ai * br;
      const double re = br - ar, im = bi - ai;
      local.value[4] += re * re + im * im;
    }
    finish_partial(local, shared, partials + entry * tiles);
    __syncthreads();
  }
}

static __global__ void measure_project(const Reduction* partials, unsigned tiles,
                                       QualityReduction* qualities, unsigned count) {
  __shared__ Reduction shared[kThreads];
  for (std::size_t entry = blockIdx.y; entry < count; entry += gridDim.y) {
    project_partials(partials + entry * tiles, tiles, qualities + entry, shared);
    __syncthreads();
  }
}

template<WorkspaceLayout OwnerLayout, WorkspaceLayout MateLayout>
static __global__ void measure_residual(ConstComplexView owners, ConstComplexView mates,
                                        const BlockId* owner_ids, const unsigned* slot_map,
                                        unsigned local_xor, std::uint64_t parity,
                                        unsigned phase, unsigned block_qubits,
                                        unsigned block_amplitudes, unsigned tiles,
                                        const QualityReduction* qualities,
                                        Reduction* partials, unsigned count) {
  __shared__ Reduction shared[kThreads];
  const unsigned tile = blockIdx.x;
  const auto tile_amplitudes = (block_amplitudes + tiles - 1) / tiles;
  const auto begin = std::size_t(tile) * tile_amplitudes;
  const auto end = std::min(begin + tile_amplitudes, std::size_t(block_amplitudes));
  for (std::size_t entry = blockIdx.y; entry < count; entry += gridDim.y) {
    Reduction local{};
    const auto& quality = qualities[entry];
    if (!quality.sums.flags[0]) {
      const auto mate_slot = slot_map[3 * entry];
      const auto owner_slot = slot_map[3 * entry + 1];
      const auto owner_offset = std::size_t(slot_map[3 * entry + 2]) * block_amplitudes;
      const auto base = std::uint64_t(owner_ids[owner_slot]) << block_qubits;
      const auto mate_base = std::size_t(mate_slot) * block_amplitudes;
      const double cr = quality.projection[0];
      const double ci = quality.projection[1];
      for (std::size_t i = begin + threadIdx.x; i < end; i += kThreads) {
        const auto recon = orbit_reload::detail::rotate(
            load<OwnerLayout>(owners, owner_offset + i), base | i, parity, phase);
        const auto mate = load<MateLayout>(mates, mate_base + (i ^ local_xor));
        const double ar = double(mate.x), ai = double(mate.y);
        const double rr = double(recon.x) - (cr * ar - ci * ai);
        const double ri = double(recon.y) - (cr * ai + ci * ar);
        local.value[0] += rr * rr + ri * ri;
        local.value[1] += ar * rr + ai * ri;
        local.value[2] += ar * ri - ai * rr;
      }
    }
    finish_partial(local, shared, partials + entry * tiles);
    __syncthreads();
  }
}

static __global__ void measure_reduce_tail(const Reduction* partials, unsigned tiles,
                                           QualityReduction* qualities, unsigned count) {
  __shared__ Reduction shared[kThreads];
  for (std::size_t entry = blockIdx.y; entry < count; entry += gridDim.y) {
    reduce_final_partials(partials + entry * tiles, tiles, &qualities[entry].tail, shared);
    __syncthreads();
  }
}

}  // namespace

Trial::~Trial() { release(); }

std::size_t Trial::estimate_device_bytes(std::size_t slots,
                                         std::size_t storage_blocks,
                                         std::size_t block_amplitudes) {
  static_cast<void>(checked_block_count(slots));
  static_cast<void>(checked_block_count(storage_blocks));
  return slots * (kMetadataBytesPerBlock + kQualityBytesPerSlot) +
         storage_blocks * block_amplitudes * sizeof(float2);
}

std::size_t Trial::estimate_host_bytes(std::size_t slots,
                                       std::size_t block_amplitudes) {
  return slots * tiles_for(block_amplitudes) * sizeof(unsigned);
}

void Trial::reserve(std::size_t slots, std::size_t storage_blocks,
                    std::size_t block_amplitudes, WorkspaceLayout layout) {
  // Any deferred D2H copy still reading the old buffers must land before
  // ensure_* frees or reallocates them.
  wait_equal();
  if (slots) static_cast<void>(checked_block_count(slots));
  if (storage_blocks) static_cast<void>(checked_block_count(storage_blocks));
  block_amplitudes_ = block_amplitudes;
  layout_ = layout;
  if (slots) ensure_metadata(static_cast<unsigned>(slots));
  if (storage_blocks) ensure_storage(static_cast<unsigned>(storage_blocks));
  if (slots)
    ensure_pinned_equal(slots * tiles_for(block_amplitudes));
}

bool Trial::enabled() const { return group_xor_ != 0 || slot_xor_ != 0; }

bool Trial::is_cross_group_owner(std::uint64_t group) const {
  return group_xor_ && observed_group_==group && !(group & pivot_);
}

bool Trial::mate_slot(unsigned slot) const noexcept {
  if (group_xor_) return true;  // 配对组内每槽都有对应 Owner 槽
  return slot_pivot_ && (slot & slot_pivot_);
}

ComplexView Trial::storage_view(std::size_t block_index) const {
  ComplexView view;
  const auto offset = block_index * block_amplitudes_;
  if (layout_ == WorkspaceLayout::kAoS) {
    view.aos = storage_ + offset;
  } else {
    view.real = reinterpret_cast<float*>(storage_) + offset;
    view.imaginary = reinterpret_cast<float*>(storage_) +
        std::size_t(storage_capacity_) * block_amplitudes_ + offset;
  }
  return view;
}

void Trial::configure(pauli_orbit::Mask mask, std::uint64_t group, unsigned slot, unsigned local,
                      std::uint32_t block_qubits, std::size_t block_amplitudes,
                      WorkspaceLayout layout) {
  // Retire the previous group's deferred comparison before reconfiguring.
  wait_equal();
  mask_ = mask;
  group_xor_ = mask.known ? group : 0;
  slot_xor_ = slot;
  local_xor_ = local;
  block_qubits_ = block_qubits;
  block_amplitudes_ = block_amplitudes;
  layout_ = layout;
  pivot_ = orbit_reload::detail::pivot_for(group_xor_);
  slot_pivot_ = static_cast<unsigned>(orbit_reload::detail::pivot_for(slot_xor_));
  observed_group_ = owner_group_ = kNoGroup;
  owner_ready_ = false;
}

std::size_t Trial::device_bytes() const {
  return capacity_ * (kMetadataBytesPerBlock + kQualityBytesPerSlot) +
         std::size_t(storage_capacity_) * block_amplitudes_ * sizeof(float2);
}

void Trial::observe(std::uint64_t group, const BlockId* ids, unsigned count,
             ConstComplexView amplitudes, WorkspaceLayout layout, hipStream_t stream) {
  observed_group_ = kNoGroup;
  measured_.clear();
  measured_valid_.clear();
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
    if (count > capacity_ || count > storage_capacity_)
      throw std::logic_error("compqsim: orbit alias owner workspace was not reserved");
    owner_group_ = group;
    ids_.assign(ids, ids+count);
    const auto total = std::size_t(count) * block_amplitudes_;
    if (layout == WorkspaceLayout::kAoS) {
      hip_check(hipMemcpyAsync(storage_,amplitudes.aos,total*sizeof(float2),
                               hipMemcpyDeviceToDevice,stream), "stage one orbit owner group");
    } else {
      // 快照与工作区同布局:双平面分别拷贝(解码复用同一存储时视图一致)。
      auto* real_base = reinterpret_cast<float*>(storage_);
      auto* imag_base = real_base + std::size_t(storage_capacity_) * block_amplitudes_;
      hip_check(hipMemcpyAsync(real_base,amplitudes.real,total*sizeof(float),
                               hipMemcpyDeviceToDevice,stream), "stage one orbit owner group real");
      hip_check(hipMemcpyAsync(imag_base,amplitudes.imaginary,total*sizeof(float),
                               hipMemcpyDeviceToDevice,stream), "stage one orbit owner group imaginary");
    }
    hip_check(hipMemcpyAsync(device_ids_,ids_.data(),count*sizeof(BlockId),hipMemcpyHostToDevice,stream),
              "copy orbit owner IDs");
  } else {
    if (!owner_ready_ || owner_group_!=(group^group_xor_) || ids_.size()!=count) return;
    for (unsigned i=0; i<count; ++i)
      if (ids_[i^slot_xor_]!=(ids[i]^block_xor)) return;
    ConstComplexView owners;
    if (layout_ == WorkspaceLayout::kAoS) {
      owners = ConstComplexView{storage_, nullptr, nullptr};
    } else {
      owners = ConstComplexView{nullptr, reinterpret_cast<float*>(storage_),
          reinterpret_cast<float*>(storage_) +
              std::size_t(storage_capacity_) * block_amplitudes_};
    }
    compare_live(owners, amplitudes, count, 0,
                 layout_, layout, stream);
  }
  observed_group_ = group;
}

bool Trial::measure_live(ConstComplexView mates, WorkspaceLayout mate_layout,
                         const std::vector<std::array<unsigned, 3>>& entries,
                         hipStream_t stream) {
  if (entries.empty() || !storage_ || !block_amplitudes_) return false;
  if (entries.size() > capacity_)
    throw std::logic_error("compqsim: orbit alias measure slots were not reserved");
  // measured_ 按 mate 槽全组尺寸(组内分块调用只填本块条目),首调定型。
  if (measured_.empty()) {
    measured_.assign(ids_.size(), compression::BlockQuality{});
    measured_valid_.assign(ids_.size(), 0);
  }
  std::vector<unsigned> flat;
  flat.reserve(entries.size() * 3);
  for (const auto& e : entries) {
    flat.push_back(e[0]);
    flat.push_back(e[1]);
    flat.push_back(e[2]);
  }
  hip_check(hipMemcpyAsync(slot_map_, flat.data(), flat.size() * sizeof(unsigned),
                           hipMemcpyHostToDevice, stream),
            "copy orbit alias measure slots");
  const unsigned tiles = tiles_for(block_amplitudes_);
  const unsigned count = static_cast<unsigned>(entries.size());
  const unsigned tile_rows = std::min(count, kMaxCompareRows);
  const unsigned reduce_rows = std::min(count, kMaxReduceRows);
  auto* partials = static_cast<Reduction*>(partials_);
  auto* qualities = static_cast<QualityReduction*>(qualities_);
  ConstComplexView owners;
  if (layout_ == WorkspaceLayout::kAoS) {
    owners = ConstComplexView{storage_, nullptr, nullptr};
  } else {
    owners = ConstComplexView{nullptr, reinterpret_cast<float*>(storage_),
        reinterpret_cast<float*>(storage_) +
            std::size_t(storage_capacity_) * block_amplitudes_};
  }
  const auto launch = [&](auto owner_tag, auto mate_tag) {
    static constexpr auto OwnerLayout = decltype(owner_tag)::value;
    static constexpr auto MateLayout = decltype(mate_tag)::value;
    hipLaunchKernelGGL((measure_partial<OwnerLayout, MateLayout>), dim3(tiles, tile_rows),
                       dim3(kThreads), 0, stream, owners, mates, device_ids_, slot_map_,
                       local_xor_, mask_.parity, static_cast<unsigned>(mask_.phase),
                       block_qubits_, static_cast<unsigned>(block_amplitudes_), tiles, partials,
                       count);
    hip_check(hipGetLastError(), "measure orbit alias partials");
    hipLaunchKernelGGL(measure_project, dim3(1, reduce_rows), dim3(kThreads), 0, stream,
                       partials, tiles, qualities, count);
    hip_check(hipGetLastError(), "project orbit alias moments");
    hipLaunchKernelGGL((measure_residual<OwnerLayout, MateLayout>), dim3(tiles, tile_rows),
                       dim3(kThreads), 0, stream, owners, mates, device_ids_, slot_map_,
                       local_xor_, mask_.parity, static_cast<unsigned>(mask_.phase),
                       block_qubits_, static_cast<unsigned>(block_amplitudes_), tiles,
                       qualities, partials, count);
    hip_check(hipGetLastError(), "measure orbit alias residuals");
    hipLaunchKernelGGL(measure_reduce_tail, dim3(1, reduce_rows), dim3(kThreads), 0, stream,
                       partials, tiles, qualities, count);
    hip_check(hipGetLastError(), "reduce orbit alias residuals");
  };
  if (layout_ == WorkspaceLayout::kAoS && mate_layout == WorkspaceLayout::kAoS)
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{});
  else if (layout_ == WorkspaceLayout::kAoS)
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{});
  else if (mate_layout == WorkspaceLayout::kAoS)
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{});
  else
    launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{},
           std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{});
  std::vector<QualityReduction> host_qualities(count);
  hip_check(hipMemcpyAsync(host_qualities.data(), qualities,
                           count * sizeof(QualityReduction), hipMemcpyDeviceToHost, stream),
            "read orbit alias measured quality");
  hip_check(hipStreamSynchronize(stream), "wait for orbit alias measured quality");
  for (unsigned i = 0; i < count; ++i) {
    const auto quality = unpack_quality(host_qualities[i]);
    const unsigned slot = entries[i][0];
    if (slot < measured_.size()) {
      measured_[slot] = quality;
      measured_valid_[slot] = quality.moments.nonfinite == 0 ? 1 : 0;
    }
  }
  return true;
}

std::size_t Trial::finish_group(
    std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
    compression::BlockQuality* quality_slice,
    compression::WindowBudgetLedger& ledger,
    const std::vector<char>& owner_alias_by_slot) {
  if (!enabled() || outputs.empty()) return 0;
  wait_equal();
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
  const bool have_measured = measured_valid_.size() == count;
  // 提案生成(收益只在此判断):精确者复用 owner 质量(零 owner 生成 Zero
  // 替换),非精确者用解码后 Owner 实测质量生成 OrbitAlias;无收益跳过。
  // 非精确且 owner 为零时绝不生成 kZero(那将把非零 mate 误标精确零)。
  std::vector<compression::AliasProposal> proposals;
  proposals.reserve(count);
  for (unsigned i=0; i<count; ++i) {
    if (!mate_slot(i)) continue;
    const auto owner=i^slot_xor_;
    if (owner>=count || (within_group && owner==i)) continue;
    if (owner_alias_by_slot.size() == count && owner_alias_by_slot[i]) continue;
    const bool zero=within_group ? outputs[owner].meta.representation==compression::Representation::kZero
                                 : owner_zero_[owner];
    const auto& block=outputs[i];
    const auto previous=compression::exact_packet_bytes(block.meta);
    compression::BlockQuality quality;
    compression::BlockMeta replacement_meta;
    bool use_zero = false;
    if (host_equal_[i]) {
      quality = within_group ? quality_slice[owner] : owner_quality_[owner];
      use_zero = zero;
      replacement_meta.representation = zero ? compression::Representation::kZero
                                             : compression::Representation::kAlias;
    } else if (have_measured && measured_valid_[i]) {
      quality = measured_[i];
      replacement_meta.representation = compression::Representation::kAlias;
    } else {
      continue;
    }
    const auto cost=compression::envelope_header_size(replacement_meta);
    if (previous<=cost) continue;
    compression::AliasProposal proposal;
    proposal.slot = i;
    proposal.quality = quality;
    proposal.saved_bytes = previous - cost;
    if (use_zero) {
      proposal.replacement = compression::ZeroParams{};
    } else {
      proposal.replacement = compression::OrbitAliasParams{ids_[owner],mask_.parity,local_xor_,
                                                          static_cast<std::uint8_t>(mask_.phase)};
    }
    proposals.push_back(std::move(proposal));
  }
  if (!within_group) owner_ready_ = false;
  if (proposals.empty()) return 0;
  return compression::apply_alias_proposals(outputs, quality_slice, proposals, ledger).aliases;
}

void Trial::release() noexcept {
  // Drain any in-flight deferred D2H copy first: it reads equal_ into
  // pinned_tile_equal_, so freeing either buffer before the synchronize
  // would be a DMA use-after-free (e.g. on exception unwinding).
  if (equal_pending_ && equal_stream_)
    static_cast<void>(hipStreamSynchronize(equal_stream_));
  equal_pending_ = false;
  equal_pending_count_ = 0;
  equal_pending_tiles_ = 0;
  equal_stream_ = nullptr;
  if (storage_) static_cast<void>(hipFree(storage_));
  if (device_ids_) static_cast<void>(hipFree(device_ids_));
  if (equal_) static_cast<void>(hipFree(equal_));
  if (partials_) static_cast<void>(hipFree(partials_));
  if (qualities_) static_cast<void>(hipFree(qualities_));
  if (slot_map_) static_cast<void>(hipFree(slot_map_));
  if (pinned_tile_equal_) static_cast<void>(hipHostFree(pinned_tile_equal_));
  storage_ = nullptr;
  device_ids_ = nullptr;
  equal_ = nullptr;
  partials_ = nullptr;
  qualities_ = nullptr;
  slot_map_ = nullptr;
  pinned_tile_equal_ = nullptr;
  pinned_tile_capacity_ = 0;
  capacity_ = storage_capacity_ = 0;
}

void Trial::ensure_pinned_equal(std::size_t entries) {
  if (entries <= pinned_tile_capacity_) return;
  wait_equal();
  if (pinned_tile_equal_) static_cast<void>(hipHostFree(pinned_tile_equal_));
  pinned_tile_equal_ = nullptr;
  pinned_tile_capacity_ = 0;
  hip_check(hipHostMalloc(reinterpret_cast<void**>(&pinned_tile_equal_),
                          entries * sizeof(unsigned), hipHostMallocDefault),
            "allocate pinned orbit comparison flags");
  pinned_tile_capacity_ = entries;
}

void Trial::wait_equal() const {
  if (!equal_pending_) return;
  hip_check(hipStreamSynchronize(equal_stream_), "wait for orbit comparison flags");
  host_equal_.assign(equal_pending_count_, 0);
  for (unsigned slot = 0; slot < equal_pending_count_; ++slot) {
    const auto* flags =
        pinned_tile_equal_ + std::size_t(slot) * equal_pending_tiles_;
    host_equal_[slot] =
        std::all_of(flags, flags + equal_pending_tiles_, [](unsigned flag) { return flag != 0; });
  }
  equal_pending_ = false;
  equal_pending_count_ = 0;
  equal_pending_tiles_ = 0;
  equal_stream_ = nullptr;
}

void Trial::compare_live(ConstComplexView owners, ConstComplexView mates, unsigned count,
                  unsigned mate_pivot, WorkspaceLayout owner_layout,
                  WorkspaceLayout mate_layout, hipStream_t stream) {
  // Materialize any previous deferred comparison before reusing pinned/device
  // flag buffers; within a group no host read happens until finalize.
  wait_equal();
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
  const std::size_t entries = std::size_t(count) * tiles;
  ensure_pinned_equal(entries);
  hip_check(hipMemcpyAsync(pinned_tile_equal_, equal_,
                           entries * sizeof(unsigned), hipMemcpyDeviceToHost, stream),
            "read orbit comparison flags");
  equal_pending_ = true;
  equal_pending_count_ = count;
  equal_pending_tiles_ = tiles;
  equal_stream_ = stream;
}

void Trial::ensure_metadata(unsigned count) {
  if (count<=capacity_) return;
  wait_equal();
  if (device_ids_) static_cast<void>(hipFree(device_ids_));
  if (equal_) static_cast<void>(hipFree(equal_));
  if (partials_) static_cast<void>(hipFree(partials_));
  if (qualities_) static_cast<void>(hipFree(qualities_));
  if (slot_map_) static_cast<void>(hipFree(slot_map_));
  device_ids_=nullptr;
  equal_=nullptr;
  partials_=nullptr;
  qualities_=nullptr;
  slot_map_=nullptr;
  capacity_=0;
  hip_check(hipMalloc(reinterpret_cast<void**>(&device_ids_),count*sizeof(BlockId)),"allocate orbit owner IDs");
  hip_check(hipMalloc(reinterpret_cast<void**>(&equal_),std::size_t(count)*kMaxTiles*sizeof(unsigned)),
            "allocate orbit comparison flags");
  hip_check(hipMalloc(&partials_,std::size_t(count)*kMaxTiles*sizeof(Reduction)),
            "allocate orbit alias measure partials");
  hip_check(hipMalloc(&qualities_,std::size_t(count)*sizeof(QualityReduction)),
            "allocate orbit alias measured quality");
  hip_check(hipMalloc(reinterpret_cast<void**>(&slot_map_),std::size_t(count)*3*sizeof(unsigned)),
            "allocate orbit alias measure slots");
  capacity_ = count;
}

void Trial::ensure_storage(unsigned count) {
  const std::size_t needed_bytes = std::size_t(count) * block_amplitudes_ * sizeof(float2);
  if (count <= storage_capacity_ && needed_bytes <= storage_capacity_bytes_) return;
  wait_equal();
  if (storage_) static_cast<void>(hipFree(storage_));
  storage_ = nullptr;
  storage_capacity_ = 0;
  storage_capacity_bytes_ = 0;
  hip_check(hipMalloc(reinterpret_cast<void**>(&storage_), needed_bytes),
            "allocate orbit alias storage");
  storage_capacity_ = count;
  storage_capacity_bytes_ = needed_bytes;
}

}  // namespace compqsim::backend::hip::orbit_alias
