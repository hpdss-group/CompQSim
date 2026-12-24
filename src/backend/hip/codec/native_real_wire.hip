#include "backend/hip/codec/native_structure_codec_internal.hpp"
#include "backend/hip/codec/native_bit_rate.hpp"
#include "backend/hip/codec/native_real_codec.hpp"
#include "backend/hip/codec/engine/dither_entropy.hpp"
#include "compression/envelope_format.hpp"
#include "compression/native_real_wire.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <sys/random.h>

namespace compqsim::backend::hip::native_structure_detail {
namespace {
namespace real = native_real_codec;
namespace pinned = native_codec::bit_packets;
using native_codec::detail::byte;
using native_codec::detail::CS;
using native_codec::detail::TPB;
using Reload = real::RealDecodeItem;

// Quantize and accumulate quality in one pass. The wire convention
// (with or without an explicit zero label) never changes the reconstruction.
namespace real_wire_impl {
using namespace native_structure_detail::real_codec;
namespace wire = compression::real_wire;
namespace codec = native_codec::detail;

struct ChunkQuote {
  unsigned short bytes, stock, dense;
  bool live, dense_rice;
};
static_assert(sizeof(ChunkQuote) == 8 && CS < (1u << 16));

constexpr unsigned waves_per_chunk = TPB / 32;
static_assert(TPB % 32 == 0);

__device__ inline double4 sum_real(double4 s) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    s.x += __shfl_down(s.x, d, 32);
    s.y += __shfl_down(s.y, d, 32);
    s.z += __shfl_down(s.z, d, 32);
    s.w += __shfl_down(s.w, d, 32);
  }
  return s;
}

static __global__ __launch_bounds__(TPB) void gather_real_dither(
    const float2* source, unsigned* labels, float bound,
    ChunkQuote* quote, codec::DGrid grid, real::RealRicePlanCache* cache, double4* partials) {
  __shared__ unsigned scratch[native_bit_rate::kQuoteScratchWords];
  __shared__ unsigned symbols[real::kChunkScalars];
  const auto first = std::size_t(blockIdx.x) * real::kChunkScalars;
  unsigned live = 0, has_zero = 0;
  double4 m{};
  for (unsigned i = threadIdx.x; i < real::kChunkScalars; i += TPB) {
    const float x = source[first + i].x;
    float y;
    const unsigned j = unsigned(first + i);
    const auto word = codec::dgrid_quantize(x, 2.f * bound, grid, j, codec::dgrid_offset(grid, j), &y);
    const double a = x, b = y, e = a - b;
    m.x += a * a;
    m.y += b * b;
    m.z += a * b;
    m.w += e * e;
    symbols[i] = word;
    labels[first + i] = word;
    live |= word;
    has_zero |= unsigned(x == 0.f || word == 0u);
  }
  // Mixed and dense label conventions reconstruct the same y. Raw chunks
  // disqualify the entire candidate, so their preview is never committed.
  m = sum_real(m);
  if (!(threadIdx.x & 31)) partials[std::size_t(blockIdx.x) * waves_per_chunk + threadIdx.x / 32] = m;
  if (!__syncthreads_or(live != 0u)) {
    if (!threadIdx.x) quote[blockIdx.x] = {2, 2, 0, false, false};
    return;
  }
  const auto stock = native_bit_rate::quote_label_bytes(symbols, scratch);
  const bool dense = !__syncthreads_or(has_zero != 0u);
  if (stock == CS) {
    if (!threadIdx.x) quote[blockIdx.x] = {CS, CS, 0, true, false};
    return;
  }

  __shared__ real::RicePlan plans[real::batch_rice_groups];
  __shared__ unsigned extent;
  const unsigned mixed_rice = stock > real::batch_rice_min
      ? real::rice_chunk_quote(symbols, plans, &extent) : stock;
  const unsigned mixed = min(stock, mixed_rice);
  if (mixed_rice < stock) real::save_real_rice_plan(cache[blockIdx.x].mixed, plans, mixed_rice);
  unsigned unmixed = 0;
  bool unmixed_rice = false;
  if (dense) {
    for (unsigned i = threadIdx.x; i < real::kChunkScalars; i += TPB)
      symbols[i] = pinned::stored_label(symbols[i], true);
    __syncthreads();
    const auto unmixed_stock = native_bit_rate::quote_label_bytes(symbols, scratch);
    const auto alternate_rice = unmixed_stock > real::batch_rice_min
        ? real::rice_chunk_quote(symbols, plans, &extent) : unmixed_stock;
    unmixed_rice = alternate_rice < unmixed_stock;
    unmixed = min(unmixed_stock, alternate_rice);
    if (unmixed >= CS) { unmixed = 0; unmixed_rice = false; }
    if (unmixed_rice) real::save_real_rice_plan(cache[blockIdx.x].unmixed, plans, alternate_rice);
  }
  if (!threadIdx.x) {
    quote[blockIdx.x] = {static_cast<unsigned short>(mixed), static_cast<unsigned short>(stock),
                         static_cast<unsigned short>(unmixed), true, unmixed_rice};
  }
}

using RealPreviewRecord = real::PackRecord;

// One wave reduces the quality moments and fixes both the packet directory
// and the final output address for every subchunk before encoding starts.
static __global__ void layout_real_dither(
    const ChunkQuote* quote, real::Chunk* chunks, RealPreviewRecord* output,
    byte* rice_flags, byte* rice_modes, const double4* partials, byte* packets,
    float bound, codec::DGrid grid, real::Geometry g) {
  const unsigned block = blockIdx.x;
  const std::size_t parts = std::size_t(g.chunks) * waves_per_chunk;
  double4 m{};
  for (std::size_t i = threadIdx.x; i < parts; i += 32) {
    const auto v = partials[std::size_t(block) * parts + i];
    m.x += v.x;
    m.y += v.y;
    m.z += v.z;
    m.w += v.w;
  }
  m = sum_real(m);
  if (threadIdx.x) return;
  const std::size_t first = std::size_t(block) * g.chunks;
  const auto* rows = quote + first;
  unsigned stock_extent = g.header_bytes;
  unsigned mixed_extent = stock_extent, dense_extent = stock_extent;
  bool dense = true, live = false, raw = false;
  for (unsigned i = 0; i < g.chunks; ++i) {
    const auto row = rows[i];
    stock_extent += row.stock;
    mixed_extent += row.bytes;
    dense_extent += row.dense;
    dense &= row.dense != 0u;
    raw |= row.bytes == CS;
    live |= row.live;
  }

  // Preserve the original eligibility rule. A Raw chunk or a whole
  // block that does not fit falls through to the general codec.
  if (!live || raw || stock_extent + pinned::kParameterBytes >= g.block_bytes) {
    rice_modes[block] = 0;
    output[block] = {m.x, m.y, m.z, m.w, {0u, live ? real::raw_block : real::zero_block}, 0u};
    return;
  }
  dense &= dense_extent < mixed_extent;
  rice_modes[block] = static_cast<byte>(dense);
  auto* packet = packets + std::size_t(block) * g.stride;
  auto* header = reinterpret_cast<unsigned*>(packet);
  // Low 28 bits carry raw_bytes; bits 28..31 carry dither flags (supports b=12..28).
  header[0] = (g.block_bytes & codec::dgrid_bytes_mask) | codec::dgrid_on |
              (dense ? 0u : codec::dgrid_mixed);
  header[1] = grid.a;
  header[2] = __float_as_uint(bound);
  header[3] = codec::dgrid_mod(
      static_cast<unsigned long long>(grid.a) * block * g.amplitudes + grid.b);
  auto* directory = reinterpret_cast<unsigned short*>(header + 4);
  unsigned end = g.header_bytes;
  bool any_rice = false;
  for (unsigned i = 0; i < g.chunks; ++i) {
    const auto row = rows[i];
    const unsigned length = dense ? row.dense : row.bytes;
    const bool use_rice = dense ? row.dense_rice : (row.bytes < row.stock);
    rice_flags[first + i] = static_cast<byte>(use_rice);
    any_rice |= use_rice;
    directory[i] = static_cast<unsigned short>(length | (use_rice ? real::batch_rice_bit : 0u));
    chunks[first + i] = {length, end};
    end += length;
  }
  if (any_rice) header[3] |= 0x80000000u;
  output[block] = {m.x, m.y, m.z, m.w, {end, real::native_block}, 0u};
}

struct RealPreviewReadback {
  pinned::Device<RealPreviewRecord> device;
  void* host = nullptr;

  explicit RealPreviewReadback(std::size_t count) : device(count) {
    pinned::check(hipHostMalloc(&host, count * sizeof(RealPreviewRecord), hipHostMallocDefault));
  }
  ~RealPreviewReadback() { if (host) (void)hipHostFree(host); }
  RealPreviewReadback(const RealPreviewReadback&) = delete;
  RealPreviewReadback& operator=(const RealPreviewReadback&) = delete;
};

struct EncodeWorkspace {
  EncodeWorkspace(std::size_t count, bool dither_key_replay, unsigned amplitudes)
      : g_(real::geometry_for(amplitudes)),
        labels(count * g_.amplitudes), chunks(count * g_.chunks),
        partials(count * g_.chunks * waves_per_chunk), nested(count * g_.stride),
        quotes(count * g_.chunks), rice_flags(count * g_.chunks), rice_modes(count),
        rice_plans(count * g_.chunks), preview(count),
        replay_enabled(dither_key_replay) {}

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes) {
    const auto g = real::geometry_for(amplitudes);
    return count * (std::uint64_t(g.amplitudes) * sizeof(unsigned) +
        std::uint64_t(g.chunks) * sizeof(real::Chunk) +
        std::uint64_t(g.chunks) * waves_per_chunk * sizeof(double4) +
        g.stride + std::uint64_t(g.chunks) * sizeof(ChunkQuote) +
        std::uint64_t(g.chunks) * sizeof(byte) + sizeof(byte) +
        std::uint64_t(g.chunks) * sizeof(real::RealRicePlanCache) +
        sizeof(RealPreviewRecord));
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(EncodeWorkspace) + count * sizeof(RealPreviewRecord);
  }

  const real::Geometry g_;
  pinned::Device<unsigned> labels;
  pinned::Device<real::Chunk> chunks;
  pinned::Device<double4> partials;
  pinned::Device<byte> nested;
  pinned::Device<ChunkQuote> quotes;
  pinned::Device<byte> rice_flags;
  pinned::Device<byte> rice_modes;
  pinned::Device<real::RealRicePlanCache> rice_plans;
  RealPreviewReadback preview;
  bool replay_enabled = false;
  std::uint64_t replay_position = 0;
};

struct Workspace {
  Workspace(std::size_t count, hipStream_t stream, bool dither_key_replay,
            unsigned amplitudes, WorkspaceLayout layout)
      : queue(stream), layout_(layout), reload(count), failures(1),
        host_reload(count),
        encoder(std::make_unique<EncodeWorkspace>(count, dither_key_replay, amplitudes)),
        decode_chunks(count * (amplitudes / real::kChunkScalars)), decode_packets(count) {}

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes) {
    return count * sizeof(Reload) +
        count * std::uint64_t(amplitudes / real::kChunkScalars) * sizeof(real::ChunkInfo) +
        count * sizeof(real::PacketInfo) + sizeof(unsigned) +
        EncodeWorkspace::device_bytes(count, amplitudes);
  }
  static std::uint64_t host_bytes(std::size_t count, unsigned amplitudes) {
    (void)amplitudes;
    return count * sizeof(Reload) + EncodeWorkspace::host_bytes(count);
  }

  template<class T> void get(T* host, const T* device, std::size_t n) const {
    pinned::check(hipMemcpyAsync(host, device, n * sizeof(T), hipMemcpyDeviceToHost, queue));
  }
  void wait() const { pinned::check(hipStreamSynchronize(queue)); }

  hipStream_t queue;
  WorkspaceLayout layout_;
  pinned::Device<Reload> reload;
  pinned::Device<unsigned> failures;
  std::vector<Reload> host_reload;
  std::unique_ptr<EncodeWorkspace> encoder;
  pinned::Device<real::ChunkInfo> decode_chunks;
  pinned::Device<real::PacketInfo> decode_packets;
};

inline unsigned real_dither_key(EncodeWorkspace& workspace) {
  // 系统熵与重放序列统一在 engine/dither_entropy.hpp(与 Quantized 路径同式)。
  if (workspace.replay_enabled) {
    return codec::replay_dither_key(workspace.replay_position);
  }
  return codec::draw_dither_key();
}

// packet_base offsets only the persistent nested packet slots (and the
// results' payload pointers): scratch/workspace indexing stays run-local,
// so consecutive runs of a mixed window pack side by side in one buffer.
bool encode(Workspace& workspace, const float2* source, unsigned blocks,
            const Initial& observed, NativeStructureCodec::Offer offer,
            PlanarEncodeResult* results, unsigned packet_base = 0) {
  auto& p = *workspace.encoder;
  const auto queue = workspace.queue;
  if (observed.imaginary_bits || !(observed.n > 0.) || !std::isfinite(observed.n)) return false;
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  const double real_budget = real_nominal_allowance(offer, observed.n);
  if (!(real_budget > 0.) || !observed.active) return false;
  const auto& g = p.g_;
  const auto scalars = std::size_t(blocks) * g.amplitudes;
  float bound = 0.f;
  // Admission may fail before entropy is read. Let the unchanged Generic
  // path nominate its own grid and apply its normal local quality fallback.
  if (scalars >= 2147483647u || !real_dither_pitch(observed.n, observed.active, offer, bound))
    return false;
  const codec::DGrid grid{real_dither_key(p), real_dither_key(p), true, true};
  auto& readback = p.preview;
  const auto chunks = blocks * g.chunks;
  auto* packet_base_ptr = p.nested.data + std::size_t(packet_base) * g.stride;
  hipLaunchKernelGGL(gather_real_dither, dim3(chunks), dim3(TPB), 0, queue,
                     source, p.labels.data, bound, p.quotes.data, grid,
                     p.rice_plans.data, p.partials.data);
  pinned::check(hipGetLastError());
  hipLaunchKernelGGL(layout_real_dither, dim3(blocks), dim3(32), 0, queue,
                     p.quotes.data, p.chunks.data, readback.device.data,
                     p.rice_flags.data, p.rice_modes.data, p.partials.data,
                     packet_base_ptr, bound, grid, g);
  pinned::check(hipGetLastError());
  hipLaunchKernelGGL(real::pack_real_chunks, dim3(chunks), dim3(TPB), 0, queue,
                     p.labels.data, packet_base_ptr, p.chunks.data, readback.device.data,
                     p.rice_flags.data, p.rice_modes.data, p.rice_plans.data, g);
  pinned::check(hipGetLastError());

  // Single host sync for the entire Real encode run.
  auto* host = static_cast<RealPreviewRecord*>(readback.host);
  workspace.get(host, readback.device.data, blocks);
  workspace.wait();
  const auto moments = [](const RealPreviewRecord& row) -> Initial {
    return {row.n, {row.q, row.mr, 0., row.error}, 0, 0};
  };
  Initial total{};
  bool has_raw = false;
  for (unsigned i = 0; i < blocks; ++i) {
    const auto& row = host[i];
    if (row.mismatch) throw std::runtime_error("compqsim: real byte quote disagrees with packet");
    total = add(total, moments(row));
    has_raw |= row.size.kind == real::raw_block;
  }
  if (has_raw || !real_accepts(total, offer)) return false;

  const auto duration = elapsed();
  for (unsigned i = 0; i < blocks; ++i) {
    const auto size = host[i].size;
    auto& out = results[i];
    out = {};
    out.meta.amplitude_count = g.amplitudes;
    if (size.kind == real::zero_block) {
      out.meta.representation = compqsim::compression::Representation::kZero;
      out.meta.params = compression::ZeroParams{};
    } else {
      out.meta.representation = compqsim::compression::Representation::kReal;
      out.meta.payload_len = size.stored;
      out.meta.params = compression::RealParams{double(bound)};
      out.device_payload = p.nested.data + std::size_t(packet_base + i) * g.stride;
      out.stats.native_compress_calls = 1;
      out.stats.native_streams = 1;
    }
    out.quality = quality(moments(host[i]));
    out.stats.prepared_quality = true;
    out.stats.compress_ms = i ? 0. : duration;
  }
  return true;
}

void enqueue_real(Workspace& p, const NativeDecodeItem* items, unsigned count,
                  unsigned* failures, hipStream_t queue) {
  const auto& g = p.encoder->g_;
  if (!count || count > codec::batch_max_packets || p.layout_ != WorkspaceLayout::kAoS ||
      !g.chunks)
    throw std::invalid_argument("compqsim: invalid resident real reload batch");
  real::RealBatch batch{};
  for (unsigned i = 0; i < count; ++i) {
    const auto& item = items[i];
    if (!compression::is_real_representation(item.meta->representation) || !item.output.aos ||
        item.meta->amplitude_count != g.amplitudes)
      throw std::invalid_argument("compqsim: invalid real-only reload batch");
    if (item.meta->payload_len < wire::minimum_bytes_for(g.amplitudes))
      throw std::invalid_argument("compqsim: truncated real-only reload packet");
    batch.items[i] = {static_cast<const byte*>(item.device_payload), item.meta->payload_len,
                      float(std::get<compression::RealParams>(item.meta->params).error_bound),
                      item.output};
  }
  real::decode_real_resident(batch, count, failures, queue, g);
}

void decode(Workspace& p, const NativeDecodeItem* items, unsigned count) {
  const auto queue = p.queue;
  auto* descriptors = p.host_reload.data();
  const auto& g = p.encoder->g_;
  for (unsigned i = 0; i < count; ++i) {
    const auto& item = items[i];
    const bool valid_output = p.layout_ == WorkspaceLayout::kAoS
        ? item.output.aos != nullptr
        : item.output.real && item.output.imaginary;
    if (!compression::is_real_representation(item.meta->representation) || !valid_output ||
        item.meta->amplitude_count != g.amplitudes)
      throw std::invalid_argument("compqsim: invalid real-only reload batch");
    if (item.meta->payload_len < wire::minimum_bytes_for(g.amplitudes))
      throw std::invalid_argument("compqsim: truncated real-only reload packet");
    descriptors[i] = {static_cast<const byte*>(item.device_payload), item.meta->payload_len,
        float(std::get<compression::RealParams>(item.meta->params).error_bound), item.output};
  }
  pinned::check(hipMemsetAsync(p.failures.data, 0, sizeof(unsigned), queue));
  if (count == 1 && p.layout_ == WorkspaceLayout::kAoS && g.amplitudes == (1u << 16)) {
    // Reuse the b=16 resident decoder for single-block queries. A by-value
    // descriptor avoids a separate upload and directory parsing launch.
    real::RealBatch batch{};
    batch.items[0] = descriptors[0];
    real::decode_real_resident(batch, count, p.failures.data, queue, g);
  } else {
    pinned::check(hipMemcpyAsync(p.reload.data, descriptors, count * sizeof(Reload),
                                hipMemcpyHostToDevice, queue));
    real::decode_real_aos(p.reload.data, count, p.failures.data, queue, g, p.layout_,
                          p.decode_chunks.data, p.decode_packets.data);
  }
  unsigned failures = 0;
  pinned::check(hipMemcpyAsync(&failures, p.failures.data,
                              sizeof(unsigned), hipMemcpyDeviceToHost, queue));
  pinned::check(hipStreamSynchronize(queue));
  if (failures) throw std::runtime_error("compqsim: real-only packet failed normal reload");
}

}  // namespace real_wire_impl

}  // namespace

struct RealWireWorkspaceBox::Impl : real_wire_impl::Workspace {
  using real_wire_impl::Workspace::Workspace;
};

RealWireWorkspaceBox::RealWireWorkspaceBox(std::size_t count, hipStream_t queue,
                                           bool dither_key_replay, unsigned amplitudes,
                                           WorkspaceLayout layout)
    : impl_(std::make_unique<Impl>(count, queue, dither_key_replay, amplitudes, layout)) {}
RealWireWorkspaceBox::~RealWireWorkspaceBox() = default;

std::uint64_t RealWireWorkspaceBox::device_bytes(std::size_t count, unsigned amplitudes) {
  return real_wire_impl::Workspace::device_bytes(count, amplitudes);
}
std::uint64_t RealWireWorkspaceBox::host_bytes(std::size_t count, unsigned amplitudes) {
  return real_wire_impl::Workspace::host_bytes(count, amplitudes);
}
hipStream_t RealWireWorkspaceBox::queue() const noexcept { return impl_->queue; }
bool RealWireWorkspaceBox::encode(const float2* source, unsigned blocks,
                                  const Initial& observed,
                                  NativeStructureCodec::Offer offer,
                                  PlanarEncodeResult* out, unsigned first_block) {
  return real_wire_impl::encode(*impl_, source, blocks, observed, offer, out, first_block);
}
void RealWireWorkspaceBox::enqueue_real(const NativeDecodeItem* items, unsigned count,
                                        unsigned* failures, hipStream_t queue) {
  real_wire_impl::enqueue_real(*impl_, items, count, failures, queue);
}
void RealWireWorkspaceBox::decode(const NativeDecodeItem* items, unsigned count) {
  real_wire_impl::decode(*impl_, items, count);
}

}  // namespace compqsim::backend::hip::native_structure_detail
