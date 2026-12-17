#pragma once

#include <climits>
#include <memory>
#include "backend/hip/codec/engine/bit_packets.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/hip/codec/engine/batch_backend.hpp"
#include "backend/hip/codec/engine/dither_grid.hpp"

namespace compqsim::backend::hip::native_real_codec {
namespace pinned = native_codec::bit_packets;
using native_codec::detail::byte;
using native_codec::detail::CS;
using native_codec::detail::TPB;
using native_codec::detail::d_iBIT_4;
using native_codec::detail::d_iRZE_1;

using pinned::Block;
using pinned::Chunk;
using pinned::Kind;
using pinned::native_block;
using pinned::raw_block;
using pinned::zero_block;

constexpr unsigned kChunkScalars = pinned::kChunkScalars;

// Runtime geometry derived from the actual block amplitude count: one
// FP32 scalar per complex amplitude in kChunkScalars-scalar subchunks.
// At 2^16 amplitudes this reproduces the historical 16-subchunk,
// 48-byte-header, 262144-byte layout exactly.
struct Geometry {
  unsigned amplitudes = 0;
  unsigned chunks = 0;
  unsigned block_bytes = 0;
  unsigned header_bytes = 0;
  unsigned stride = 0;
};
__host__ __device__ inline Geometry geometry_for(unsigned amplitudes) {
  Geometry g;
  g.amplitudes = amplitudes;
  g.chunks = amplitudes / kChunkScalars;
  g.block_bytes = amplitudes * sizeof(float);
  g.header_bytes = 16u + 2u * g.chunks;
  g.stride = (g.block_bytes + g.header_bytes + 7u) & ~7u;
  return g;
}

struct DecodeItem {
  const byte* payload;
  Block block;
  float bound;
};

struct RealDecodeItem {
  const byte* packet;
  unsigned length;
  float bound;
  ComplexView output;
};

struct PackRecord {
  Block block;
  unsigned mode_mismatch;
};

__global__ void make_headers(Chunk* chunks, Block* blocks, byte* packets, float bound,
                             const byte* preview_raw_flags, PackRecord* packed, Geometry g) {
  auto* own = chunks + std::size_t(blockIdx.x) * g.chunks;
  auto* packet = packets + std::size_t(blockIdx.x) * g.stride;
  unsigned end = g.header_bytes, nonzero = 0, raw_mismatch = 0;
  for (unsigned i = 0; i < g.chunks; ++i) {
    own[i].offset = end;
    end += own[i].length;
    nonzero |= own[i].nonzero;
    raw_mismatch |= unsigned(own[i].length == CS) !=
        (preview_raw_flags[std::size_t(blockIdx.x) * g.chunks + i] != 0);
  }
  Block block;
  if (!nonzero) {
    block = {0u, zero_block};
  } else if (end + pinned::kParameterBytes >= g.block_bytes) {
    block = {g.block_bytes, raw_block};
  } else {
    block = {end, native_block};
    auto* header = reinterpret_cast<unsigned long long*>(packet);
    header[0] = g.block_bytes;
    header[1] = __float_as_uint(bound);
    auto* directory = reinterpret_cast<unsigned short*>(packet + 16u);
    for (unsigned i = 0; i < g.chunks; ++i) directory[i] = own[i].length;
  }
  blocks[blockIdx.x] = block;
  packed[blockIdx.x] = {block, unsigned(block.kind == native_block && raw_mismatch)};
}

__global__ void compact(const float* original, const byte* scratch, const Chunk* chunks,
                        const Block* blocks, byte* packets, Geometry g) {
  const auto parent = blockIdx.x / g.chunks;
  const auto local = blockIdx.x % g.chunks;
  const auto block = blocks[parent];
  if (block.kind == zero_block) return;
  const auto chunk = chunks[blockIdx.x];
  const auto offset = std::size_t(blockIdx.x) * CS;
  auto* packet = packets + std::size_t(parent) * g.stride;
  const bool raw = block.kind == raw_block;
  const auto* source = raw ? reinterpret_cast<const byte*>(original) : scratch;
  auto* dest = packet + (raw ? local * CS : chunk.offset);
  const auto length = raw ? unsigned(CS) : chunk.length;
  for (unsigned i = threadIdx.x; i < length; i += blockDim.x) dest[i] = source[offset + i];
}

// Real packets use the plain Rice layout and reject predictor metadata.
using native_codec::detail::batch_escape;
using native_codec::detail::batch_extent_mask;
using native_codec::detail::batch_rice_bit;
using native_codec::detail::batch_rice_group;
using native_codec::detail::batch_rice_groups;
using native_codec::detail::batch_rice_directory;
using native_codec::detail::batch_rice_min;
using native_codec::detail::batch_rice_tag;
using native_codec::detail::RiceGroup;
using native_codec::detail::rice_emit_chunk;
using native_codec::detail::rice_group;
using native_codec::detail::rice_group_valid;
using native_codec::detail::rice_layout;
using native_codec::detail::rice_quote_labels;
using native_codec::detail::rice_remainder;
using native_codec::detail::rice_u16;
using native_codec::detail::rice_u32;
using native_codec::detail::rice_wave_prefix;
using native_codec::detail::rice_wave_sum;
static_assert(CS == native_codec::detail::batch_chunk_bytes);

struct RicePlan {
  unsigned k, escapes, unary, wire_offset, scratch_offset;
};

__device__ unsigned rice_chunk_quote(const unsigned* words, RicePlan* plans, unsigned* total) {
  const unsigned group = threadIdx.x / 64;
  const unsigned lane = threadIdx.x & 63u;
  const auto* data = words + group * batch_rice_group + 8 * lane;
  unsigned labels[8];
  unsigned sum = 0, escapes = 0;
  for (unsigned j = 0; j < 8; ++j) {
    const auto word = data[j];
    const bool escaped = word >= batch_escape;
    labels[j] = escaped ? 0 : word;
    sum += labels[j];
    escapes += escaped;
  }
  sum = rice_wave_sum(sum);
  escapes = rice_wave_sum(escapes);
  const auto best = rice_quote_labels(labels, sum);
  if (lane == 0) plans[group] = {best.k, escapes, best.unary, 0, 0};
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned pos = batch_rice_directory, scratch_pos = 0;
    for (int g = 0; g < batch_rice_groups; ++g)
      rice_layout(plans[g], pos, scratch_pos);
    *total = pos;
  }
  __syncthreads();
  return *total;
}

// Validate before emitting any output. Each wave handles a whole Rice group.
// Expanding back to labels before dgrid_value preserves signed shifts, the
// literal-zero sentinel, escaping, and FP32 addition and multiplication.
template<WorkspaceLayout Layout>
__device__ __forceinline__ void store_real_decode(ComplexView destination,unsigned item,float q) {
  store<Layout>(destination,item,make_float2(q,0.f));
}


// For local indices <= 65535 and field keys < 2^31-1, one Mersenne fold
// produces a value below 2p. The FMA yields the RN binary64 quotient:
// (r+.5)/p = base*(1+2^-31+2^-62+...), base=(r+.5)*2^-31.
// The dropped terms are far smaller than the rational's minimum distance to
// any binary64 midpoint. Keep the subtraction of .5 after the rounded FMA.
__device__ inline double fast_real_dither_offset(native_codec::detail::DGrid grid,unsigned local) {
  constexpr unsigned p=0x7fffffffu;
  const auto word=static_cast<unsigned long long>(grid.a)*local+grid.b;
  const unsigned sum=unsigned((word&p)+(word>>31));
  const unsigned r=sum>=p ? sum-p : sum;
  const double base=(double(r)+.5)*0x1p-31;
  const double quotient=__builtin_fma(base,0x1.00000002p-31,base);
  return quotient-.5;
}

__device__ inline float fast_real_dither_value(unsigned word,float step,
                                               native_codec::detail::DGrid grid,unsigned local) {
  if (word>=0x800000u) return __uint_as_float(word);
  if (grid.mixed && !word) return 0.f;
  const unsigned z=word-unsigned(grid.mixed);
  const int k=int(z>>1)^-int(z&1u);
  return float((double(k)-fast_real_dither_offset(grid,local))*double(step));
}

template<WorkspaceLayout Layout>
__device__ void decode_rice_dither(const byte* packet,unsigned size,float step,
    native_codec::detail::DGrid grid,unsigned first,unsigned short* positions,
    unsigned* failures,ComplexView aos) {
  const unsigned group_index=threadIdx.x/64u,lane=threadIdx.x%64u;
  RiceGroup group{};
  bool invalid=!rice_group<false>(packet,size,group_index,group);
  // For exactly 512 delimiters the number of zero bits bounds every gap,
  // independently of remainder words. Keep the full parser for escape groups
  // and wide groups whose quotients need individual range checks.
  const bool validate_during_expand=!invalid && !group.escape_count &&
      8u*group.unary_bytes-batch_rice_group<(batch_escape>>group.k);
  if (!invalid && !lane && !validate_during_expand) invalid=!rice_group_valid(group);
  if (__syncthreads_or(invalid)) {
    if (!threadIdx.x) atomicAdd(failures,1u);
    return;
  }
  positions+=group_index*batch_rice_group;
  unsigned completed=0;
  for (unsigned wave_byte=0;wave_byte<group.unary_bytes;wave_byte+=64u*4u) {
    const auto offset=wave_byte+lane*4u;
    unsigned word=0;
    if (offset+4u<=group.unary_bytes) word=rice_u32(group.unary+offset);
    else for (unsigned i=0;i<4u && offset+i<group.unary_bytes;++i)
      word|=unsigned(group.unary[offset+i])<<(8u*i);
    const auto count=__popc(word);
    const auto prefix=rice_wave_prefix(count,lane);
    unsigned item=completed+prefix-count;
    completed+=__shfl(prefix,63,64);
    // All lanes in the wave have the same total. Reject an overflowing wave
    // batch before any lane can write past its 512 scratch positions.
    if (validate_during_expand && completed>batch_rice_group) break;
    while (word) {
      positions[item++]=8u*offset+__ffs(word)-1u;
      word&=word-1u;
    }
  }
  // The last delimiter must be in the last byte; unused high bits in that
  // byte have already been checked by counting every delimiter.
  if (__syncthreads_or(validate_during_expand &&
          (completed!=batch_rice_group || !group.unary[group.unary_bytes-1u]))) {
    if (!threadIdx.x) atomicAdd(failures,1u);
    return;
  }
  const auto group_first=8u*lane;
  int previous=group_first ? positions[group_first-1u] : -1;
  unsigned labels[8];
  for (unsigned i=0;i<8u;++i) {
    const auto item=group_first+i;
    const int position=positions[item];
    labels[i]=(unsigned(position-previous-1)<<group.k)|rice_remainder(group,item);
    previous=position;
  }
  unsigned left=0,right=group.escape_count;
  while (left<right) {
    const auto middle=(left+right)/2u;
    if (rice_u16(group.escapes+6u*middle)<group_first) left=middle+1u;
    else right=middle;
  }
  for (;left<group.escape_count;++left) {
    const auto* escape=group.escapes+6u*left;
    const auto item=rice_u16(escape);
    if (item>=group_first+8u) break;
    labels[item-group_first]=rice_u32(escape+2u);
  }
  for (unsigned i=0;i<8u;++i) {
    const unsigned item=group_index*batch_rice_group+group_first+i;
    const float q=fast_real_dither_value(labels[i],step,grid,first+item);
    store_real_decode<Layout>(aos,item,q);
  }
}


struct QuotedRicePlan {
  RicePlan groups[batch_rice_groups];
  unsigned bytes;
};

struct RealRicePlanCache {
  QuotedRicePlan mixed, unmixed;
};

__device__ inline void save_real_rice_plan(QuotedRicePlan& slot,const RicePlan* groups,unsigned bytes) {
  const auto lane=threadIdx.x;
  if (lane<batch_rice_groups) slot.groups[lane]=groups[lane];
  if (!lane) slot.bytes=bytes;
}

// The per-subchunk flags and per-block mode byte written by
// measure_real_dither identify exactly the plan that was quoted for these
// words. Stock and Raw keep their existing emitter.
__global__ __launch_bounds__(TPB) void pack_cached_real_rice_chunks(
    const float* input,const unsigned* labels,byte* scratch,Chunk* chunks,
    const byte* selected,const byte* modes,const RealRicePlanCache* cache,Geometry g) {
  __shared__ unsigned long long work[3*(CS/sizeof(unsigned long long))];
  if (!selected[blockIdx.x]) {
    pinned::pack_chunk_body(input,labels,scratch,chunks,work);
    return;
  }
  const auto& options=cache[blockIdx.x];
  const auto& plan=modes[blockIdx.x/g.chunks] ? options.unmixed : options.mixed;
  __shared__ RicePlan groups[batch_rice_groups];
  if (threadIdx.x<batch_rice_groups) groups[threadIdx.x]=plan.groups[threadIdx.x];
  auto* words=reinterpret_cast<unsigned*>(work);
  for (unsigned i=threadIdx.x;i<kChunkScalars;i+=TPB)
    words[i]=labels[std::size_t(blockIdx.x)*kChunkScalars+i];
  __syncthreads();
  rice_emit_chunk<false>(words,groups,words+kChunkScalars,scratch+std::size_t(blockIdx.x)*CS);
  if (!threadIdx.x) chunks[blockIdx.x]={plan.bytes,1u,0u};
}

// Device buffers reserve one block_bytes scratch slice and one stride
// packet slot per parent block, chunks Chunk records and one Block summary.
inline void pack_labels(const float* input, const std::uint32_t* symbols, unsigned blocks,
                        float bound, byte* scratch, Chunk* chunks, Block* results, byte* packets,
                        const byte* preview_raw_flags, PackRecord* packed, hipStream_t stream,
                        const byte* rice_flags, const byte* rice_modes,
                        const RealRicePlanCache* plans, Geometry g) {
  pinned::validate_bound(bound);
  if (!input || !symbols || !blocks || (g.chunks && blocks > UINT_MAX / g.chunks) ||
      !scratch || !chunks || !results || !packets || !preview_raw_flags || !packed)
    throw std::invalid_argument("Real codec needs complete blocks and scratch");
  const auto count = blocks * g.chunks;
  if (!rice_flags || !rice_modes || !plans)
    throw std::invalid_argument("Real codec needs rice flags and cached plans");
  hipLaunchKernelGGL(pack_cached_real_rice_chunks,dim3(count),dim3(TPB),0,stream,
                    input,symbols,scratch,chunks,rice_flags,rice_modes,plans,g);
  hipLaunchKernelGGL(native_real_codec::make_headers, dim3(blocks), dim3(1), 0, stream,
                     chunks, results, packets, bound, preview_raw_flags, packed, g);
  hipLaunchKernelGGL(native_real_codec::compact, dim3(count), dim3(256), 0, stream,
                     input, scratch, chunks, results, packets, g);
  pinned::check(hipGetLastError());
}

__device__ inline unsigned long long read_word(const byte* p, unsigned width) {
  unsigned long long word = 0;
  for (unsigned i = 0; i < width; ++i) word |= static_cast<unsigned long long>(p[i]) << (8u * i);
  return word;
}

// Per-packet directory parse results shared by every subchunk decode block.
// Parsing the directory once per packet (parse_real_packets) replaces the
// former per-subchunk rescan, whose cost grew quadratically with the
// subchunk count (65536 subchunks at b=28).
// Plain aggregates: HIP does not support initializing __shared__ objects,
// so no default member initializers here.
struct ChunkInfo {
  unsigned start, size, rice;
};
struct PacketInfo {
  unsigned valid, grid_a, grid_b, zero_component, grid_on, grid_mixed;
};

// One block per packet; the block's threads cooperatively validate every
// directory entry and prefix-sum the chunk starts (segment scan: each
// thread owns one contiguous segment, thread 0 scans the segment sums).
template<WorkspaceLayout Layout>
__global__ __launch_bounds__(TPB) void parse_real_packets(const RealDecodeItem* real_items,
                                                          ChunkInfo* chunks_out,
                                                          PacketInfo* infos, Geometry g) {
  __shared__ unsigned seg_sums[TPB];
  __shared__ unsigned seg_offsets[TPB];
  __shared__ unsigned seg_valid[TPB];
  __shared__ unsigned seg_rice[TPB];
  __shared__ unsigned shared_valid, shared_tagged;
  __shared__ PacketInfo shared_info;
  const auto parent = blockIdx.x;
  const auto real = real_items[parent];
  const auto* packet = real.packet;
  const bool raw = real.length == g.block_bytes;
  if (!threadIdx.x) {
    PacketInfo info{};
    bool valid = Layout == WorkspaceLayout::kAoS ? real.output.aos != nullptr
                                                 : real.output.real && real.output.imaginary;
    bool tagged = false;
    if (raw) {
      valid &= packet && real.length == g.block_bytes;
    } else {
      valid &= packet && real.length > g.header_bytes && real.length < g.block_bytes &&
               real.bound >= FLT_MIN && real.bound <= FLT_MAX / 2.f;
      if (valid) {
        const auto marker = read_word(packet, 4);
        const auto grid = native_codec::detail::dgrid_read(packet);
        info = {0u, grid.a, grid.b, grid.zero_component, grid.on ? 1u : 0u,
                grid.mixed ? 1u : 0u};
        if (grid.on) {
          // Same masked rule as the host validators: the header carries
          // only the low 28 bits of the raw extent.
          valid = (marker & native_codec::detail::dgrid_bytes_mask) ==
                      (g.block_bytes & native_codec::detail::dgrid_bytes_mask) &&
                  (marker & native_codec::detail::dgrid_on) != 0 &&
                  grid.a < 2147483647u && grid.b < 2147483647u &&
                  read_word(packet + 8u, 4) == __float_as_uint(real.bound);
          tagged = (read_word(packet + 12u, 4) >> 31u) != 0u;
        } else {
          valid = read_word(packet, 8) == g.block_bytes &&
                  read_word(packet + 8u, 8) == __float_as_uint(real.bound);
        }
      } else if (packet && real.length >= 16u) {
        const auto grid = native_codec::detail::dgrid_read(packet);
        info = {0u, grid.a, grid.b, grid.zero_component, grid.on ? 1u : 0u,
                grid.mixed ? 1u : 0u};
      }
    }
    info.valid = valid ? 1u : 0u;
    shared_info = info;
    shared_valid = valid ? 1u : 0u;
    shared_tagged = tagged ? 1u : 0u;
  }
  __syncthreads();
  auto* base = chunks_out + std::size_t(parent) * g.chunks;
  if (raw) {
    for (unsigned i = threadIdx.x; i < g.chunks; i += TPB)
      base[i] = {i * CS, CS, 0u};
    if (!threadIdx.x) infos[parent] = shared_info;
    return;
  }
  if (!shared_valid) {
    if (!threadIdx.x) infos[parent] = shared_info;
    return;
  }
  const unsigned seg = (g.chunks + TPB - 1) / TPB;
  const unsigned begin = threadIdx.x * seg;
  const unsigned end = begin + seg < g.chunks ? begin + seg : g.chunks;
  unsigned sum = 0, valid = 1, any_rice = 0;
  for (unsigned i = begin; i < end; ++i) {
    const auto entry = unsigned(read_word(packet + 16u + 2u * i, 2));
    const auto length = entry & batch_extent_mask;
    const bool coded_rice = (entry & batch_rice_bit) != 0u;
    const bool entry_valid = length >= 2u && length <= CS &&
                             (!coded_rice || (shared_tagged && length >= batch_rice_min &&
                                              length < CS));
    valid &= entry_valid ? 1u : 0u;
    any_rice |= coded_rice ? 1u : 0u;
    base[i] = {0u, length, coded_rice ? 1u : 0u};
    sum += length;
  }
  seg_sums[threadIdx.x] = sum;
  seg_valid[threadIdx.x] = valid;
  seg_rice[threadIdx.x] = any_rice;
  __syncthreads();
  if (!threadIdx.x) {
    unsigned running = g.header_bytes, all_valid = shared_valid, has_rice = 0;
    for (unsigned t = 0; t < TPB; ++t) {
      seg_offsets[t] = running;
      running += seg_sums[t];
      all_valid &= seg_valid[t];
      has_rice |= seg_rice[t];
    }
    shared_valid = all_valid && running == real.length &&
                           (shared_tagged != 0) == (has_rice != 0)
                       ? 1u
                       : 0u;
  }
  __syncthreads();
  unsigned running = seg_offsets[threadIdx.x];
  for (unsigned i = begin; i < end; ++i) {
    base[i].start = running;
    running += base[i].size;
  }
  if (!threadIdx.x) {
    shared_info.valid = shared_valid;
    infos[parent] = shared_info;
  }
}

template<WorkspaceLayout Layout>
__global__ __launch_bounds__(TPB) void decode_chunks(const RealDecodeItem* real_items,
                                                     const ChunkInfo* chunk_infos,
                                                     const PacketInfo* packet_infos,
                                                    unsigned* failures, Geometry g) {
  __shared__ unsigned long long work[3 * (CS / sizeof(unsigned long long))];
  auto* in = reinterpret_cast<byte*>(work);
  auto* out = in + CS;
  auto* temp = out + CS;
  const auto local = blockIdx.x % g.chunks;
  const auto parent=blockIdx.x/g.chunks;
  const auto real=real_items[parent];
  DecodeItem item{real.packet,{real.length,raw_block},real.bound};
  ComplexView destination=real.output;
  const auto* packet = item.payload;
  // The directory was parsed once per packet by parse_real_packets; this
  // block only reads its own chunk record and the packet verdict.
  __shared__ unsigned shared_start, shared_size;
  __shared__ bool shared_rice, shared_valid;
  __shared__ unsigned shared_grid_a, shared_grid_b, shared_zero_component;
  __shared__ bool shared_grid_on, shared_grid_mixed;
  unsigned start = 0, size = 0;
  native_codec::detail::DGrid grid{};
  bool rice = false;
  if (!threadIdx.x) {
    const auto info = packet_infos[parent];
    const auto chunk = chunk_infos[std::size_t(parent) * g.chunks + local];
    start = chunk.start;
    size = chunk.size;
    rice = chunk.rice != 0;
    grid = {info.grid_a, info.grid_b, info.grid_on != 0, info.grid_mixed != 0,
            info.zero_component};
    shared_start = start;
    shared_size = size;
    shared_rice = rice;
    shared_valid = info.valid != 0;
    shared_grid_a = grid.a;
    shared_grid_b = grid.b;
    shared_grid_on = grid.on;
    shared_grid_mixed = grid.mixed;
    shared_zero_component = grid.zero_component;
  }
  __syncthreads();
  start = shared_start;
  size = shared_size;
  rice = shared_rice;
  grid = {shared_grid_a, shared_grid_b, shared_grid_on, shared_grid_mixed,
          shared_zero_component};
  if (!shared_valid) {
    if (!threadIdx.x) atomicAdd(failures, 1u);
    return;
  }

  destination = offset_view(destination, std::size_t(local) * kChunkScalars);
  if (rice) {
    decode_rice_dither<Layout>(packet+start,size,2.f*item.bound,grid,local*kChunkScalars,
        reinterpret_cast<unsigned short*>(work),failures,destination);
    return;
  }
  const bool coded = size && size < CS;
  if (coded) {
    if ((unsigned(packet[start + size - 1u]) << 8u |
         unsigned(packet[start + size - 2u])) != CS) {
      if (!threadIdx.x) atomicAdd(failures, 1u);
      return;
    }
    for (unsigned i = threadIdx.x; i < size; i += TPB) in[i] = packet[start + i];
    __syncthreads();
    int extent = size;
    d_iRZE_1(extent, in, out, temp);
    __syncthreads();
    if (extent == CS) d_iBIT_4(extent, out, in);
    __syncthreads();
    if (extent != CS) {
      if (!threadIdx.x) atomicAdd(failures, 1u);
      return;
    }
  }
  const auto* symbols = reinterpret_cast<const std::uint32_t*>(in);
  for (unsigned i=threadIdx.x;i<kChunkScalars;i+=TPB) {
    float q=0.f;
    if (coded) q=grid.on
        ? fast_real_dither_value(symbols[i],2.f*item.bound,grid,local*kChunkScalars+i)
        : pinned::decode_label(symbols[i],item.bound);
    else if (size) q=__uint_as_float(
        static_cast<unsigned>(read_word(packet+start+sizeof(float)*i,sizeof(float))));
    store_real_decode<Layout>(destination,i,q);
  }
}

// The caller checks the common failure counter before any gates use the window.
// A rejected chunk does not load beyond its structural extent or publish its
// own values. Other chunks may finish before the caller reports the failure.
inline void decode_real_aos(const RealDecodeItem* items,unsigned count,unsigned* failures,
                            hipStream_t stream, Geometry g, WorkspaceLayout layout,
                            ChunkInfo* chunk_scratch = nullptr,
                            PacketInfo* packet_scratch = nullptr) {
  if (!count) return;
  if (!items || !failures || !g.chunks || count>UINT_MAX/g.chunks)
    throw std::invalid_argument("Real codec needs device decode items and a failure counter");
  // Persistent caller-owned scratch (Workspace) avoids a per-call allocation;
  // the fallback keeps the historical entry point working standalone.
  std::unique_ptr<pinned::Device<ChunkInfo>> chunk_fallback;
  std::unique_ptr<pinned::Device<PacketInfo>> packet_fallback;
  if (!chunk_scratch || !packet_scratch) {
    chunk_fallback = std::make_unique<pinned::Device<ChunkInfo>>(std::size_t(count) * g.chunks);
    packet_fallback = std::make_unique<pinned::Device<PacketInfo>>(count);
    chunk_scratch = chunk_fallback->data;
    packet_scratch = packet_fallback->data;
  }
  const auto launch = [&](auto layout_tag) {
    constexpr auto layout_value = decltype(layout_tag)::value;
    hipLaunchKernelGGL((native_real_codec::parse_real_packets<layout_value>),
                       dim3(count),dim3(TPB),0,stream,items,chunk_scratch,packet_scratch,g);
    pinned::check(hipGetLastError());
    hipLaunchKernelGGL((native_real_codec::decode_chunks<layout_value>),
                       dim3(count*g.chunks),dim3(TPB),0,stream,items,chunk_scratch,
                       packet_scratch,failures,g);
    pinned::check(hipGetLastError());
  };
  if (layout == WorkspaceLayout::kAoS) launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kAoS>{});
  else launch(std::integral_constant<WorkspaceLayout, WorkspaceLayout::kSoA>{});
  if (packet_fallback) pinned::check(hipStreamSynchronize(stream));
}

}  // namespace compqsim::backend::hip::native_real_codec
