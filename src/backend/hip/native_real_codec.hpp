#pragma once

#include <cstdio>
#include <cstdlib>
#include "backend/hip/native_codec/bit_packets.hpp"
#include "backend/hip/native_codec/batch_backend.hpp"
#include "backend/hip/native_codec/dither_grid.hpp"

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
constexpr unsigned kBlockScalars = 2u << 15u;
constexpr unsigned kBlockBytes = kBlockScalars * sizeof(float);
constexpr unsigned kChunksPerBlock = kBlockScalars / kChunkScalars;
constexpr unsigned kNativeHeaderBytes = 16u + 2u * kChunksPerBlock;
constexpr unsigned kStride = (kBlockBytes + kNativeHeaderBytes + 7u) & ~7u;
static_assert(kBlockBytes == 262144 && kChunksPerBlock == 16 && kNativeHeaderBytes == 48);

struct DecodeItem {
  const byte* payload;
  float* output;
  Block block;
  float bound;
};

struct RealDecodeItem {
  const byte* packet;
  unsigned length;
  float bound;
  float2* output;
  bool real_gain=false;
};

__global__ void make_headers(Chunk* chunks, Block* blocks, byte* packets, float bound) {
  auto* own = chunks + std::size_t(blockIdx.x) * kChunksPerBlock;
  auto* packet = packets + std::size_t(blockIdx.x) * kStride;
  unsigned end = kNativeHeaderBytes, nonzero = 0;
  for (unsigned i = 0; i < kChunksPerBlock; ++i) {
    own[i].offset = end;
    end += own[i].length;
    nonzero |= own[i].nonzero;
  }
  if (!nonzero) {
    blocks[blockIdx.x] = {0u, zero_block};
  } else if (end + pinned::kParameterBytes >= kBlockBytes) {
    blocks[blockIdx.x] = {kBlockBytes, raw_block};
  } else {
    blocks[blockIdx.x] = {end, native_block};
    auto* header = reinterpret_cast<unsigned long long*>(packet);
    header[0] = kBlockBytes;
    header[1] = __float_as_uint(bound);
    auto* directory = reinterpret_cast<unsigned short*>(packet + 16u);
    for (unsigned i = 0; i < kChunksPerBlock; ++i) directory[i] = own[i].length;
  }
}

__global__ void compact(const float* original, const byte* scratch, const Chunk* chunks,
                        const Block* blocks, byte* packets) {
  const auto parent = blockIdx.x / kChunksPerBlock;
  const auto local = blockIdx.x % kChunksPerBlock;
  const auto block = blocks[parent];
  if (block.kind == zero_block) return;
  const auto chunk = chunks[blockIdx.x];
  const auto offset = std::size_t(blockIdx.x) * CS;
  auto* packet = packets + std::size_t(parent) * kStride;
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

// A different label transport must preserve the original Raw decisions.
__global__ __launch_bounds__(TPB) void pack_rice_chunks(
    const float* input,const std::uint32_t* labels,byte* scratch,Chunk* chunks,
    const unsigned* selected) {
  __shared__ unsigned long long work[3*(CS/sizeof(unsigned long long))];
  const auto local=blockIdx.x%kChunksPerBlock;
  if (!(selected[blockIdx.x/kChunksPerBlock]&(1u<<local))) {
    pinned::pack_chunk_body(input,labels,scratch,chunks,work);
    return;
  }
  __shared__ RicePlan plans[batch_rice_groups];
  __shared__ unsigned extent;
  auto* words=reinterpret_cast<unsigned*>(work);
  for (unsigned i=threadIdx.x;i<kChunkScalars;i+=TPB)
    words[i]=labels[std::size_t(blockIdx.x)*kChunkScalars+i];
  __syncthreads();
  const auto bytes=rice_chunk_quote(words,plans,&extent);
  rice_emit_chunk<false>(words,plans,words+kChunkScalars,scratch+std::size_t(blockIdx.x)*CS);
  if (!threadIdx.x) chunks[blockIdx.x]={bytes,1u,0u};
}

// Validate before emitting any output. Each wave handles a whole Rice group.
// Expanding back to labels before dgrid_value preserves signed shifts, the
// literal-zero sentinel, escaping, and FP32 addition and multiplication.
template<bool DirectReal>
__device__ __forceinline__ void store_real_decode(float* output,float2* aos,unsigned item,
                                                 float q,float gain,bool scaled) {
  if constexpr (DirectReal) aos[item]=make_float2(scaled ? __fmul_rn(q,gain) : q,0.f);
  else output[item]=q;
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

template<bool DirectReal>
__device__ void decode_rice_dither(const byte* packet,unsigned size,float step,
    native_codec::detail::DGrid grid,unsigned first,float* output,unsigned short* positions,
    unsigned* failures,bool fast_reload,float2* aos,float gain,bool scaled,bool fast_math) {
  const unsigned group_index=threadIdx.x/64u,lane=threadIdx.x%64u;
  RiceGroup group{};
  bool invalid=!rice_group<false>(packet,size,group_index,group);
  // For exactly 512 delimiters the number of zero bits bounds every gap,
  // independently of remainder words. Keep the full parser for escape groups
  // and wide groups whose quotients need individual range checks.
  const bool validate_during_expand=fast_reload && !invalid && !group.escape_count &&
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
    const float q=fast_math ? fast_real_dither_value(labels[i],step,grid,first+item)
                            : native_codec::detail::dgrid_value(labels[i],step,grid,first+item);
    store_real_decode<DirectReal>(output,aos,item,q,gain,scaled);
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

// The selected tag in measure_real_dither identifies exactly the plan that
// was quoted for these words. Stock and Raw keep their existing emitter.
__global__ __launch_bounds__(TPB) void pack_cached_real_rice_chunks(
    const float* input,const unsigned* labels,byte* scratch,Chunk* chunks,
    const unsigned* selected,const RealRicePlanCache* cache) {
  __shared__ unsigned long long work[3*(CS/sizeof(unsigned long long))];
  const auto local=blockIdx.x%kChunksPerBlock;
  const auto mask=selected[blockIdx.x/kChunksPerBlock];
  if (!(mask&(1u<<local))) {
    pinned::pack_chunk_body(input,labels,scratch,chunks,work);
    return;
  }
  const auto& options=cache[blockIdx.x];
  const auto& plan=(mask&0x80000000u) ? options.unmixed : options.mixed;
  __shared__ RicePlan groups[batch_rice_groups];
  if (threadIdx.x<batch_rice_groups) groups[threadIdx.x]=plan.groups[threadIdx.x];
  auto* words=reinterpret_cast<unsigned*>(work);
  for (unsigned i=threadIdx.x;i<kChunkScalars;i+=TPB)
    words[i]=labels[std::size_t(blockIdx.x)*kChunkScalars+i];
  __syncthreads();
  rice_emit_chunk<false>(words,groups,words+kChunkScalars,scratch+std::size_t(blockIdx.x)*CS);
  if (!threadIdx.x) chunks[blockIdx.x]={plan.bytes,1u,0u};
}

// Device buffers reserve one 262144-byte scratch slice and one kStride
// packet slot per parent block, 16 Chunk records and one Block summary.
inline void pack_labels(const float* input, const std::uint32_t* symbols, unsigned blocks,
                        float bound, byte* scratch, Chunk* chunks, Block* results, byte* packets,
                        hipStream_t stream,const unsigned* rice_masks=nullptr,const RealRicePlanCache* plans=nullptr) {
  pinned::validate_bound(bound);
  if (!input || !symbols || !blocks || blocks > UINT_MAX / kChunksPerBlock ||
      !scratch || !chunks || !results || !packets)
    throw std::invalid_argument("Real codec needs complete blocks and scratch");
  const auto count = blocks * kChunksPerBlock;
  if (rice_masks && plans)
    hipLaunchKernelGGL(pack_cached_real_rice_chunks,dim3(count),dim3(TPB),0,stream,
                      input,symbols,scratch,chunks,rice_masks,plans);
  else if (rice_masks)
    hipLaunchKernelGGL(pack_rice_chunks,dim3(count),dim3(TPB),0,stream,input,symbols,scratch,chunks,rice_masks);
  else
    hipLaunchKernelGGL(pinned::pack_chunks,dim3(count),dim3(TPB),0,stream,input,symbols,scratch,chunks);
  hipLaunchKernelGGL(native_real_codec::make_headers, dim3(blocks), dim3(1), 0, stream,
                     chunks, results, packets, bound);
  hipLaunchKernelGGL(native_real_codec::compact, dim3(count), dim3(256), 0, stream,
                     input, scratch, chunks, results, packets);
  pinned::check(hipGetLastError());
}

// Use the effective coefficient of each scalar when computing encode-time
// moments on the input. A raw piece retains the exact real component.
__device__ inline float accepted_scalar(const float* original, const std::uint32_t* symbols,
                                        const Chunk* chunks, const Block* blocks,
                                        std::size_t scalar, float bound) {
  const auto kind = blocks[scalar / kBlockScalars].kind;
  if (kind == zero_block) return 0.f;
  if (kind == raw_block || chunks[scalar / kChunkScalars].length == CS) return original[scalar];
  return pinned::decode_label(symbols[scalar], bound);
}

__device__ inline unsigned long long read_word(const byte* p, unsigned width) {
  unsigned long long word = 0;
  for (unsigned i = 0; i < width; ++i) word |= static_cast<unsigned long long>(p[i]) << (8u * i);
  return word;
}

template<bool DirectReal>
__global__ __launch_bounds__(TPB) void decode_chunks(const DecodeItem* items,unsigned* failures,
                                                    bool fast_reload,const RealDecodeItem* real_items,bool fast_math) {
  __shared__ unsigned long long work[3 * (CS / sizeof(unsigned long long))];
  auto* in = reinterpret_cast<byte*>(work);
  auto* out = in + CS;
  auto* temp = out + CS;
  const auto local = blockIdx.x % kChunksPerBlock;
  const auto parent=blockIdx.x/kChunksPerBlock;
  DecodeItem item{};
  float2* aos=nullptr;
  bool scaled=false;
  if constexpr (DirectReal) {
    const auto real=real_items[parent];
    const auto kind=real.length==kBlockBytes ? raw_block : native_block;
    item={real.packet,nullptr,{real.length,kind},real.bound};
    aos=real.output;
    scaled=real.real_gain;
  } else item=items[parent];
  const auto* packet = item.payload;
  const auto block = item.block;
  unsigned start = 0, size = 0;
  native_codec::detail::DGrid grid{};
  bool tagged=false,rice=false,has_rice=false;
  bool valid = DirectReal ? aos!=nullptr : item.output!=nullptr;
  if (block.kind == native_block) {
    valid &= packet && block.stored > kNativeHeaderBytes && block.stored < kBlockBytes &&
        item.bound >= FLT_MIN && item.bound <= FLT_MAX / 2.f;
    if (valid) {
      const auto marker=read_word(packet,4);
      grid=native_codec::detail::dgrid_read(packet);
      if (grid.on) {
        valid=(marker|native_codec::detail::dgrid_mixed)==
            (kBlockBytes | native_codec::detail::dgrid_on | native_codec::detail::dgrid_mixed) &&
            grid.a<2147483647u && grid.b<2147483647u &&
            read_word(packet+8u,4)==__float_as_uint(item.bound);
        tagged=(read_word(packet+12u,4)>>31u)!=0u;
      } else {
        valid = read_word(packet, 8) == kBlockBytes &&
            read_word(packet + 8u, 8) == __float_as_uint(item.bound);
      }
      unsigned end = kNativeHeaderBytes;
      for (unsigned i = 0; i < kChunksPerBlock; ++i) {
        const auto entry=unsigned(read_word(packet+16u+2u*i,2));
        const auto length=entry&batch_extent_mask;
        const bool coded_rice=(entry&batch_rice_bit)!=0u;
        valid &= length>=2u && length<=CS && (!coded_rice || (tagged && length>=batch_rice_min && length<CS));
        has_rice |= coded_rice;
        if (i == local) {
          rice=coded_rice;
          start = end;
          size = length;
        }
        end += length;
      }
      valid &= end == block.stored && tagged==has_rice;
    }
  } else if (block.kind == raw_block) {
    valid &= packet && block.stored == kBlockBytes;
    start = local * CS;
    size = CS;
  } else {
    valid &= block.kind == zero_block && block.stored == 0u;
  }
  if (!valid) {
    if (!threadIdx.x) atomicAdd(failures, 1u);
    return;
  }

  float gain=1.f;
  float* destination=nullptr;
  if constexpr (DirectReal) {
    aos+=local*kChunkScalars;
    if (scaled) {
      const auto gain_bits=unsigned(read_word(packet+block.stored,4u));
      if (gain_bits<0x00800000u || gain_bits>=0x7f800000u) {
        if (!threadIdx.x) atomicOr(failures,1u);
        return;
      }
      gain=__uint_as_float(gain_bits);
      // The raw chunks of a mixed dither stream already carry their exact
      // coefficients. Plain Real and full Raw retain the old gain behavior.
      scaled=!grid.on || size!=CS;
    }
  } else destination=item.output+local*kChunkScalars;
  if (rice) {
    decode_rice_dither<DirectReal>(packet+start,size,2.f*item.bound,grid,local*kChunkScalars,
        destination,reinterpret_cast<unsigned short*>(work),failures,fast_reload,aos,gain,scaled,fast_math);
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
    if (extent == CS) d_iBIT_4(extent, out, in, temp);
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
        ? (fast_math ? fast_real_dither_value(symbols[i],2.f*item.bound,grid,local*kChunkScalars+i)
                     : native_codec::detail::dgrid_value(symbols[i],2.f*item.bound,grid,local*kChunkScalars+i))
        : pinned::decode_label(symbols[i],item.bound);
    else if (size) q=__uint_as_float(
        static_cast<unsigned>(read_word(packet+start+sizeof(float)*i,sizeof(float))));
    store_real_decode<DirectReal>(destination,aos,i,q,gain,scaled);
  }
}

inline bool fast_real_reload_enabled() {
  static const bool fast_reload=[] {
    const auto* value=std::getenv("COMPQSIM_PROOF_REAL_DITHER_FAST_RELOAD");
    const bool active=value && value[0]=='1' && value[1]=='\0';
    if (active) std::fprintf(stderr,"PROOF_REAL_FAST_RELOAD active=1\n");
    return active;
  }();
  return fast_reload;
}

// The caller checks the common failure counter before any gates use the window.
// A rejected chunk does not load beyond its structural extent or publish its
// own values. Other chunks may finish before the caller reports the failure.
inline bool fast_real_math_enabled() {
  static const bool enabled=[] {
    const auto* active=std::getenv("COMPQSIM_PROOF_REAL_DITHER_FAST_MATH");
    const bool use_fast=active && active[0]=='1' && active[1]=='\0';
    if (use_fast) std::fprintf(stderr,"PROOF_REAL_FAST_MATH active=1\n");
    return use_fast;
  }();
  return enabled;
}

inline void decode_real_aos(const RealDecodeItem* items,unsigned count,unsigned* failures,hipStream_t stream) {
  if (!count) return;
  if (!items || !failures || count>UINT_MAX/kChunksPerBlock)
    throw std::invalid_argument("Real codec needs device decode items and a failure counter");
  hipLaunchKernelGGL((native_real_codec::decode_chunks<true>),dim3(count*kChunksPerBlock),dim3(TPB),0,stream,
                     nullptr,failures,fast_real_reload_enabled(),items,fast_real_math_enabled());
  pinned::check(hipGetLastError());
}

inline void decode(const DecodeItem* items,unsigned count,unsigned* failures,hipStream_t stream) {
  if (!count) return;
  if (!items || !failures || count>UINT_MAX/kChunksPerBlock)
    throw std::invalid_argument("Real codec needs device decode items and a failure counter");
  hipLaunchKernelGGL((native_real_codec::decode_chunks<false>),dim3(count*kChunksPerBlock),dim3(TPB),0,stream,
                     items,failures,fast_real_reload_enabled(),nullptr,fast_real_math_enabled());
  pinned::check(hipGetLastError());
}

}  // namespace compqsim::backend::hip::native_real_codec
