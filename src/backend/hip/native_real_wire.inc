// Included inside the native Pair codec's private namespace. The representative
// workspace holds exactly one FP32 real for every original complex amplitude.
namespace real_codec {
namespace wire = compression::real_wire;

constexpr unsigned threads = 256;
constexpr std::uint64_t invalid_stock_quote = std::numeric_limits<std::uint64_t>::max();
static_assert(kIn == wire::amplitudes && wire::raw_bytes == pair::kBlockBytes);
static_assert(pair::kStride >= wire::raw_bytes + wire::gain_bytes);

struct Stats {
  std::uint64_t shared_windows=0, shared_blocks=0, shared_compact_bytes=0, shared_general_bytes=0;
  std::uint64_t shared_compact_selected=0, shared_general_selected=0, shared_raw_unexpected=0;
  std::uint64_t shared_audit_windows=0, shared_checked_values=0, shared_gain=0, shared_forced_general=0;
  unsigned windows = 0, eligible = 0, kept = 0, replaced_pair = 0;
  unsigned exact_real = 0, quality_fallback = 0, rate_fallback = 0;
  unsigned direction_only = 0, norm_only = 0, direction_and_norm = 0;
  std::uint64_t dither_rice_saved=0;
  unsigned dither_rice_kept=0,dither_rice_chunks=0,dither_unmixed_blocks=0;
  unsigned dither_tried=0,dither_kept=0,dither_norm_low=0,dither_norm_high=0;
  unsigned dither_direction=0,dither_range=0,dither_rate_lost=0,dither_raw=0,dither_quality=0;
  unsigned previews = 0, packs = 0, stock_quotes = 0, stock_cached = 0;
  unsigned preview_readbacks = 0, preview_layouts_in_measure = 0, split_previews = 0;
  unsigned device_joint_probes=0, device_joint_nominated=0, device_joint_reused=0, device_joint_missed=0;
  unsigned budget_stock_quotes = 0, budget_stock_feasible = 0;
  unsigned budget_stock_range = 0, budget_stock_unfeasible = 0, budget_stock_won = 0;
  unsigned near_real_stock_quotes = 0, near_real_stock_won = 0;
  unsigned exact_real_stock_deferred = 0;
  unsigned live_prepack_priced = 0, live_pack_avoided = 0;
  unsigned fused_previews = 0, fused_reused_source = 0;
  unsigned budget_stock_first_pass=0, budget_stock_refit_attempts=0, budget_stock_refit_pass=0;
  unsigned budget_stock_fast_quotes=0;
  unsigned budget_stock_refit_safe=0, budget_stock_refit_range=0;
  unsigned direct_windows = 0, direct_no_budget = 0, direct_range = 0;
  unsigned direct_first_pass = 0, direct_grid_refined = 0, direct_norm_refined = 0;
  unsigned direct_corrected_pass = 0, direct_kept = 0;
  unsigned joint_attempts = 0, joint_no_interval = 0, joint_remeasured = 0;
  unsigned joint_pass = 0, joint_measure_rejected = 0, joint_v3_fallback = 0, joint_kept = 0;
  unsigned gain_measured = 0, gain_pass = 0, gain_kept = 0;
  unsigned gain_audit_rejected = 0, gain_audit_ideal = 0, gain_audit_fp32 = 0, gain_audit_shorter = 0;
  unsigned local_tried = 0, local_pass = 0, local_kept = 0, local_raw_blocks = 0;
  unsigned grid_tried = 0, grid_nonwire = 0, grid_gain = 0, grid_feasible = 0, grid_kept = 0;
  unsigned grid_multi_tried = 0, grid_multi_blocks = 0, grid_multi_feasible = 0;
  unsigned grid_multi_kept = 0, grid_multi_kept_blocks = 0;
  unsigned grid_after_missing = 0, grid_after_quality = 0, grid_after_rate = 0;
  std::uint64_t stored = 0, saved = 0;
  double ms = 0.;
};

static __global__ void gather(const float2* source, float* real, std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) real[i] = source[i].x;
}

// Match generate_labels exactly while reading the AoS input only once.
// Produce the existing Real workspace and quote from the same shared labels.
struct alignas(unsigned long long) RealLabelScratch {
  unsigned words[2 * pair::kChunkScalars];
};
static_assert(native_pair_rate::kQuoteScratchWords <= pair::kChunkScalars);

__device__ inline unsigned dense_real_dither_word(unsigned word) {
  return word<0x800000u ? word-1u : word;
}

constexpr unsigned dense_real_dither_mask=0x80000000u;

static __global__ __launch_bounds__(TPB) void gather_real_dither(
    const float2* source,float* real,unsigned* labels,float bound,
    native_pair_rate::Chunk* quote,hippfpl::detail::DGrid grid,bool try_rice,pair::RealRicePlanCache* cache) {
  __shared__ RealLabelScratch workspace;
  auto* original=workspace.words;
  auto* symbols=original+pair::kChunkScalars;
  const auto first=std::size_t(blockIdx.x)*pair::kChunkScalars;
  unsigned live=0, has_zero=0;
  for (unsigned i=threadIdx.x;i<pair::kChunkScalars;i+=TPB) {
    const float x=source[first+i].x;
    real[first+i]=x;
    const auto word=hippfpl::detail::dgrid_word(x,2.f*bound,grid,unsigned(first+i));
    symbols[i]=word;
    labels[first+i]=word;
    live|=word;
    has_zero|=unsigned(x==0.f || word==0u);
  }
  if (!__syncthreads_or(live!=0u)) {
    if (!threadIdx.x) quote[blockIdx.x]={2u,0u};
    return;
  }
  native_pair_rate::quote_label_bytes(symbols,quote,original);
  if (!try_rice) return;
  const bool dense=!__syncthreads_or(has_zero!=0u);
  auto& row=quote[blockIdx.x];
  const unsigned stock=row.bytes;
  if (stock==CS) {
    if (!threadIdx.x && dense) row.live=1u|(CS<<16u);
    return;
  }

  __shared__ pair::RicePlan plans[pair::batch_rice_groups];
  __shared__ unsigned extent;
  const unsigned mixed_rice=stock>pair::batch_rice_min ? pair::rice_chunk_quote(symbols,plans,&extent) : stock;
  const unsigned mixed=min(stock,mixed_rice);
  if (cache && mixed_rice<stock) pair::save_real_rice_plan(cache[blockIdx.x].mixed,plans,mixed_rice);
  unsigned unmixed=0;
  bool unmixed_rice=false;
  if (dense) {
    for (unsigned i=threadIdx.x;i<pair::kChunkScalars;i+=TPB)
      symbols[i]=dense_real_dither_word(labels[first+i]);
    __syncthreads();
    native_pair_rate::quote_label_bytes(symbols,quote,original);
    __syncthreads();
    const auto unmixed_stock=row.bytes;
    const auto alternate_rice=unmixed_stock>pair::batch_rice_min
        ? pair::rice_chunk_quote(symbols,plans,&extent) : unmixed_stock;
    unmixed_rice=alternate_rice<unmixed_stock;
    unmixed=min(unmixed_stock,alternate_rice);
    if (unmixed>=CS) { unmixed=0; unmixed_rice=false; }
    if (cache && unmixed_rice) pair::save_real_rice_plan(cache[blockIdx.x].unmixed,plans,alternate_rice);
  }
  if (!threadIdx.x) {
    // A Raw chunk stays Raw, while a coded chunk must remain coded.
    const auto mixed_previous=mixed<stock ? stock : 0u;
    row={mixed,1u|(mixed_previous<<1u)|(unmixed<<16u)|
        (unmixed_rice ? dense_real_dither_mask : 0u)};
  }
}


template<bool Price, bool ReuseSource = false>
static __device__ __forceinline__ void gather_labels_impl(
    const float2* source, float* real, unsigned* labels, float bound,
    native_pair_rate::Chunk* quote) {
  __shared__ RealLabelScratch workspace;
  auto* original = workspace.words;
  auto* symbols = original + pair::kChunkScalars;
  const auto start = std::size_t(blockIdx.x) * pair::kChunkScalars;
  unsigned live = 0;
  for (unsigned i = threadIdx.x; i < pair::kChunkScalars; i += TPB) {
    const float value = source[start + i].x;
    const auto word = __float_as_uint(value);
    original[i] = word;
    real[start + i] = value;
    if constexpr (Price) live |= word & 0x7fffffffu;
  }
  __syncthreads();
  int extent = CS;
  d_QABS_4(extent, reinterpret_cast<byte*>(original), reinterpret_cast<byte*>(symbols), bound,
           std::numeric_limits<float>::infinity());
  __syncthreads();
  for (unsigned i = threadIdx.x; i < pair::kChunkScalars; i += TPB) labels[start + i] = symbols[i];
  if constexpr (Price) {
    if (__syncthreads_or(live != 0u)) {
      // The barrier after QABS releases the source words. The quote reads
      // labels from the disjoint second half of the allocation.
      if constexpr (ReuseSource) native_pair_rate::quote_label_bytes(symbols, quote, original);
      else native_pair_rate::quote_label_bytes(symbols, quote);
    } else if (!threadIdx.x) quote[blockIdx.x] = {2u, 0u};
  }
}

static __global__ __launch_bounds__(TPB) void gather_labels(
    const float2* source, float* real, unsigned* labels, float bound) {
  gather_labels_impl<false>(source, real, labels, bound, nullptr);
}

static __global__ __launch_bounds__(TPB) void gather_labels_and_quote(
    const float2* source, float* real, unsigned* labels, float bound,
    native_pair_rate::Chunk* quote) {
  gather_labels_impl<true>(source, real, labels, bound, quote);
}

static __global__ __launch_bounds__(TPB) void gather_labels_and_quote_reusing_source(
    const float2* source, float* real, unsigned* labels, float bound,
    native_pair_rate::Chunk* quote) {
  gather_labels_impl<true, true>(source, real, labels, bound, quote);
}

// Translate the label quote to the same per-chunk and whole-block choices
// made by native_pair_pfpl::make_headers. Only the winning candidate is packed.
static __device__ __forceinline__ void make_preview_layout(unsigned block,
    const native_pair_rate::Chunk* quote, pair::Chunk* chunks, pair::Block* sizes, unsigned* raw_chunks) {
  const auto base = block * pair::kChunksPerBlock;
  unsigned end = pair::kNativeHeaderBytes, nonzero = 0, raw_mask = 0;
  for (unsigned i = 0; i < pair::kChunksPerBlock; ++i) {
    const auto row = quote[base + i];
    chunks[base + i] = {row.bytes, row.live, end};
    end += row.bytes;
    nonzero |= row.live;
    raw_mask |= unsigned(row.bytes == CS) << i;
  }
  raw_chunks[block] = raw_mask;
  if (!nonzero) sizes[block] = {0u, pair::zero_block};
  else if (end + pinned::kParameterBytes >= pair::kBlockBytes)
    sizes[block] = {pair::kBlockBytes, pair::raw_block};
  else sizes[block] = {end, pair::native_block};
}

static __global__ void preview_layout(const native_pair_rate::Chunk* quote, pair::Chunk* chunks,
                                     pair::Block* sizes, unsigned* raw_chunks) {
  make_preview_layout(blockIdx.x,quote,chunks,sizes,raw_chunks);
}

static __global__ void check_chunk_modes(const pair::Chunk* chunks, const pair::Block* sizes,
                                        const unsigned* raw_chunks, unsigned* faults) {
  if (sizes[blockIdx.x].kind != pair::native_block) return;
  const auto base = blockIdx.x * pair::kChunksPerBlock;
  unsigned raw_mask = 0;
  for (unsigned i = 0; i < pair::kChunksPerBlock; ++i)
    raw_mask |= unsigned(chunks[base + i].length == CS) << i;
  if (raw_mask != raw_chunks[blockIdx.x]) atomicOr(faults, 1u);
}

struct RealPreviewRecord {
  Initial moments;
  pair::Block size;
  double lattice, cross;
  unsigned rice_chunks=0;
};


static __global__ void measure_real_dither(
    const float* real,unsigned* labels,native_pair_rate::Chunk* quote,
    pair::Chunk* chunks,pair::Block* sizes,unsigned* bits,float bound,float gain,
    hippfpl::detail::DGrid grid,RealPreviewRecord* output,unsigned* rice_masks) {
  const unsigned lane=threadIdx.x, block=blockIdx.x;
  unsigned saved=0,rice_chunks=0;
  if (!lane) {
    if (rice_masks) {
      auto* rows=quote+block*pair::kChunksPerBlock;
      unsigned stock_extent=pair::kNativeHeaderBytes;
      unsigned mixed_extent=stock_extent,unmixed_extent=stock_extent;
      bool dense=true;
      for (unsigned i=0;i<pair::kChunksPerBlock;++i) {
        const auto row=rows[i];
        const unsigned stock=(row.live>>1u)&0x7fffu;
        const unsigned unmixed=(row.live>>16u)&0x7fffu;
        stock_extent+=stock ? stock : row.bytes;
        mixed_extent+=row.bytes;
        unmixed_extent+=unmixed;
        dense&=unmixed!=0u;
      }
      const bool native=stock_extent+pinned::kParameterBytes<pair::kBlockBytes;
      const bool unmixed=native && dense && unmixed_extent<mixed_extent;
      unsigned mask=0;
      for (unsigned i=0;i<pair::kChunksPerBlock;++i) {
        const auto row=rows[i];
        const unsigned stock=(row.live>>1u)&0x7fffu;
        if (unmixed) {
          rows[i]={(row.live>>16u)&0x7fffu,1u};
          mask|=unsigned((row.live&dense_real_dither_mask)!=0u)<<i;
        } else if (native) {
          mask|=unsigned(stock!=0u)<<i;
        } else if (stock) {
          rows[i]={stock,1u};
        }
      }
      if (native) saved=stock_extent-(unmixed ? unmixed_extent : mixed_extent);
      rice_chunks=__popc(mask);
      if (unmixed) mask|=dense_real_dither_mask;
      rice_masks[block]=mask;
    }
    make_preview_layout(block,quote,chunks,sizes,bits);
  }
  __syncthreads();
  const auto first=std::size_t(block)*kIn;
  const auto kind=sizes[block].kind;
  const bool unmixed=rice_masks && (rice_masks[block]&dense_real_dither_mask);
  Initial local{};
  for (unsigned i=lane;i<kIn;i+=threads) {
    const auto at=first+i;
    const float x=real[at];
    const bool coded=kind==pair::native_block && chunks[at/pair::kChunkScalars].length!=CS;
    const auto word=labels[at];
    if (unmixed && coded) labels[at]=dense_real_dither_word(word);
    const float q=coded ? __fmul_rn(hippfpl::detail::dgrid_value(word,2.f*bound,grid,unsigned(at)),gain)
                         : (kind==pair::zero_block ? 0.f : x);
    observe(local,make_float2(x,0.f),make_float2(q,0.f));
  }
  __shared__ Initial sums[threads];
  sums[lane]=local;
  __syncthreads();
  for (unsigned stride=threads/2;stride;stride/=2u) {
    if (lane<stride) sums[lane]=add(sums[lane],sums[lane+stride]);
    __syncthreads();
  }
  if (!lane) output[block]={sums[0],sizes[block],double(bits[block]),double(saved),rice_chunks|(unmixed ? dense_real_dither_mask : 0u)};
}

static __global__ void mark_real_dither(const pair::Block* sizes,byte* packets,const unsigned* rice_masks,
                                        hippfpl::detail::DGrid grid) {
  const auto block=blockIdx.x;
  if (sizes[block].kind!=pair::native_block) return;
  auto* header=reinterpret_cast<unsigned*>(packets+std::size_t(block)*pair::kStride);
  header[0]=pair::kBlockBytes | hippfpl::detail::dgrid_on | hippfpl::detail::dgrid_mixed;
  header[1]=grid.a;
  header[3]=hippfpl::detail::dgrid_mod(static_cast<unsigned long long>(grid.a)*block*kIn+grid.b);
  const auto mask=rice_masks ? rice_masks[block] : 0u;
  if (mask&dense_real_dither_mask) header[0]&=~hippfpl::detail::dgrid_mixed;
  if (!(mask&0xffffu)) return;
  header[3]|=0x80000000u;
  auto* directory=reinterpret_cast<unsigned short*>(header+4u);
  for (unsigned i=0;i<pair::kChunksPerBlock;++i)
    if ((mask>>i)&1u) directory[i]|=pair::batch_rice_bit;
}

constexpr unsigned preview_split_parts=4;
constexpr unsigned preview_split_lanes=threads/preview_split_parts;
static_assert(threads==256 && preview_split_lanes==64);

struct RealPreviewPartial {
  Initial moments;
  double lattice, cross;
};

__device__ RealPreviewPartial add_preview_partial(RealPreviewPartial a,RealPreviewPartial b) {
  return {add(a.moments,b.moments),a.lattice+b.lattice,a.cross+b.cross};
}

constexpr unsigned real_joint_capacity=32;

struct RealJointRecords {
  RealPreviewRecord initial[real_joint_capacity], corrected[real_joint_capacity];
  float revised;
};

struct RealJointReadback {
  pinned::Device<RealJointRecords> device{1};
  void* host=nullptr;

  RealJointReadback() {
    pinned::check(hipHostMalloc(&host,sizeof(RealJointRecords),hipHostMallocDefault));
  }
  ~RealJointReadback() { if (host) (void)hipHostFree(host); }
  RealJointReadback(const RealJointReadback&)=delete;
  RealJointReadback& operator=(const RealJointReadback&)=delete;
};

bool real_joint_readback_enabled(std::size_t count) {
  return count<=real_joint_capacity && enabled("COMPQSIM_REAL_PREVIEW_SPLIT") &&
      enabled("COMPQSIM_REAL_PREVIEW_DEVICE_JOINT");
}

struct RealPreviewReadback {
  pinned::Device<RealPreviewRecord> device;
  pinned::Device<RealPreviewPartial> split;
  std::unique_ptr<RealJointReadback> joint;
  void* host=nullptr;

  explicit RealPreviewReadback(std::size_t count) : device(count),
      split(enabled("COMPQSIM_REAL_PREVIEW_SPLIT") ? count*preview_split_parts : 0u),
      joint(real_joint_readback_enabled(count) ? std::make_unique<RealJointReadback>() : nullptr) {
    pinned::check(hipHostMalloc(&host,count*sizeof(RealPreviewRecord),hipHostMallocDefault));
  }
  ~RealPreviewReadback() { if (host) (void)hipHostFree(host); }
  RealPreviewReadback(const RealPreviewReadback&)=delete;
  RealPreviewReadback& operator=(const RealPreviewReadback&)=delete;
};

struct RealPreviewMeasurement {
  RealPreviewRecord* output=nullptr;
  const native_pair_rate::Chunk* quotes=nullptr;
  pair::Chunk* chunks=nullptr;
  pair::Block* sizes=nullptr;
  unsigned* raw_chunks=nullptr;
  bool collect_lattice=false;
};

template<bool CollectCross, bool Scale = false, bool Combined = false>
static __global__ void measure(const float2* source, const float* real, const unsigned* labels,
                               const pair::Chunk* chunks, const pair::Block* sizes,
                               float bound, Initial* output, double* lattice_energy, float gain,
                               RealPreviewMeasurement result = {}) {
  const unsigned lane = threadIdx.x;
  if constexpr (Combined) {
    if (result.quotes) {
      if (!lane) make_preview_layout(blockIdx.x,result.quotes,result.chunks,result.sizes,result.raw_chunks);
      __syncthreads();
    }
  }
  const auto first = std::size_t(blockIdx.x) * kIn;
  const bool measure_lattice = (Combined ? result.collect_lattice : lattice_energy!=nullptr) &&
      sizes[blockIdx.x].kind == pair::native_block;
  double lattice = 0.;
  double cross = 0.;
  Initial local{};
  for (unsigned i = lane; i < kIn; i += threads) {
    const auto at = first + i;
    auto q = pair::accepted_scalar(real, labels, chunks, sizes, at, bound);
    if constexpr (Scale) q *= gain;
    // Combined previews run only after the exact-real input check. The
    // gathered real workspace already holds the original scalar values.
    const auto x = Combined ? make_float2(real[at],0.f) : source[at];
    observe(local, x, make_float2(q, 0.f));
    if (measure_lattice && chunks[at / pair::kChunkScalars].length != CS && labels[at] < pinned::kEscape) {
      lattice += double(q) * q;
      if constexpr (CollectCross) cross += (double(q) - x.x) * q;
    }
  }
  __shared__ Initial sums[threads];
  __shared__ double lattices[threads];
  __shared__ double crosses[CollectCross ? threads : 1];
  sums[lane] = local;
  if (measure_lattice) lattices[lane] = lattice;
  if constexpr (CollectCross) {
    if (measure_lattice) crosses[lane] = cross;
  }
  __syncthreads();
  for (unsigned stride = threads / 2; stride; stride /= 2) {
    if (lane < stride) {
      sums[lane] = add(sums[lane], sums[lane + stride]);
      if (measure_lattice) lattices[lane] += lattices[lane + stride];
      if constexpr (CollectCross) {
        if (measure_lattice) crosses[lane] += crosses[lane + stride];
      }
    }
    __syncthreads();
  }
  if (!lane) {
    if constexpr (Combined) {
      double result_cross=0.;
      if constexpr (CollectCross) {
        if (measure_lattice) result_cross=crosses[0];
      }
      result.output[blockIdx.x]={sums[0],sizes[blockIdx.x],measure_lattice ? lattices[0] : 0.,result_cross};
      return;
    }
    output[blockIdx.x] = sums[0];
    if (lattice_energy) {
      lattice_energy[blockIdx.x] = measure_lattice ? lattices[0] : 0.;
      if constexpr (CollectCross)
        lattice_energy[gridDim.x + blockIdx.x] = measure_lattice ? crosses[0] : 0.;
    }
  }
}

template<bool CollectCross,bool Scale=false,bool Planned=false>
static __global__ __launch_bounds__(preview_split_lanes) void split_real_measure(
    const float* real,const unsigned* labels,const pair::Chunk* chunks,const pair::Block* sizes,
    float bound,float gain,bool collect_lattice,RealPreviewPartial* output,const float* planned=nullptr) {
  if constexpr (Planned) {
    bound=*planned;
    if (!(bound>0.f)) return;
  }
  const unsigned lane=threadIdx.x, part=blockIdx.x, block=blockIdx.y;
  const unsigned first_lane=preview_split_parts*lane+part;
  const auto first=std::size_t(block)*kIn;
  const auto* layout=chunks+std::size_t(block)*pair::kChunksPerBlock;
  const auto kind=sizes[block].kind;
  RealPreviewPartial local{};
  const bool measure_lattice=collect_lattice && kind==pair::native_block;
  for (unsigned chunk=0;chunk<pair::kChunksPerBlock;++chunk) {
    const bool coded=kind==pair::native_block && layout[chunk].length!=CS;
    const auto chunk_first=first+chunk*pair::kChunkScalars;
    for (unsigned i=first_lane;i<pair::kChunkScalars;i+=threads) {
      const auto at=chunk_first+i;
      const auto x=real[at];
      const unsigned label=coded ? labels[at] : 0u;
      auto q=coded ? pinned::decode_label(label,bound) : kind==pair::zero_block ? 0.f : x;
      if constexpr (Scale) q*=gain;
      observe(local.moments,make_float2(x,0.f),make_float2(q,0.f));
      if (measure_lattice && coded && label<pinned::kEscape) {
        local.lattice+=double(q)*q;
        if constexpr (CollectCross) local.cross+=(double(q)-x)*q;
      }
    }
  }
  // The old 256-lane reduction combines strides 128,64,...,1. Interleaving
  // original lanes by part keeps all strides >=4 local and unchanged.
  __shared__ RealPreviewPartial partial[preview_split_lanes];
  partial[lane]=local;
  __syncthreads();
  for (unsigned stride=preview_split_lanes/2;stride;stride/=2u) {
    if (lane<stride) partial[lane]=add_preview_partial(partial[lane],partial[lane+stride]);
    __syncthreads();
  }
  if (!lane) output[block*preview_split_parts+part]=partial[0];
}

template<bool Planned=false>
static __global__ void finish_split_real_measure(const RealPreviewPartial* partial,
    const pair::Block* sizes,RealPreviewRecord* output,unsigned blocks,const float* planned=nullptr) {
  if constexpr (Planned)
    if (!(*planned>0.f)) return;
  const unsigned block=blockIdx.x*blockDim.x+threadIdx.x;
  if (block>=blocks) return;
  const auto* row=partial+block*preview_split_parts;
  const auto even=add_preview_partial(row[0],row[2]);
  const auto odd=add_preview_partial(row[1],row[3]);
  const auto total=add_preview_partial(even,odd);
  output[block]={total.moments,sizes[block],total.lattice,total.cross};
}

// Device approximation of joint_bound. Host consumes these moments only
// when its original long-double solver selects the identical FP32 pitch.
__device__ double joint_norm_shift(double target,double q,double l) {
  const auto rel=(target-q)/l;
  return rel<=-1. ? -1. : rel/(sqrt(1.+rel)+1.);
}

__device__ float nominate_joint_on_device(Initial total,double l,double cross,
    NativePairCodec::Offer offer,float bound) {
  const auto n=total.n, q=total.m.q, e=total.m.e, d=offer.direction;
  if (!(n>0. && q>=l && l>0. && e>=0. && d>0. && d<1. && offer.norm_lo>0. && offer.norm_hi>=offer.norm_lo) ||
      !isfinite(n) || !isfinite(q) || !isfinite(e) || !isfinite(cross) || !isfinite(offer.norm_hi)) return 0.f;
  const double a=(1.-d)*l, b=cross-d*l, c=e-d*q;
  const auto delta=fma(-a,c,b*b);
  if (delta<0. || !isfinite(delta)) return 0.f;
  const auto root=-b-copysign(sqrt(delta),b);
  const auto first=root/a, second=root!=0. ? c/root : first;
  const auto dir_lo=fmin(first,second), dir_hi=fmax(first,second);
  const auto norm_lo=n*offer.norm_lo, norm_hi=n*offer.norm_hi;
  if (!(norm_hi>q-l)) return 0.f;
  auto lo=fmax(dir_lo,joint_norm_shift(norm_lo,q,l));
  auto hi=fmin(dir_hi,joint_norm_shift(norm_hi,q,l));
  if (!(hi>=lo && hi> -1.)) return 0.f;
  const auto margin=fmin((norm_hi-norm_lo)/4.,n*(2.*std::numeric_limits<float>::epsilon()));
  const auto inside_lo=fmax(lo,joint_norm_shift(norm_lo+margin,q,l));
  const auto inside_hi=fmin(hi,joint_norm_shift(norm_hi-margin,q,l));
  if (inside_lo<=inside_hi) {
    lo=inside_lo;
    hi=inside_hi;
  }
  const auto step_lo=bound*(1.+lo), step_hi=bound*(1.+hi);
  const auto target=joint_norm_shift(fmin(fmax(n,norm_lo),norm_hi),q,l);
  const auto selected=bound*(1.+fmin(fmax(target,lo),hi));
  if (!(selected>0.) || !isfinite(selected) || selected>std::numeric_limits<float>::max()) return 0.f;
  float revised=static_cast<float>(selected);
  if (double(revised)>selected) revised=nextafterf(revised,0.f);
  if (revised<std::numeric_limits<float>::min() || !isfinite(2.f*revised) || !isfinite(.5f/revised)) return 0.f;
  if (revised<step_lo) revised=nextafterf(revised,std::numeric_limits<float>::infinity());
  return revised!=bound && revised>=step_lo && revised<=step_hi && isfinite(2.f*revised) ? revised : 0.f;
}

static __global__ void plan_real_joint(RealJointRecords* out,unsigned blocks,NativePairCodec::Offer offer,
                                       float bound,std::uint64_t incumbent_bytes,std::uint64_t stock_bytes) {
  Initial total{};
  double lattice=0., cross=0.;
  std::uint64_t actual_bytes=0;
  for (unsigned i=0;i<blocks;++i) {
    const auto& row=out->initial[i];
    total=add(total,row.moments);
    lattice+=row.lattice;
    cross+=row.cross;
    actual_bytes+=pinned::kEnvelopeBytes+row.size.stored+
        (row.size.kind!=pair::zero_block ? pinned::kParameterBytes : 0u);
  }
  const auto q=total.m.q;
  const bool feasible=isfinite(total.m.mr) && isfinite(total.m.mi) && q>0. && total.m.e/q<=offer.direction &&
      q>=offer.norm_lo*total.n && q<=offer.norm_hi*total.n;
  out->revised=!feasible && actual_bytes<incumbent_bytes && (!stock_bytes || actual_bytes<stock_bytes)
      ? nominate_joint_on_device(total,lattice,cross,offer,bound) : 0.f;
}

static __global__ void prepare_reload(const Reload* items, unsigned count, float* real,
                                     pair::DecodeItem* decoded) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto item = items[i];
  const auto kind = item.length == wire::raw_bytes ? pair::raw_block : pair::native_block;
  decoded[i] = {item.packet, real + std::size_t(i) * kIn, {item.length, kind}, item.bound};
}

static __global__ void scatter(const Reload* items, const float* real, unsigned* failures) {
  if (*failures) return;
  const auto block = blockIdx.x;
  const auto item = items[block];
  const auto* source = real + std::size_t(block) * kIn;
  if (item.real_gain) {
    const auto bits = unsigned(pair::read_word(item.packet + item.length, wire::gain_bytes));
    if (bits < 0x00800000u || bits >= 0x7f800000u) {
      if (!threadIdx.x) atomicOr(failures, 1u);
      return;
    }
    const float gain = __uint_as_float(bits);
    const bool shifted=item.length!=wire::raw_bytes && (pair::read_word(item.packet,4)&0x80000000u);
    for (unsigned i = threadIdx.x; i < kIn; i += threads) {
      const bool raw_chunk=shifted && pair::read_word(item.packet+16u+2u*(i/pair::kChunkScalars),2)==CS;
      item.output[i] = make_float2(raw_chunk ? source[i] : __fmul_rn(source[i],gain),0.f);
    }
  } else {
    for (unsigned i = threadIdx.x; i < kIn; i += threads) item.output[i] = make_float2(source[i], 0.f);
  }
}

static __global__ void append_gain(const pair::Block* sizes, byte* packets, float gain, bool shifted) {
  const auto block = blockIdx.x;
  const auto size = sizes[block].stored;
  if (!size || (shifted && sizes[block].kind!=pair::native_block)) return;
  auto* target = packets + std::size_t(block) * pair::kStride + size;
  const auto bits = __float_as_uint(gain);
  for (unsigned i = 0; i < wire::gain_bytes; ++i) target[i] = byte(bits >> (8u * i));
}

static __global__ void write_raw_real(const unsigned* selected, const float* real, byte* packets) {
  const auto block = blockIdx.x;
  if (!selected[block]) return;
  const auto* source = real + std::size_t(block) * kIn;
  auto* target = reinterpret_cast<float*>(packets + std::size_t(block) * pair::kStride);
  for (unsigned i = threadIdx.x; i < kIn; i += threads) target[i] = source[i];
}

template<class State>
std::uint64_t quote_stock(State& p, const float2* source, unsigned blocks, float bound) {
  ++p.real_stats.stock_quotes;
  const auto chunks = blocks * pinned::kChunksPerBlock;
  hipLaunchKernelGGL(native_pair_rate::quote_chunks, dim3(chunks), dim3(TPB), 0, p.queue,
                     reinterpret_cast<const float*>(source), nullptr, bound, p.quotes.data);
  pinned::check(hipGetLastError());
  p.get(p.host_quotes.data(), p.quotes.data, chunks);
  p.wait();
  std::uint64_t bytes = 0;
  for (unsigned i = 0; i < blocks; ++i) {
    const auto* begin = p.host_quotes.data() + i * pinned::kChunksPerBlock;
    const auto* end = begin + pinned::kChunksPerBlock;
    if (std::any_of(begin, end, [](auto chunk) { return chunk.live > 1; })) return invalid_stock_quote;
    const auto stock = quoted_nested(begin, pinned::kChunksPerBlock);
    bytes += pinned::kEnvelopeBytes + stock +
        (stock && stock != pinned::kBlockBytes ? pinned::kParameterBytes : 0);
  }
  return bytes;
}


// The stock rate quote has already checked every signed bin. Reconstruct its
// effective scalar values after the quoted raw chunk and raw block decisions.
// Only its moment sums are needed. Do not replace the Real candidate's moments.
template<bool ReturnBytes>
static __global__ void measure_exact_real_stock(const float2* source,
    const native_pair_rate::Chunk* quoted, float half, double* output, bool collect_refit) {
  const unsigned lane=threadIdx.x;
  const unsigned block=blockIdx.x;
  const auto* chunks=quoted+std::size_t(block)*pinned::kChunksPerBlock;
  constexpr unsigned price_values=ReturnBytes ? 1u : 0u;
  const unsigned stride=(collect_refit ? 5u : 3u)+price_values;
  unsigned bytes=pinned::kNativeHeaderBytes, live=0;
  if constexpr (ReturnBytes) {
    __shared__ unsigned packet[2];
    if (!lane) {
      for (unsigned j=0;j<pinned::kChunksPerBlock;++j) {
        bytes+=chunks[j].bytes;
        live|=chunks[j].live;
      }
      packet[0]=bytes;
      packet[1]=live;
    }
    __syncthreads();
    bytes=packet[0];
    live=packet[1];
    // A signed-bin failure used to be reported in the chunk readback.
    // Preserve it without running the reconstruction on that block.
    if (live>1u) {
      if (!lane) output[stride*block+stride-1u]=-1.;
      return;
    }
  } else {
    for (unsigned j=0;j<pinned::kChunksPerBlock;++j) {
      bytes+=chunks[j].bytes;
      live|=chunks[j].live;
    }
  }
  const bool raw=bytes+pinned::kParameterBytes>=pinned::kBlockBytes;
  const float inverse=.5f/half, pitch=2.f*half;
  double n=0., q=0., e=0., lattice=0., cross=0.;
  for (unsigned i=lane;i<kIn;i+=threads) {
    const auto x=source[std::size_t(block)*kIn+i].x;
    float y=0.f;
    if (live) {
      if (raw || chunks[2u*i/pinned::kChunkScalars].bytes==CS) y=x;
      else {
        const int bin=int(roundf(__fmul_rn(x,inverse)));
        const float nearest=__fmul_rn(float(bin),pitch);
        constexpr int maxbin=1<<22;
        const bool movable=bin>-maxbin && bin<maxbin && fabsf(__fsub_rn(x,nearest))<=half;
        y=movable ? nearest : pinned::decode_label(__float_as_uint(x),half);
        if (collect_refit && movable) {
          lattice+=double(y)*y;
          cross+=(double(y)-x)*y;
        }
      }
    }
    const double residual=double(x)-y;
    n+=double(x)*x;
    q+=double(y)*y;
    e+=residual*residual;
  }
  __shared__ double sums[5][threads];
  sums[0][lane]=n;
  sums[1][lane]=q;
  sums[2][lane]=e;
  if (collect_refit) {
    sums[3][lane]=lattice;
    sums[4][lane]=cross;
  }
  __syncthreads();
  for (unsigned stride=threads/2;stride;stride/=2u) {
    if (lane<stride) {
      sums[0][lane]+=sums[0][lane+stride];
      sums[1][lane]+=sums[1][lane+stride];
      sums[2][lane]+=sums[2][lane+stride];
      if (collect_refit) {
        sums[3][lane]+=sums[3][lane+stride];
        sums[4][lane]+=sums[4][lane+stride];
      }
    }
    __syncthreads();
  }
  if (!lane) {
    if constexpr (ReturnBytes) {
      const auto payload=!live ? 0u : raw ? pinned::kBlockBytes : bytes+pinned::kParameterBytes;
      output[stride*block+stride-1u]=double(pinned::kEnvelopeBytes+payload);
    }
    output[stride*block]=sums[0][0];
    output[stride*block+1u]=sums[1][0];
    output[stride*block+2u]=sums[2][0];
    if (collect_refit) {
      output[stride*block+3u]=sums[3][0];
      output[stride*block+4u]=sums[4][0];
    }
  }
}

inline bool label_range(double source_norm, float bound) {
  return std::sqrt(source_norm) * double(.5f / bound) < 0x1p31 * (1. - 0x1p-20);
}

inline double minimum_grid(double source_norm) {
  // Guard the rounded reciprocal and the signed integer conversion in QABS.
  return std::max(double(std::numeric_limits<float>::min()),
                  std::sqrt(source_norm) / (2. * 0x1p31 * (1. - 0x1p-18)));
}

struct RealPreview { Initial total; double lattice, lattice_cross; std::uint64_t bytes; };

// Choose a single pitch from the expected E/Q offer and restrict the
// theoretical cell noise to the existing abstract Real grid. The actual
// reconstructed packet still has to pass both quality checks.
inline bool real_dither_plan(double n,double count,NativePairCodec::Offer offer,
                             float old_bound,float& bound,float& gain) {
  if (!(n>0. && count>0. && offer.direction>0. && offer.direction<1. &&
        offer.norm_lo>0. && offer.norm_hi>offer.norm_lo)) return false;
  const double rho=(offer.norm_lo+offer.norm_hi)/2.;
  constexpr double fp_pad=0x1p-23;
  constexpr double tail=4.358898943540674;
  const double minimum_gain=(1.+(1.-offer.direction)*rho+fp_pad)/2.;
  double t=std::min(count*double(old_bound)*old_bound/(3.*n),rho/(minimum_gain*minimum_gain)-1.);
  if (!(t>0.) || !std::isfinite(t)) return false;
  const double gain_lo=std::sqrt(rho/(1.+t)), gain_hi=std::sqrt(rho);
  const double a=std::max(std::abs((1.-offer.direction)*gain_lo-1.),
                          std::abs((1.-offer.direction)*gain_hi-1.));
  const double sd=std::sqrt((4.*rho*a*a*t+
      .8*rho*rho*(1.-offer.direction)*(1.-offer.direction)*t*t)/count);
  const double guarded_gain=minimum_gain+tail*sd/2.;
  t=std::min(t,rho/(guarded_gain*guarded_gain)-1.);
  if (!(t>0.) || !normalize_bound(std::sqrt(3.*n*t/count),bound)) return false;
  // The peak is at most sqrt(N). Keep the entire offer inside the dither
  // native label range, including FP rounding at the range boundary.
  if (!(std::sqrt(n)/(2.*double(bound))<double((1u<<22)-2u))) return false;
  const double actual_t=count*double(bound)*bound/(3.*n);
  gain=float(std::sqrt(rho/(1.+actual_t)));
  return gain>=FLT_MIN && std::isfinite(gain);
}


extern "C" void compqsim_final_proof_epoch(std::size_t*,unsigned*);

struct UniformRealProofReceipt {
  std::size_t stage=0;
  unsigned trial=0;
  std::uint64_t ordinal=0;
  const BlockId* ids=nullptr;
  bool published_candidate=false;
  bool shifted_candidate=false;

  void before_key(const BlockId* physical,unsigned blocks,const Initial& input,float half,float gain) {
    if (!enabled("COMPQSIM_PROOF_REAL_RECEIPTS")) return;
    if (enabled("COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY"))
      throw std::logic_error("compqsim: Real proof receipts require fresh random keys");
    if (!physical || !blocks || !input.active || input.imag_energy!=0. || input.active>std::uint64_t(blocks)*kIn)
      throw std::logic_error("compqsim: keyed Real proof window has invalid physical inputs");
    compqsim_final_proof_epoch(&stage,&trial);
    static thread_local std::uint64_t serial=0;
    ordinal=++serial;
    ids=physical;
    std::string slots;
    for (unsigned i=0;i<blocks;++i) {
      if (i) slots.push_back(',');
      slots+=std::to_string(static_cast<unsigned long long>(ids[i]));
    }
    std::fprintf(stderr,"PROOF_REAL_ADMIT stage=%zu trial=%u real=%llu blocks=%u block_slots=%u "
        "active=%llu n=%.17g half=%.17g gain=%.17g ids=%s key_source=getrandom\n",
        stage,trial,static_cast<unsigned long long>(ordinal),blocks,kIn,
        static_cast<unsigned long long>(input.active),input.n,double(half),double(gain),slots.c_str());
  }

  void preview(unsigned i,const RealPreviewRecord& row) const {
    if (!ordinal) return;
    const auto& m=row.moments;
    const auto wire_kind=row.size.kind==pair::native_block ? "coded" :
        row.size.kind==pair::raw_block ? "raw" : "zero";
    std::fprintf(stderr,"PROOF_REAL_PREVIEW stage=%zu trial=%u real=%llu block=%llu first=%llu "
        "kind=%s raw_mask=%u n=%.17g q=%.17g e=%.17g mr=%.17g mi=%.17g\n",
        stage,trial,static_cast<unsigned long long>(ordinal),static_cast<unsigned long long>(ids[i]),
        static_cast<unsigned long long>(i)*kIn,wire_kind,unsigned(row.lattice),
        m.n,m.m.q,m.m.e,m.m.mr,m.m.mi);
  }

  ~UniformRealProofReceipt() {
    if (ordinal) std::fprintf(stderr,"PROOF_REAL_RETURN stage=%zu trial=%u real=%llu "
        "backend_real=%d shifted=%d\n",stage,trial,static_cast<unsigned long long>(ordinal),
        int(published_candidate),int(shifted_candidate));
  }
};

inline unsigned real_dither_key() {
  static const bool replay=enabled("COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY");
  if (replay) {
    static thread_local std::uint64_t position=0;
    std::uint64_t word=(++position)*0x9e3779b97f4a7c15ULL;
    word=(word^(word>>30))*0xbf58476d1ce4e5b9ULL;
    word=(word^(word>>27))*0x94d049bb133111ebULL;
    return unsigned((word^(word>>31))%2147483647u);
  }
  constexpr unsigned field=2147483647u;
  for (;;) {
    unsigned word=0;
    ssize_t received;
    do { received=::getrandom(&word,sizeof(word),0); }
    while (received<0 && errno==EINTR);
    if (received!=sizeof(word)) throw std::runtime_error("compqsim: real dither entropy failed");
    word &= field;
    if (word!=field) return word;
  }
}


// Let t be the fractional change in grid pitch. Only the native integer
// labels move, so Q(t)=Q+L(2t+t²) and E(t)=E+2Bt+Lt², where B is the
// real error's overlap with the movable part. The modeled E(t)-D Q(t)
// is a convex quadratic. Intersect its roots with the norm corridor and
// favor preserving the input norm within that joint interval.
inline bool joint_bound(const RealPreview& preview, NativePairCodec::Offer offer, float bound, float& revised) {
  const long double n = preview.total.n, q = preview.total.m.q, e = preview.total.m.e;
  const long double l = preview.lattice, cross = preview.lattice_cross, d = offer.direction;
  if (!(n > 0.L && q >= l && l > 0.L && e >= 0.L && d > 0.L && d < 1.L &&
        offer.norm_lo > 0. && offer.norm_hi >= offer.norm_lo) ||
      !std::isfinite(n) || !std::isfinite(q) || !std::isfinite(e) || !std::isfinite(cross) ||
      !std::isfinite(offer.norm_hi)) return false;

  const auto a = (1.L - d) * l;
  const auto b = cross - d * l;
  const auto c = e - d * q;
  const auto delta = std::fma(-a, c, b * b);
  if (delta < 0.L || !std::isfinite(delta)) return false;
  const auto root = -b - std::copysign(std::sqrt(delta), b);
  const auto first = root / a;
  const auto second = root != 0.L ? c / root : first;
  const auto direction_lo = std::min(first, second), direction_hi = std::max(first, second);
  const auto norm_lo = n * offer.norm_lo, norm_hi = n * offer.norm_hi;
  if (!(norm_hi > q - l)) return false;
  const auto norm_shift = [&](long double target) {
    const auto rel = (target - q) / l;
    return rel <= -1.L ? -1.L : rel / (std::sqrt(1.L + rel) + 1.L);
  };
  auto lo = std::max(direction_lo, norm_shift(norm_lo));
  auto hi = std::min(direction_hi, norm_shift(norm_hi));
  if (!(hi >= lo && hi > -1.L)) return false;

  // Leave room for the final FP32 multiply at a radial endpoint when the
  // intersection allows it. The following device measure is authoritative.
  const auto margin = std::min((norm_hi - norm_lo) / 4.L,
                               n * (2.L * std::numeric_limits<float>::epsilon()));
  const auto inside_lo = std::max(lo, norm_shift(norm_lo + margin));
  const auto inside_hi = std::min(hi, norm_shift(norm_hi - margin));
  if (inside_lo <= inside_hi) {
    lo = inside_lo;
    hi = inside_hi;
  }
  const auto step_lo = bound * (1.L + lo), step_hi = bound * (1.L + hi);
  const auto norm_target = norm_shift(std::clamp(n, norm_lo, norm_hi));
  const auto selected = bound * (1.L + std::clamp(norm_target, lo, hi));
  if (!normalize_bound(double(selected), revised)) return false;
  if (revised < step_lo) revised = std::nextafter(revised, std::numeric_limits<float>::infinity());
  return revised != bound && revised >= step_lo && revised <= step_hi && std::isfinite(2.f * revised);
}


template<class State>
std::uint64_t budget_quote_exact_real(State& p,const float2* source,unsigned blocks,float half) {
  auto& stats=p.real_stats;
  ++stats.budget_stock_quotes;
  p.live_real_reference_raw=false;
  const auto raw=std::uint64_t(blocks)*(pinned::kEnvelopeBytes+pinned::kBlockBytes);
  static const bool fast=enabled("COMPQSIM_PFPL_BUDGET_FAST_REAL_QUOTE");
  const auto sample=[&](float trial) {
    RealPreview result{};
    // Fitting has consumed its pilot sums. The candidate's reconstructed
    // per-block moments remain intact for the real wire pack.
    if (fast) {
      ++stats.stock_quotes;
      ++stats.budget_stock_fast_quotes;
      const auto chunks=blocks*pinned::kChunksPerBlock;
      hipLaunchKernelGGL(native_pair_rate::quote_chunks,dim3(chunks),dim3(TPB),0,p.queue,
                         reinterpret_cast<const float*>(source),nullptr,trial,p.quotes.data);
      pinned::check(hipGetLastError());
      hipLaunchKernelGGL((measure_exact_real_stock<true>),dim3(blocks),dim3(threads),0,p.queue,
                         source,p.quotes.data,trial,p.pilot.data,p.real_quote_refit);
    } else {
      result.bytes=quote_stock(p,source,blocks,trial);
      if (result.bytes==invalid_stock_quote) return result;
      hipLaunchKernelGGL((measure_exact_real_stock<false>),dim3(blocks),dim3(threads),0,p.queue,
                         source,p.quotes.data,trial,p.pilot.data,p.real_quote_refit);
    }
    pinned::check(hipGetLastError());
    const unsigned stride=(p.real_quote_refit ? 5u : 3u)+(fast ? 1u : 0u);
    p.get(p.host_pilot.data(),p.pilot.data,stride*blocks);
    p.wait();
    for (unsigned i=0;i<blocks;++i) {
      if (fast) {
        const auto price=p.host_pilot[stride*i+stride-1u];
        if (!(price>0.)) {
          result.bytes=invalid_stock_quote;
          return result;
        }
        result.bytes+=std::uint64_t(price);
      }
      result.total.n+=p.host_pilot[stride*i];
      result.total.m.q+=p.host_pilot[stride*i+1u];
      result.total.m.e+=p.host_pilot[stride*i+2u];
      if (p.real_quote_refit) {
        result.lattice+=p.host_pilot[stride*i+3u];
        result.lattice_cross+=p.host_pilot[stride*i+4u];
      }
    }
    return result;
  };
  const auto feasible=[&](const RealPreview& trial) {
    return trial.bytes!=invalid_stock_quote && accepts(trial.total,p.offer);
  };

  const auto first=sample(half);
  if (feasible(first)) {
    ++stats.budget_stock_feasible;
    ++stats.budget_stock_first_pass;
    return first.bytes;
  }
  if (p.real_quote_refit && first.bytes!=invalid_stock_quote) {
    float revised=0.f;
    const auto& m=first.total;
    bool proposed=joint_bound(first,p.offer,half,revised);
    if (!proposed && m.n>0. && m.m.e>0. && !(m.m.e<=p.offer.direction*m.m.q)) {
      const double target_q=std::max(m.n*p.offer.norm_lo,std::min(m.n,m.m.q));
      const double predicted=double(half)*std::sqrt(p.offer.direction*target_q/m.m.e);
      proposed=normalize_bound(predicted,revised) && revised<half;
    }
    if (!proposed && p.real_source_n>0. && p.real_source_active) {
      // A single safe nomination when a live fit is unavailable. The norm
      // corridor and direction each bound the allowed relative L2 radius.
      const auto root=std::sqrt(p.offer.direction);
      const auto radius=std::min({1.-std::sqrt(p.offer.norm_lo),
          std::sqrt(p.offer.norm_hi)-1., root/(1.+root)});
      const auto predicted=std::sqrt(p.real_source_n/p.real_source_active)*radius;
      proposed=normalize_bound(predicted,revised) && revised<half;
      stats.budget_stock_refit_safe+=proposed;
    }
    if (proposed) {
      ++stats.budget_stock_refit_attempts;
      const auto refitted=sample(revised);
      if (feasible(refitted)) {
        ++stats.budget_stock_refit_pass;
        ++stats.budget_stock_feasible;
        return refitted.bytes;
      }
      stats.budget_stock_refit_range+=refitted.bytes==invalid_stock_quote;
    }
  }
  if (first.bytes==invalid_stock_quote) ++stats.budget_stock_range;
  else ++stats.budget_stock_unfeasible;
  p.live_real_reference_raw=true;
  return raw;
}

// Propose the closest adjustment into the interior of the norm corridor, and
// test the additive certificate before scheduling a device measurement.
inline float propose_gain(Initial m, NativePairCodec::Offer offer) {
  if (!(m.n > 0. && m.m.q > 0. && offer.norm_lo > 0. && offer.norm_hi >= offer.norm_lo)) return 1.f;
  const double ratio = m.m.q / m.n;
  if (!std::isfinite(ratio) || (ratio >= offer.norm_lo && ratio <= offer.norm_hi)) return 1.f;
  const double margin = std::min((offer.norm_hi - offer.norm_lo) / 4.,
                                 4. * std::numeric_limits<float>::epsilon());
  const auto target = std::clamp(ratio, offer.norm_lo + margin, offer.norm_hi - margin);
  const float gain = float(std::sqrt(target / ratio));
  if (gain == 1.f || !(gain >= std::numeric_limits<float>::min()) || !std::isfinite(gain)) return 1.f;
  const double g = gain, shift = g - 1.;
  const double scaled_error = g*g*m.m.e + 2.*g*shift*(m.m.mr - m.n) + shift*shift*m.n;
  return scaled_error <= offer.direction * (g*g*m.m.q) ? gain : 1.f;
}

// On a rejected candidate, measure whether the same labels would pass with the
// E/Q-minimizing gain. This does not change the persisted packet selection.
inline float audit_gain(Initial m, NativePairCodec::Offer offer) {
  if (!(m.n > 0. && m.m.q > 0. && m.m.mr > 0. &&
        offer.norm_lo > 0. && offer.norm_hi >= offer.norm_lo)) return 1.f;
  const double ratio = m.m.q / m.n;
  const double margin = std::min((offer.norm_hi - offer.norm_lo) / 4.,
                                 4. * std::numeric_limits<float>::epsilon());
  const double gain = std::clamp(m.n / m.m.mr,
      std::sqrt((offer.norm_lo + margin) / ratio), std::sqrt((offer.norm_hi - margin) / ratio));
  if (!std::isfinite(gain) || !(gain >= std::numeric_limits<float>::min()) ||
      gain > std::numeric_limits<float>::max()) return 1.f;
  const double shift = gain - 1.;
  const double error = gain*gain*m.m.e + 2.*gain*shift*(m.m.mr - m.n) + shift*shift*m.n;
  return error <= offer.direction * gain*gain*m.m.q ? float(gain) : 1.f;
}

// The existing Pair projection reads the entire input, even on shape rejection.
// Its realness statistics are steering only. Accepted labels and chunk modes
// below determine the quality of the actually persisted real packet.
#include "backend/hip/native_real_local_grid_repair.inc"

#include "common_real_wire.inc"

template<class State>
bool encode(State& p, const float2* source, unsigned blocks, double stock_bound,
            bool incumbent, bool prefer_real,const BlockId* ids) {
  UniformRealProofReceipt real_proof;
  auto& stats = p.real_stats;
  ++stats.windows;
  const bool preview = p.real_preview;
  const bool direct = p.real_direct;
  const bool joint = p.real_joint;
  Initial observed{};
  if (preview) {
    observed.n = p.real_source_n;
    observed.imag_energy = p.real_source_imag;
    observed.active = p.real_source_active;
  } else {
    for (unsigned i = 0; i < blocks; ++i) observed = add(observed, p.host_totals[i]);
  }
  if (!(observed.n > 0.) || !std::isfinite(observed.n) || !std::isfinite(observed.imag_energy) ||
      observed.imag_energy > p.offer.direction * p.offer.norm_hi * observed.n * (1. + 2e-10))
    return false;
  ++stats.eligible;
  stats.exact_real += observed.imag_energy == 0.;
  const auto start = std::chrono::steady_clock::now();
  double live_prepack_ms=0.;
  const auto elapsed = [&] {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count()
        - live_prepack_ms;
  };
  const auto reject = [&](unsigned& counter) { ++counter; stats.ms += elapsed(); return false; };

  float stock_grid = 0.f;
  const bool prekey_real=p.shared_prekey_real;
  const bool budget_stock=!prekey_real && p.real_budget_quote && observed.imag_energy==0.;
  const bool near_real_stock = !prekey_real && direct && observed.imag_energy>0. &&
      p.budget_stock_quote &&
      enabled("COMPQSIM_PFPL_BUDGET_NEAR_REAL");
  const bool stock_grid_valid = !budget_stock && !near_real_stock &&
      normalize_bound(stock_bound, stock_grid);
  float bound = stock_grid;
  double target_norm = 0., real_budget = 0., grid_floor = 0.;
  if (direct) {
    ++stats.direct_windows;
    target_norm = std::clamp(1., p.offer.norm_lo, p.offer.norm_hi) * observed.n;
    const double real_norm = std::max(0., observed.n - observed.imag_energy);
    const double radial = std::sqrt(target_norm) - std::sqrt(real_norm);
    real_budget = p.offer.direction * target_norm - observed.imag_energy - radial * radial;
    if (!(real_budget > 0.) || !observed.active) return reject(stats.direct_no_budget);
    // QABS spacing is 2*bound. A uniform cell has mean squared error bound^2/3.
    // Nonzero real support is at most observed.active. This model only proposes a grid.
    grid_floor = minimum_grid(observed.n);
    const double model_grid = std::sqrt(3. * real_budget / double(observed.active));
    if (!normalize_bound(std::max(model_grid, grid_floor), bound) || !label_range(observed.n, bound))
      return reject(stats.direct_range);
  } else if (!stock_grid_valid) return reject(stats.rate_fallback);
  std::uint64_t stock_bytes = preview && !budget_stock && !near_real_stock ? p.real_stock_quote : 0u;
  if (stock_bytes) ++stats.stock_cached;
  // The energy gives a conservative upper bound on every scalar before
  // quantization. When it proves the int32 label range, defer an uncached
  // stock quote until the real candidate is feasible and beats Pair.
  if (!direct && !stock_bytes && (!preview || !label_range(observed.n, stock_grid)))
    stock_bytes = quote_stock(p, source, blocks, stock_grid);
  if (!direct && stock_bytes == invalid_stock_quote) return reject(stats.rate_fallback);

  float quoted_bound=0.f;
  const auto comparable_stock=[&] {
    if (near_real_stock) {
      if (!stock_bytes) {
        ++stats.near_real_stock_quotes;
        stock_bytes=p.budget_stock_quote(p.budget_stock_quote_user, 0);
        if (!stock_bytes) stock_bytes=invalid_stock_quote;
      }
    } else if (budget_stock) {
      if (!(bound>=FLT_MIN)) return invalid_stock_quote;
      if (bound!=quoted_bound) {
        stock_bytes=budget_quote_exact_real(p,source,blocks,bound);
        quoted_bound=bound;
      }
    } else {
      if (!stock_grid_valid) return invalid_stock_quote;
      if (!stock_bytes) stock_bytes=quote_stock(p,source,blocks,stock_grid);
    }
    return stock_bytes;
  };

  std::uint64_t incumbent_bytes = invalid_stock_quote;
  // A qualifying exact-real packet preserves the source subspace.
  // It can displace a leaky Pair, but must still beat the stock quote.
  if (incumbent && !prefer_real) {
    incumbent_bytes = 0;
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& meta = p.results[i].meta;
      incumbent_bytes += pinned::kEnvelopeBytes + meta.payload_len +
          (std::holds_alternative<compression::InterleavedParams>(meta.params) ? pinned::kParameterBytes : 0);
    }
  }

  auto* real = reinterpret_cast<float*>(p.reps.data);
  const auto scalars = std::size_t(blocks) * kIn;
  static const bool dither_enabled=enabled("COMPQSIM_PROOF_REAL_DITHER");
  const auto shared_wire=shared_wire_config();
  auto* const rice_masks=shared_wire.force_general ? nullptr : p.real_dither_rice_masks.data;
  std::uint64_t rice_saved=0;
  unsigned rice_chunks=0,unmixed_blocks=0;
  const float deterministic_bound=bound;
  float dither_gain=1.f;
  bool shifted=false;
  hippfpl::detail::DGrid grid{};
  if (dither_enabled && direct && preview && observed.imag_energy==0. && scalars<2147483647u) {
    float proposed=0.f;
    if (p.real_preview_readback && real_dither_plan(observed.n,observed.active,p.offer,bound,proposed,dither_gain)) {
      ++stats.dither_tried;
      shifted=true;
      bound=proposed;
      real_proof.before_key(ids,blocks,observed,bound,dither_gain);
      grid={real_dither_key(),real_dither_key(),true,true};
    } else ++stats.dither_range;
  }
  if (prekey_real && !shifted) {
    // Admission may fail before entropy is read. Let the unchanged Generic
    // path nominate its own grid and apply its normal local quality fallback.
    ++p.shared_no_plan;
    return false;
  }
  const auto pack = [&] {
    ++stats.packs;
    pair::pack_labels(real, p.labels.data, blocks, bound, p.scratch.data, p.chunks.data,
                      p.sizes.data, p.nested.data, p.queue,shifted ? rice_masks : nullptr,p.real_rice_plans.data);
    if (shifted) {
      hipLaunchKernelGGL(mark_real_dither,dim3(blocks),dim3(1),0,p.queue,p.sizes.data,p.nested.data,rice_masks,grid);
      pinned::check(hipGetLastError());
    }
  };
  auto* readback=preview && observed.imag_energy==0. ? p.real_preview_readback.get() : nullptr;
  bool layout_pending=false;
  const auto preview_labels = [&] {
    ++stats.previews;
    const auto chunks = blocks * pair::kChunksPerBlock;
    static const bool reuse_source = enabled("COMPQSIM_PFPL_BUDGET_FUSED_REAL_PREVIEW_V2");
    static const bool fused = enabled("COMPQSIM_PFPL_BUDGET_FUSED_REAL_PREVIEW");
    if (shifted) {
      hipLaunchKernelGGL(gather_real_dither,dim3(chunks),dim3(TPB),0,p.queue,
                         source,real,p.labels.data,bound,p.quotes.data,grid,rice_masks!=nullptr,p.real_rice_plans.data);
    } else if (reuse_source) {
      ++stats.fused_previews;
      ++stats.fused_reused_source;
      hipLaunchKernelGGL(gather_labels_and_quote_reusing_source, dim3(chunks), dim3(TPB), 0, p.queue,
                         source, real, p.labels.data, bound, p.quotes.data);
    } else if (fused) {
      ++stats.fused_previews;
      hipLaunchKernelGGL(gather_labels_and_quote, dim3(chunks), dim3(TPB), 0, p.queue,
                         source, real, p.labels.data, bound, p.quotes.data);
    } else {
      hipLaunchKernelGGL(gather_labels, dim3(chunks), dim3(TPB), 0, p.queue,
                         source, real, p.labels.data, bound);
      hipLaunchKernelGGL(native_pair_rate::quote_chunks, dim3(chunks), dim3(TPB), 0, p.queue,
                         real, p.labels.data, bound, p.quotes.data);
    }
    if (readback) layout_pending=true;
    else hipLaunchKernelGGL(preview_layout, dim3(blocks), dim3(1), 0, p.queue,
                            p.quotes.data, p.chunks.data, p.sizes.data, p.bits.data);
    pinned::check(hipGetLastError());
  };
  if (preview) {
    preview_labels();
  } else {
    hipLaunchKernelGGL(gather, dim3((scalars + threads - 1) / threads), dim3(threads), 0, p.queue,
                       source, real, scalars);
    pinned::check(hipGetLastError());
    pinned::generate_labels(real, scalars, bound, p.labels.data, p.queue);
    pack();
  }
  float measured_bound = bound, measured_gain = 1.f;
  RealJointRecords joint_candidate;
  joint_candidate.revised=0.f;
  const auto adopt_real_rows = [&](const unsigned char* host,bool collect_lattice,bool collect_cross) {
    RealPreview value{};
    for (unsigned i=0;i<blocks;++i) {
      RealPreviewRecord row;
      std::memcpy(&row,host+i*sizeof(row),sizeof(row));
      p.host_totals[i]=row.moments;
      p.host_sizes[i]=row.size;
      value.total=add(value.total,row.moments);
      if (collect_lattice) value.lattice+=row.lattice;
      if (collect_cross) value.lattice_cross+=row.cross;
      value.bytes+=pinned::kEnvelopeBytes+row.size.stored+
          (row.size.kind!=pair::zero_block ? pinned::kParameterBytes : 0u);
    }
    return value;
  };

  const auto read_preview = [&](bool collect_lattice, bool collect_cross = false, float gain = 1.f) {
    measured_bound = bound;
    measured_gain = gain;
    if (shifted) {
      hipLaunchKernelGGL(measure_real_dither,dim3(blocks),dim3(threads),0,p.queue,
                         real,p.labels.data,p.quotes.data,p.chunks.data,p.sizes.data,p.bits.data,
                         bound,dither_gain,grid,readback->device.data,rice_masks);
      pinned::check(hipGetLastError());
      auto* host=static_cast<unsigned char*>(readback->host);
      p.get(host,reinterpret_cast<const unsigned char*>(readback->device.data),blocks*sizeof(RealPreviewRecord));
      p.wait();
      layout_pending=false;
      measured_gain=dither_gain;
      RealPreview value{};
      rice_saved=0;
      rice_chunks=0;
      unmixed_blocks=0;
      for (unsigned i=0;i<blocks;++i) {
        RealPreviewRecord row;
        std::memcpy(&row,host+i*sizeof(row),sizeof(row));
        p.host_totals[i]=row.moments;
        p.host_sizes[i]=row.size;
        real_proof.preview(i,row);
        value.total=add(value.total,row.moments);
        value.bytes+=pinned::kEnvelopeBytes+row.size.stored+(row.size.kind!=pair::zero_block ?
            pinned::kParameterBytes+unsigned(row.size.kind==pair::native_block && dither_gain!=1.f)*wire::gain_bytes : 0u);
        value.lattice+=row.lattice!=0. || row.size.kind==pair::raw_block;
        rice_saved+=std::uint64_t(row.cross);
        rice_chunks+=row.rice_chunks&0xffffu;
        unmixed_blocks+=unsigned((row.rice_chunks&dense_real_dither_mask)!=0u);
      }
      return value;
    }
    if (readback) {
      const bool split=readback->split.data!=nullptr;
      const bool joint_run=split && collect_cross && readback->joint;
      auto* initial=joint_run ? readback->joint->device.data->initial : readback->device.data;
      if (split) {
        if (layout_pending)
          hipLaunchKernelGGL(preview_layout,dim3(blocks),dim3(1),0,p.queue,
                             p.quotes.data,p.chunks.data,p.sizes.data,p.bits.data);
        const dim3 work(preview_split_parts,blocks);
        if (collect_cross) {
          hipLaunchKernelGGL((split_real_measure<true>),work,dim3(preview_split_lanes),0,p.queue,
                             real,p.labels.data,p.chunks.data,p.sizes.data,bound,1.f,true,readback->split.data);
        } else if (gain!=1.f) {
          hipLaunchKernelGGL((split_real_measure<false,true>),work,dim3(preview_split_lanes),0,p.queue,
                             real,p.labels.data,p.chunks.data,p.sizes.data,bound,gain,false,readback->split.data);
        } else {
          hipLaunchKernelGGL((split_real_measure<false>),work,dim3(preview_split_lanes),0,p.queue,
                             real,p.labels.data,p.chunks.data,p.sizes.data,bound,1.f,collect_lattice,readback->split.data);
        }
        hipLaunchKernelGGL((finish_split_real_measure<false>),dim3((blocks+63u)/64u),dim3(64),0,p.queue,
                           readback->split.data,p.sizes.data,initial,blocks);
      } else {
        const RealPreviewMeasurement result{readback->device.data,layout_pending ? p.quotes.data : nullptr,
                                            p.chunks.data,p.sizes.data,p.bits.data,collect_lattice};
        if (collect_cross) {
          hipLaunchKernelGGL((measure<true,false,true>),dim3(blocks),dim3(threads),0,p.queue,
                             source,real,p.labels.data,p.chunks.data,p.sizes.data,bound,nullptr,nullptr,1.f,result);
        } else if (gain!=1.f) {
          hipLaunchKernelGGL((measure<false,true,true>),dim3(blocks),dim3(threads),0,p.queue,
                             source,real,p.labels.data,p.chunks.data,p.sizes.data,bound,nullptr,nullptr,gain,result);
        } else {
          hipLaunchKernelGGL((measure<false,false,true>),dim3(blocks),dim3(threads),0,p.queue,
                             source,real,p.labels.data,p.chunks.data,p.sizes.data,bound,nullptr,nullptr,1.f,result);
        }
      }
      if (joint_run) {
        auto* device=readback->joint->device.data;
        hipLaunchKernelGGL(plan_real_joint,dim3(1),dim3(1),0,p.queue,
                           device,blocks,p.offer,bound,incumbent_bytes,stock_bytes);
        const dim3 work(preview_split_parts,blocks);
        hipLaunchKernelGGL((split_real_measure<false,false,true>),work,dim3(preview_split_lanes),0,p.queue,
                           real,p.labels.data,p.chunks.data,p.sizes.data,bound,1.f,false,
                           readback->split.data,&device->revised);
        hipLaunchKernelGGL((finish_split_real_measure<true>),dim3((blocks+63u)/64u),dim3(64),0,p.queue,
                           readback->split.data,p.sizes.data,device->corrected,blocks,&device->revised);
      }
      pinned::check(hipGetLastError());
      auto* host=static_cast<unsigned char*>(readback->host);
      if (joint_run) {
        p.get(static_cast<unsigned char*>(readback->joint->host),
              reinterpret_cast<const unsigned char*>(readback->joint->device.data),sizeof(RealJointRecords));
      } else p.get(host,reinterpret_cast<const unsigned char*>(initial),blocks*sizeof(RealPreviewRecord));
      p.wait();
      if (joint_run) {
        std::memcpy(&joint_candidate,readback->joint->host,sizeof(joint_candidate));
        ++stats.device_joint_probes;
        stats.device_joint_nominated+=joint_candidate.revised>0.f;
        host=reinterpret_cast<unsigned char*>(joint_candidate.initial);
      }
      ++stats.preview_readbacks;
      stats.preview_layouts_in_measure+=layout_pending && !split;
      stats.split_previews+=split;
      layout_pending=false;

      return adopt_real_rows(host,collect_lattice,collect_cross);
    }
    // Reuse Pair's idle pilot buffers for the two scalar arrays.
    if (collect_cross) {
      hipLaunchKernelGGL(measure<true>, dim3(blocks), dim3(threads), 0, p.queue,
                         source, real, p.labels.data, p.chunks.data, p.sizes.data, bound, p.reduced.data,
                         p.pilot.data, 1.f);
    } else if (gain != 1.f) {
      hipLaunchKernelGGL((measure<false, true>), dim3(blocks), dim3(threads), 0, p.queue,
                         source, real, p.labels.data, p.chunks.data, p.sizes.data, bound, p.reduced.data,
                         nullptr, gain);
    } else {
      hipLaunchKernelGGL(measure<false>, dim3(blocks), dim3(threads), 0, p.queue,
                         source, real, p.labels.data, p.chunks.data, p.sizes.data, bound, p.reduced.data,
                         collect_lattice ? p.pilot.data : nullptr, 1.f);
    }
    pinned::check(hipGetLastError());
    p.get(p.host_totals.data(), p.reduced.data, blocks);
    p.get(p.host_sizes.data(), p.sizes.data, blocks);
    if (collect_lattice) p.get(p.host_pilot.data(), p.pilot.data, (collect_cross ? 2u : 1u) * blocks);
    p.wait();

    RealPreview value{};
    for (unsigned i = 0; i < blocks; ++i) {
      value.total = add(value.total, p.host_totals[i]);
      if (collect_lattice) value.lattice += p.host_pilot[i];
      if (collect_cross) value.lattice_cross += p.host_pilot[blocks + i];
      const auto& size = p.host_sizes[i];
      value.bytes += pinned::kEnvelopeBytes + size.stored +
          (size.kind != pair::zero_block ? pinned::kParameterBytes : 0);
    }
    return value;
  };
  const auto feasible = [&](const Initial& total) {
    return std::isfinite(total.m.mr) && std::isfinite(total.m.mi) && accepts(total, p.offer);
  };
  const bool route_queued=preview && p.route_at_real_preview && p.templates &&
      p.templates->launch_preview_real_route(source,blocks);
  auto candidate = read_preview(direct,joint);
  if (shifted) {
    const auto& total=candidate.total;
    stats.dither_raw+=candidate.lattice!=0.;
    stats.dither_norm_low+=total.m.q<p.offer.norm_lo*total.n;
    stats.dither_norm_high+=total.m.q>p.offer.norm_hi*total.n;
    stats.dither_direction+=!(distortion(total)<=p.offer.direction);
    const bool unexpected_shared_raw=shared_wire.active && candidate.lattice!=0.;
    stats.shared_raw_unexpected+=unexpected_shared_raw;
    if (!feasible(total) || unexpected_shared_raw) {
      ++stats.dither_quality;
      shifted=false;
      bound=deterministic_bound;
      preview_labels();
      candidate=read_preview(direct,joint);
    }
  }

  // The existing first Real preview wait also completes the route samples.
  if (route_queued) {
    p.live_real_route=p.templates->read_preview_real_route(blocks);
    p.route_real+=p.live_real_route==RealBudgetRoute::kReal;
  }
  bool joint_corrected = false;
  if (direct && feasible(candidate.total)) {
    ++stats.direct_first_pass;
  } else if (direct) {
    if (joint && candidate.bytes < incumbent_bytes && (!stock_bytes || candidate.bytes < stock_bytes)) {
      ++stats.joint_attempts;
      float revised = 0.f;
      if (joint_bound(candidate, p.offer, bound, revised)) {
        const auto original_bound = bound;
        bound = revised;
        ++stats.joint_remeasured;
        RealPreview measured;
        if (joint_candidate.revised==revised) {
          measured_bound=bound;
          measured_gain=1.f;
          measured=adopt_real_rows(reinterpret_cast<const unsigned char*>(joint_candidate.corrected),false,false);
          ++stats.device_joint_reused;
        } else {
          if (readback && readback->joint) ++stats.device_joint_missed;
          measured=read_preview(false);
        }
        if (feasible(measured.total)) {
          candidate = measured;
          joint_corrected = true;
          ++stats.joint_pass;
          ++stats.direct_corrected_pass;
        } else {
          bound = original_bound;
          ++stats.joint_measure_rejected;
        }
      } else {
        ++stats.joint_no_interval;
      }
      if (!joint_corrected) ++stats.joint_v3_fallback;
    }
    const bool direction_bad = !(distortion(candidate.total) <= p.offer.direction);
    const bool norm_bad = !(candidate.total.m.q >= p.offer.norm_lo * candidate.total.n &&
                            candidate.total.m.q <= p.offer.norm_hi * candidate.total.n);
    if (!joint_corrected && direction_bad) {
      // Use the measured error to tighten the pitch once. The next measured preview
      // still decides feasibility because rounding error need not vary monotonically.
      const double real_error = candidate.total.m.e - observed.imag_energy;
      if (real_error > real_budget && std::isfinite(real_error)) {
        const double proposal = double(bound) * std::sqrt(real_budget / real_error);
        float revised = 0.f;
        if (proposal >= grid_floor && normalize_bound(proposal, revised) && revised < bound &&
            label_range(observed.n, revised)) {
          ++stats.direct_grid_refined;
          bound = revised;
          preview_labels();
          candidate = read_preview(false);
          if (feasible(candidate.total)) ++stats.direct_corrected_pass;
        }
      }
    } else if (!joint_corrected && norm_bad && candidate.lattice > 0.) {
      // Raw chunks and escaped FP32 labels are fixed. Only integer labels respond
      // to a pitch adjustment. Re-measure their actual FP32 products before packing.
      const double fixed_norm = std::max(0., candidate.total.m.q - candidate.lattice);
      if (target_norm > fixed_norm) {
        const double proposal = double(bound) * std::sqrt((target_norm - fixed_norm) / candidate.lattice);
        float revised = 0.f;
        if (normalize_bound(proposal, revised) && revised != bound) {
          ++stats.direct_norm_refined;
          bound = revised;
          candidate = read_preview(false);
          if (feasible(candidate.total)) ++stats.direct_corrected_pass;
        }
      }
    }
  }
  float packet_gain = shifted ? dither_gain : 1.f;
  std::vector<unsigned> raw_blocks;
  unsigned raw_count = 0;
  if (!feasible(candidate.total) && observed.imag_energy == 0. && p.real_gain) {
    const float gain = propose_gain(candidate.total, p.offer);
    if (gain != 1.f) {
      ++stats.gain_measured;
      auto scaled = read_preview(false, false, gain);
      if (feasible(scaled.total)) {
        ++stats.gain_pass;
        for (unsigned i = 0; i < blocks; ++i)
          if (p.host_sizes[i].stored) scaled.bytes += wire::gain_bytes;
        candidate = scaled;
        packet_gain = gain;
      }
    }
  }
  LocalGridBatch repaired{};
  bool local_grid_selected = false;
  if (!feasible(candidate.total) && observed.imag_energy == 0. && p.real_local_grid) {
    if (measured_bound != bound || measured_gain != 1.f) candidate = read_preview(false);
    const auto worthwhile = [&](std::uint64_t bytes) {
      if (prekey_real) return true;
      if (bytes>=incumbent_bytes) return false;
      const auto competitor=comparable_stock();
      return competitor!=invalid_stock_quote && bytes<competitor;
    };
    if (!feasible(candidate.total))
      local_grid_selected = try_local_grid(p, source, real, blocks, bound, candidate, repaired, worthwhile);
  }
  if (!feasible(candidate.total) && observed.imag_energy == 0. && p.real_local_raw &&
      blocks > 1 && p.offer.norm_lo <= 1. && p.offer.norm_hi >= 1.) {
    ++stats.local_tried;
    if (measured_bound != bound || measured_gain != 1.f) candidate = read_preview(false);
    auto localized = candidate;
    localized.total = {};
    raw_blocks.resize(blocks);
    for (unsigned i = 0; i < blocks; ++i) {
      auto part = p.host_totals[i];
      if (part.n > 0. && !feasible(part)) {
        raw_blocks[i] = 1;
        ++raw_count;
        const auto size = p.host_sizes[i].stored;
        localized.bytes += wire::raw_bytes - size + (size == 0 ? pinned::kParameterBytes : 0u);
        part.m = {part.n, part.n, 0., 0.};
      }
      localized.total = add(localized.total, part);
    }
    if (raw_count && raw_count < blocks && feasible(localized.total)) {
      ++stats.local_pass;
      candidate = localized;
    } else {
      raw_blocks.clear();
      raw_count = 0;
    }
  }
  const auto& total = candidate.total;
  const auto stored_bytes = candidate.bytes;
  if (!feasible(total)) {
    if (!prekey_real && p.real_gain_audit && observed.imag_energy == 0.) {
      ++stats.gain_audit_rejected;
      const float gain = audit_gain(total, p.offer);
      if (gain != 1.f) {
        ++stats.gain_audit_ideal;
        auto trial = read_preview(false, false, gain);
        if (feasible(trial.total)) {
          ++stats.gain_audit_fp32;
          for (unsigned i = 0; i < blocks; ++i)
            if (p.host_sizes[i].stored) trial.bytes += wire::gain_bytes;
          const auto stock = budget_stock ? comparable_stock() : (stock_bytes ? stock_bytes :
              (stock_grid_valid ? quote_stock(p, source, blocks, stock_grid) : invalid_stock_quote));
          if (stock != invalid_stock_quote && trial.bytes < std::min(stock, incumbent_bytes))
            ++stats.gain_audit_shorter;
        }
      }
    }
    const bool direction_bad = !(distortion(total) <= p.offer.direction);
    const bool norm_bad = !(total.m.q >= p.offer.norm_lo * total.n && total.m.q <= p.offer.norm_hi * total.n);
    if (direction_bad && !norm_bad) ++stats.direction_only;
    if (!direction_bad && norm_bad) ++stats.norm_only;
    if (direction_bad && norm_bad) ++stats.direction_and_norm;
    return reject(stats.quality_fallback);
  }
  if (!prekey_real && stored_bytes >= incumbent_bytes) { stats.dither_rate_lost+=shifted; return reject(stats.rate_fallback); }
  // The same-grid estimate is no longer needed when the caller will
  // compare the resulting Real packet with the live budget packet.
  // Preserve any comparison already used during a local Real repair.
  const bool deferred_stock=budget_stock && p.defer_real_stock && !stock_bytes;
  const auto stock=prekey_real ? 0u : deferred_stock
      ? std::uint64_t(blocks)*(pinned::kEnvelopeBytes+pinned::kBlockBytes)
      : comparable_stock();
  if (stock==invalid_stock_quote) { stats.dither_rate_lost+=shifted; return reject(stats.rate_fallback); }
  const auto baseline_bytes = std::min(stock, incumbent_bytes);
  if (!prekey_real && stored_bytes >= baseline_bytes) { stats.dither_rate_lost+=shifted; return reject(stats.rate_fallback); }

  bool priced_before_pack=false;
  // The preview gives a per-block byte count using the exact Real format.
  // Mixed local repairs keep the existing post-pack comparison.
  if (deferred_stock && p.live_real_stock_wins && preview && !raw_count && !local_grid_selected) {
    std::uint64_t preview_bytes=0;
    for (unsigned i=0;i<blocks;++i) {
      const auto& size=p.host_sizes[i];
      const bool nonzero=size.kind!=pair::zero_block;
      preview_bytes+=pinned::kEnvelopeBytes+size.stored+
          (nonzero ? pinned::kParameterBytes+(packet_gain!=1.f && (!shifted || size.kind==pair::native_block)
            ? wire::gain_bytes : 0u) : 0u);
    }
    if (preview_bytes==stored_bytes) {
      priced_before_pack=true;
      ++stats.live_prepack_priced;
      const auto quote_started=std::chrono::steady_clock::now();
      const bool real_only=real_budget_route_mode()==2 && p.live_real_route==RealBudgetRoute::kReal;
      p.routed_real+=real_only;
      const bool stock_won=!real_only && p.live_real_stock_wins(p.budget_stock_quote_user,preview_bytes);
      live_prepack_ms=std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-quote_started).count();
      if (stock_won) {
        stats.dither_rate_lost+=shifted;
        p.live_stock_selected_before_pack=true;
        ++stats.exact_real_stock_deferred;
        ++stats.live_pack_avoided;
        stats.ms+=elapsed();
        return false;
      }
    }
  }

  if (preview) {
    for (unsigned i = 0; i < blocks; ++i) p.expected[i] = p.host_sizes[i].stored;
    pack();
    pinned::check(hipMemsetAsync(p.failures.data, 0, sizeof(unsigned), p.queue));
    hipLaunchKernelGGL(check_chunk_modes, dim3(blocks), dim3(1), 0, p.queue,
                       p.chunks.data, p.sizes.data, p.bits.data, p.failures.data);
    pinned::check(hipGetLastError());
    unsigned faults = 0;
    p.get(&faults, p.failures.data, 1);
    p.get(p.host_sizes.data(), p.sizes.data, blocks);
    p.wait();
    if (faults) throw std::runtime_error("compqsim: real label preview disagrees with raw chunk modes");
    for (unsigned i = 0; i < blocks; ++i)
      if (p.expected[i] != p.host_sizes[i].stored)
        throw std::runtime_error("compqsim: real byte quote disagrees with BIT/RZE packet");
  }

  if (shared_wire.active && shifted) {
    // The production quote picks the shorter of mixed or unmixed compact and the
    // initial PFPL BIT/RZE quote, for exactly the same quantized words and Raw mask.
    const auto general_bytes=stored_bytes+rice_saved;
    if (shared_wire.audit) {
      stats.shared_checked_values+=audit_shared_wire(p,real,blocks,grid,bound,packet_gain,rice_masks,general_bytes);
      ++stats.shared_audit_windows;
    }
    ++stats.shared_windows;
    stats.shared_blocks+=blocks;
    stats.shared_general_bytes+=general_bytes;
    stats.shared_compact_bytes+=shared_wire.force_general ? 0u : stored_bytes;
    stats.shared_compact_selected+=rice_saved!=0;
    stats.shared_general_selected+=rice_saved==0;
    stats.shared_forced_general+=shared_wire.force_general;
    stats.shared_gain+=packet_gain!=1.f;
  }
  if (packet_gain != 1.f) {
    hipLaunchKernelGGL(append_gain, dim3(blocks), dim3(1), 0, p.queue,
                       p.sizes.data, p.nested.data, packet_gain, shifted);
    pinned::check(hipGetLastError());
    ++stats.gain_kept;
  }
  if (raw_count) {
    pinned::check(hipMemcpyAsync(p.bits.data, raw_blocks.data(), blocks * sizeof(unsigned),
                                 hipMemcpyHostToDevice, p.queue));
    hipLaunchKernelGGL(write_raw_real, dim3(blocks), dim3(threads), 0, p.queue,
                       p.bits.data, real, p.nested.data);
    pinned::check(hipGetLastError());
    p.wait();
    ++stats.local_kept;
    stats.local_raw_blocks += raw_count;
  }
  if (local_grid_selected) install_local_grid(p, repaired);
  const auto duration = elapsed();
  const auto prior_ms = incumbent ? p.results[0].stats.compress_ms : 0.;
  std::uint64_t actual_bytes=0;
  for (unsigned i = 0; i < blocks; ++i) {
    auto size = p.host_sizes[i];
    if (raw_count && raw_blocks[i]) {
      size = {wire::raw_bytes, pair::raw_block};
      auto& local = p.host_totals[i];
      local.m = {local.n, local.n, 0., 0.};
    }
    auto& out = p.results[i];
    out = {};
    out.meta.layout = compression::PayloadLayout::kAoS;
    out.meta.amplitude_count = kIn;
    if (size.kind == pair::zero_block) {
      out.meta.codec = compression::kCodecZero;
      out.meta.params = compression::ZeroParams{};
    } else {
      const auto* local = local_grid_selected ? repaired.find(i) : nullptr;
      const bool scaled = (local ? local->gain : packet_gain) != 1.f && (!shifted || size.kind==pair::native_block);
      out.meta.codec = scaled ? compression::kCodecRealScaled : compression::kCodecReal;
      out.meta.payload_len = size.stored + (scaled ? wire::gain_bytes : 0u);
      out.meta.params = compression::InterleavedParams{double(local ? local->bound : bound)};
      out.device_payload = p.nested.data + std::size_t(i) * pair::kStride;
      out.stats.native_compress_calls = 1;
      out.stats.native_streams = 1;
    }
    if (priced_before_pack)
      actual_bytes+=communication::envelope_header_size(out.meta)+out.meta.payload_len;
    out.quality = quality(p.host_totals[i]);
    out.stats.prepared_quality = true;
    out.stats.compress_ms = i ? 0. : prior_ms + duration;
  }
  if (priced_before_pack && actual_bytes!=stored_bytes)
    throw std::logic_error("compqsim: prepack Real preview disagrees with committed bytes");
  ++stats.kept;
  stats.dither_kept+=shifted;
  real_proof.published_candidate=true;
  real_proof.shifted_candidate=shifted;
  if (shifted && rice_saved) {
    ++stats.dither_rice_kept;
    stats.dither_rice_chunks+=rice_chunks;
    stats.dither_unmixed_blocks+=unmixed_blocks;
    stats.dither_rice_saved+=rice_saved;
  }
  stats.budget_stock_won+=budget_stock && !deferred_stock;
  stats.near_real_stock_won+=near_real_stock;
  if (deferred_stock) {
    p.live_real_stock_deferred=!priced_before_pack;
    ++stats.exact_real_stock_deferred;
  } else if (budget_stock) p.live_real_reference=stock;
  stats.direct_kept += direct;
  stats.joint_kept += joint_corrected;
  stats.replaced_pair += incumbent;
  stats.stored += stored_bytes;
  if (!prekey_real && !deferred_stock) stats.saved += baseline_bytes - stored_bytes;
  stats.ms += duration;
  return true;
}

template<class State>
void decode(State& p, const NativeDecodeItem* items, unsigned count, hipStream_t queue,
            Reload* descriptors, unsigned* pending_failures) {
  for (unsigned i = 0; i < count; ++i) {
    const auto& item = items[i];
    if (!compression::is_real_projection_codec(item.meta->codec) || !item.output.aos)
      throw std::invalid_argument("compqsim: invalid real-only reload batch");
    const bool scaled = item.meta->codec == compression::kCodecRealScaled;
    const unsigned gain_bytes = scaled ? wire::gain_bytes : 0u;
    if (item.meta->payload_len < wire::minimum_bytes + gain_bytes)
      throw std::invalid_argument("compqsim: truncated real-only reload packet");
    descriptors[i] = {static_cast<const byte*>(item.device_payload), item.meta->payload_len - gain_bytes,
        float(std::get<compression::InterleavedParams>(item.meta->params).error_bound), item.output.aos, scaled};
  }
  pinned::check(hipMemcpyAsync(p.reload.data, descriptors, count * sizeof(Reload),
                              hipMemcpyHostToDevice, queue));
  pinned::check(hipMemsetAsync(p.failures.data, 0, sizeof(unsigned), queue));
  static const bool fuse_reload=[] {
    const bool active=enabled("COMPQSIM_PROOF_REAL_DITHER_FUSE_RELOAD");
    if (active) std::fprintf(stderr,"PROOF_REAL_FUSED_RELOAD active=1\n");
    return active;
  }();
  if (fuse_reload) pair::decode_real_aos(p.reload.data,count,p.failures.data,queue);
  else {
    auto* real=reinterpret_cast<float*>(p.reps.data);
    hipLaunchKernelGGL(prepare_reload,dim3((count+threads-1)/threads),dim3(threads),0,queue,
                       p.reload.data,count,real,p.decode_items.data);
    pinned::check(hipGetLastError());
    pair::decode(p.decode_items.data,count,p.failures.data,queue);
    hipLaunchKernelGGL(scatter,dim3(count),dim3(threads),0,queue,p.reload.data,real,p.failures.data);
    pinned::check(hipGetLastError());
  }
  unsigned failures = 0;
  pinned::check(hipMemcpyAsync(pending_failures ? pending_failures : &failures, p.failures.data,
                              sizeof(unsigned), hipMemcpyDeviceToHost, queue));
  if (pending_failures) return;
  pinned::check(hipStreamSynchronize(queue));
  if (failures) throw std::runtime_error("compqsim: real-only packet failed normal reload");
}

inline void report(Stats& stats) {
  if (!stats.windows) return;
  if (stats.shared_windows || stats.shared_raw_unexpected)
    std::fprintf(stderr,"PROOF_SHARED_QUANT_WIRE windows=%llu blocks=%llu compact=%llu general=%llu "
        "compact_selected=%llu general_selected=%llu gain=%llu raw_unexpected=%llu "
        "audit_windows=%llu checked_values=%llu bit_mismatch=0 forced_general=%llu\n",
        static_cast<unsigned long long>(stats.shared_windows),static_cast<unsigned long long>(stats.shared_blocks),
        static_cast<unsigned long long>(stats.shared_compact_bytes),static_cast<unsigned long long>(stats.shared_general_bytes),
        static_cast<unsigned long long>(stats.shared_compact_selected),static_cast<unsigned long long>(stats.shared_general_selected),
        static_cast<unsigned long long>(stats.shared_gain),static_cast<unsigned long long>(stats.shared_raw_unexpected),
        static_cast<unsigned long long>(stats.shared_audit_windows),static_cast<unsigned long long>(stats.shared_checked_values),
        static_cast<unsigned long long>(stats.shared_forced_general));
  if (stats.dither_rice_saved)
    std::fprintf(stderr,"PROOF_REAL_RECODE kept=%u saved=%llu rice_chunks=%u unmixed_blocks=%u\n",stats.dither_rice_kept,
        static_cast<unsigned long long>(stats.dither_rice_saved),stats.dither_rice_chunks,stats.dither_unmixed_blocks);
  if (stats.dither_tried || stats.dither_range)
    std::fprintf(stderr,"PROOF_REAL_DITHER tried=%u kept=%u norm_low=%u norm_high=%u direction=%u "
        "range=%u rate_lost=%u raw=%u quality=%u\n",stats.dither_tried,stats.dither_kept,
        stats.dither_norm_low,stats.dither_norm_high,stats.dither_direction,stats.dither_range,
        stats.dither_rate_lost,stats.dither_raw,stats.dither_quality);
  if (stats.device_joint_probes)
    std::fprintf(stderr,"REAL_DEVICE_JOINT probes=%u nominated=%u reused=%u missed=%u\n",
                 stats.device_joint_probes,stats.device_joint_nominated,stats.device_joint_reused,stats.device_joint_missed);
  if (stats.split_previews)
    std::fprintf(stderr,"REAL_PREVIEW_SPLIT measurements=%u parts=%u\n",
                 stats.split_previews,preview_split_parts);
  if (stats.preview_readbacks)
    std::fprintf(stderr,"REAL_PREVIEW_READBACK combined=%u fused_layout=%u\n",
                 stats.preview_readbacks,stats.preview_layouts_in_measure);
  if (stats.budget_stock_fast_quotes)
    std::fprintf(stderr,"REAL_FAST_BUDGET_QUOTE exact_real_quotes=%u\n",stats.budget_stock_fast_quotes);
  if (stats.budget_stock_quotes) {
    std::fprintf(stderr,"REAL_BUDGET_STOCK_REFIT first_pass=%u attempts=%u refit_pass=%u "
                         "safe_nomination=%u refit_range=%u raw=%u\n",
        stats.budget_stock_first_pass,stats.budget_stock_refit_attempts,stats.budget_stock_refit_pass,
        stats.budget_stock_refit_safe,stats.budget_stock_refit_range,
        stats.budget_stock_range+stats.budget_stock_unfeasible);
  }
  if (stats.budget_stock_quotes)
    std::fprintf(stderr,"REAL_BUDGET_STOCK quotes=%u feasible=%u raw_range=%u raw_quality=%u kept=%u\n",
        stats.budget_stock_quotes,stats.budget_stock_feasible,stats.budget_stock_range,
        stats.budget_stock_unfeasible,stats.budget_stock_won);
  if (stats.grid_tried)
    std::fprintf(stderr, "REAL_GRID_REPAIR windows=%u tried=%u nonwire=%u gain=%u feasible=%u kept=%u "
                 "multi_tried=%u multi_blocks=%u multi_feasible=%u multi_kept=%u multi_kept_blocks=%u "
                 "after_missing=%u after_quality=%u after_rate=%u\n",
                 stats.windows, stats.grid_tried, stats.grid_nonwire, stats.grid_gain,
                 stats.grid_feasible, stats.grid_kept, stats.grid_multi_tried, stats.grid_multi_blocks,
                 stats.grid_multi_feasible, stats.grid_multi_kept, stats.grid_multi_kept_blocks,
                 stats.grid_after_missing, stats.grid_after_quality, stats.grid_after_rate);
  if (stats.fused_previews)
    std::fprintf(stderr,"REAL_FUSED_PREVIEW previews=%u fused=%u reused_source=%u\n",
                 stats.previews,stats.fused_previews,stats.fused_reused_source);
  if (stats.live_prepack_priced)
    std::fprintf(stderr,"REAL_PREPACK_BUDGET_QUOTE compared=%u packs_avoided=%u\n",
                 stats.live_prepack_priced,stats.live_pack_avoided);
  if (stats.exact_real_stock_deferred)
    std::fprintf(stderr,"REAL_DEFERRED_BUDGET_QUOTE accepted=%u\n",stats.exact_real_stock_deferred);
  if (stats.near_real_stock_quotes)
    std::fprintf(stderr,"REAL_NEAR_BUDGET_STOCK quotes=%u kept=%u\n",
                 stats.near_real_stock_quotes,stats.near_real_stock_won);
  std::fprintf(stderr, "REAL_ENCODE windows=%u eligible=%u exact_real=%u kept=%u replaced_pair=%u "
      "quality_fallback=%u rate_fallback=%u direction_only=%u norm_only=%u direction_and_norm=%u "
      "previews=%u packs=%u stock_quotes=%u stock_cached=%u "
      "direct_windows=%u direct_no_budget=%u direct_range=%u direct_first_pass=%u "
      "direct_grid_refined=%u direct_norm_refined=%u direct_corrected_pass=%u direct_kept=%u "
      "joint_attempts=%u joint_no_interval=%u joint_remeasured=%u joint_pass=%u "
      "joint_measure_rejected=%u joint_v3_fallback=%u joint_kept=%u "
      "stored=%llu saved=%llu ms=%.6f gain_measured=%u gain_pass=%u gain_kept=%u "
      "local_tried=%u local_pass=%u local_kept=%u local_raw_blocks=%u "
      "gain_audit_rejected=%u gain_audit_ideal=%u gain_audit_fp32=%u gain_audit_shorter=%u "
      "validation_decodes=0\n",
      stats.windows, stats.eligible, stats.exact_real, stats.kept, stats.replaced_pair,
      stats.quality_fallback, stats.rate_fallback, stats.direction_only, stats.norm_only,
      stats.direction_and_norm, stats.previews, stats.packs, stats.stock_quotes, stats.stock_cached,
      stats.direct_windows, stats.direct_no_budget, stats.direct_range, stats.direct_first_pass,
      stats.direct_grid_refined, stats.direct_norm_refined, stats.direct_corrected_pass, stats.direct_kept,
      stats.joint_attempts, stats.joint_no_interval, stats.joint_remeasured, stats.joint_pass,
      stats.joint_measure_rejected, stats.joint_v3_fallback, stats.joint_kept,
      static_cast<unsigned long long>(stats.stored),
      static_cast<unsigned long long>(stats.saved), stats.ms,
      stats.gain_measured, stats.gain_pass, stats.gain_kept, stats.local_tried, stats.local_pass,
      stats.local_kept, stats.local_raw_blocks, stats.gain_audit_rejected,
      stats.gain_audit_ideal, stats.gain_audit_fp32, stats.gain_audit_shorter);
  stats = {};
}

}  // namespace real_codec
