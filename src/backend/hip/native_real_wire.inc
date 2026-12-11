// The Real workspace holds one FP32 value for every original complex amplitude.
namespace real_codec {
namespace wire = compression::real_wire;

constexpr unsigned threads = 256;
static_assert(kIn == wire::amplitudes && wire::raw_bytes == real::kBlockBytes);

struct Stats {
  std::uint64_t shared_windows=0, shared_blocks=0, shared_compact_bytes=0, shared_general_bytes=0;
  std::uint64_t shared_compact_selected=0, shared_general_selected=0, shared_raw_unexpected=0;
  unsigned windows = 0, eligible = 0, kept = 0;
  unsigned quality_fallback = 0;
  std::uint64_t dither_rice_saved=0;
  unsigned dither_rice_kept=0,dither_rice_chunks=0,dither_unmixed_blocks=0;
  unsigned dither_tried=0,dither_kept=0,dither_direction=0,dither_range=0,dither_raw=0,dither_quality=0;
  unsigned previews = 0, packs = 0;
  unsigned preview_readbacks = 0;
  unsigned direct_no_budget = 0, direct_range = 0;
  std::uint64_t stored = 0;
  double ms = 0.;
};

// Generate the same QABS labels while reading the AoS input only once.
// Produce the existing Real workspace and quote from the same shared labels.
struct alignas(unsigned long long) RealLabelScratch {
  unsigned words[2 * real::kChunkScalars];
};
static_assert(native_bit_rate::kQuoteScratchWords <= real::kChunkScalars);

__device__ inline unsigned dense_real_dither_word(unsigned word) {
  return word<0x800000u ? word-1u : word;
}

constexpr unsigned dense_real_dither_mask=0x80000000u;

static __global__ __launch_bounds__(TPB) void gather_real_dither(
    const float2* source,float* real,unsigned* labels,float bound,
    native_bit_rate::Chunk* quote,compqsim::backend::hip::native_codec::detail::DGrid grid,bool try_rice,real::RealRicePlanCache* cache) {
  __shared__ RealLabelScratch workspace;
  auto* original=workspace.words;
  auto* symbols=original+real::kChunkScalars;
  const auto first=std::size_t(blockIdx.x)*real::kChunkScalars;
  unsigned live=0, has_zero=0;
  for (unsigned i=threadIdx.x;i<real::kChunkScalars;i+=TPB) {
    const float x=source[first+i].x;
    real[first+i]=x;
    const auto word=compqsim::backend::hip::native_codec::detail::dgrid_word(x,2.f*bound,grid,unsigned(first+i));
    symbols[i]=word;
    labels[first+i]=word;
    live|=word;
    has_zero|=unsigned(x==0.f || word==0u);
  }
  if (!__syncthreads_or(live!=0u)) {
    if (!threadIdx.x) quote[blockIdx.x]={2u,0u};
    return;
  }
  native_bit_rate::quote_label_bytes(symbols,quote,original);
  if (!try_rice) return;
  const bool dense=!__syncthreads_or(has_zero!=0u);
  auto& row=quote[blockIdx.x];
  const unsigned stock=row.bytes;
  if (stock==CS) {
    if (!threadIdx.x && dense) row.live=1u|(CS<<16u);
    return;
  }

  __shared__ real::RicePlan plans[real::batch_rice_groups];
  __shared__ unsigned extent;
  const unsigned mixed_rice=stock>real::batch_rice_min ? real::rice_chunk_quote(symbols,plans,&extent) : stock;
  const unsigned mixed=min(stock,mixed_rice);
  if (cache && mixed_rice<stock) real::save_real_rice_plan(cache[blockIdx.x].mixed,plans,mixed_rice);
  unsigned unmixed=0;
  bool unmixed_rice=false;
  if (dense) {
    for (unsigned i=threadIdx.x;i<real::kChunkScalars;i+=TPB)
      symbols[i]=dense_real_dither_word(labels[first+i]);
    __syncthreads();
    native_bit_rate::quote_label_bytes(symbols,quote,original);
    __syncthreads();
    const auto unmixed_stock=row.bytes;
    const auto alternate_rice=unmixed_stock>real::batch_rice_min
        ? real::rice_chunk_quote(symbols,plans,&extent) : unmixed_stock;
    unmixed_rice=alternate_rice<unmixed_stock;
    unmixed=min(unmixed_stock,alternate_rice);
    if (unmixed>=CS) { unmixed=0; unmixed_rice=false; }
    if (cache && unmixed_rice) real::save_real_rice_plan(cache[blockIdx.x].unmixed,plans,alternate_rice);
  }
  if (!threadIdx.x) {
    // A Raw chunk stays Raw, while a coded chunk must remain coded.
    const auto mixed_previous=mixed<stock ? stock : 0u;
    row={mixed,1u|(mixed_previous<<1u)|(unmixed<<16u)|
        (unmixed_rice ? dense_real_dither_mask : 0u)};
  }
}


static __global__ __launch_bounds__(TPB) void gather_labels(
    const float2* source, float* real, unsigned* labels, float bound) {
  __shared__ RealLabelScratch workspace;
  auto* original = workspace.words;
  auto* symbols = original + real::kChunkScalars;
  const auto start = std::size_t(blockIdx.x) * real::kChunkScalars;
  for (unsigned i = threadIdx.x; i < real::kChunkScalars; i += TPB) {
    const float value = source[start + i].x;
    original[i] = __float_as_uint(value);
    real[start + i] = value;
  }
  __syncthreads();
  int extent = CS;
  d_QABS_4(extent, reinterpret_cast<byte*>(original), reinterpret_cast<byte*>(symbols), bound,
           std::numeric_limits<float>::infinity());
  __syncthreads();
  for (unsigned i = threadIdx.x; i < real::kChunkScalars; i += TPB) labels[start + i] = symbols[i];
}

// Translate the label quote to the same per-chunk and whole-block choices
// made by native_real_codec::make_headers. Only the winning candidate is packed.
static __device__ __forceinline__ void make_preview_layout(unsigned block,
    const native_bit_rate::Chunk* quote, real::Chunk* chunks, real::Block* sizes, unsigned* raw_chunks) {
  const auto base = block * real::kChunksPerBlock;
  unsigned end = real::kNativeHeaderBytes, nonzero = 0, raw_mask = 0;
  for (unsigned i = 0; i < real::kChunksPerBlock; ++i) {
    const auto row = quote[base + i];
    chunks[base + i] = {row.bytes, row.live, end};
    end += row.bytes;
    nonzero |= row.live;
    raw_mask |= unsigned(row.bytes == CS) << i;
  }
  raw_chunks[block] = raw_mask;
  if (!nonzero) sizes[block] = {0u, real::zero_block};
  else if (end + pinned::kParameterBytes >= real::kBlockBytes)
    sizes[block] = {real::kBlockBytes, real::raw_block};
  else sizes[block] = {end, real::native_block};
}

static __global__ void preview_layout(const native_bit_rate::Chunk* quote, real::Chunk* chunks,
                                     real::Block* sizes, unsigned* raw_chunks) {
  make_preview_layout(blockIdx.x,quote,chunks,sizes,raw_chunks);
}

struct RealPreviewRecord {
  Initial moments;
  real::Block size;
  unsigned raw_mask=0, rice_saved=0;
  unsigned rice_chunks=0;
};


static __global__ void measure_real_dither(
    const float* real,unsigned* labels,native_bit_rate::Chunk* quote,
    real::Chunk* chunks,real::Block* sizes,unsigned* bits,float bound,
    compqsim::backend::hip::native_codec::detail::DGrid grid,RealPreviewRecord* output,unsigned* rice_masks) {
  const unsigned lane=threadIdx.x, block=blockIdx.x;
  unsigned saved=0,rice_chunks=0;
  if (!lane) {
    if (rice_masks) {
      auto* rows=quote+block*real::kChunksPerBlock;
      unsigned stock_extent=real::kNativeHeaderBytes;
      unsigned mixed_extent=stock_extent,unmixed_extent=stock_extent;
      bool dense=true;
      for (unsigned i=0;i<real::kChunksPerBlock;++i) {
        const auto row=rows[i];
        const unsigned stock=(row.live>>1u)&0x7fffu;
        const unsigned unmixed=(row.live>>16u)&0x7fffu;
        stock_extent+=stock ? stock : row.bytes;
        mixed_extent+=row.bytes;
        unmixed_extent+=unmixed;
        dense&=unmixed!=0u;
      }
      const bool native=stock_extent+pinned::kParameterBytes<real::kBlockBytes;
      const bool unmixed=native && dense && unmixed_extent<mixed_extent;
      unsigned mask=0;
      for (unsigned i=0;i<real::kChunksPerBlock;++i) {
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
    const bool coded=kind==real::native_block && chunks[at/real::kChunkScalars].length!=CS;
    const auto word=labels[at];
    if (unmixed && coded) labels[at]=dense_real_dither_word(word);
    const float q=coded ? compqsim::backend::hip::native_codec::detail::dgrid_value(word,2.f*bound,grid,unsigned(at))
                         : (kind==real::zero_block ? 0.f : x);
    observe(local,make_float2(x,0.f),make_float2(q,0.f));
  }
  __shared__ Initial sums[threads];
  sums[lane]=local;
  __syncthreads();
  for (unsigned stride=threads/2;stride;stride/=2u) {
    if (lane<stride) sums[lane]=add(sums[lane],sums[lane+stride]);
    __syncthreads();
  }
  if (!lane) output[block]={sums[0],sizes[block],bits[block],saved,
                            rice_chunks|(unmixed ? dense_real_dither_mask : 0u)};
}

static __global__ void mark_real_dither(const real::Block* sizes,byte* packets,const unsigned* rice_masks,
                                        compqsim::backend::hip::native_codec::detail::DGrid grid) {
  const auto block=blockIdx.x;
  if (sizes[block].kind!=real::native_block) return;
  auto* header=reinterpret_cast<unsigned*>(packets+std::size_t(block)*real::kStride);
  header[0]=real::kBlockBytes | compqsim::backend::hip::native_codec::detail::dgrid_on | compqsim::backend::hip::native_codec::detail::dgrid_mixed;
  header[1]=grid.a;
  header[3]=compqsim::backend::hip::native_codec::detail::dgrid_mod(static_cast<unsigned long long>(grid.a)*block*kIn+grid.b);
  const auto mask=rice_masks ? rice_masks[block] : 0u;
  if (mask&dense_real_dither_mask) header[0]&=~compqsim::backend::hip::native_codec::detail::dgrid_mixed;
  if (!(mask&0xffffu)) return;
  header[3]|=0x80000000u;
  auto* directory=reinterpret_cast<unsigned short*>(header+4u);
  for (unsigned i=0;i<real::kChunksPerBlock;++i)
    if ((mask>>i)&1u) directory[i]|=real::batch_rice_bit;
}

constexpr unsigned preview_split_parts=4;
constexpr unsigned preview_split_lanes=threads/preview_split_parts;
static_assert(threads==256 && preview_split_lanes==64);

struct RealPreviewReadback {
  pinned::Device<RealPreviewRecord> device;
  pinned::Device<Initial> split;
  void* host=nullptr;

  explicit RealPreviewReadback(std::size_t count) : device(count),
      split(count*preview_split_parts) {
    pinned::check(hipHostMalloc(&host,count*sizeof(RealPreviewRecord),hipHostMallocDefault));
  }
  ~RealPreviewReadback() { if (host) (void)hipHostFree(host); }
  RealPreviewReadback(const RealPreviewReadback&)=delete;
  RealPreviewReadback& operator=(const RealPreviewReadback&)=delete;
};

struct EncodeWorkspace {
  explicit EncodeWorkspace(std::size_t count)
      : labels(count*real::kBlockScalars), chunks(count*real::kChunksPerBlock),
        sizes(count), scratch(count*real::kBlockBytes), nested(count*real::kStride), bits(count),
        quotes(count*pinned::kChunksPerBlock), rice_masks(rice_mask_count(count)),
        rice_plans(rice_plan_count(count)), preview(count), host_totals(count), host_sizes(count) {}

  static std::uint64_t device_bytes(std::size_t count) {
    return count*(real::kBlockScalars*sizeof(unsigned) +
        real::kChunksPerBlock*sizeof(real::Chunk) + sizeof(real::Block) +
        real::kBlockBytes + real::kStride + sizeof(unsigned) +
        pinned::kChunksPerBlock*sizeof(native_bit_rate::Chunk) +
        sizeof(RealPreviewRecord) + preview_split_parts*sizeof(Initial)) +
        rice_mask_count(count)*sizeof(unsigned) + rice_plan_count(count)*sizeof(real::RealRicePlanCache);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(EncodeWorkspace) + count*(sizeof(RealPreviewRecord)+sizeof(Initial)+sizeof(real::Block));
  }

  pinned::Device<unsigned> labels;
  pinned::Device<real::Chunk> chunks;
  pinned::Device<real::Block> sizes;
  pinned::Device<byte> scratch,nested;
  pinned::Device<unsigned> bits;
  pinned::Device<native_bit_rate::Chunk> quotes;
  pinned::Device<unsigned> rice_masks;
  pinned::Device<real::RealRicePlanCache> rice_plans;
  RealPreviewReadback preview;
  std::vector<Initial> host_totals;
  std::vector<real::Block> host_sizes;
  Stats stats;
  unsigned no_plan=0;

 private:
  static std::size_t rice_mask_count(std::size_t count) {
    return enabled("COMPQSIM_PROOF_REAL_DITHER_RECODE") ? count : 0u;
  }
  static std::size_t rice_plan_count(std::size_t count) {
    return enabled("COMPQSIM_PROOF_REAL_DITHER_FAST_RATE") ? count*real::kChunksPerBlock : 0u;
  }
};

struct Workspace {
  Workspace(std::size_t count,hipStream_t stream,bool encode_enabled)
      : queue(stream), reps(count*kIn/2u), reload(count), decode_items(count), failures(1),
        host_reload(count), encoder(encode_enabled ? std::make_unique<EncodeWorkspace>(count) : nullptr) {}

  static std::uint64_t device_bytes(std::size_t count,bool encode_enabled) {
    return count*(kIn/2u*sizeof(float2)+sizeof(Reload)+sizeof(real::DecodeItem))+sizeof(unsigned) +
        (encode_enabled ? EncodeWorkspace::device_bytes(count) : 0u);
  }
  static std::uint64_t host_bytes(std::size_t count,bool encode_enabled) {
    return count*sizeof(Reload)+(encode_enabled ? EncodeWorkspace::host_bytes(count) : 0u);
  }

  template<class T> void get(T* host,const T* device,std::size_t n) const {
    pinned::check(hipMemcpyAsync(host,device,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }
  void wait() const { pinned::check(hipStreamSynchronize(queue)); }

  hipStream_t queue;
  // A Real packet can still be decoded when nomination for new Real packets is disabled.
  pinned::Device<float2> reps;
  pinned::Device<Reload> reload;
  pinned::Device<real::DecodeItem> decode_items;
  pinned::Device<unsigned> failures;
  std::vector<Reload> host_reload;
  std::unique_ptr<EncodeWorkspace> encoder;
};

static __global__ __launch_bounds__(preview_split_lanes) void split_real_measure(
    const float* real,const unsigned* labels,const real::Chunk* chunks,const real::Block* sizes,
    float bound,Initial* output) {
  const unsigned lane=threadIdx.x, part=blockIdx.x, block=blockIdx.y;
  const unsigned first_lane=preview_split_parts*lane+part;
  const auto first=std::size_t(block)*kIn;
  const auto* layout=chunks+std::size_t(block)*real::kChunksPerBlock;
  const auto kind=sizes[block].kind;
  Initial local{};
  for (unsigned chunk=0;chunk<real::kChunksPerBlock;++chunk) {
    const bool coded=kind==real::native_block && layout[chunk].length!=CS;
    const auto chunk_first=first+chunk*real::kChunkScalars;
    for (unsigned i=first_lane;i<real::kChunkScalars;i+=threads) {
      const auto at=chunk_first+i;
      const auto x=real[at];
      const unsigned label=coded ? labels[at] : 0u;
      const auto q=coded ? pinned::decode_label(label,bound) : kind==real::zero_block ? 0.f : x;
      observe(local,make_float2(x,0.f),make_float2(q,0.f));
    }
  }
  // The old 256-lane reduction combines strides 128,64,...,1. Interleaving
  // original lanes by part keeps all strides >=4 local and unchanged.
  __shared__ Initial partial[preview_split_lanes];
  partial[lane]=local;
  __syncthreads();
  for (unsigned stride=preview_split_lanes/2;stride;stride/=2u) {
    if (lane<stride) partial[lane]=add(partial[lane],partial[lane+stride]);
    __syncthreads();
  }
  if (!lane) output[block*preview_split_parts+part]=partial[0];
}

static __global__ void finish_split_real_measure(const Initial* partial,
    const real::Block* sizes,RealPreviewRecord* output,unsigned blocks) {
  const unsigned block=blockIdx.x*blockDim.x+threadIdx.x;
  if (block>=blocks) return;
  const auto* row=partial+block*preview_split_parts;
  const auto even=add(row[0],row[2]);
  const auto odd=add(row[1],row[3]);
  output[block]={add(even,odd),sizes[block]};
}

static __global__ void prepare_reload(const Reload* items, unsigned count, float* real,
                                     real::DecodeItem* decoded) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto item = items[i];
  const auto kind = item.length == wire::raw_bytes ? real::raw_block : real::native_block;
  decoded[i] = {item.packet, real + std::size_t(i) * kIn, {item.length, kind}, item.bound};
}

static __global__ void scatter(const Reload* items, const float* real, unsigned* failures) {
  if (*failures) return;
  const auto block = blockIdx.x;
  const auto item = items[block];
  const auto* source = real + std::size_t(block) * kIn;
  for (unsigned i = threadIdx.x; i < kIn; i += threads)
    item.output[i] = make_float2(source[i], 0.f);
}

extern "C" void compqsim_final_proof_epoch(std::size_t*,unsigned*);

struct UniformRealProofReceipt {
  std::size_t stage=0;
  unsigned trial=0;
  std::uint64_t ordinal=0;
  const BlockId* ids=nullptr;
  bool published_candidate=false;
  bool shifted_candidate=false;

  void before_key(const BlockId* physical,unsigned blocks,const Initial& input,float half) {
    if (!enabled("COMPQSIM_PROOF_REAL_RECEIPTS")) return;
    if (enabled("COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY"))
      throw std::logic_error("compqsim: Real proof receipts require fresh random keys");
    if (!physical || !blocks || !input.active || input.imaginary_bits!=0u || input.active>std::uint64_t(blocks)*kIn)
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
        "active=%llu n=%.17g half=%.17g gain=1 ids=%s key_source=getrandom\n",
        stage,trial,static_cast<unsigned long long>(ordinal),blocks,kIn,
        static_cast<unsigned long long>(input.active),input.n,double(half),slots.c_str());
  }

  void preview(unsigned i,const RealPreviewRecord& row) const {
    if (!ordinal) return;
    const auto& m=row.moments;
    const auto wire_kind=row.size.kind==real::native_block ? "coded" :
        row.size.kind==real::raw_block ? "raw" : "zero";
    std::fprintf(stderr,"PROOF_REAL_PREVIEW stage=%zu trial=%u real=%llu block=%llu first=%llu "
        "kind=%s raw_mask=%u n=%.17g q=%.17g e=%.17g mr=%.17g mi=%.17g\n",
        stage,trial,static_cast<unsigned long long>(ordinal),static_cast<unsigned long long>(ids[i]),
        static_cast<unsigned long long>(i)*kIn,wire_kind,row.raw_mask,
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


bool encode(Workspace& workspace, const float2* source, unsigned blocks, const BlockId* ids,
            const Initial& observed,NativeStructureCodec::Offer offer,
            std::vector<PlanarEncodeResult>& results) {
  auto& p=*workspace.encoder;
  const auto queue=workspace.queue;
  UniformRealProofReceipt real_proof;
  auto& stats = p.stats;
  ++stats.windows;
  if (observed.imaginary_bits || !(observed.n > 0.) || !std::isfinite(observed.n)) return false;
  ++stats.eligible;
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  const auto reject = [&](unsigned& counter) { ++counter; stats.ms += elapsed(); return false; };

  const bool deterministic_prekey=deterministic_prekey_route_enabled();
  float bound=0.f;
  const double real_budget=real_nominal_allowance(offer,observed.n);
  if (!(real_budget>0.) || !observed.active) return reject(stats.direct_no_budget);
  if (!real_nearest_pitch(observed.n,observed.active,real_budget,bound))
    return reject(stats.direct_range);

  auto* real = reinterpret_cast<float*>(workspace.reps.data);
  const auto scalars = std::size_t(blocks) * kIn;
  static const bool dither_enabled=enabled("COMPQSIM_PROOF_REAL_DITHER");
  static const bool shared_quant=enabled("COMPQSIM_PROOF_SHARED_QUANT");
  auto* const rice_masks=p.rice_masks.data;
  std::uint64_t rice_saved=0;
  unsigned rice_chunks=0,unmixed_blocks=0;
  bool shifted=false;
  compqsim::backend::hip::native_codec::detail::DGrid grid{};
  if (!deterministic_prekey && dither_enabled && scalars<2147483647u) {
    float proposed=0.f;
    if (real_dither_pitch(observed.n,observed.active,offer,proposed)) {
      ++stats.dither_tried;
      shifted=true;
      bound=proposed;
      real_proof.before_key(ids,blocks,observed,bound);
      grid={real_dither_key(),real_dither_key(),true,true};
    } else ++stats.dither_range;
  }
  if (!deterministic_prekey && !shifted) {
    // Admission may fail before entropy is read. Let the unchanged Generic
    // path nominate its own grid and apply its normal local quality fallback.
    ++p.no_plan;
    return false;
  }
  auto& readback=p.preview;
  ++stats.previews;
  const auto chunks=blocks*real::kChunksPerBlock;
  if (shifted) {
    hipLaunchKernelGGL(gather_real_dither,dim3(chunks),dim3(TPB),0,queue,
                       source,real,p.labels.data,bound,p.quotes.data,grid,rice_masks!=nullptr,p.rice_plans.data);
  } else {
    hipLaunchKernelGGL(gather_labels,dim3(chunks),dim3(TPB),0,queue,
                       source,real,p.labels.data,bound);
    hipLaunchKernelGGL(native_bit_rate::quote_chunks,dim3(chunks),dim3(TPB),0,queue,
                       real,p.labels.data,bound,p.quotes.data);
  }
  pinned::check(hipGetLastError());

  if (shifted) {
    hipLaunchKernelGGL(measure_real_dither,dim3(blocks),dim3(threads),0,queue,
                       real,p.labels.data,p.quotes.data,p.chunks.data,p.sizes.data,p.bits.data,
                       bound,grid,readback.device.data,rice_masks);
  } else {
    hipLaunchKernelGGL(preview_layout,dim3(blocks),dim3(1),0,queue,
                       p.quotes.data,p.chunks.data,p.sizes.data,p.bits.data);
    const dim3 work(preview_split_parts,blocks);
    hipLaunchKernelGGL(split_real_measure,work,dim3(preview_split_lanes),0,queue,
                       real,p.labels.data,p.chunks.data,p.sizes.data,bound,readback.split.data);
    hipLaunchKernelGGL(finish_split_real_measure,dim3((blocks+63u)/64u),dim3(64),0,queue,
                       readback.split.data,p.sizes.data,readback.device.data,blocks);
    ++stats.preview_readbacks;
  }
  pinned::check(hipGetLastError());
  auto* host=static_cast<unsigned char*>(readback.host);
  workspace.get(host,reinterpret_cast<const unsigned char*>(readback.device.data),blocks*sizeof(RealPreviewRecord));
  workspace.wait();

  Initial total{};
  std::uint64_t stored_bytes=0;
  bool has_raw=false;
  for (unsigned i=0;i<blocks;++i) {
    RealPreviewRecord row;
    std::memcpy(&row,host+i*sizeof(row),sizeof(row));
    p.host_totals[i]=row.moments;
    p.host_sizes[i]=row.size;
    total=add(total,row.moments);
    stored_bytes+=pinned::kEnvelopeBytes+row.size.stored+
        (row.size.kind!=real::zero_block ? pinned::kParameterBytes : 0u);
    if (shifted) {
      real_proof.preview(i,row);
      has_raw|=row.raw_mask!=0u || row.size.kind==real::raw_block;
      rice_saved+=row.rice_saved;
      rice_chunks+=row.rice_chunks&0xffffu;
      unmixed_blocks+=unsigned((row.rice_chunks&dense_real_dither_mask)!=0u);
    }
  }
  const bool feasible=real_accepts(total,offer);
  if (shifted) {
    stats.dither_raw+=has_raw;
    stats.dither_direction+=!feasible;
    const bool unexpected_shared_raw=shared_quant && has_raw;
    stats.shared_raw_unexpected+=unexpected_shared_raw;
    if (!feasible || unexpected_shared_raw) {
      ++stats.dither_quality;
      return reject(stats.quality_fallback);
    }
  } else if (!feasible) return reject(stats.quality_fallback);

  // Preview statistics have been consumed. Reuse the readback for the actual
  // packed lengths and Raw mode check, produced together with the headers.
  static_assert(sizeof(real::PackRecord) <= sizeof(RealPreviewRecord));
  static_assert(alignof(real::PackRecord) <= alignof(RealPreviewRecord));
  auto* packed = reinterpret_cast<real::PackRecord*>(readback.device.data);
  ++stats.packs;
  real::pack_labels(real,p.labels.data,blocks,bound,p.scratch.data,p.chunks.data,
                    p.sizes.data,p.nested.data,p.bits.data,packed,queue,
                    shifted ? rice_masks : nullptr,p.rice_plans.data);
  if (shifted) {
    hipLaunchKernelGGL(mark_real_dither,dim3(blocks),dim3(1),0,queue,
                       p.sizes.data,p.nested.data,rice_masks,grid);
    pinned::check(hipGetLastError());
  }
  workspace.get(host, reinterpret_cast<const unsigned char*>(packed), blocks*sizeof(real::PackRecord));
  workspace.wait();
  bool bad_mode = false, bad_size = false;
  for (unsigned i = 0; i < blocks; ++i) {
    real::PackRecord row;
    std::memcpy(&row, host + i*sizeof(row), sizeof(row));
    bad_mode |= row.mode_mismatch != 0;
    bad_size |= p.host_sizes[i].stored != row.block.stored;
    p.host_sizes[i] = row.block;
  }
  if (bad_mode) throw std::runtime_error("compqsim: real label preview disagrees with raw chunk modes");
  if (bad_size) throw std::runtime_error("compqsim: real byte quote disagrees with BIT/RZE packet");

  if (shared_quant && shifted) {
    // The production quote picks the shorter of mixed or unmixed compact and the
    // initial PFPL BIT/RZE quote, for exactly the same quantized words and Raw mask.
    const auto general_bytes=stored_bytes+rice_saved;
    ++stats.shared_windows;
    stats.shared_blocks+=blocks;
    stats.shared_general_bytes+=general_bytes;
    stats.shared_compact_bytes+=stored_bytes;
    stats.shared_compact_selected+=rice_saved!=0;
    stats.shared_general_selected+=rice_saved==0;
  }
  const auto duration = elapsed();
  for (unsigned i = 0; i < blocks; ++i) {
    const auto size = p.host_sizes[i];
    auto& out = results[i];
    out = {};
    out.meta.layout = compression::PayloadLayout::kAoS;
    out.meta.amplitude_count = kIn;
    if (size.kind == real::zero_block) {
      out.meta.codec = compression::kCodecZero;
      out.meta.params = compression::ZeroParams{};
    } else {
      out.meta.codec = compression::kCodecReal;
      out.meta.payload_len = size.stored;
      out.meta.params = compression::InterleavedParams{double(bound)};
      out.device_payload = p.nested.data + std::size_t(i) * real::kStride;
      out.stats.native_compress_calls = 1;
      out.stats.native_streams = 1;
    }
    out.quality = quality(p.host_totals[i]);
    out.stats.prepared_quality = true;
    out.stats.compress_ms = i ? 0. : duration;
  }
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
  stats.stored += stored_bytes;
  stats.ms += duration;
  return true;
}

void decode(Workspace& p, const NativeDecodeItem* items, unsigned count) {
  const auto queue = p.queue;
  auto* descriptors = p.host_reload.data();
  for (unsigned i = 0; i < count; ++i) {
    const auto& item = items[i];
    if (!compression::is_real_projection_codec(item.meta->codec) || !item.output.aos)
      throw std::invalid_argument("compqsim: invalid real-only reload batch");
    if (item.meta->payload_len < wire::minimum_bytes)
      throw std::invalid_argument("compqsim: truncated real-only reload packet");
    descriptors[i] = {static_cast<const byte*>(item.device_payload), item.meta->payload_len,
        float(std::get<compression::InterleavedParams>(item.meta->params).error_bound), item.output.aos};
  }
  pinned::check(hipMemcpyAsync(p.reload.data, descriptors, count * sizeof(Reload),
                              hipMemcpyHostToDevice, queue));
  pinned::check(hipMemsetAsync(p.failures.data, 0, sizeof(unsigned), queue));
  static const bool fuse_reload=[] {
    const bool active=enabled("COMPQSIM_PROOF_REAL_DITHER_FUSE_RELOAD");
    if (active) std::fprintf(stderr,"PROOF_REAL_FUSED_RELOAD active=1\n");
    return active;
  }();
  if (fuse_reload) real::decode_real_aos(p.reload.data,count,p.failures.data,queue);
  else {
    auto* real=reinterpret_cast<float*>(p.reps.data);
    hipLaunchKernelGGL(prepare_reload,dim3((count+threads-1)/threads),dim3(threads),0,queue,
                       p.reload.data,count,real,p.decode_items.data);
    pinned::check(hipGetLastError());
    real::decode(p.decode_items.data,count,p.failures.data,queue);
    hipLaunchKernelGGL(scatter,dim3(count),dim3(threads),0,queue,p.reload.data,real,p.failures.data);
    pinned::check(hipGetLastError());
  }
  unsigned failures = 0;
  pinned::check(hipMemcpyAsync(&failures, p.failures.data,
                              sizeof(unsigned), hipMemcpyDeviceToHost, queue));
  pinned::check(hipStreamSynchronize(queue));
  if (failures) throw std::runtime_error("compqsim: real-only packet failed normal reload");
}

inline void report(Stats& stats) {
  if (!stats.windows) return;
  if (stats.shared_windows || stats.shared_raw_unexpected)
    std::fprintf(stderr,"PROOF_SHARED_QUANT_WIRE windows=%llu blocks=%llu compact=%llu general=%llu "
        "compact_selected=%llu general_selected=%llu raw_unexpected=%llu\n",
        static_cast<unsigned long long>(stats.shared_windows),static_cast<unsigned long long>(stats.shared_blocks),
        static_cast<unsigned long long>(stats.shared_compact_bytes),static_cast<unsigned long long>(stats.shared_general_bytes),
        static_cast<unsigned long long>(stats.shared_compact_selected),static_cast<unsigned long long>(stats.shared_general_selected),
        static_cast<unsigned long long>(stats.shared_raw_unexpected));
  if (stats.dither_rice_saved)
    std::fprintf(stderr,"PROOF_REAL_RECODE kept=%u saved=%llu rice_chunks=%u unmixed_blocks=%u\n",stats.dither_rice_kept,
        static_cast<unsigned long long>(stats.dither_rice_saved),stats.dither_rice_chunks,stats.dither_unmixed_blocks);
  if (stats.dither_tried || stats.dither_range)
    std::fprintf(stderr,"PROOF_REAL_DITHER tried=%u kept=%u direction=%u range=%u raw=%u quality=%u\n",
        stats.dither_tried,stats.dither_kept,stats.dither_direction,stats.dither_range,stats.dither_raw,stats.dither_quality);
  if (stats.preview_readbacks) {
    std::fprintf(stderr,"REAL_PREVIEW_SPLIT measurements=%u parts=%u\n",
                 stats.preview_readbacks,preview_split_parts);
    std::fprintf(stderr,"REAL_PREVIEW_READBACK combined=%u fused_layout=0\n",
                 stats.preview_readbacks);
  }
  std::fprintf(stderr, "REAL_ENCODE windows=%u eligible=%u exact_real=%u kept=%u "
      "quality_fallback=%u previews=%u packs=%u direct_no_budget=%u direct_range=%u "
      "stored=%llu ms=%.6f validation_decodes=0\n",
      stats.windows,stats.eligible,stats.eligible,stats.kept,stats.quality_fallback,
      stats.previews,stats.packs,stats.direct_no_budget,stats.direct_range,
      static_cast<unsigned long long>(stats.stored),stats.ms);
  stats = {};
}

}  // namespace real_codec
