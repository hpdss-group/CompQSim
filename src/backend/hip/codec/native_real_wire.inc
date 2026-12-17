// The Real workspace holds one FP32 value for every original complex amplitude.
namespace real_codec {
namespace wire = compression::real_wire;

constexpr unsigned threads = 256;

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


// Translate the label quote to the same per-chunk and whole-block choices
// made by native_real_codec::make_headers. Only the winning candidate is
// packed. Raw-chunk marking is per subchunk (one byte each), so any
// subchunk count fits; returns whether any subchunk previewed Raw.
static __device__ __forceinline__ unsigned make_preview_layout(unsigned block,
    const native_bit_rate::Chunk* quote, real::Chunk* chunks, real::Block* sizes,
    byte* raw_flags, real::Geometry g) {
  const auto base = block * g.chunks;
  unsigned end = g.header_bytes, nonzero = 0, raw_any = 0;
  for (unsigned i = 0; i < g.chunks; ++i) {
    const auto row = quote[base + i];
    chunks[base + i] = {row.bytes, row.live, end};
    end += row.bytes;
    nonzero |= row.live;
    const unsigned raw = unsigned(row.bytes == CS);
    raw_flags[base + i] = static_cast<byte>(raw);
    raw_any |= raw;
  }
  if (!nonzero) sizes[block] = {0u, real::zero_block};
  else if (end + pinned::kParameterBytes >= g.block_bytes)
    sizes[block] = {g.block_bytes, real::raw_block};
  else sizes[block] = {end, real::native_block};
  return raw_any;
}

struct RealPreviewRecord {
  Initial moments;
  real::Block size;
  unsigned raw_any=0;
};


static __global__ void measure_real_dither(
    const float* real,unsigned* labels,native_bit_rate::Chunk* quote,
    real::Chunk* chunks,real::Block* sizes,byte* raw_flags,float bound,
    compqsim::backend::hip::native_codec::detail::DGrid grid,RealPreviewRecord* output,
    byte* rice_flags,byte* rice_modes,real::Geometry g) {
  const unsigned lane=threadIdx.x, block=blockIdx.x;
  __shared__ unsigned shared_raw_any;
  if (!lane) {
    if (rice_flags && rice_modes) {
      auto* rows=quote+block*g.chunks;
      unsigned stock_extent=g.header_bytes;
      unsigned mixed_extent=stock_extent,unmixed_extent=stock_extent;
      bool dense=true;
      for (unsigned i=0;i<g.chunks;++i) {
        const auto row=rows[i];
        const unsigned stock=(row.live>>1u)&0x7fffu;
        const unsigned unmixed=(row.live>>16u)&0x7fffu;
        stock_extent+=stock ? stock : row.bytes;
        mixed_extent+=row.bytes;
        unmixed_extent+=unmixed;
        dense&=unmixed!=0u;
      }
      const bool native=stock_extent+pinned::kParameterBytes<g.block_bytes;
      const bool unmixed_mode=native && dense && unmixed_extent<mixed_extent;
      for (unsigned i=0;i<g.chunks;++i) {
        const auto row=rows[i];
        const unsigned stock=(row.live>>1u)&0x7fffu;
        byte flag=0;
        if (unmixed_mode) {
          rows[i]={(row.live>>16u)&0x7fffu,1u};
          flag=byte((row.live&dense_real_dither_mask)!=0u);
        } else if (native) {
          flag=byte(stock!=0u);
        } else if (stock) {
          rows[i]={stock,1u};
        }
        rice_flags[block*g.chunks+i]=flag;
      }
      rice_modes[block]=byte(unmixed_mode);
    }
    shared_raw_any=make_preview_layout(block,quote,chunks,sizes,raw_flags,g);
  }
  __syncthreads();
  const auto first=std::size_t(block)*g.amplitudes;
  const auto kind=sizes[block].kind;
  const bool unmixed=rice_modes && rice_modes[block];
  Initial local{};
  for (unsigned i=lane;i<g.amplitudes;i+=threads) {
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
  if (!lane) output[block]={sums[0],sizes[block],shared_raw_any};
}

static __global__ void mark_real_dither(const real::Block* sizes,byte* packets,const byte* rice_flags,
                                        const byte* rice_modes,
                                        compqsim::backend::hip::native_codec::detail::DGrid grid,
                                        real::Geometry g) {
  const auto block=blockIdx.x;
  if (sizes[block].kind!=real::native_block) return;
  auto* header=reinterpret_cast<unsigned*>(packets+std::size_t(block)*g.stride);
  // The dither header stores only the low 28 bits of the raw extent; the
  // remaining bits are dither mode flags. At b>=26 the full extent would
  // collide with those flags (at b=28 it *is* the mixed flag), and every
  // validator already derives the extent from the amplitude count.
  header[0]=(g.block_bytes & compqsim::backend::hip::native_codec::detail::dgrid_bytes_mask) | compqsim::backend::hip::native_codec::detail::dgrid_on | compqsim::backend::hip::native_codec::detail::dgrid_mixed;
  header[1]=grid.a;
  header[3]=compqsim::backend::hip::native_codec::detail::dgrid_mod(static_cast<unsigned long long>(grid.a)*block*g.amplitudes+grid.b);
  if (rice_modes && rice_modes[block]) header[0]&=~compqsim::backend::hip::native_codec::detail::dgrid_mixed;
  if (!rice_flags) return;
  bool any_rice=false;
  auto* directory=reinterpret_cast<unsigned short*>(header+4u);
  for (unsigned i=0;i<g.chunks;++i)
    if (rice_flags[block*g.chunks+i]) { directory[i]|=real::batch_rice_bit; any_rice=true; }
  if (any_rice) header[3]|=0x80000000u;
}

struct RealPreviewReadback {
  pinned::Device<RealPreviewRecord> device;
  void* host=nullptr;

  explicit RealPreviewReadback(std::size_t count) : device(count) {
    pinned::check(hipHostMalloc(&host,count*sizeof(RealPreviewRecord),hipHostMallocDefault));
  }
  ~RealPreviewReadback() { if (host) (void)hipHostFree(host); }
  RealPreviewReadback(const RealPreviewReadback&)=delete;
  RealPreviewReadback& operator=(const RealPreviewReadback&)=delete;
};

struct EncodeWorkspace {
  EncodeWorkspace(std::size_t count, bool dither_key_replay, unsigned amplitudes)
      : g_(real::geometry_for(amplitudes)),
        labels(count*g_.amplitudes), chunks(count*g_.chunks),
        sizes(count), scratch(count*g_.block_bytes), nested(count*g_.stride),
        raw_flags(count*g_.chunks), quotes(count*g_.chunks),
        rice_flags(count*g_.chunks), rice_modes(count),
        rice_plans(count*g_.chunks), preview(count), host_totals(count), host_sizes(count),
        replay_enabled(dither_key_replay) {}

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes) {
    const auto g = real::geometry_for(amplitudes);
    return count*(std::uint64_t(g.amplitudes)*sizeof(unsigned) +
        std::uint64_t(g.chunks)*sizeof(real::Chunk) + sizeof(real::Block) +
        g.block_bytes + g.stride + std::uint64_t(g.chunks)*sizeof(byte) +
        std::uint64_t(g.chunks)*sizeof(native_bit_rate::Chunk) +
        sizeof(RealPreviewRecord)) +
        std::uint64_t(count)*g.chunks*sizeof(byte) + count*sizeof(byte) +
        std::uint64_t(count)*g.chunks*sizeof(real::RealRicePlanCache);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(EncodeWorkspace) + count*(sizeof(RealPreviewRecord)+sizeof(Initial)+sizeof(real::Block));
  }

  const real::Geometry g_;
  pinned::Device<unsigned> labels;
  pinned::Device<real::Chunk> chunks;
  pinned::Device<real::Block> sizes;
  pinned::Device<byte> scratch,nested;
  pinned::Device<byte> raw_flags;
  pinned::Device<native_bit_rate::Chunk> quotes;
  // Per-subchunk Rice flags plus a per-block mode byte replace the former
  // 32-bit mask (bit 31 was the mode flag), which cannot address more
  // than 31 subchunks.
  pinned::Device<byte> rice_flags;
  pinned::Device<byte> rice_modes;
  pinned::Device<real::RealRicePlanCache> rice_plans;
  RealPreviewReadback preview;
  std::vector<Initial> host_totals;
  std::vector<real::Block> host_sizes;
  // 运行级回放状态:随本工作区(一次模拟)创建,跨阶段/窗口/重试延续;
  // 不再用进程级线程局部计数(同进程后续模拟不再续 key)。
  bool replay_enabled = false;
  std::uint64_t replay_position = 0;
};

struct Workspace {
  Workspace(std::size_t count,hipStream_t stream,bool dither_key_replay,
            unsigned amplitudes,WorkspaceLayout layout)
      : queue(stream), layout_(layout), reps(count*amplitudes/2u), reload(count), failures(1),
        host_reload(count), encoder(std::make_unique<EncodeWorkspace>(count, dither_key_replay, amplitudes)),
        decode_chunks(count*(amplitudes/real::kChunkScalars)), decode_packets(count) {}

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes) {
    return count*(std::uint64_t(amplitudes)/2u*sizeof(float2)+sizeof(Reload)) +
        count*std::uint64_t(amplitudes/real::kChunkScalars)*sizeof(real::ChunkInfo) +
        count*sizeof(real::PacketInfo)+sizeof(unsigned) +
        EncodeWorkspace::device_bytes(count, amplitudes);
  }
  static std::uint64_t host_bytes(std::size_t count, unsigned amplitudes) {
    (void)amplitudes;
    return count*sizeof(Reload)+EncodeWorkspace::host_bytes(count);
  }

  template<class T> void get(T* host,const T* device,std::size_t n) const {
    pinned::check(hipMemcpyAsync(host,device,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }
  void wait() const { pinned::check(hipStreamSynchronize(queue)); }

  hipStream_t queue;
  WorkspaceLayout layout_;
  // A Real packet can still be decoded when nomination for new Real packets is disabled.
  pinned::Device<float2> reps;
  pinned::Device<Reload> reload;
  pinned::Device<unsigned> failures;
  std::vector<Reload> host_reload;
  std::unique_ptr<EncodeWorkspace> encoder;
  // Per-packet directory parse scratch: filled once per packet by
  // parse_real_packets, then read in O(1) by each subchunk decode block.
  pinned::Device<real::ChunkInfo> decode_chunks;
  pinned::Device<real::PacketInfo> decode_packets;
};

inline unsigned real_dither_key(EncodeWorkspace& workspace) {
  if (workspace.replay_enabled) {
    std::uint64_t word=(++workspace.replay_position)*0x9e3779b97f4a7c15ULL;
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


// packet_base offsets only the persistent nested packet slots (and the
// results' payload pointers): scratch/workspace indexing stays run-local,
// so consecutive runs of a mixed window pack side by side in one buffer.
bool encode(Workspace& workspace, const float2* source, unsigned blocks,
            const Initial& observed,NativeStructureCodec::Offer offer,
            PlanarEncodeResult* results, unsigned packet_base = 0) {
  auto& p=*workspace.encoder;
  const auto queue=workspace.queue;
  if (observed.imaginary_bits || !(observed.n > 0.) || !std::isfinite(observed.n)) return false;
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  float bound=0.f;
  const double real_budget=real_nominal_allowance(offer,observed.n);
  if (!(real_budget>0.) || !observed.active) return false;
  if (!real_nearest_pitch(observed.n,observed.active,real_budget,bound))
    return false;

  auto* real = reinterpret_cast<float*>(workspace.reps.data);
  const auto& g = p.g_;
  const auto scalars = std::size_t(blocks) * g.amplitudes;
  auto* const rice_flags=p.rice_flags.data;
  auto* const rice_modes=p.rice_modes.data;
  compqsim::backend::hip::native_codec::detail::DGrid grid{};
  float proposed=0.f;
  // Admission may fail before entropy is read. Let the unchanged Generic
  // path nominate its own grid and apply its normal local quality fallback.
  if (scalars>=2147483647u || !real_dither_pitch(observed.n,observed.active,offer,proposed))
    return false;
  bound=proposed;
  grid={real_dither_key(p),real_dither_key(p),true,true};
  auto& readback=p.preview;
  const auto chunks=blocks*g.chunks;
  hipLaunchKernelGGL(gather_real_dither,dim3(chunks),dim3(TPB),0,queue,
                     source,real,p.labels.data,bound,p.quotes.data,grid,rice_flags!=nullptr,p.rice_plans.data);
  pinned::check(hipGetLastError());

  hipLaunchKernelGGL(measure_real_dither,dim3(blocks),dim3(threads),0,queue,
                     real,p.labels.data,p.quotes.data,p.chunks.data,p.sizes.data,p.raw_flags.data,
                     bound,grid,readback.device.data,rice_flags,rice_modes,g);
  pinned::check(hipGetLastError());
  auto* host=static_cast<unsigned char*>(readback.host);
  workspace.get(host,reinterpret_cast<const unsigned char*>(readback.device.data),blocks*sizeof(RealPreviewRecord));
  workspace.wait();

  Initial total{};
  bool has_raw=false;
  for (unsigned i=0;i<blocks;++i) {
    RealPreviewRecord row;
    std::memcpy(&row,host+i*sizeof(row),sizeof(row));
    p.host_totals[i]=row.moments;
    p.host_sizes[i]=row.size;
    total=add(total,row.moments);
    has_raw|=row.raw_any!=0u || row.size.kind==real::raw_block;
  }
  const bool feasible=real_accepts(total,offer);
  if (!feasible || has_raw) return false;

  // Preview statistics have been consumed. Reuse the readback for the actual
  // packed lengths and Raw mode check, produced together with the headers.
  static_assert(sizeof(real::PackRecord) <= sizeof(RealPreviewRecord));
  static_assert(alignof(real::PackRecord) <= alignof(RealPreviewRecord));
  auto* packed = reinterpret_cast<real::PackRecord*>(readback.device.data);
  auto* packet_base_ptr = p.nested.data + std::size_t(packet_base) * g.stride;
  real::pack_labels(real,p.labels.data,blocks,bound,p.scratch.data,p.chunks.data,
                    p.sizes.data,packet_base_ptr,p.raw_flags.data,packed,queue,
                    rice_flags,rice_modes,p.rice_plans.data,g);
  hipLaunchKernelGGL(mark_real_dither,dim3(blocks),dim3(1),0,queue,
                     p.sizes.data,packet_base_ptr,rice_flags,rice_modes,grid,g);
  pinned::check(hipGetLastError());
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

  const auto duration = elapsed();
  for (unsigned i = 0; i < blocks; ++i) {
    const auto size = p.host_sizes[i];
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
    out.quality = quality(p.host_totals[i]);
    out.stats.prepared_quality = true;
    out.stats.compress_ms = i ? 0. : duration;
  }
  return true;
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
  pinned::check(hipMemcpyAsync(p.reload.data, descriptors, count * sizeof(Reload),
                              hipMemcpyHostToDevice, queue));
  pinned::check(hipMemsetAsync(p.failures.data, 0, sizeof(unsigned), queue));
  real::decode_real_aos(p.reload.data,count,p.failures.data,queue,g,p.layout_,
                        p.decode_chunks.data,p.decode_packets.data);
  unsigned failures = 0;
  pinned::check(hipMemcpyAsync(&failures, p.failures.data,
                              sizeof(unsigned), hipMemcpyDeviceToHost, queue));
  pinned::check(hipStreamSynchronize(queue));
  if (failures) throw std::runtime_error("compqsim: real-only packet failed normal reload");
}

}  // namespace real_codec
