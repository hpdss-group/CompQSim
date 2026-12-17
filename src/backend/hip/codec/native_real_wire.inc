// Quantize and accumulate quality in one pass. The wire convention
// (with or without an explicit zero label) never changes the reconstruction.
namespace real_codec {
namespace wire = compression::real_wire;
namespace codec = native_codec::detail;
static_assert(kIn == wire::amplitudes && wire::raw_bytes == real::kBlockBytes);

struct ChunkQuote {
  unsigned short bytes, stock, dense;
  bool live, dense_rice;
};
static_assert(sizeof(ChunkQuote) == 8 && CS < (1u << 16));

constexpr unsigned waves_per_chunk=TPB/32;
static_assert(TPB % 32 == 0);

__device__ inline double4 sum_real(double4 s) {
#pragma unroll
  for (int d=16;d;d>>=1) {
    s.x+=__shfl_down(s.x,d,32);
    s.y+=__shfl_down(s.y,d,32);
    s.z+=__shfl_down(s.z,d,32);
    s.w+=__shfl_down(s.w,d,32);
  }
  return s;
}

static __global__ __launch_bounds__(TPB) void gather_real_dither(
    const float2* source,unsigned* labels,float bound,
    ChunkQuote* quote, codec::DGrid grid, real::RealRicePlanCache* cache, double4* partials) {
  __shared__ unsigned scratch[native_bit_rate::kQuoteScratchWords];
  __shared__ unsigned symbols[real::kChunkScalars];
  const auto first=std::size_t(blockIdx.x)*real::kChunkScalars;
  unsigned live=0, has_zero=0;
  double4 m{};
  for (unsigned i=threadIdx.x;i<real::kChunkScalars;i+=TPB) {
    const float x=source[first+i].x;
    float y;
    const unsigned j=unsigned(first+i);
    const auto word=codec::dgrid_quantize(x,2.f*bound,grid,j,codec::dgrid_offset(grid,j),&y);
    const double a=x,b=y,e=a-b;
    m.x+=a*a; m.y+=b*b; m.z+=a*b; m.w+=e*e;
    symbols[i]=word;
    labels[first+i]=word;
    live|=word;
    has_zero|=unsigned(x==0.f || word==0u);
  }
  // Mixed and dense label conventions reconstruct the same y. Raw chunks
  // disqualify the entire candidate, so their preview is never committed.
  m=sum_real(m);
  if (!(threadIdx.x&31)) partials[blockIdx.x*waves_per_chunk+threadIdx.x/32]=m;
  if (!__syncthreads_or(live!=0u)) {
    if (!threadIdx.x) quote[blockIdx.x] = {2, 2, 0, false, false};
    return;
  }
  const auto stock=native_bit_rate::quote_label_bytes(symbols,scratch);
  const bool dense=!__syncthreads_or(has_zero!=0u);
  if (stock==CS) {
    if (!threadIdx.x) quote[blockIdx.x] = {CS, CS, 0, true, false};
    return;
  }

  __shared__ real::RicePlan plans[real::batch_rice_groups];
  __shared__ unsigned extent;
  const unsigned mixed_rice=stock>real::batch_rice_min ? real::rice_chunk_quote(symbols,plans,&extent) : stock;
  const unsigned mixed=min(stock,mixed_rice);
  if (mixed_rice<stock) real::save_real_rice_plan(cache[blockIdx.x].mixed,plans,mixed_rice);
  unsigned unmixed=0;
  bool unmixed_rice=false;
  if (dense) {
    for (unsigned i=threadIdx.x;i<real::kChunkScalars;i+=TPB)
      symbols[i]=pinned::stored_label(symbols[i],true);
    __syncthreads();
    const auto unmixed_stock=native_bit_rate::quote_label_bytes(symbols,scratch);
    const auto alternate_rice=unmixed_stock>real::batch_rice_min
        ? real::rice_chunk_quote(symbols,plans,&extent) : unmixed_stock;
    unmixed_rice=alternate_rice<unmixed_stock;
    unmixed=min(unmixed_stock,alternate_rice);
    if (unmixed>=CS) { unmixed=0; unmixed_rice=false; }
    if (unmixed_rice) real::save_real_rice_plan(cache[blockIdx.x].unmixed,plans,alternate_rice);
  }
  if (!threadIdx.x) {
    quote[blockIdx.x] = {static_cast<unsigned short>(mixed), static_cast<unsigned short>(stock),
                         static_cast<unsigned short>(unmixed), true, unmixed_rice};
  }
}

using RealPreviewRecord = real::PackRecord;

// One wave reduces the quality moments and fixes both the packet directory
// and the final output address for every chunk before encoding starts.
static __global__ void layout_real_dither(const ChunkQuote* quote, real::Chunk* chunks,
    RealPreviewRecord* output, unsigned* rice_masks, const double4* partials, byte* packets,
    float bound, codec::DGrid grid) {
  const unsigned block = blockIdx.x;
  constexpr unsigned parts=real::kChunksPerBlock*waves_per_chunk;
  double4 m{};
  for (unsigned i=threadIdx.x;i<parts;i+=32) {
    const auto v=partials[block*parts+i];
    m.x+=v.x; m.y+=v.y; m.z+=v.z; m.w+=v.w;
  }
  m=sum_real(m);
  if (threadIdx.x) return;
  const auto first = block * real::kChunksPerBlock;
  const auto* rows = quote + first;
  unsigned stock_extent = real::kNativeHeaderBytes;
  unsigned mixed_extent = stock_extent, dense_extent = stock_extent;
  unsigned mixed_rice = 0, dense_rice = 0;
  bool dense = true, live = false, raw = false;
  for (unsigned i=0; i<real::kChunksPerBlock; ++i) {
    const auto row = rows[i];
    stock_extent += row.stock;
    mixed_extent += row.bytes;
    dense_extent += row.dense;
    mixed_rice |= unsigned(row.bytes < row.stock) << i;
    dense_rice |= unsigned(row.dense_rice) << i;
    dense &= row.dense != 0u;
    raw |= row.bytes == CS;
    live |= row.live;
  }

  // Preserve the original eligibility rule. A Raw chunk or a whole
  // block that does not fit falls through to the general codec.
  if (!live || raw || stock_extent + pinned::kParameterBytes >= real::kBlockBytes) {
    output[block] = {m.x,m.y,m.z,m.w,{0u,live ? real::raw_block : real::zero_block},0u};
    return;
  }
  dense &= dense_extent < mixed_extent;
  const auto rice = dense ? dense_rice : mixed_rice;
  rice_masks[block] = rice | (dense ? real::dense_mask : 0u);
  auto* packet = packets + std::size_t(block) * real::kStride;
  auto* header = reinterpret_cast<unsigned*>(packet);
  header[0] = real::kBlockBytes | codec::dgrid_on | (dense ? 0u : codec::dgrid_mixed);
  header[1] = grid.a;
  header[2] = __float_as_uint(bound);
  header[3] = codec::dgrid_mod(static_cast<unsigned long long>(grid.a)*block*kIn+grid.b);
  if (rice) header[3] |= 0x80000000u;
  auto* directory = reinterpret_cast<unsigned short*>(header+4);
  unsigned end = real::kNativeHeaderBytes;
  for (unsigned i=0; i<real::kChunksPerBlock; ++i) {
    const auto row = rows[i];
    const unsigned length = dense ? row.dense : row.bytes;
    directory[i] = length | ((rice >> i & 1u) ? real::batch_rice_bit : 0u);
    chunks[first+i] = {length, end};
    end += length;
  }
  output[block] = {m.x,m.y,m.z,m.w,{end,real::native_block},0u};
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
  EncodeWorkspace(std::size_t count, bool dither_key_replay)
      : labels(count*real::kBlockScalars), chunks(count*real::kChunksPerBlock),
        partials(count*real::kChunksPerBlock*waves_per_chunk), nested(count*real::kStride),
        quotes(count*real::kChunksPerBlock), rice_masks(count),
        rice_plans(rice_plan_count(count)), preview(count),
        replay_enabled(dither_key_replay) {}

  static std::uint64_t device_bytes(std::size_t count) {
    return count*(real::kBlockScalars*sizeof(unsigned) +
        real::kChunksPerBlock*(sizeof(real::Chunk) + waves_per_chunk*sizeof(double4) +
            sizeof(ChunkQuote)) + real::kStride +
        sizeof(RealPreviewRecord)) +
        count*sizeof(unsigned) + rice_plan_count(count)*sizeof(real::RealRicePlanCache);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return count*sizeof(RealPreviewRecord);
  }

  pinned::Device<unsigned> labels;
  pinned::Device<real::Chunk> chunks;
  pinned::Device<double4> partials;
  pinned::Device<byte> nested;
  pinned::Device<ChunkQuote> quotes;
  pinned::Device<unsigned> rice_masks;
  pinned::Device<real::RealRicePlanCache> rice_plans;
  RealPreviewReadback preview;
  // 运行级回放状态:随本工作区(一次模拟)创建,跨阶段/窗口/重试延续;
  // 不再用进程级线程局部计数(同进程后续模拟不再续 key)。
  bool replay_enabled = false;
  std::uint64_t replay_position = 0;

 private:
  static std::size_t rice_plan_count(std::size_t count) {
    return count*real::kChunksPerBlock;
  }
};

struct Workspace {
  Workspace(std::size_t count,hipStream_t stream,bool dither_key_replay)
      : queue(stream), reload(count), failures(1),
        host_reload(count), encoder(count, dither_key_replay) {}

  static std::uint64_t device_bytes(std::size_t count) {
    return count*sizeof(Reload)+sizeof(unsigned) +
        EncodeWorkspace::device_bytes(count);
  }
  static std::uint64_t host_bytes(std::size_t count) {
    return count*sizeof(Reload)+EncodeWorkspace::host_bytes(count);
  }

  template<class T> void get(T* host,const T* device,std::size_t n) const {
    pinned::check(hipMemcpyAsync(host,device,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }
  void wait() const { pinned::check(hipStreamSynchronize(queue)); }

  hipStream_t queue;
  pinned::Device<Reload> reload;
  pinned::Device<unsigned> failures;
  std::vector<Reload> host_reload;
  EncodeWorkspace encoder;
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

bool encode(Workspace& workspace, const float2* source, unsigned blocks,
            const Initial& observed,NativeStructureCodec::Offer offer,
            std::vector<PlanarEncodeResult>& results) {
  auto& p=workspace.encoder;
  const auto queue=workspace.queue;
  if (observed.imaginary_bits || !(observed.n > 0.) || !std::isfinite(observed.n)) return false;
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  float bound=0.f;
  // The dithered grid has its own label-range check. Draw keys only after admission.
  if (std::size_t(blocks) * kIn >= 2147483647u ||
      !real_dither_pitch(observed.n,observed.active,offer,bound))
    return false;
  const codec::DGrid grid{real_dither_key(p),real_dither_key(p),true,true};
  auto* const rice_masks = p.rice_masks.data;
  auto& readback=p.preview;
  const auto chunks=blocks*real::kChunksPerBlock;
  hipLaunchKernelGGL(gather_real_dither,dim3(chunks),dim3(TPB),0,queue,
                     source,p.labels.data,bound,p.quotes.data,grid,p.rice_plans.data,p.partials.data);
  pinned::check(hipGetLastError());
  hipLaunchKernelGGL(layout_real_dither,dim3(blocks),dim3(32),0,queue,p.quotes.data,
                     p.chunks.data,readback.device.data,rice_masks,p.partials.data,p.nested.data,bound,grid);
  pinned::check(hipGetLastError());
  hipLaunchKernelGGL(real::pack_real_chunks,dim3(chunks),dim3(TPB),0,queue,
                     p.labels.data,p.nested.data,p.chunks.data,readback.device.data,rice_masks,p.rice_plans.data);
  pinned::check(hipGetLastError());

  // The assembled candidate stays private until the whole window passes.
  auto* host = static_cast<RealPreviewRecord*>(readback.host);
  workspace.get(host,readback.device.data,blocks);
  workspace.wait();
  auto moments = [](const RealPreviewRecord& row) -> Initial {
    return {row.n,{row.q,row.mr,0.,row.error},0,0};
  };
  Initial total{};
  bool has_raw = false;
  for (unsigned i=0; i<blocks; ++i) {
    const auto& row = host[i];
    if (row.mismatch) throw std::runtime_error("compqsim: real byte quote disagrees with packet");
    total=add(total,moments(row));
    has_raw |= row.size.kind==real::raw_block;
  }
  if (has_raw || !real_accepts(total,offer)) return false;

  const auto duration = elapsed();
  for (unsigned i = 0; i < blocks; ++i) {
    const auto size = host[i].size;
    auto& out = results[i];
    out = {};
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
    out.quality = quality(moments(host[i]));
    out.stats.prepared_quality = true;
    out.stats.compress_ms = i ? 0. : duration;
  }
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
  real::decode_real_aos(p.reload.data,count,p.failures.data,queue);
  unsigned failures = 0;
  pinned::check(hipMemcpyAsync(&failures, p.failures.data,
                              sizeof(unsigned), hipMemcpyDeviceToHost, queue));
  pinned::check(hipStreamSynchronize(queue));
  if (failures) throw std::runtime_error("compqsim: real-only packet failed normal reload");
}

}  // namespace real_codec
