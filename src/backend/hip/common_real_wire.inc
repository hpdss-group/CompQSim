// Included inside real_codec after mark_real_dither and the existing wire declarations.
// Both spellings use the Real carrier: 16 chunks of 4096 one-component words,
// a 48-byte header/directory, the same rebased dither keys and optional FP32 gain.
// The stock alternative uses the general PFPL BIT/RZE transform and encoder.
struct SharedWireConfig {
  bool active, force_general, audit;
};

inline SharedWireConfig shared_wire_config() {
  static const auto config=[] {
    const bool active=enabled("COMPQSIM_PROOF_SHARED_QUANT");
    const auto* requested=std::getenv("COMPQSIM_PROOF_SHARED_QUANT_WIRE");
    if (active && requested && std::strcmp(requested,"auto") && std::strcmp(requested,"general"))
      throw std::invalid_argument("compqsim: shared wire must be auto or general");
    const bool force_general=active && requested && std::strcmp(requested,"general")==0;
    const bool audit=active && enabled("COMPQSIM_PROOF_SHARED_QUANT_AUDIT");
    if (force_general && audit)
      throw std::invalid_argument("compqsim: paired shared-wire audit requires auto selection");
    return SharedWireConfig{active,force_general,audit};
  }();
  return config;
}

static __global__ void recover_shared_mixed_words(const unsigned* selected, const unsigned* flags,
                                                  unsigned* mixed, std::size_t count) {
  const auto i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (i<count) {
    const auto code=selected[i];
    const bool unmixed=flags && (flags[i/kIn]&dense_real_dither_mask);
    mixed[i]=unmixed && code<0x800000u ? code+1u : code;
  }
}

static __global__ void compare_shared_wire_values(const float* compact, const float* general,
                                                   const unsigned* labels,
                                                   hippfpl::detail::DGrid grid, float bound, float gain,
                                                   std::size_t count, unsigned* faults) {
  const auto i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (i<count) {
    const float original=hippfpl::detail::dgrid_value(labels[i],2.f*bound,grid,unsigned(i));
    const auto expected=__float_as_uint(__fmul_rn(original,gain));
    if (__float_as_uint(__fmul_rn(compact[i],gain))!=expected ||
        __float_as_uint(__fmul_rn(general[i],gain))!=expected)
      atomicAdd(faults,1u);
  }
}

// Test instrumentation, kept outside the normal winner-only packing path.
// The scalar decoder accepts both a whole-zero payload and a dither packet.
// Native Real appends this same gain after the lossless carrier body.
template<class State>
std::uint64_t audit_shared_wire(State& p, const float* source, unsigned blocks,
                                hippfpl::detail::DGrid grid, float bound, float gain,
                                const unsigned* masks, std::uint64_t quote) {
  const auto scalar_count=std::size_t(blocks)*kIn;
  const auto chunk_count=blocks*pair::kChunksPerBlock;
  const auto groups=unsigned((scalar_count+threads-1)/threads);
  pinned::Device<unsigned> canonical(scalar_count);
  pinned::Device<byte> stock_scratch(std::size_t(blocks)*pair::kBlockBytes);
  pinned::Device<byte> stock_packets(std::size_t(blocks)*pair::kStride);
  pinned::Device<pair::Chunk> stock_chunks(chunk_count);
  pinned::Device<pair::Block> stock_sizes_device(blocks);
  pinned::Device<pair::DecodeItem> descriptors(2u*blocks);
  pinned::Device<float> outputs(2u*scalar_count);
  pinned::Device<unsigned> faults(1);

  hipLaunchKernelGGL(recover_shared_mixed_words,dim3(groups),dim3(threads),0,p.queue,
                     p.labels.data,masks,canonical.data,scalar_count);
  pinned::check(hipGetLastError());
  pair::pack_labels(source,canonical.data,blocks,bound,stock_scratch.data,stock_chunks.data,
                     stock_sizes_device.data,stock_packets.data,p.queue,nullptr,nullptr);
  hipLaunchKernelGGL(mark_real_dither,dim3(blocks),dim3(1),0,p.queue,
                     stock_sizes_device.data,stock_packets.data,nullptr,grid);
  pinned::check(hipGetLastError());
  pinned::check(hipMemsetAsync(faults.data,0,sizeof(unsigned),p.queue));
  hipLaunchKernelGGL(check_chunk_modes,dim3(blocks),dim3(1),0,p.queue,
                     stock_chunks.data,stock_sizes_device.data,p.bits.data,faults.data);
  pinned::check(hipGetLastError());
  std::vector<pair::Block> stock_sizes(blocks);
  p.get(stock_sizes.data(),stock_sizes_device.data,blocks);
  unsigned wrong_raw_mask=0;
  p.get(&wrong_raw_mask,faults.data,1);
  p.wait();
  if (wrong_raw_mask) throw std::runtime_error("compqsim: stock spelling changed shared Raw mask");

  std::vector<pair::DecodeItem> host_descriptors(2u*blocks);
  std::uint64_t actual_stock=0;
  for (unsigned i=0;i<blocks;++i) {
    const auto compact=p.host_sizes[i], stock=stock_sizes[i];
    if (compact.kind!=stock.kind || stock.kind==pair::raw_block)
      throw std::runtime_error("compqsim: stock spelling changed shared packet kind");
    actual_stock+=pinned::kEnvelopeBytes+stock.stored;
    if (stock.kind==pair::native_block)
      actual_stock+=pinned::kParameterBytes+(gain!=1.f ? wire::gain_bytes : 0u);
    host_descriptors[i]={p.nested.data+std::size_t(i)*pair::kStride,
                         outputs.data+std::size_t(i)*kIn,compact,bound};
    host_descriptors[blocks+i]={stock_packets.data+std::size_t(i)*pair::kStride,
                                outputs.data+std::size_t(blocks+i)*kIn,stock,bound};
  }
  if (actual_stock!=quote) throw std::runtime_error("compqsim: shared stock quote differed from packed size");
  pinned::check(hipMemcpyAsync(descriptors.data,host_descriptors.data(),
      host_descriptors.size()*sizeof(pair::DecodeItem),hipMemcpyHostToDevice,p.queue));
  pair::decode(descriptors.data,2u*blocks,faults.data,p.queue);
  unsigned decode_errors=0;
  p.get(&decode_errors,faults.data,1);
  p.wait();
  if (decode_errors) throw std::runtime_error("compqsim: shared candidate failed the normal scalar decoder");
  hipLaunchKernelGGL(compare_shared_wire_values,dim3(groups),dim3(threads),0,p.queue,
                     outputs.data,outputs.data+scalar_count,canonical.data,grid,bound,gain,scalar_count,faults.data);
  pinned::check(hipGetLastError());
  unsigned bit_mismatch=0;
  p.get(&bit_mismatch,faults.data,1);
  p.wait();
  if (bit_mismatch) throw std::runtime_error("compqsim: shared encodings did not preserve FP32 reconstruction");
  return scalar_count;
}
