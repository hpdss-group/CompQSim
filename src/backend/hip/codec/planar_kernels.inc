// PlanarCodec 分节片段:平面扫描/打包、批量质量与预备包校验核(匿名命名空间内)。
// 由 planar_codec.hip 按序包含,不可独立包含。
template<WorkspaceLayout InputLayout>
__global__ void scan_components(ConstComplexView input, std::size_t n, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const auto v = load<InputLayout>(input, i);
    const unsigned x = __float_as_uint(v.x), y = __float_as_uint(v.y);
    local.flags[0] += !isfinite(v.x);
    local.flags[1] += !isfinite(v.y);
    local.flags[2] += x != 0;
    local.flags[3] += y != 0;
    local.value[0] += double(v.x) * v.x + double(v.y) * v.y;
    local.value[1] += unsigned((x & 0x7fffffffu) != 0) + unsigned((y & 0x7fffffffu) != 0);
  }
  finish_partial(local, shared, partial);
}

__global__ void pack_planes(ConstComplexView input, std::size_t n, float2* output) {
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step)
    output[i] = load<WorkspaceLayout::kSoA>(input, i);
  return;
}

__global__ void unpack_planes(const float2* input, std::size_t n, ComplexView output) {
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step)
    store<WorkspaceLayout::kSoA>(output, i, input[i]);
  return;
}

__global__ void validate_native_packet(const unsigned char* packet, std::size_t stored,
                                       std::size_t n, double eb, Reduction* result) {
  Reduction out{};
  out.flags[0] = !valid_native_packet(packet, stored, n, eb);
  *result = out;
}

template<std::size_t Width>
struct EncodeScanViews {
  ConstComplexView inputs[Width];
};

// Real and imaginary counts stay in separate lanes, as in scan_components:
// the grid is only partial_count(chunk_amplitudes) blocks wide, so a tile
// reaches 65536 amplitudes at b=21 and a packed 16-bit lane would wrap to
// zero. Per-partial 32-bit lanes cannot wrap for a legal block: tiles are
// at most 2048 amplitudes up to one chunk and ceil(n/32) beyond it, with n
// bounded by validate_configuration. The row reduction sums the lanes into
// the 64-bit Reduction flags.
template<std::size_t Width, WorkspaceLayout InputLayout>
__global__ void scan_encode_batch_kernel(EncodeScanViews<Width> views, std::size_t n,
                                        Reduction* partial) {
  static_assert(kThreads == 256);
  const unsigned tid = threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * kThreads;
  const auto input = views.inputs[blockIdx.y];
  double energy = 0.;
  unsigned invalid_re = 0, invalid_im = 0, nonzero_re = 0, nonzero_im = 0, support = 0;
  // Packet flags preserve the sign of zero; density ignores it.
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + tid; i < n; i += stride) {
    const auto v = load<InputLayout>(input, i);
    const unsigned x = __float_as_uint(v.x), y = __float_as_uint(v.y);
    nonzero_re += unsigned(x != 0);
    nonzero_im += unsigned(y != 0);
    invalid_re += unsigned(!isfinite(v.x));
    invalid_im += unsigned(!isfinite(v.y));
    support += unsigned((x & 0x7fffffffu) != 0) + unsigned((y & 0x7fffffffu) != 0);
    const double re = v.x, im = v.y;
    energy += re * re;
    energy += im * im;
  }
  __shared__ double sum[kThreads];
  __shared__ unsigned flags[5][kThreads];
  #pragma unroll
  for (unsigned d = 128; d >= kQualityWidth; d >>= 1) {
    if (tid >= d && tid < 2 * d) {
      sum[tid] = energy;
      flags[0][tid] = invalid_re;
      flags[1][tid] = invalid_im;
      flags[2][tid] = nonzero_re;
      flags[3][tid] = nonzero_im;
      flags[4][tid] = support;
    }
    __syncthreads();
    if (tid < d) {
      energy += sum[tid + d];
      invalid_re += flags[0][tid + d];
      invalid_im += flags[1][tid + d];
      nonzero_re += flags[2][tid + d];
      nonzero_im += flags[3][tid + d];
      support += flags[4][tid + d];
    }
  }
  if (tid < kQualityWidth) {
    #pragma unroll
    for (int d = kQualityWidth / 2; d; d >>= 1) {
      energy += __shfl_down(energy, d, kQualityWidth);
      invalid_re += __shfl_down(invalid_re, d, kQualityWidth);
      invalid_im += __shfl_down(invalid_im, d, kQualityWidth);
      nonzero_re += __shfl_down(nonzero_re, d, kQualityWidth);
      nonzero_im += __shfl_down(nonzero_im, d, kQualityWidth);
      support += __shfl_down(support, d, kQualityWidth);
    }
    if (!tid) {
      Reduction result{};
      result.value[0] = energy;
      result.value[1] = support;
      result.flags[0] = invalid_re;
      result.flags[1] = invalid_im;
      result.flags[2] = nonzero_re;
      result.flags[3] = nonzero_im;
      partial[blockIdx.y * gridDim.x + blockIdx.x] = result;
    }
  }
}

// Reduce one row of `blocks` partials per blockIdx.x into out[blockIdx.x].
__global__ void reduce_batch_rows(const Reduction* partial, unsigned blocks, Reduction* out) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  const Reduction* row = partial + std::size_t(blockIdx.x) * blocks;
  for (unsigned i = threadIdx.x; i < blocks; i += kThreads) combine(local, row[i]);
  finish_partial(local, shared, out);
}

struct NativeQualityView {
  ConstComplexView original;
  const float2* reconstructed;
};
template<std::size_t Width>
struct NativeQualityViews {
  NativeQualityView blocks[Width]{};
};

template <WorkspaceLayout InputLayout>
__global__ void chunk_moments(ConstComplexView input, const float2* reconstructed,
                              std::size_t n, Reduction* partial) {
  moments_partial<InputLayout, false>(input, reconstructed, n, partial);
}

template <WorkspaceLayout InputLayout>
__global__ void chunk_residuals(ConstComplexView input, const float2* reconstructed,
                                std::size_t n, QualityReduction quality, Reduction* partial) {
  residuals_partial_value<InputLayout>(input, reconstructed, n, quality, partial);
}

template <std::size_t Width, WorkspaceLayout InputLayout>
__global__ void moments_native_batch(NativeQualityViews<Width> views, std::size_t n, Reduction* partial) {
  const auto view = views.blocks[blockIdx.y];
  moments_partial<InputLayout, false>(
      view.original, view.reconstructed, n, partial + std::size_t(blockIdx.y) * gridDim.x);
  return;
}

template <std::size_t Width, WorkspaceLayout InputLayout>
__global__ void residuals_native_batch(NativeQualityViews<Width> views, std::size_t n,
                                       Reduction* partial, const QualityReduction* quality) {
  const auto view = views.blocks[blockIdx.y];
  residuals_partial_value<InputLayout>(
      view.original, view.reconstructed, n, quality[blockIdx.y],
      partial + std::size_t(blockIdx.y) * gridDim.x);
  return;
}

struct NativePreparedInput {
  const unsigned char* packet;
  std::size_t bytes;
  double bound;
};
template<std::size_t Width>
struct NativePreparedInputs {
  NativePreparedInput packets[Width]{};
};

template<std::size_t Width>
__global__ void validate_prepared_native(NativePreparedInputs<Width> inputs, std::size_t values,
                                        Reduction* out) {
  const auto input = inputs.packets[blockIdx.y];
  Reduction result{};
  result.flags[1]=!valid_native_packet(input.packet,input.bytes,values,input.bound);
  out[blockIdx.y]=result;
}


struct PreparedPacketCheck {
  bool invalid_header = false;
};

PreparedPacketCheck unpack_prepared_check(const Reduction& measured) {
  return {bool(measured.flags[1])};
}

using native_codec::CheckedPreview;

struct PreviewReadback {
  CheckedPreview* host = nullptr;
  CheckedPreview* device = nullptr;
  PreviewReadback() = default;
  PreviewReadback(const PreviewReadback&) = delete;
  PreviewReadback& operator=(const PreviewReadback&) = delete;
  ~PreviewReadback() {
    if (host) static_cast<void>(hipHostFree(host));
  }
  void allocate(std::size_t count) {
    void* address = nullptr;
    checked(hipHostMalloc(&address, count * sizeof(CheckedPreview), hipHostMallocMapped),
            "allocate native certificate readback");
    host = static_cast<CheckedPreview*>(address);
    checked(hipHostGetDevicePointer(&address, host, 0), "map native certificate readback");
    device = static_cast<CheckedPreview*>(address);
  }
};

struct WorkerInputs {
  const float2* original[blocks_per_slot(PlanarCodec::kNativeBatchBlocks)]{};
};

__global__ void worker_moments(WorkerInputs inputs, const float2* decoded, std::size_t n,
                               Reduction* partial) {
  const auto* original = inputs.original[blockIdx.y];
  // Small blocks are explicitly decoded. An invalid extent has no decoded data.
  if (!original) {
    if (!threadIdx.x) partial[blockIdx.y * gridDim.x + blockIdx.x] = {};
    return;
  }
  moments_partial<WorkspaceLayout::kAoS, false, true>(
      {original, nullptr, nullptr}, decoded + blockIdx.y * n, n,
      partial + blockIdx.y * gridDim.x);
}

// One subgroup per packet. A native batch covers at most 32 directory
// entries and 32 moment partials. Zero padding keeps the 256-lane sum order.
__global__ void certify_worker(const Reduction* partial, unsigned parts, CheckedPreview* reports,
                               const unsigned char* packets, std::size_t stride, float bound,
                               unsigned raw_bytes) {
  native_codec::finalize_packet<false>(partial, parts, reports, packets, stride, bound, raw_bytes);
}

struct PreparedBlock {
  ConstComplexView input{};
  Reduction scan{};
  BlockQuality quality{};
  int packet_index = -1;
  PreparedPacketCheck packet_check{};
  bool has_scan = false;
  bool quality_ready = false;
  // Externally provided slot (masked submission): no Generic packet is
  // prepared; external_moments is the provider's preview used by window
  // certification and budget writeback accounting.
  bool external = false;
  compression::unified_window::Moments external_moments{};
  double bound = 0.;
  bool multichunk_native = false;
  // Exact (Raw) moments computed once by prepared_outcome and reused by
  // finish_prepared's Raw fallback, so quote, writeback and settlement
  // share bit-identical moments for Raw slots.
  std::optional<compression::BlockQuality> exact_quality_cache;
  // The split-stream path assembled (and indexed) the whole-block payload
  // in generic_payload during preparation; finish_prepared must not try
  // to reassemble it from batch slots a later window already reused.
  bool multichunk_assembled = false;
  std::uint32_t multichunk_length = 0;
  float multichunk_bound = 0.f;
  double scan_ms = 0.0, encode_ms = 0.0, decode_ms = 0.0, quality_ms = 0.0;
};

