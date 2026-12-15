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

// A partial tile covers at most 2048 amplitudes, so each packed 16-bit count
// stays below 65536. The loop handles every legal block width, not only b=16.
template<std::size_t Width, WorkspaceLayout InputLayout>
__global__ void scan_encode_batch_kernel(EncodeScanViews<Width> views, std::size_t n,
                                        Reduction* partial) {
  static_assert(kThreads == 256);
  const unsigned tid = threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * kThreads;
  const auto input = views.inputs[blockIdx.y];
  double energy = 0.;
  unsigned invalid = 0, nonzero = 0, support = 0;
  // Packet flags preserve the sign of zero; density ignores it.
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + tid; i < n; i += stride) {
    const auto v = load<InputLayout>(input, i);
    const unsigned x = __float_as_uint(v.x), y = __float_as_uint(v.y);
    nonzero += unsigned(x != 0) | (unsigned(y != 0) << 16);
    invalid += unsigned(!isfinite(v.x)) | (unsigned(!isfinite(v.y)) << 16);
    support += unsigned((x & 0x7fffffffu) != 0) + unsigned((y & 0x7fffffffu) != 0);
    const double re = v.x, im = v.y;
    energy += re * re;
    energy += im * im;
  }
  __shared__ double sum[kThreads];
  __shared__ unsigned flags[3][kThreads];
  #pragma unroll
  for (unsigned d = 128; d >= kQualityWidth; d >>= 1) {
    if (tid >= d && tid < 2 * d) {
      sum[tid] = energy;
      flags[0][tid] = invalid;
      flags[1][tid] = nonzero;
      flags[2][tid] = support;
    }
    __syncthreads();
    if (tid < d) {
      energy += sum[tid + d];
      invalid += flags[0][tid + d];
      nonzero += flags[1][tid + d];
      support += flags[2][tid + d];
    }
  }
  if (tid < kQualityWidth) {
    #pragma unroll
    for (int d = kQualityWidth / 2; d; d >>= 1) {
      energy += __shfl_down(energy, d, kQualityWidth);
      invalid += __shfl_down(invalid, d, kQualityWidth);
      nonzero += __shfl_down(nonzero, d, kQualityWidth);
      support += __shfl_down(support, d, kQualityWidth);
    }
    if (!tid) {
      Reduction result{};
      result.value[0] = energy;
      result.value[1] = support;
      result.flags[0] = invalid & 65535u;
      result.flags[1] = invalid >> 16;
      result.flags[2] = nonzero & 65535u;
      result.flags[3] = nonzero >> 16;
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
  residuals_partial<InputLayout>(
      view.original, view.reconstructed, n, partial + std::size_t(blockIdx.y) * gridDim.x,
      quality + blockIdx.y);
  return;
}

struct NativePreparedInput {
  const unsigned char* packet;
  const float* original;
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

struct PreparedBlock {
  ConstComplexView input{};
  Reduction scan{};
  QualityReduction quality{};
  int packet_index = -1;
  PreparedPacketCheck packet_check{};
  bool has_scan = false;
  bool quality_ready = false;
  double bound = 0.;
  bool multichunk_native = false;
  std::uint32_t multichunk_length = 0;
  float multichunk_bound = 0.f;
  double scan_ms = 0.0, encode_ms = 0.0, decode_ms = 0.0, quality_ms = 0.0;
};

