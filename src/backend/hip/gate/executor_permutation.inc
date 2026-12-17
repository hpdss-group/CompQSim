// 门执行核分节片段:置换程序、CX 阶梯与反射核。
// 由 executor.hip 在匿名命名空间内按序包含,不可独立包含。
template <bool Streaming, WorkspaceLayout Layout>
__global__ void permutation_run_kernel(ComplexView amps, std::uint64_t dim, PermutationProgram p) {
  const bool two = p.target[1] != 0;
  const auto count = dim >> (two ? 2 : 1);
  const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto k = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       k < count; k += stride) {
    // Exactly one representative per coset has both pivot bits clear.
    const auto low = p.pivot[0] - 1;
    auto i = (k & low) | ((k & ~low) << 1);
    if (two) {
      const auto high = p.pivot[1] - 1;
      i = (i & high) | ((i & ~high) << 1);
    }
    const auto x = i | PermutationProgram::one;
    auto flip = __builtin_parityll(x & p.control[0]) ? p.target[0] : 0;
    if (two && __builtin_parityll(x & p.control[1])) flip ^= p.target[1];
    if (!flip) continue;
    exchange_at<Streaming, Layout>(amps, i, i ^ flip);
    if (two) {
      const auto j = i ^ (flip == p.target[0] ? p.target[1] : p.target[0]);
      exchange_at<Streaming, Layout>(amps, j, j ^ flip);
    }
  }
  return;
}

template <bool Left>
__device__ __forceinline__ std::uint32_t ladder_partner(std::uint32_t x, const LadderPass& p) {
#pragma unroll
  for (int l = 0; l < 5; ++l) {
    const auto d = 1u << l;
    x ^= (Left ? x << d : x >> d) & p.mask[l];
  }
  return x ^ p.flip;
}

template <bool Streaming, WorkspaceLayout Layout, bool Left>
__global__ void cx_ladder_kernel(ComplexView amps, std::uint64_t dim, LadderPass pass) {
  const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    const auto j = ladder_partner<Left>(static_cast<std::uint32_t>(i), pass);
    if (i < j) exchange_at<Streaming, Layout>(amps, i, j);
  }
  return;
}

__device__ __forceinline__ std::uint32_t reflected_index(std::uint32_t x, ReflectedPass p) {
  const auto reversed = __brev(x);
  const auto reflected = p.shift < 0 ? reversed << -p.shift : reversed >> p.shift;
  return (x & p.self) ^ (reflected & p.other) ^ p.flip;
}

// Close the six lane bits under reflection: 0,1,2 and their mirrors.
// Both groups then load contiguous spans of eight complex amplitudes.
// The wave permutes values in registers, with one owner per outer pair.
template <bool Streaming, WorkspaceLayout Layout, bool Wave>
__global__ void reflected_kernel(ComplexView amps, std::uint64_t dim, ReflectedPass p) {
  static_assert(kBlockThreads % 64 == 0);
  if (!Wave || warpSize != 64) {
    const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < dim; i += stride) {
      const auto x = static_cast<std::uint32_t>(i);
      const auto j = reflected_index(x, p);
      if (i < j) exchange_at<Streaming, Layout>(amps, i, j);
    }
    return;
  }
  const unsigned hi = 29 - p.shift;
  const auto mask = 7u | (7u << hi);
  const unsigned lane = threadIdx.x & 63;
  const auto address = (lane & 7u) | ((lane >> 3) << hi);
  const auto partner = reflected_index(address, p);
  const int source = (partner & 7u) | (((partner >> hi) & 7u) << 3);
  const auto gap = (1u << (hi - 3)) - 1;
  const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    const auto w = static_cast<std::uint32_t>(i >> 6);
    const auto a = ((w & gap) << 3) | ((w & ~gap) << 6);
    const auto b = reflected_index(a, p) & ~mask;
    if (a > b) continue;
    const auto u = load<Layout>(amps, a | address);
    const auto v = a == b ? u : load<Layout>(amps, b | address);
    const float2 x{__shfl(v.x, source, 64), __shfl(v.y, source, 64)};
    const float2 y{__shfl(u.x, source, 64), __shfl(u.y, source, 64)};
    store<Layout>(amps, a | address, x);
    if (a != b) store<Layout>(amps, b | address, y);
  }
  return;
}

template <bool Streaming, WorkspaceLayout Layout, bool Estimate>
std::size_t launch_permutation(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                               std::size_t count, hipStream_t stream, std::uint64_t& traffic) {
  if (dim <= (std::uint64_t{1} << 32)) {
    LadderPass passes[2];
    if (const auto n = prepare_cx_ladder(gates, count, passes)) {
      if constexpr (Estimate) { traffic += 8; return n; }
      const auto blocks = fusion_blocks(dim);
      for (const auto& pass : passes) {
        if (gates[0].q1 > gates[0].q0)
          cx_ladder_kernel<Streaming, Layout, true><<<blocks, kBlockThreads, 0, stream>>>(amps, dim, pass);
        else
          cx_ladder_kernel<Streaming, Layout, false><<<blocks, kBlockThreads, 0, stream>>>(amps, dim, pass);
        hip_check(hipGetLastError(), "CX ladder launch");
      }
      return n;
    }
    ReflectedPass pairs[2];
    if (const auto layers = prepare_reflected(gates, count, pairs)) {
      for (unsigned i = 0; i < layers; ++i) {
        ReflectedPass parts[3];
        const auto count_parts = schedule_reflected(pairs[i], parts);
        if constexpr (Estimate) { traffic += 4 * count_parts; continue; }
        for (unsigned j = 0; j < count_parts; ++j) {
          const auto& p = parts[j];
          const auto sum = 31 - p.shift;
          if (sum >= 5 && (std::uint64_t{1} << sum) < dim && (p.other & (7u << (sum - 2)))) {
            reflected_kernel<Streaming, Layout, true><<<fusion_blocks(dim), kBlockThreads, 0, stream>>>(
                amps, dim, p);
          } else {
            reflected_kernel<Streaming, Layout, false><<<fusion_blocks(dim), kBlockThreads, 0, stream>>>(
                amps, dim, p);
          }
          hip_check(hipGetLastError(), "reflected permutation launch");
        }
      }
      return count;
    }
  }
  PermutationProgram program{};
  const auto length = permutation_prefix(gates, count, program);
  if (!length) return 0;
  if (!program.identity()) {
    if constexpr (Estimate) { traffic += 4; return length; }
    const auto blocks = fusion_blocks(dim >> (program.target[1] ? 2 : 1));
    permutation_run_kernel<Streaming, Layout><<<dim3(blocks), dim3(kBlockThreads), 0, stream>>>(
        amps, dim, program);
    hip_check(hipGetLastError(), "permutation run launch");
  }
  return length;
}

