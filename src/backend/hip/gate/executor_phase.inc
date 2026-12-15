// 门执行核分节片段:相位/对角核与缓冲 CTA 配对。
// 由 executor.hip 在匿名命名空间内按序包含,不可独立包含。
struct U3RoundedOp {
  U3Op u3;
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    // Fix the same per-product rounding as the frozen AoS U3 kernel.
    const float2 low = dadd(diagonal_fma(u3.m00, a), diagonal_fma(u3.m01, b));
    const float2 high = dadd(diagonal_fma(u3.m10, a), diagonal_fma(u3.m11, b));
    a = low;
    b = high;
  }
};

// Insert the target bit in the lane index for short pairs or once per
// workgroup for long pairs. Every thread owns one disjoint pair. The
// dispatch bounds both the byte-addressed buffer and the exact grid.
template <typename Op, bool Inside = false>
__global__ void pair_buffer_cta_kernel(float2* amps, std::uint32_t records,
                                       std::uint32_t mask, Op op) {
  const auto pair_start = blockIdx.x * kBlockThreads;
  const auto below = mask - 1;
  const auto low_start = Inside ? 2 * pair_start : (pair_start & below) | ((pair_start & ~below) << 1);
  const auto lane = Inside ? (threadIdx.x & below) | ((threadIdx.x & ~below) << 1) : threadIdx.x;
  const auto high_start = low_start | mask;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
  using BufferResource = std::uint32_t __attribute__((ext_vector_type(4)));
  const auto addr = reinterpret_cast<std::uintptr_t>(amps);
  const BufferResource resource = {
      static_cast<std::uint32_t>(addr),
      static_cast<std::uint32_t>(addr >> 32) & UINT32_C(0xffff),
      records,
      // GFX9 buffer descriptor: NUM_FORMAT=FLOAT, DATA_FORMAT=32, no swizzle.
      UINT32_C(0x00027000),
  };
  const std::uint32_t lane_offset = lane * sizeof(float2);
  const std::uint32_t low_offset = low_start * sizeof(float2);
  const std::uint32_t high_offset = high_start * sizeof(float2);
  std::uint64_t low_word, high_word;
  asm volatile(
      "buffer_load_dwordx2 %0, %2, %3, %4 offen\n\t"
      "buffer_load_dwordx2 %1, %2, %3, %5 offen\n\t"
      "s_waitcnt vmcnt(0)"
      : "=&v"(low_word), "=&v"(high_word)
      : "v"(lane_offset), "s"(resource), "s"(low_offset), "s"(high_offset)
      : "memory");
  float2 low, high;
  __builtin_memcpy(&low, &low_word, sizeof(low));
  __builtin_memcpy(&high, &high_word, sizeof(high));
#else
  auto low = amps[low_start + lane];
  auto high = amps[high_start + lane];
#endif
  if constexpr (std::is_same_v<Op, RYOp> || std::is_same_v<Op, RXOp>) {
    op.apply_rn(low, high);
  } else {
    op(low, high);
  }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
  __builtin_memcpy(&low_word, &low, sizeof(low_word));
  __builtin_memcpy(&high_word, &high, sizeof(high_word));
  asm volatile(
      "buffer_store_dwordx2 %0, %2, %3, %4 offen\n\t"
      "buffer_store_dwordx2 %1, %2, %3, %5 offen"
      : : "v"(low_word), "v"(high_word), "v"(lane_offset), "s"(resource),
          "s"(low_offset), "s"(high_offset)
      : "memory");
#else
  amps[low_start + lane] = low;
  amps[high_start + lane] = high;
#endif
  return;
}

template <bool Streaming, bool Alternating, bool IdentityLow = false>
__global__ void diagonal_adjacent_kernel(float2* amps, std::uint32_t mask, float2 lo, float2 hi) {
  const auto i = 2u * (blockIdx.x * blockDim.x + threadIdx.x);
  auto* p = __builtin_assume_aligned(amps + i, alignof(float4));
  float4 packed;
  stream_load<Streaming>(packed, p);
  const auto first = IdentityLow ? make_float2(1.0f, 0.0f) :
                     (Alternating ? lo : ((i & mask) != 0 ? hi : lo));
  const auto second = Alternating ? hi : first;
  const auto a = diagonal_fma(first, make_float2(packed.x, packed.y));
  const auto b = diagonal_fma(second, make_float2(packed.z, packed.w));
  packed = make_float4(a.x, a.y, b.x, b.y);
  stream_store<Streaming>(p, packed);
  return;
}

// At bit one the phase acts on the second 16-byte packet of each 32-byte pair.
// Whole-wave reads and writes keep that hardware access pattern contiguous.
template <bool Streaming>
__global__ void phase_bit_one_packet_kernel(float2* amps, float2 factor) {
  const std::uint32_t packet = blockIdx.x * blockDim.x + threadIdx.x;
  auto* address = __builtin_assume_aligned(amps + 2u * packet, alignof(float4));
  float4 packed;
  stream_load<Streaming>(packed, address);
  if ((packet & 1u) != 0) {
    const float2 a = diagonal_fma(factor, make_float2(packed.x, packed.y));
    const float2 b = diagonal_fma(factor, make_float2(packed.z, packed.w));
    packed = make_float4(a.x, a.y, b.x, b.y);
  }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  // Retain spectator packets in the contiguous store without modifying bits.
  QuadWords words;
  __builtin_memcpy(&words, &packed, sizeof(words));
  asm volatile("" : "+v"(words));
  __builtin_memcpy(&packed, &words, sizeof(packed));
#endif
  stream_store<Streaming>(address, packed);
  return;
}

bool vector_aos_eligible(ComplexView amps, std::size_t dim) {
  return dim >= (std::uint64_t{1} << 20) && dim <= (std::uint64_t{1} << 32) &&
         reinterpret_cast<std::uintptr_t>(amps.aos) % alignof(float4) == 0;
}

__global__ void rz_linear_kernel(ComplexView amps, float2 lo, float2 hi) {
  // Highest-bit SoA launch: the two halves are exactly one grid apart.
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto j = i + gridDim.x * blockDim.x;
  constexpr auto layout = WorkspaceLayout::kSoA;
  store<layout>(amps, i, diagonal_fma(lo, load<layout>(amps, i)));
  store<layout>(amps, j, diagonal_fma(hi, load<layout>(amps, j)));
  return;
}

template <bool Streaming, WorkspaceLayout Layout>
__device__ __forceinline__ void apply_phase(ComplexView amps, std::uint64_t i, float2 factor) {
  const auto value = read_amp<Streaming, Layout>(amps, i);
  // Preserve the original rounding order for each load policy.
  if constexpr (Streaming && Layout == WorkspaceLayout::kAoS)
    write_amp<Streaming, Layout>(amps, i, diagonal_fma(factor, value));
  else
    write_amp<Streaming, Layout>(amps, i, dmul(factor, value));
}

// 相位族（Z/S/SDG/T/TDG/P）稀疏条件版：目标位=1 时乘因子。
template <bool Streaming, WorkspaceLayout Layout>
__global__ void phase_kernel(ComplexView amps, std::uint64_t dim, std::uint64_t mask,
                             float2 factor) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & mask) != 0) {
      apply_phase<Streaming, Layout>(amps, i, factor);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

template <bool Streaming, WorkspaceLayout Layout>
__global__ void phase_compact_kernel(ComplexView amps, std::uint32_t count,
                                     std::uint32_t mask, float2 factor) {
  const auto stride = gridDim.x * blockDim.x;
  const auto below = mask - 1u;
  for (auto k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += stride) {
    const auto i = (k & below) | ((k & ~below) << 1) | mask;
    apply_phase<Streaming, Layout>(amps, i, factor);
  }
  return;
}

// 相位族 select 版（目标位 q0==0 专用）：连续写回，按位选择复乘因子。
// 未命中的槽位也执行原来的 (1,0) 复乘。
template <WorkspaceLayout Layout>
__global__ void phase_select_kernel(ComplexView amps, std::uint64_t dim, float2 factor) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    const bool hit = (i & 1u) != 0;
    const auto f = hit ? factor : make_float2(1.0f, 0.0f);
    store<Layout>(amps, i, dmul(f, load<Layout>(amps, i)));
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// Only the 10 endpoint performs the exchange. SWAP flips both bits.
