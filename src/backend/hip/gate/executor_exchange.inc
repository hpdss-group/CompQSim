// 门执行核分节片段:交换与受控包核。
// 由 executor.hip 在匿名命名空间内按序包含,不可独立包含。
template <WorkspaceLayout Layout, bool Swap>
__global__ void exchange_kernel(ComplexView amps, std::uint64_t dim, std::uint64_t m0,
                                std::uint64_t m1) {
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    if ((i & m0) != 0 && (i & m1) == 0) {
      const auto j = Swap ? i ^ (m0 | m1) : i | m1;
      const auto value = load<Layout>(amps, i);
      store<Layout>(amps, i, load<Layout>(amps, j));
      store<Layout>(amps, j, value);
    }
  }
  return;
}

template <bool Streaming>
__device__ __forceinline__ void exchange_pair(float2* left, float2* right) {
  float2 a, b;
  stream_load<Streaming>(a, left);
  stream_load<Streaming>(b, right);
  stream_store<Streaming>(left, b);
  stream_store<Streaming>(right, a);
}

template <bool Streaming, WorkspaceLayout Layout, typename Index, typename OtherIndex>
__device__ __forceinline__ void exchange_at(ComplexView amps, Index i, OtherIndex j) {
  if constexpr (Layout == WorkspaceLayout::kAoS) {
    exchange_pair<Streaming>(amps.aos + i, amps.aos + j);
  } else {
    const auto a = load<Layout>(amps, i);
    store<Layout>(amps, i, load<Layout>(amps, j));
    store<Layout>(amps, j, a);
  }
}

// Neighboring lanes keep their amplitude index on each side of a long
// CX or SWAP pair. For SWAP, map 01 to 10 by clearing the low bit.
template <bool Streaming, bool Inside, bool Swap>
__global__ void exchange_tile_kernel(float2* amps, unsigned control, unsigned target) {
  const auto below = target - 1u;
  const auto tile = blockIdx.x * kBlockThreads;
  const auto base = Inside ? 2u * tile : (tile & below) | ((tile & ~below) << 1);
  const auto lane = threadIdx.x;
  if (!(lane & control)) return;
  const auto i = base + (Inside ? (lane & below) | ((lane & ~below) << 1) : lane);
  const auto j = (Swap ? i ^ control : i) | target;
  exchange_pair<Streaming>(amps + i, amps + j);
}

// For 8- and 16-byte runs, masked stores fragment each sector. Own
// both endpoints in one thread and select the result in registers.
// XOR on the low bit also pairs the two unchanged SWAP lanes (00,11).
template <bool Swap>
__global__ void exchange_select_kernel(float2* amps, unsigned control, unsigned target) {
  const unsigned below = target - 1u;
  const unsigned t = blockIdx.x * kBlockThreads + threadIdx.x;
  const auto live = t & control;
  const unsigned i = (t & below) | ((t & ~below) << 1);
  const unsigned j = (Swap ? (i ^ control) : i) | target;
  float2 a, b;
  stream_load<true>(a, amps + i);
  stream_load<true>(b, amps + j);
  auto lo = live ? b : a;
  auto hi = live ? a : b;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  // Keep both stores unconditional even if the compiler folds the selects.
  asm volatile("" : "+v"(lo.x), "+v"(lo.y), "+v"(hi.x), "+v"(hi.y));
#endif
  stream_store<true>(amps + i, lo);
  stream_store<true>(amps + j, hi);
}

// Compact the active sector first, then exchange values in-place in a wave.
__global__ void cx_active_lane_kernel(float2* amps, unsigned below, unsigned distance) {
  const auto tid = blockIdx.x * kBlockThreads + threadIdx.x;
  const auto address = (tid & below) | ((tid & ~below) << 1) | (below + 1u);
  auto v = amps[address];
  v.x = __shfl_xor(v.x, distance);
  v.y = __shfl_xor(v.y, distance);
  amps[address] = v;
  return;
}

// A packet holds two amplitudes. CX swaps inside it (Target 0), with
// its neighbor (1), or across a wave (2, 3). Only CX(1,0) reads the whole
// grid and updates odd packets. CZ selects packet or amplitude signs.
template <GateType Gate, bool OddPackets, unsigned Target = 0>
__global__ void controlled_packet_kernel(float2* amps, std::uint32_t control_pairs, unsigned distance) {
  auto k = blockIdx.x * kBlockThreads + threadIdx.x;
  if constexpr (Target == 3) {
    // Put opposite target halves on paired lanes, preserving lower address bits.
    constexpr unsigned half = 16u;
    const auto packed = (k & (half - 1u)) | ((k & ~(2u * half - 1u)) >> 1);
    const auto low = distance - 1u;
    k = (packed & low) | ((packed & ~low) << 1) | ((k & half) ? distance : 0u);
    distance = half;
  }
  const auto lower = control_pairs - 1u;
  const auto active = (k & lower) | ((k & ~lower) << 1) | control_pairs;
  const auto index = Gate == GateType::CX && OddPackets ? k : active;
  auto* address = __builtin_assume_aligned(amps + 2u * index, alignof(float4));
  QuadWords packet;
  __builtin_memcpy(&packet, address, sizeof(packet));
  if constexpr (Gate == GateType::CX) {
    if constexpr (Target == 0) {
      if (!OddPackets || (k & 1u)) packet = QuadWords{packet[2], packet[3], packet[0], packet[1]};
    } else {
      // The target bit in the compressed index selects the partner lane.
      #pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        if constexpr (Target == 1) packet[j] = adjacent_lane_word(packet[j]);
        else packet[j] = __shfl_xor(packet[j], distance);
      }
    }
  } else if constexpr (OddPackets) {
    packet ^= ((k & 1u) << 31);
  } else {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Keep the spectator amplitude in the 128-bit transaction.
    asm volatile("" : "+v"(packet));
#endif
    constexpr auto sign = 1u << 31;
    packet ^= QuadWords{0u, 0u, sign, sign};
  }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  if constexpr (Gate == GateType::CZ || OddPackets) asm volatile("" : "+v"(packet));
#endif
  __builtin_memcpy(address, &packet, sizeof(packet));
  return;
}

// 高位 CX 只枚举控制位为 1、目标位为 0 的振幅。
template <bool Streaming, WorkspaceLayout Layout>
__global__ void cx_compact_kernel(ComplexView amps, std::uint64_t pair_count,
                                  std::uint64_t c_mask, std::uint64_t t_mask,
                                  std::uint64_t lower_bits, std::uint64_t middle_bits) {
  const std::uint64_t total = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t tid = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t upper_bits = ~(lower_bits | middle_bits);
  for (std::uint64_t k = tid; k < pair_count; k += total) {
    // 在两个作用位插入空位，保留 wave64 内连续的低六位。
    const std::uint64_t i = (k & lower_bits) | ((k & middle_bits) << 1) |
                            ((k & upper_bits) << 2) | c_mask;
    const std::uint64_t j = i | t_mask;
    exchange_at<Streaming, Layout>(amps, i, j);
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

