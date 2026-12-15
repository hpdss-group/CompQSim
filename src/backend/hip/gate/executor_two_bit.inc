// 门执行核分节片段:双比特受影响核与 CZ/交换变体。
// 由 executor.hip 在匿名命名空间内按序包含,不可独立包含。
template <bool Streaming, WorkspaceLayout Layout, bool Exchange>
__global__ void affected_two_bit_kernel(ComplexView amps, std::uint32_t first_mask,
                                         std::uint32_t second_mask, std::uint32_t lower_bits,
                                         std::uint32_t middle_bits) {
  // The exact grid contains dim/4 threads. Insert two zero bits into the index.
  const auto k = blockIdx.x * blockDim.x + threadIdx.x;
  const auto expanded = (k & lower_bits) | ((k & middle_bits) << 1) |
                        ((k & ~(lower_bits | middle_bits)) << 2);
  if constexpr (Exchange) {
    const auto i = expanded | first_mask;
    const auto j = expanded | second_mask;
    exchange_at<Streaming, Layout>(amps, i, j);
  } else {
    const auto i = expanded | first_mask | second_mask;
    const auto value = read_amp<Streaming, Layout>(amps, i);
    write_amp<Streaming, Layout>(amps, i, make_float2(-value.x, -value.y));
  }
  return;
}

// Each lane owns a pair of adjacent amplitudes. A nearby partner is
// already in this wave. For a distant one, map it to lane bit 4.
template <bool Swap, unsigned LowBit, bool Local>
__global__ void exchange_low_wave_kernel(float2* amps, std::uint32_t partner) {
  static_assert(kBlockThreads == 256);
  const auto tid = blockIdx.x * kBlockThreads + threadIdx.x;
  const auto distance = Local ? partner >> 1 : 16u;
  const bool upper = (tid & distance) != 0;
  const auto k = (tid & 15u) | ((tid & ~31u) >> 1);
  const auto below = (partner >> 1) - 1u;
  const auto i = Local ? 2u * tid
                       : (2u * ((k & below) | ((k & ~below) << 1)) | (upper ? partner : 0u));
  auto* p = __builtin_assume_aligned(amps + i, alignof(float4));
  QuadWords packet;
  __builtin_memcpy(&packet, p, sizeof(packet));
  if constexpr (LowBit == 1) {
    const auto flip = Swap ? (distance | 1u) : distance;
    const QuadWords other{__shfl_xor(packet[0], flip), __shfl_xor(packet[1], flip),
                          __shfl_xor(packet[2], flip), __shfl_xor(packet[3], flip)};
    const bool odd = (tid & 1u) != 0;
    if (Swap ? odd != upper : odd) packet = other;
  } else {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if constexpr (!Swap) asm volatile("" : "+v"(packet));
#endif
    const bool use_even = Swap && upper;
    const auto re = __shfl_xor(use_even ? packet[0] : packet[2], distance);
    const auto im = __shfl_xor(use_even ? packet[1] : packet[3], distance);
    if constexpr (Swap) {
      packet[0] = upper ? re : packet[0];
      packet[1] = upper ? im : packet[1];
      packet[2] = upper ? packet[2] : re;
      packet[3] = upper ? packet[3] : im;
    } else {
      packet[2] = re;
      packet[3] = im;
    }
  }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  if constexpr (!Swap || LowBit == 1) asm volatile("" : "+v"(packet));
#endif
  __builtin_memcpy(p, &packet, sizeof(packet));
  return;
}

// For the lowest mask combinations, select and store the entire run.
template <WorkspaceLayout Layout, bool Select>
__global__ void cz_kernel(ComplexView amps, std::uint64_t dim, std::uint64_t m0,
                          std::uint64_t m1) {
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    const bool hit = (i & m0) != 0 && (i & m1) != 0;
    if (Select || hit) {
      const auto value = load<Layout>(amps, i);
      store<Layout>(amps, i, hit ? make_float2(-value.x, -value.y) : value);
    }
  }
  return;
}

// LDS fallback for CX controlled by bit 0 and SWAP involving bit 0.
// A workgroup must contain both endpoints of every participating pair.
constexpr unsigned kLxSpanAmps = 2 * kBlockThreads;

template <WorkspaceLayout Layout, bool Swap>
__global__ void exchange_lx_kernel(ComplexView amps, std::uint64_t dim, std::uint64_t partner) {
  __shared__ float2 buf[kLxSpanAmps];
  const auto base = static_cast<std::uint64_t>(blockIdx.x) * kLxSpanAmps;
  const auto offset = 2u * threadIdx.x;
  const auto i = base + offset;
  const bool active = i + 1 < dim;
  if (active) {
    buf[offset] = load<Layout>(amps, i);
    buf[offset + 1] = load<Layout>(amps, i + 1);
  }
  __syncthreads();
  if (!active) return;
  const auto flip = Swap ? partner | 1u : partner;
  if (Swap && (i & partner)) {
    store<Layout>(amps, i, buf[offset ^ flip]);
    store<Layout>(amps, i + 1, buf[offset + 1]);
  } else {
    store<Layout>(amps, i, buf[offset]);
    store<Layout>(amps, i + 1, buf[(offset + 1) ^ flip]);
  }
  return;
}

// ---- Host 侧 launch ----

