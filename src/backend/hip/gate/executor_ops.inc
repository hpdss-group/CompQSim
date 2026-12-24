// 门执行核分节片段:缩放、单门算子与单比特配对核。
// 由 executor.hip 在匿名命名空间内按序包含,不可独立包含。
// Host dispatch telemetry: one count per launched fusion plan (see
// GatePlanHits). Drained by the execution context at synchronize points.
inline void hit_plan(PlanHit hit, GatePlanHitCounters* counters) {
  if (counters) (*counters)[hit].fetch_add(1, std::memory_order_relaxed);
}

__device__ __forceinline__ float2 dadd(float2 a, float2 b) {
  return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 dmul(float2 a, float2 b) {
  return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

template<WorkspaceLayout Layout>
__global__ void scale_state_kernel(ComplexView amps, std::uint64_t dim, float2 factor) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint32_t>(blockDim.x);
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    store<Layout>(amps, i, dmul(load<Layout>(amps, i), factor));
  }
  return;
}

// ---- 每门 Op 计算函数（成对门原地更新两个振幅） ----

struct U3Op {
  float2 m00, m01, m10, m11;
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    const float2 ra = a;
    const float2 rb = b;
    a = dadd(dmul(m00, ra), dmul(m01, rb));
    b = dadd(dmul(m10, ra), dmul(m11, rb));
  }
};

struct HOp {
  float inv_sqrt2;
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    const float2 ra = a;
    const float2 rb = b;
    a = make_float2((ra.x + rb.x) * inv_sqrt2, (ra.y + rb.y) * inv_sqrt2);
    b = make_float2((ra.x - rb.x) * inv_sqrt2, (ra.y - rb.y) * inv_sqrt2);
  }
};

// RX：a' = c·a − i·s·b，b' = −i·s·a + c·b（c=cos(θ/2)，s=sin(θ/2)）。
struct RXOp {
  float c, s;
  // Preserve the AoS multiply-add order across the two addressing modes.
  __device__ __forceinline__ void apply_rn(float2& low, float2& high) const {
    const auto a = make_float2(__fmaf_rn(c, low.x, __fmul_rn(s, high.y)),
                               __fmaf_rn(c, low.y, -__fmul_rn(s, high.x)));
    const auto b = make_float2(__fmaf_rn(c, high.x, __fmul_rn(s, low.y)),
                               __fmaf_rn(c, high.y, -__fmul_rn(s, low.x)));
    low = a;
    high = b;
  }
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    const float2 ra = a;
    const float2 rb = b;
    a = make_float2(c * ra.x + s * rb.y, c * ra.y - s * rb.x);
    // Preserve the fused operand chosen by the frozen AoS kernel in both layouts.
    b = make_float2(__fmaf_rn(c, rb.x, __fmul_rn(s, ra.y)), c * rb.y - s * ra.x);
  }
};

// RY：a' = c·a − s·b，b' = s·a + c·b（无虚数因子）。
struct RYOp {
  float c, s;
  __device__ __forceinline__ void apply_rn(float2& low, float2& high) const {
    const auto a = make_float2(__fmaf_rn(c, low.x, -__fmul_rn(s, high.x)),
                               __fmaf_rn(c, low.y, -__fmul_rn(s, high.y)));
    const auto b = make_float2(__fmaf_rn(s, low.x, __fmul_rn(c, high.x)),
                               __fmaf_rn(s, low.y, __fmul_rn(c, high.y)));
    low = a;
    high = b;
  }
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    const float2 ra = a;
    const float2 rb = b;
    a = make_float2(c * ra.x - s * rb.x, c * ra.y - s * rb.y);
    b = make_float2(s * ra.x + c * rb.x, s * ra.y + c * rb.y);
  }
};

struct XOp {
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    const float2 t = a;
    a = b;
    b = t;
  }
};

// Y（带相位的置换，非纯交换）：a' = −i·b = (b.y, −b.x)，b' = i·a = (−a.y, a.x)。
struct YOp {
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    const float2 ra = a;
    const float2 rb = b;
    a = make_float2(rb.y, -rb.x);
    b = make_float2(-ra.y, ra.x);
  }
};

// RZ：两分支分别乘 e^{∓iθ/2}。
struct RZOp {
  float2 lo, hi;
  __device__ __forceinline__ void operator()(float2& a, float2& b) const {
    const float2 ra = a;
    const float2 rb = b;
    a = dmul(lo, ra);
    b = dmul(hi, rb);
  }
};

// ---- 遍历骨架：grid-stride 连续遍历 + 条件判断（命中线程计算） ----

template <WorkspaceLayout Layout, typename Op, typename Index>
__device__ __forceinline__ void apply_pair(ComplexView amps, Index i, Index j, const Op& op) {
  if constexpr (Layout == WorkspaceLayout::kAoS) {
    op(amps.aos[i], amps.aos[j]);
  } else {
    auto a = load<Layout>(amps, i);
    auto b = load<Layout>(amps, j);
    op(a, b);
    store<Layout>(amps, i, a);
    store<Layout>(amps, j, b);
  }
}

template <WorkspaceLayout Layout, typename Op>
__global__ void pair_kernel(ComplexView amps, std::uint64_t dim, std::uint64_t mask, Op op) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & mask) == 0) {  // 每对 (i, i|mask) 只在目标位=0 的线程处理一次
      apply_pair<Layout>(amps, i, i | mask, op);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type，显式 return 消除
}

// Each gate streams disjoint pairs once. Keep both reads and writes
// non-temporal on gfx936, including the 16-byte packets for nearby pairs.
template <bool Streaming, typename T>
__device__ __forceinline__ void stream_load(T& v, const void* addr) {
  static_assert(sizeof(T) == 8 || sizeof(T) == 16);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
  using Words = std::uint32_t __attribute__((ext_vector_type(sizeof(T) / 4), may_alias));
  if constexpr (Streaming) {
    const auto bits = __builtin_nontemporal_load(static_cast<const Words*>(addr));
    __builtin_memcpy(&v, &bits, sizeof(v));
    return;
  }
#endif
  __builtin_memcpy(&v, addr, sizeof(v));
}

template <bool Streaming, typename T>
__device__ __forceinline__ void stream_store(void* addr, T v) {
  static_assert(sizeof(T) == 8 || sizeof(T) == 16);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
  using Words = std::uint32_t __attribute__((ext_vector_type(sizeof(T) / 4), may_alias));
  if constexpr (Streaming) {
    Words bits;
    __builtin_memcpy(&bits, &v, sizeof(v));
    __builtin_nontemporal_store(bits, static_cast<Words*>(addr));
    return;
  }
#endif
  __builtin_memcpy(addr, &v, sizeof(v));
}

template <bool Streaming, WorkspaceLayout Layout, typename Index>
__device__ __forceinline__ float2 read_amp(ComplexView amps, Index i) {
  if constexpr (Streaming && Layout == WorkspaceLayout::kAoS) {
    float2 value;
    stream_load<true>(value, amps.aos + i);
    return value;
  }
  return load<Layout>(amps, i);
}

template <bool Streaming, WorkspaceLayout Layout, typename Index>
__device__ __forceinline__ void write_amp(ComplexView amps, Index i, float2 value) {
  if constexpr (Streaming && Layout == WorkspaceLayout::kAoS) stream_store<true>(amps.aos + i, value);
  else store<Layout>(amps, i, value);
}

template <bool Streaming, WorkspaceLayout Layout, typename Op>
__global__ void pair_adjacent_kernel(ComplexView amps, Op op) {
  // Both launches use full_blocks(dim) with exactly one thread per pair.
  const std::uint32_t i = 2u * (blockIdx.x * blockDim.x + threadIdx.x);
  if constexpr (Layout == WorkspaceLayout::kAoS) {
    auto* p = __builtin_assume_aligned(amps.aos + i, alignof(float4));
    float4 packed;
    stream_load<Streaming>(packed, p);
    auto a = make_float2(packed.x, packed.y);
    auto b = make_float2(packed.z, packed.w);
    op(a, b);
    packed = make_float4(a.x, a.y, b.x, b.y);
    stream_store<Streaming>(p, packed);
  } else {
    auto* rp = __builtin_assume_aligned(amps.real + i, alignof(float2));
    auto* ip = __builtin_assume_aligned(amps.imaginary + i, alignof(float2));
    float2 re, im;
    __builtin_memcpy(&re, rp, sizeof(re));
    __builtin_memcpy(&im, ip, sizeof(im));
    auto a = make_float2(re.x, im.x);
    auto b = make_float2(re.y, im.y);
    op(a, b);
    re = make_float2(a.x, b.x);
    im = make_float2(a.y, b.y);
    __builtin_memcpy(rp, &re, sizeof(re));
    __builtin_memcpy(ip, &im, sizeof(im));
  }
  return;
}

using QuadWords = std::uint32_t __attribute__((ext_vector_type(4)));
using QuadFloats = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ std::uint32_t adjacent_lane_word(std::uint32_t word) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
  // The quad permutation [1, 0, 3, 2] flips the lane's lowest bit.
  constexpr unsigned permute = 1u | (0u << 2) | (3u << 4) | (2u << 6);
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_mov_dpp(static_cast<int>(word), permute, 0xf, 0xf, false));
#else
  return __shfl_xor(word, 1);
#endif
}

__device__ __forceinline__ float2 diagonal_fma(float2 factor, float2 value) {
  return make_float2(__fmaf_rn(factor.x, value.x, -__fmul_rn(factor.y, value.y)),
                     __fmaf_rn(factor.y, value.x, __fmul_rn(factor.x, value.y)));
}

template <bool Streaming, bool Adjacent, typename Op>
__global__ void pair_wave_packet_kernel(float2* amps, Op op, unsigned distance) {
  const auto lane = blockIdx.x * kBlockThreads + threadIdx.x;
  // Two amplitudes per lane. Flipping packet bit q-1 stays within a group
  // of 32 lanes for q=1..5. Each lane stores only the packet it read.
  auto* slot = __builtin_assume_aligned(amps + 2u * lane, 16);
  QuadWords own;
  stream_load<Streaming>(own, slot);
  QuadWords other;
  #pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    if constexpr (Adjacent) {
      other[j] = adjacent_lane_word(own[j]);
    } else {
      other[j] = __shfl_xor(own[j], distance);
    }
  }
  constexpr std::uint32_t sign = std::uint32_t{1} << 31;
  const bool upper = (lane & (Adjacent ? 1u : distance)) != 0;
  const std::uint32_t upper_sign = upper ? sign : 0u;
  if constexpr (std::is_same_v<Op, HOp>) {
    // The lower lane adds both inputs. The upper lane adds the lower input
    // to the negated upper input, preserving the subtract-then-multiply.
    const QuadWords signed_own = own ^ upper_sign;
    QuadFloats a, b;
    __builtin_memcpy(&a, &other, sizeof(a));
    __builtin_memcpy(&b, &signed_own, sizeof(b));
    const QuadFloats output = (a + b) * op.inv_sqrt2;
    stream_store<Streaming>(slot, output);
  } else if constexpr (std::is_same_v<Op, YOp>) {
    const std::uint32_t lower_sign = upper_sign ^ sign;
    const QuadWords output{other[1] ^ upper_sign, other[0] ^ lower_sign,
                           other[3] ^ upper_sign, other[2] ^ lower_sign};
    stream_store<Streaming>(slot, output);
  } else if constexpr (std::is_same_v<Op, RXOp>) {
    QuadFloats a, b;
    __builtin_memcpy(&a, &own, sizeof(a));
    __builtin_memcpy(&b, &other, sizeof(b));
    const QuadFloats output{
        __fmaf_rn(op.c, a[0], __fmul_rn(op.s, b[1])),
        __fmaf_rn(op.c, a[1], -__fmul_rn(op.s, b[0])),
        __fmaf_rn(op.c, a[2], __fmul_rn(op.s, b[3])),
        __fmaf_rn(op.c, a[3], -__fmul_rn(op.s, b[2])),
    };
    stream_store<Streaming>(slot, output);
  } else if constexpr (std::is_same_v<Op, RYOp>) {
    const QuadWords low_words = upper ? other : own;
    const QuadWords high_words = upper ? own : other;
    QuadFloats low, high;
    __builtin_memcpy(&low, &low_words, sizeof(low));
    __builtin_memcpy(&high, &high_words, sizeof(high));
    const float c = upper ? op.s : op.c;
    const float s = upper ? op.c : -op.s;
    const QuadFloats output{
        __fmaf_rn(c, low[0], __fmul_rn(s, high[0])),
        __fmaf_rn(c, low[1], __fmul_rn(s, high[1])),
        __fmaf_rn(c, low[2], __fmul_rn(s, high[2])),
        __fmaf_rn(c, low[3], __fmul_rn(s, high[3])),
    };
    stream_store<Streaming>(slot, output);
  } else if constexpr (std::is_same_v<Op, U3Op>) {
    const auto low_words = upper ? other : own;
    const auto high_words = upper ? own : other;
    QuadFloats low, high, output;
    __builtin_memcpy(&low, &low_words, sizeof(low));
    __builtin_memcpy(&high, &high_words, sizeof(high));
    const auto c0 = upper ? op.m10 : op.m00;
    const auto c1 = upper ? op.m11 : op.m01;
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const auto v = dadd(diagonal_fma(c0, make_float2(low[j], low[j + 1])),
                          diagonal_fma(c1, make_float2(high[j], high[j + 1])));
      output[j] = v.x;
      output[j + 1] = v.y;
    }
    stream_store<Streaming>(slot, output);
  } else {
    stream_store<Streaming>(slot, other);
  }
  return;
}

template <WorkspaceLayout Layout, typename Op, bool ExactGrid = false, bool Streaming = false>
__global__ void pair_compact_kernel(ComplexView amps, std::uint32_t count, std::uint32_t mask, Op op) {
  const std::uint32_t stride = gridDim.x * blockDim.x;
  const std::uint32_t below = mask - 1;
  for (std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; ExactGrid || k < count; k += stride) {
    const std::uint32_t i = (k & below) | ((k & ~below) << 1);
    const std::uint32_t j = i | mask;
    if constexpr (Streaming && Layout == WorkspaceLayout::kAoS) {
      float2 a, b;
      stream_load<Streaming>(a, amps.aos + i);
      stream_load<Streaming>(b, amps.aos + j);
      if constexpr (std::is_same_v<Op, RXOp>) op.apply_rn(a, b);
      else op(a, b);
      stream_store<Streaming>(amps.aos + i, a);
      stream_store<Streaming>(amps.aos + j, b);
    } else {
      apply_pair<Layout>(amps, i, j, op);
    }
    if constexpr (ExactGrid) return;
  }
  return;
}

