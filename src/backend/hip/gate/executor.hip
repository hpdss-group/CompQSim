// FP32 gate dispatch for AoS and split real/imaginary workspaces.
// Each prepared gate runs in order on the caller's stream.
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/gate/cross_program.hpp"
#include "backend/hip/gate/reflected_program.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {
namespace {

static_assert(sizeof(float2) == 8, "float2 must be 8 bytes (re + im floats)");
static_assert(offsetof(float2, y) == sizeof(float), "float2.y must follow float2.x");

constexpr unsigned kBlockThreads = 256;

// Host dispatch telemetry: one count per launched fusion plan (see
// GatePlanHits). Drained by the execution context at synchronize points.
enum PlanHit : unsigned { kHitPhase, kHitPermutation, kHitCounted, kHitAxial,
                          kHitPlain, kHitMapped, kHitDuo, kHitPermMix, kHitSingle,
                          kHitCount };
std::atomic<std::uint64_t> g_plan_hits[kHitCount];
inline void hit_plan(PlanHit hit) {
  g_plan_hits[hit].fetch_add(1, std::memory_order_relaxed);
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

unsigned int full_blocks(std::uint64_t dim) {
  // 平均每线程约 2 个振幅：总线程 = dim/2。
  const std::uint64_t blocks = dim / (2 * kBlockThreads);
  return static_cast<unsigned int>(blocks == 0 ? 1 : blocks);
}

void check_launch(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

template <bool Streaming, WorkspaceLayout Layout, typename Op>
void launch_pair(ComplexView amps, std::size_t dim, const PreparedGate& g, Op op, const char* what,
                 hipStream_t stream) {
  constexpr bool dense_aos = Layout == WorkspaceLayout::kAoS &&
      (std::is_same_v<Op, XOp> || std::is_same_v<Op, YOp> || std::is_same_v<Op, HOp> ||
       std::is_same_v<Op, RXOp> || std::is_same_v<Op, RYOp> || std::is_same_v<Op, U3Op>);
  if constexpr (dense_aos) {
    if (g.q0 >= 6 && dim >= (std::uint64_t{1} << 20) && dim <= (std::uint64_t{1} << 32)) {
      const auto launch = [&](auto exact_op) {
        const auto blocks = dim3(full_blocks(dim));
        const auto mask = static_cast<std::uint32_t>(g.mask0);
        if constexpr (Streaming) {
          // Use pointer-width addresses for streams, including states over 4 GiB.
          pair_compact_kernel<Layout, decltype(exact_op), true, true><<<blocks, dim3(kBlockThreads), 0, stream>>>(
              amps, static_cast<std::uint32_t>(dim / 2), mask, exact_op);
        } else {
          const auto bytes = static_cast<std::uint32_t>(dim * sizeof(float2));
          if (mask < kBlockThreads) {
            pair_buffer_cta_kernel<decltype(exact_op), true><<<blocks, dim3(kBlockThreads), 0, stream>>>(
                amps.aos, bytes, mask, exact_op);
          } else {
            pair_buffer_cta_kernel<<<blocks, dim3(kBlockThreads), 0, stream>>>(amps.aos, bytes, mask, exact_op);
          }
        }
      };
      if constexpr (std::is_same_v<Op, U3Op>) {
        launch(U3RoundedOp{op});
      } else {
        launch(op);
      }
      check_launch(hipGetLastError(), what);
      return;
    }
  }
  constexpr bool independent_fma = !std::is_same_v<Op, RZOp> && !std::is_same_v<Op, U3Op>;
  const auto aligned = [](const void* p, std::size_t alignment) {
    return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
  };
  const bool vector_aligned = Layout == WorkspaceLayout::kAoS
      ? aligned(amps.aos, alignof(float4))
      : aligned(amps.real, alignof(float2)) && aligned(amps.imaginary, alignof(float2));
  if constexpr (dense_aos) {
    if (g.q0 >= 1 && g.q0 <= 5 && vector_aos_eligible(amps, dim)) {
      const auto blocks = dim3(full_blocks(dim));
      const auto threads = dim3(kBlockThreads);
      if (g.q0 == 1) {
        pair_wave_packet_kernel<Streaming, true><<<blocks, threads, 0, stream>>>(amps.aos, op, 1u);
      } else {
        pair_wave_packet_kernel<Streaming, false><<<blocks, threads, 0, stream>>>(
            amps.aos, op, static_cast<unsigned>(g.mask0 >> 1));
      }
      check_launch(hipGetLastError(), what);
      return;
    }
  }
  if constexpr (Layout == WorkspaceLayout::kAoS && std::is_same_v<Op, U3Op>) {
    if (g.q0 == 0 && vector_aos_eligible(amps, dim)) {
      pair_adjacent_kernel<Streaming, Layout, U3RoundedOp><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, U3RoundedOp{op});
      check_launch(hipGetLastError(), what);
      return;
    }
  }
  if (independent_fma && g.q0 == 0 && vector_aligned &&
      dim >= (std::uint64_t{1} << 18) && dim <= (std::uint64_t{1} << 32)) {
    pair_adjacent_kernel<Streaming, Layout, Op><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, op);
    check_launch(hipGetLastError(), what);
    return;
  }
  if constexpr (Layout == WorkspaceLayout::kAoS &&
                (std::is_same_v<Op, HOp> || std::is_same_v<Op, RYOp> ||
                 std::is_same_v<Op, XOp> || std::is_same_v<Op, YOp>)) {
    if (g.q0 >= 3 && g.q0 <= 5 &&
        dim >= (std::uint64_t{1} << 18) && dim <= (std::uint64_t{1} << 20)) {
      // These power-of-two working sets launch exactly one thread per pair.
      pair_compact_kernel<Layout, Op, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, static_cast<std::uint32_t>(dim / 2), static_cast<std::uint32_t>(g.mask0), op);
      check_launch(hipGetLastError(), what);
      return;
    }
  }
  if (dim <= (std::uint64_t{1} << 16) &&
      (Layout == WorkspaceLayout::kAoS || g.q0 >= 2)) {
    pair_compact_kernel<Layout, Op><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, static_cast<std::uint32_t>(dim / 2), static_cast<std::uint32_t>(g.mask0), op);
    check_launch(hipGetLastError(), what);
    return;
  }
  pair_kernel<Layout, Op><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps, dim, g.mask0,
                                                                             op);
  check_launch(hipGetLastError(), what);
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

template <bool Streaming, WorkspaceLayout Layout>
void launch_phase(ComplexView amps, std::size_t dim, const PreparedGate& g, hipStream_t stream) {
  const float2 factor =
      make_float2(compqsim::coeff_phase_re(g), compqsim::coeff_phase_im(g));
  if constexpr (Layout == WorkspaceLayout::kAoS) {
    if (g.q0 == 1 && vector_aos_eligible(amps, dim)) {
      phase_bit_one_packet_kernel<Streaming><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps.aos, factor);
      check_launch(hipGetLastError(), "phase bit-one packets kernel launch");
      return;
    }
  }
  if (g.q0 == 0) {
    if constexpr (Layout == WorkspaceLayout::kAoS) {
      if (vector_aos_eligible(amps, dim)) {
        // Match the phase-select identity multiply, including its signed-zero behavior.
        diagonal_adjacent_kernel<Streaming, true, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
            amps.aos, 1u, float2{}, factor);
        check_launch(hipGetLastError(), "phase adjacent kernel launch");
        return;
      }
    }
    phase_select_kernel<Layout><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, dim, factor);
    check_launch(hipGetLastError(), "phase-select kernel launch");
  } else {
    const bool small = dim <= (std::uint64_t{1} << 16);
    const auto wide_bit = (dim <= (std::uint64_t{1} << 20) ? 3u : 4u) +
                          (Layout == WorkspaceLayout::kSoA);
    const bool wide = dim >= (std::uint64_t{1} << 20) && g.q0 >= wide_bit;
    if (dim <= (std::uint64_t{1} << 32) && (small || wide)) {
      const auto blocks = full_blocks(small ? dim : dim / 2);
      phase_compact_kernel<Streaming, Layout><<<dim3(blocks), dim3(kBlockThreads), 0, stream>>>(
          amps, static_cast<std::uint32_t>(dim / 2), static_cast<std::uint32_t>(g.mask0), factor);
      check_launch(hipGetLastError(), "phase compact kernel launch");
    } else {
      phase_kernel<Streaming, Layout><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, factor);
      check_launch(hipGetLastError(), "phase kernel launch");
    }
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

template <bool Streaming, WorkspaceLayout Layout>
void launch_two_bit(ComplexView amps, std::size_t dim, const PreparedGate& g, hipStream_t stream) {
  const auto low = std::min(g.q0, g.q1);
  if constexpr (Layout == WorkspaceLayout::kAoS) {
    const auto high = std::max(g.q0, g.q1);
    if (vector_aos_eligible(amps, dim)) {
      const auto partner = static_cast<std::uint32_t>(std::max(g.mask0, g.mask1));
      const auto blocks = dim3(full_blocks(dim));
      const auto half_grid = dim3(full_blocks(dim / 2));
      const auto threads = dim3(kBlockThreads);
      const auto launch_tile = [&](auto swap) {
        constexpr bool is_swap = decltype(swap)::value;
        const unsigned control = 1u << low;
        if (partner < kBlockThreads) {
          exchange_tile_kernel<Streaming, true, is_swap><<<blocks, threads, 0, stream>>>(amps.aos, control, partner);
        } else {
          exchange_tile_kernel<Streaming, false, is_swap><<<blocks, threads, 0, stream>>>(amps.aos, control, partner);
        }
        check_launch(hipGetLastError(), "tiled exchange launch");
      };
      // Preserve lane order for short 32-byte runs and for long streams
      // of 128-byte runs. Separated 64-byte runs favor compact indexing.
      if (g.type == GateType::SWAP && dim >= (std::uint64_t{1} << 24) &&
          (low == 2 || (low == 3 && high == low + 1) ||
           (low == 4 && dim > (std::uint64_t{1} << 24)))) {
        launch_tile(std::true_type{});
        return;
      }
      // Larger states use the compact two-bit kernel for 128-byte active runs.
      if (g.type == GateType::CX && g.q1 > g.q0) {
        const auto control = static_cast<unsigned>(g.mask0);
        if (control == 16u && dim <= (std::uint64_t{1} << 24)) {
          // Drop the packet bit and the lower control bit.
          const auto distance = partner >> 2;
          if (distance < 16u) {
            controlled_packet_kernel<GateType::CX, false, 2><<<half_grid, threads, 0, stream>>>(
                amps.aos, control >> 1, distance);
          } else {
            controlled_packet_kernel<GateType::CX, false, 3><<<half_grid, threads, 0, stream>>>(
                amps.aos, control >> 1, distance);
          }
          check_launch(hipGetLastError(), "CX packet exchange");
          return;
        }
        // Group short contiguous runs into workgroup tiles.
        if ((control == 8u && dim > (std::uint64_t{1} << 22)) ||
            (control == 4u && g.q1 > 5 && dim >= (std::uint64_t{1} << 24))) {
          launch_tile(std::false_type{});
          return;
        }
      }
      // Four or eight consecutive active amplitudes. Removing the control
      // lowers any higher target by one bit, keeping the XOR within 32 lanes.
      if (g.type == GateType::CX && (g.q0 == 2 || g.q0 == 3) && g.q1 <= 5) {
        const auto below = static_cast<unsigned>(g.mask0 - 1u);
        const auto distance = static_cast<unsigned>(g.mask1) >> (g.q1 > g.q0);
        cx_active_lane_kernel<<<blocks, threads, 0, stream>>>(amps.aos, below, distance);
        check_launch(hipGetLastError(), "CX active lane kernel launch");
        return;
      }
      // A lower target stays inside one packet or one wave even after
      // removing the inactive half of a controlled gate.
      if (g.type == GateType::CX && g.q0 > g.q1 && g.q1 <= 5 && high >= 4) {
        if (g.q1 == 0) {
          controlled_packet_kernel<GateType::CX, false><<<half_grid, threads, 0, stream>>>(amps.aos, partner >> 1, 0u);
        } else if (g.q1 == 1) {
          controlled_packet_kernel<GateType::CX, false, 1><<<half_grid, threads, 0, stream>>>(amps.aos, partner >> 1, 1u);
        } else {
          controlled_packet_kernel<GateType::CX, false, 2><<<half_grid, threads, 0, stream>>>(
              amps.aos, partner >> 1, static_cast<unsigned>(g.mask1 >> 1));
        }
        check_launch(hipGetLastError(), "CX active packet kernel launch");
        return;
      }
      if (g.type == GateType::CX && g.q0 == 1 && g.q1 == 0) {
        controlled_packet_kernel<GateType::CX, true><<<blocks, threads, 0, stream>>>(amps.aos, 1u, 0u);
        check_launch(hipGetLastError(), "CX adjacent packet kernel launch");
        return;
      }
      if (g.type == GateType::CZ && low < 2 && high >= 2) {
        if (low == 1) {
          controlled_packet_kernel<GateType::CZ, true><<<half_grid, threads, 0, stream>>>(amps.aos, partner >> 1, 0u);
        } else {
          controlled_packet_kernel<GateType::CZ, false><<<half_grid, threads, 0, stream>>>(amps.aos, partner >> 1, 0u);
        }
        check_launch(hipGetLastError(), "CZ active packet kernel launch");
        return;
      }
      if (low < 2 && (g.type == GateType::SWAP || (g.type == GateType::CX && g.q0 == low))) {
        if (partner >= kBlockThreads && dim >= (std::uint64_t{1} << 24)) {
          if (g.type == GateType::SWAP) {
            exchange_select_kernel<true><<<blocks, threads, 0, stream>>>(amps.aos, 1u << low, partner);
          } else {
            exchange_select_kernel<false><<<blocks, threads, 0, stream>>>(amps.aos, 1u << low, partner);
          }
          check_launch(hipGetLastError(), "long-range register exchange");
          return;
        }
        const auto launch = [&](auto local) {
          constexpr bool near = decltype(local)::value;
          if (g.type == GateType::SWAP) {
            if (low == 1) exchange_low_wave_kernel<true, 1, near><<<blocks, threads, 0, stream>>>(amps.aos, partner);
            else exchange_low_wave_kernel<true, 0, near><<<blocks, threads, 0, stream>>>(amps.aos, partner);
          } else {
            if (low == 1) exchange_low_wave_kernel<false, 1, near><<<blocks, threads, 0, stream>>>(amps.aos, partner);
            else exchange_low_wave_kernel<false, 0, near><<<blocks, threads, 0, stream>>>(amps.aos, partner);
          }
          return;
        };
        if (high <= 5) launch(std::true_type{});
        else launch(std::false_type{});
        check_launch(hipGetLastError(), "low-bit wave kernel launch");
        return;
      }
    }
  }
  // For a 32-byte run, compact when the high bit skips whole workgroups.
  // The top bit already splits the original grid into two contiguous halves.
  const auto upper_mask = std::max(g.mask0, g.mask1);
  const bool split_sector = Layout == WorkspaceLayout::kAoS && low == 2 &&
                            upper_mask >= kBlockThreads && upper_mask < dim / 2;
  const bool compact_diagonal = g.type == GateType::CZ &&
      low >= (Layout == WorkspaceLayout::kAoS ? 2 : 3);
  const bool compact_cx = Layout == WorkspaceLayout::kAoS && g.type == GateType::CX &&
      low >= 3 && low <= 5;
  if ((split_sector || compact_diagonal || compact_cx || (g.type == GateType::SWAP && low >= 3)) &&
      (Layout == WorkspaceLayout::kAoS || std::max(g.q0, g.q1) >= 6) &&
      dim >= (std::uint64_t{1} << 20) && dim <= (std::uint64_t{1} << 32)) {
    const auto first = static_cast<std::uint32_t>(g.mask0);
    const auto second = static_cast<std::uint32_t>(g.mask1);
    const auto lower = std::min(first, second) - 1u;
    const auto middle = ((std::max(first, second) >> 1) - 1u) ^ lower;
    const auto blocks = dim3(full_blocks(dim / 2));
    const auto threads = dim3(kBlockThreads);
    if (g.type != GateType::CZ) {
      const auto partner = g.type == GateType::CX ? first | second : second;
      affected_two_bit_kernel<Streaming, Layout, true><<<blocks, threads, 0, stream>>>(amps, first, partner, lower, middle);
    } else {
      affected_two_bit_kernel<Streaming, Layout, false><<<blocks, threads, 0, stream>>>(amps, first, second, lower, middle);
    }
    check_launch(hipGetLastError(), "compact two-bit gate launch");
    return;
  }
  if (g.type == GateType::CX) {
    if (g.q0 == 0 && g.mask1 < kLxSpanAmps) {
      exchange_lx_kernel<Layout, false><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask1);
      check_launch(hipGetLastError(), "CX-lx kernel launch");
    } else if (g.q0 >= 6 && g.q1 >= 6 && dim >= (std::size_t{1} << 20)) {
      const std::uint64_t lower_bits = std::min(g.mask0, g.mask1) - 1;
      const std::uint64_t middle_bits = ((std::max(g.mask0, g.mask1) >> 1) - 1) ^ lower_bits;
      cx_compact_kernel<Streaming, Layout><<<dim3(full_blocks(dim / 2)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim / 4, g.mask0, g.mask1, lower_bits, middle_bits);
      check_launch(hipGetLastError(), "CX compact kernel launch");
    } else {
      exchange_kernel<Layout, false><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      check_launch(hipGetLastError(), "CX kernel launch");
    }
  } else if (g.type == GateType::CZ) {
    if ((g.mask0 | g.mask1) <= 5) {
      cz_kernel<Layout, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      check_launch(hipGetLastError(), "CZ-select kernel launch");
    } else {
      cz_kernel<Layout, false><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      check_launch(hipGetLastError(), "CZ kernel launch");
    }
  } else {
    if (low == 0 && upper_mask < kLxSpanAmps) {
      exchange_lx_kernel<Layout, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, upper_mask);
      check_launch(hipGetLastError(), "SWAP-lx kernel launch");
    } else {
      exchange_kernel<Layout, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      check_launch(hipGetLastError(), "SWAP kernel launch");
    }
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

// Use a 64-bit grid stride for large inputs. Keep each 1-D launch below 2^32
// work items even when a caller materializes a 32-bit or larger workspace.
constexpr unsigned fusion_blocks(std::uint64_t workers) {
  const auto count = std::min(workers, std::uint64_t{1} << 31);
  return static_cast<unsigned>((count + kBlockThreads - 1) / kBlockThreads);
}
static_assert(fusion_blocks(std::uint64_t{1} << 34) * std::uint64_t{kBlockThreads} ==
              (std::uint64_t{1} << 31));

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

template <bool Streaming, WorkspaceLayout Layout>
std::size_t launch_permutation(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                               std::size_t count, hipStream_t stream) {
  if (dim <= (std::uint64_t{1} << 32)) {
    LadderPass passes[2];
    if (const auto n = prepare_cx_ladder(gates, count, passes)) {
      const auto blocks = fusion_blocks(dim);
      for (const auto& pass : passes) {
        if (gates[0].q1 > gates[0].q0)
          cx_ladder_kernel<Streaming, Layout, true><<<blocks, kBlockThreads, 0, stream>>>(amps, dim, pass);
        else
          cx_ladder_kernel<Streaming, Layout, false><<<blocks, kBlockThreads, 0, stream>>>(amps, dim, pass);
        check_launch(hipGetLastError(), "CX ladder launch");
      }
      return n;
    }
    ReflectedPass pairs[2];
    if (const auto layers = prepare_reflected(gates, count, pairs)) {
      for (unsigned i = 0; i < layers; ++i) {
        const auto sum = 31 - pairs[i].shift;
        if (sum >= 5 && (std::uint64_t{1} << sum) < dim && (pairs[i].other & (7u << (sum - 2)))) {
          reflected_kernel<Streaming, Layout, true><<<fusion_blocks(dim), kBlockThreads, 0, stream>>>(
              amps, dim, pairs[i]);
        } else {
          reflected_kernel<Streaming, Layout, false><<<fusion_blocks(dim), kBlockThreads, 0, stream>>>(
              amps, dim, pairs[i]);
        }
        check_launch(hipGetLastError(), "reflected permutation launch");
      }
      return count;
    }
  }
  PermutationProgram program{};
  const auto length = permutation_prefix(gates, count, program);
  if (!length) return 0;
  if (!program.identity()) {
    const auto blocks = fusion_blocks(dim >> (program.target[1] ? 2 : 1));
    permutation_run_kernel<Streaming, Layout><<<dim3(blocks), dim3(kBlockThreads), 0, stream>>>(
        amps, dim, program);
    check_launch(hipGetLastError(), "permutation run launch");
  }
  return length;
}

// A sparse term skips one parity class. Fold polarity into a spare
// index bit so the inner loop reads just one active factor per term.
struct SparsePhases {
  struct Term { std::uint32_t mask; float re, im; };
  // A two-sided phase becomes two mutually exclusive terms. Reserve a
  // short tail so a few such phases do not force the whole run off the
  // packed path. Each amplitude still sees its factors in source order.
  static constexpr unsigned capacity = PhaseProgram::capacity + 4;
  Term terms[capacity];
  unsigned size;
};

template <class Program>
SparsePhases pack_sparse_phases(const Program& program) {
  SparsePhases terms{};
  for (unsigned t = 0; t < program.size; ++t) {
    const auto& term = program.terms[t];
    const auto mask = static_cast<std::uint32_t>(term.mask);
    if (!(program.skip_lo & (1u << t)))
      terms.terms[terms.size++] = {mask | 0x80000000u, term.lo.x, term.lo.y};
    if (!(program.skip_hi & (1u << t)))
      terms.terms[terms.size++] = {mask, term.hi.x, term.hi.y};
  }
  return terms;
}

template <bool Streaming, WorkspaceLayout Layout, unsigned Width, bool Packed>
__global__ void sparse_phase_kernel(ComplexView amps, SparsePhases terms,
                                    std::uint32_t high, std::uint32_t low) {
  // Power-of-two dimension, at least Width * kBlockThreads. One visit per thread.
  auto k = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if constexpr (Width == 4) k += k & -low;
  k += k & -high;
  float2 values[Width];
  if constexpr (Packed) {
    #pragma unroll
    for (unsigned t = 0; t < Width / 2; ++t) {
      auto* p = __builtin_assume_aligned(amps.aos + (k | (t ? high : 0)), alignof(float4));
      float4 v;
      stream_load<Streaming>(v, p);
      values[2 * t] = make_float2(v.x, v.y);
      values[2 * t + 1] = make_float2(v.z, v.w);
    }
  } else {
    #pragma unroll
    for (unsigned t = 0; t < Width; ++t) {
      const auto index = k | (t & 1 ? high : 0) | (t & 2 ? low : 0);
      values[t] = read_amp<Streaming, Layout>(amps, index);
    }
  }
  const auto x = k | 0x80000000u;
  for (unsigned j = 0; j < terms.size; ++j) {
    const auto& term = terms.terms[j];
    if (__builtin_parity(x & term.mask)) {
      const auto f = make_float2(term.re, term.im);
      #pragma unroll
      for (auto& v : values) v = diagonal_fma(f, v);
    }
  }
  if constexpr (Packed) {
    #pragma unroll
    for (unsigned t = 0; t < Width / 2; ++t) {
      auto* p = __builtin_assume_aligned(amps.aos + (k | (t ? high : 0)), alignof(float4));
      const auto a = values[2 * t], b = values[2 * t + 1];
      stream_store<Streaming>(p, make_float4(a.x, a.y, b.x, b.y));
    }
  } else {
    #pragma unroll
    for (unsigned t = 0; t < Width; ++t) {
      const auto index = k | (t & 1 ? high : 0) | (t & 2 ? low : 0);
      write_amp<Streaming, Layout>(amps, index, values[t]);
    }
  }
  return;
}

// Evaluate the original phase factors in order while the amplitude is in registers.
template <bool Streaming, WorkspaceLayout Layout, unsigned Width>
__global__ void phase_run_kernel(ComplexView amps, std::uint64_t dim, const PhaseProgram program,
                                 std::uint64_t first, std::uint64_t second) {
  const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim / Width; i += stride) {
    // Insert zero bits at the selected positions, from the lower bit up.
    auto k = i;
    if constexpr (Width == 4) k += k & -second;
    if constexpr (Width >= 2) k += k & -first;
    float2 values[Width];
    #pragma unroll
    for (unsigned t = 0; t < Width; ++t) {
      const auto j = k | (t & 1 ? first : 0) | (t & 2 ? second : 0);
      values[t] = read_amp<Streaming, Layout>(amps, j);
    }
    for (unsigned j = 0; j < program.size; ++j) {
      const auto& term = program.terms[j];
      const bool high = (__popcll(k & term.mask) & 1) != 0;
      const auto skip = high ? program.skip_hi : program.skip_lo;
      if (!((skip >> j) & 1)) {
        const auto f = high ? term.hi : term.lo;
        #pragma unroll
        for (auto& v : values) v = diagonal_fma(f, v);
      }
    }
    #pragma unroll
    for (unsigned t = 0; t < Width; ++t) {
      const auto j = k | (t & 1 ? first : 0) | (t & 2 ? second : 0);
      write_amp<Streaming, Layout>(amps, j, values[t]);
    }
  }
  return;
}

template <bool Streaming, WorkspaceLayout Layout>
void launch_phase_program(ComplexView amps, std::size_t dim, const PhaseProgram& program,
                          hipStream_t stream) {
  // Keep low wavefront bits contiguous. Short programs favor less index arithmetic.
  // All slots differing only in unused bits have the very same phase program.
  std::uint64_t free_bits = dim - 1;
  for (unsigned t = 0; t < program.size; ++t) free_bits &= ~program.terms[t].mask;
  std::uint64_t unused = free_bits & ~std::uint64_t{63};
  const auto active = ~0u >> (32 - program.size);
  // The extra predicate work is bounded by a quarter of the original
  // term count. The phase masks and their inverses share bit 31.
  const auto dense = unsigned(__builtin_popcount(active & ~(program.skip_lo | program.skip_hi)));
  if (program.size >= 3 && dim >= 4 * kBlockThreads && dim <= (std::uint64_t{1} << 31) &&
      program.size + dense <= SparsePhases::capacity && 4 * dense <= program.size) {
    const bool packed = Layout == WorkspaceLayout::kAoS && (free_bits & 1) &&
                        reinterpret_cast<std::uintptr_t>(amps.aos) % alignof(float4) == 0;
    if (packed || unused) {
      const auto terms = pack_sparse_phases(program);
      auto available = static_cast<std::uint32_t>(unused) | (packed ? 1u : 0u);
      const auto high = 1u << (31 - __builtin_clz(available));
      available ^= high;
      if (available && program.size >= 6) {
        const auto low = packed ? 1u : 1u << (31 - __builtin_clz(available));
        const auto blocks = fusion_blocks(dim / 4);
        if (packed)
          sparse_phase_kernel<Streaming, Layout, 4, true><<<blocks, kBlockThreads, 0, stream>>>(
              amps, terms, high, low);
        else
          sparse_phase_kernel<Streaming, Layout, 4, false><<<blocks, kBlockThreads, 0, stream>>>(
              amps, terms, high, low);
      } else {
        const auto blocks = fusion_blocks(dim / 2);
        if (packed)
          sparse_phase_kernel<Streaming, Layout, 2, true><<<blocks, kBlockThreads, 0, stream>>>(
              amps, terms, 1u, 0u);
        else
          sparse_phase_kernel<Streaming, Layout, 2, false><<<blocks, kBlockThreads, 0, stream>>>(
              amps, terms, high, 0u);
      }
      check_launch(hipGetLastError(), "sparse phase run launch");
      return;
    }
  }
  const auto first = unused ? std::uint64_t{1} << (63 - __builtin_clzll(unused)) : 0;
  unused ^= first;
  const auto threads = dim3(kBlockThreads);
  if (unused && program.size >= 6) {
    const auto second = std::uint64_t{1} << (63 - __builtin_clzll(unused));
    phase_run_kernel<Streaming, Layout, 4><<<dim3(fusion_blocks(dim / 4)), threads, 0, stream>>>(
        amps, dim, program, first, second);
  } else if (first && program.size >= 3) {
    phase_run_kernel<Streaming, Layout, 2><<<dim3(fusion_blocks(dim / 2)), threads, 0, stream>>>(
        amps, dim, program, first, 0);
  } else {
    phase_run_kernel<Streaming, Layout, 1><<<dim3(fusion_blocks(dim / 2)), threads, 0, stream>>>(
        amps, dim, program, 0, 0);
  }
  check_launch(hipGetLastError(), "phase run launch");
  return;
}

__device__ __forceinline__ void apply_rotation(const MixProgram::Axis& op, float2& a, float2& b) {
  switch (op.type) {
    case GateType::H: HOp{op.a.x}(a, b); break;
    case GateType::RX: RXOp{op.a.x, op.a.y}.apply_rn(a, b); break;
    case GateType::RY: RYOp{op.a.x, op.a.y}.apply_rn(a, b); break;
    case GateType::U3: U3RoundedOp{U3Op{op.a, op.b, op.c, op.d}}(a, b); break;
    default: break;
  }
}

template <unsigned W>
__device__ __forceinline__ void apply_phases(const PhaseMix& p, unsigned first, unsigned last,
                                              std::uint64_t base, std::uint64_t partner, float2* tile) {
  for (unsigned j = first; j < last; ++j) {
    const auto& term = p.terms[j];
    const bool x = __builtin_parityll(base & term.mask);
    const bool a = (p.rotation.mask & term.mask) != 0;
    const bool b = (partner & term.mask) != 0;
    #pragma unroll
    for (unsigned k = 0; k < (1u << W); ++k) {
      const bool high = x ^ ((k & 1) && a) ^ ((k & 2) && b);
      if (!(((high ? p.skip_hi : p.skip_lo) >> j) & 1))
        tile[k] = diagonal_fma(high ? term.hi : term.lo, tile[k]);
    }
  }
}

// Axis and tile indices are compile-time constants to keep amplitudes in registers.
template <unsigned Axis, unsigned W, typename Program>
__device__ __forceinline__ void apply_mix_axis(const Program& program, float2* tile) {
  const auto& op = program.axis[Axis];
  constexpr unsigned bit = 1u << Axis;
  #pragma unroll
  for (unsigned j = 0; j < (1u << W); ++j) {
    if (j & bit) continue;
    auto& a = tile[j];
    auto& b = tile[j | bit];
    apply_rotation(op, a, b);
    if constexpr (std::is_same_v<Program, ExtendedMix>) {
      if (op.repeated) {
        const auto v = op.b;
        if (op.type == GateType::RX) RXOp{v.x, v.y}.apply_rn(a, b);
        else if (op.type == GateType::RY) RYOp{v.x, v.y}.apply_rn(a, b);
        else {
          const auto x = a, y = b;
          a = make_float2(__fadd_rn(x.x, y.x) * v.x, __fadd_rn(x.y, y.y) * v.x);
          b = make_float2(__fadd_rn(x.x, -y.x) * v.x, __fadd_rn(x.y, -y.y) * v.x);
        }
      }
    }
    if (op.phase == MixProgram::Phase::Both) a = diagonal_fma(op.lo, a);
    if (op.phase != MixProgram::Phase::None) b = diagonal_fma(op.hi, b);
  }
  if constexpr (Axis + 1 < W) apply_mix_axis<Axis + 1, W>(program, tile);
}

// At each axis the tile already contains all previous updates. The low
// address of each pair therefore supplies the current control assignments.
template <unsigned Axis, unsigned W>
__device__ __forceinline__ void apply_axial(const AxialMix& p, const std::uint64_t* address,
                                            float2* tile) {
  constexpr unsigned bit = 1u << Axis;
  #pragma unroll
  for (unsigned j = 0; j < (1u << W); ++j) {
    if (j & bit) continue;
    auto& a = tile[j];
    auto& b = tile[j | bit];
    apply_rotation(p.axis[Axis], a, b);
    const bool swap = __builtin_parityll((address[j] | PermutationProgram::one) & p.control[Axis]);
    const auto lo = a, hi = b;
    a = swap ? hi : lo;
    b = swap ? lo : hi;
  }
  if constexpr (Axis + 1 < W) apply_axial<Axis + 1, W>(p, address, tile);
}

template <unsigned Axis, unsigned W>
__device__ __forceinline__ void apply_counted(const CountedMix& p, const std::uint64_t* address,
                                              float2* tile) {
  constexpr unsigned bit = 1u << Axis;
  const auto& c = p.phases[Axis];
  #pragma unroll
  for (unsigned j = 0; j < (1u << W); ++j) {
    if (j & bit) continue;
    auto& a = tile[j];
    auto& b = tile[j | bit];
    apply_rotation(p.axis[Axis], a, b);
    // A low-side hit is a high-side miss. Count equal factors, but do
    // not combine them: retain the original rounding after every multiply.
    const auto x = static_cast<std::uint32_t>(address[j]);
    const auto lo = c.low + __builtin_popcount((x ^ c.flip) & c.controls);
    for (unsigned k = 0; k < lo; ++k) a = diagonal_fma(c.factor, a);
    for (unsigned k = lo; k < c.size; ++k) b = diagonal_fma(c.factor, b);
  }
  if constexpr (Axis + 1 < W) apply_counted<Axis + 1, W>(p, address, tile);
}

template <unsigned W>
__device__ __forceinline__ void permute_tile(const PermMix& p, std::uint64_t base, float2* tile) {
  const auto x = base | PermutationProgram::one;
  const bool a = __builtin_parityll(x & p.control[0]);
  #pragma unroll
  for (unsigned j = 0; j < (1u << W); j += 2) {
    const auto lo = tile[j], hi = tile[j + 1];
    tile[j] = a ? hi : lo;
    tile[j + 1] = a ? lo : hi;
  }
  if constexpr (W == 2) {
    const bool b = __builtin_parityll(x & p.control[1]);
    #pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      const auto lo = tile[j], hi = tile[j + 2];
      tile[j] = b ? hi : lo;
      tile[j + 2] = b ? lo : hi;
    }
  }
}

template <unsigned W>
__device__ __forceinline__ void apply_tile(const PermMix& p, std::uint64_t base, float2* tile) {
  if (p.first) permute_tile<W>(p, base, tile);
  #pragma unroll
  for (unsigned j = 0; j < (1u << W); j += 2) apply_rotation(p.rotation, tile[j], tile[j + 1]);
  if (!p.first) permute_tile<W>(p, base, tile);
}

template <unsigned W>
__device__ __forceinline__ void apply_tile(const PhaseMix& p, std::uint64_t base, float2* tile) {
  static_assert(W == 1);
  apply_phases<1>(p, 0, p.before, base, 0, tile);
  apply_rotation(p.rotation, tile[0], tile[1]);
  apply_phases<1>(p, p.before, p.size, base, 0, tile);
}

// Spare high bits can be processed together. Share the selector and the
// phase coefficient between two independent pairs without changing order.
struct SharedPhaseMix {
  SparsePhases phases;
  MixProgram::Axis rotation;
  std::uint64_t partner;
  unsigned before;
};

__device__ __forceinline__ void shared_phases(const SharedPhaseMix& p, unsigned begin, unsigned end,
                                               std::uint32_t x, float2* t) {
  for (auto j = begin; j < end; ++j) {
    const auto& term = p.phases.terms[j];
    const bool high = __builtin_parity(x & term.mask);
    const auto f = make_float2(term.re, term.im);
    if (high) {
      t[0] = diagonal_fma(f, t[0]);
      t[2] = diagonal_fma(f, t[2]);
    }
    if (high != ((std::uint32_t(p.rotation.mask) & term.mask) != 0)) {
      t[1] = diagonal_fma(f, t[1]);
      t[3] = diagonal_fma(f, t[3]);
    }
  }
}

template <unsigned W>
__device__ __forceinline__ void apply_tile(const SharedPhaseMix& p, std::uint64_t base, float2* t) {
  static_assert(W == 2);
  const auto x = std::uint32_t(base) | 0x80000000u;
  shared_phases(p, 0, p.before, x, t);
  apply_rotation(p.rotation, t[0], t[1]);
  apply_rotation(p.rotation, t[2], t[3]);
  shared_phases(p, p.before, p.phases.size, x, t);
}

// Each bit selects one of the four tile entries at zero external parity.
// Odd parity flips all four decisions, including any inverted predicates.
struct MaskedDuo {
  struct Term { std::uint32_t mask, lanes; float2 factor; };
  Term terms[Duo::capacity];
  MixProgram::Axis first, second;
  unsigned before, split, size;
};

__device__ __forceinline__ void masked_phases(const MaskedDuo& p, unsigned begin, unsigned end,
                                               std::uint32_t base, float2* t) {
  for (auto j = begin; j < end; ++j) {
    const auto& term = p.terms[j];
    const auto lanes = term.lanes ^ (0u - unsigned(__builtin_parity(base & term.mask)));
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k)
      if (lanes & (1u << k)) t[k] = diagonal_fma(term.factor, t[k]);
  }
}

template <unsigned W>
__device__ __forceinline__ void apply_tile(const MaskedDuo& p, std::uint64_t base, float2* t) {
  static_assert(W == 2);
  masked_phases(p, 0, p.before, base, t);
  apply_rotation(p.first, t[0], t[1]);
  apply_rotation(p.first, t[2], t[3]);
  masked_phases(p, p.before, p.split, base, t);
  apply_rotation(p.second, t[0], t[2]);
  apply_rotation(p.second, t[1], t[3]);
  masked_phases(p, p.split, p.size, base, t);
}

template <unsigned W>
__device__ __forceinline__ void apply_tile(const Duo& p, std::uint64_t base, float2* tile) {
  static_assert(W == 2);
  const auto& q = p.left;
  apply_phases<2>(q, 0, q.before, base, p.right.mask, tile);
  apply_rotation(q.rotation, tile[0], tile[1]);
  apply_rotation(q.rotation, tile[2], tile[3]);
  apply_phases<2>(q, q.before, p.split, base, p.right.mask, tile);
  apply_rotation(p.right, tile[0], tile[2]);
  apply_rotation(p.right, tile[1], tile[3]);
  apply_phases<2>(q, p.split, q.size, base, p.right.mask, tile);
}

template <unsigned W, typename Program>
__device__ __forceinline__ void apply_tile(const Program& p, std::uint64_t, float2* tile) {
  apply_mix_axis<0, W>(p, tile);
}

template <bool Streaming, WorkspaceLayout Layout, unsigned W, typename Program>
__global__ void mix_run_kernel(ComplexView amps, std::uint64_t dim, Program program,
                               std::uint64_t targets) {
  const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < (dim >> W); i += stride) {
    auto base = i;
    auto bits = targets;
    #pragma unroll
    for (unsigned j = 0; j < W; ++j) {
      const auto bit = bits & -bits;  // Insert a zero at the next lowest target.
      base += base & -bit;
      bits &= bits - 1;
    }
    constexpr unsigned size = 1u << W;
    float2 tile[size];
    std::uint64_t address[size];
    #pragma unroll
    for (unsigned j = 0; j < size; ++j) {
      auto k = base;
      #pragma unroll
      for (unsigned axis = 0; axis < W; ++axis)
        if (j & (1u << axis)) {
          if constexpr (std::is_base_of_v<MixProgram, Program>) k |= program.axis[axis].mask;
          else if constexpr (std::is_same_v<Program, PermMix> || std::is_same_v<Program, SharedPhaseMix>)
            k |= axis ? program.partner : program.rotation.mask;
          else if constexpr (std::is_same_v<Program, MaskedDuo>) k |= axis ? program.second.mask : program.first.mask;
          else if constexpr (std::is_same_v<Program, Duo>) k |= axis ? program.right.mask : program.left.rotation.mask;
          else k |= program.rotation.mask;
        }
      address[j] = k;
      tile[j] = read_amp<Streaming, Layout>(amps, k);
    }
    if constexpr (std::is_same_v<Program, ExtendedMix>) {
      // The control may itself be a later rotation axis. Use each input pair's index.
      if (program.pre_control) {
        #pragma unroll
        for (unsigned j = 0; j < size; j += 2)
          if ((address[j] | PermutationProgram::one) & program.pre_control)
            XOp{}(tile[j], tile[j + 1]);
      }
    }
    if constexpr (std::is_same_v<Program, AxialMix>) apply_axial<0, W>(program, address, tile);
    else if constexpr (std::is_same_v<Program, CountedMix>) apply_counted<0, W>(program, address, tile);
    else apply_tile<W>(program, base, tile);
    if constexpr (std::is_same_v<Program, MappedMix>) {
      const auto x = base | PermutationProgram::one;
      #pragma unroll
      for (unsigned k = 0; k < W; ++k)
        if (__builtin_parityll(x & program.parity[k])) base ^= program.axis[k].mask;
      #pragma unroll
      for (unsigned j = 0; j < size; ++j) {
        address[j] = base;
        #pragma unroll
        for (unsigned k = 0; k < W; ++k)
          if (j & (1u << k)) address[j] ^= program.column[k];
      }
    }
    #pragma unroll
    for (unsigned j = 0; j < size; ++j) {
      write_amp<Streaming, Layout>(amps, address[j], tile[j]);
    }
  }
  return;
}

template <bool Streaming, WorkspaceLayout Layout, typename Program>
void launch_tile(ComplexView amps, std::size_t dim, const Program& p, hipStream_t stream) {
  if constexpr (std::is_same_v<Program, CountedMix>) hit_plan(kHitCounted);
  else if constexpr (std::is_same_v<Program, AxialMix>) hit_plan(kHitAxial);
  else if constexpr (std::is_same_v<Program, Duo>) hit_plan(kHitDuo);
  else if constexpr (std::is_same_v<Program, PermMix>) hit_plan(kHitPermMix);
  else if constexpr (std::is_same_v<Program, MappedMix>) hit_plan(kHitMapped);
  else hit_plan(kHitPlain);
  const dim3 threads(kBlockThreads);
  if constexpr (std::is_same_v<Program, CountedMix>) {
    constexpr auto width = CountedMix::axes;
    mix_run_kernel<Streaming, Layout, width><<<fusion_blocks(dim >> width), threads, 0, stream>>>(
        amps, dim, p, p.targets);
  } else if constexpr (std::is_base_of_v<MixProgram, Program>) {
    static_assert(MixProgram::max_width == 4);
    const dim3 grid(fusion_blocks(dim >> p.width));
    switch (p.width) {
      case 1:
        if constexpr (!std::is_same_v<Program, AxialMix>)
          mix_run_kernel<Streaming, Layout, 1><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets);
        break;
      case 2: mix_run_kernel<Streaming, Layout, 2><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets); break;
      case 3: mix_run_kernel<Streaming, Layout, 3><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets); break;
      case 4: mix_run_kernel<Streaming, Layout, 4><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets); break;
    }
  } else if constexpr (std::is_same_v<Program, Duo>) {
    const auto& a = p.left;
    const auto valid = (1u << a.size) - 1;
    if (dim <= (std::uint64_t{1} << 32) && ((a.skip_lo | a.skip_hi) & valid) == valid) {
      MaskedDuo q{};
      q.first = a.rotation;
      q.second = p.right;
      q.before = a.before;
      q.split = p.split;
      q.size = a.size;
      for (unsigned j = 0; j < a.size; ++j) {
        const auto& term = a.terms[j];
        const bool inv = (a.skip_hi >> j) & 1u;
        const auto lanes = (inv ? 0b1111u : 0u) ^ (term.mask & q.first.mask ? 0b1010u : 0u) ^
                           (term.mask & q.second.mask ? 0b1100u : 0u);
        q.terms[j] = {std::uint32_t(term.mask), lanes, inv ? term.lo : term.hi};
      }
      mix_run_kernel<Streaming, Layout, 2><<<fusion_blocks(dim / 4), threads, 0, stream>>>(
          amps, dim, q, q.first.mask | q.second.mask);
    } else {
      mix_run_kernel<Streaming, Layout, 2><<<fusion_blocks(dim / 4), threads, 0, stream>>>(
          amps, dim, p, a.rotation.mask | p.right.mask);
    }
  } else {
    if constexpr (std::is_same_v<Program, PhaseMix>) {
      if (p.partner) {
        SharedPhaseMix program{};
        program.partner = p.partner;
        program.rotation = p.rotation;
        program.before = p.before;
        program.phases = pack_sparse_phases(p);
        mix_run_kernel<Streaming, Layout, 2><<<fusion_blocks(dim / 4), threads, 0, stream>>>(
            amps, dim, program, p.rotation.mask | p.partner);
        check_launch(hipGetLastError(), "shared phase mix launch");
        return;
      }
    }
    if constexpr (std::is_same_v<Program, PermMix>) {
      if (p.partner) {
        mix_run_kernel<Streaming, Layout, 2><<<fusion_blocks(dim / 4), threads, 0, stream>>>(
            amps, dim, p, p.rotation.mask | p.partner);
        check_launch(hipGetLastError(), "two-axis permutation mix launch");
        return;
      }
    }
    mix_run_kernel<Streaming, Layout, 1><<<fusion_blocks(dim / 2), threads, 0, stream>>>(
        amps, dim, p, p.rotation.mask);
  }
  check_launch(hipGetLastError(), "mix run launch");
  return;
}

template <bool Streaming, WorkspaceLayout Layout>
void apply_gates_impl(ComplexView amps, std::size_t dim, const PreparedGate* gates, std::size_t count,
                      hipStream_t stream) {
  constexpr unsigned low_mask = Layout == WorkspaceLayout::kAoS ? 7 : 15;
  const auto emit = [&](const auto& plan, std::size_t) {
    launch_tile<Streaming, Layout>(amps, dim, plan, stream);
  };
  std::size_t next_rotation = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const PreparedGate& g = gates[i];
    if (count - i >= 2 && (phase_rotation(g.type) || xor_gate(g.type))) {
      // Skip pure permutation runs. Bound rescans of non-closing prefixes.
      next_rotation = std::max(i, next_rotation);
      while (next_rotation < count && xor_gate(gates[next_rotation].type)) ++next_rotation;
      const auto pure = next_rotation - i;
      if (next_rotation < count && pure < PhaseProgram::lookahead && phase_rotation(gates[next_rotation].type)) {
        PhaseProgram program{};
        const auto length = prepare_phase_prefix(gates + i, count - i, program);
        if (length) {
          const auto extra = select_mix(gates + i + length, count - i - length, &program, emit, low_mask, dim);
          if (!extra) {
            hit_plan(kHitPhase);
            launch_phase_program<Streaming, Layout>(amps, dim, program, stream);
          }
          i += length + extra - 1;
          continue;
        }
      }
      // Leave a whole X/CX run preceding a rotation available to the phase matcher.
      if (pure >= min_permutation && pure <= PhaseProgram::lookahead &&
          (pure > 2 || next_rotation == count || !mix_rotation(gates[next_rotation].type)) &&
          (next_rotation == count || !phase_rotation(gates[next_rotation].type))) {
        if (const auto n = launch_permutation<Streaming, Layout>(amps, dim, gates + i, pure, stream)) {
          hit_plan(kHitPermutation);
          i += n - 1;
          continue;
        }
      }
    }
    if (count - i >= 2 && (mix_rotation(g.type) ||
                           (xor_gate(g.type) && mix_rotation(gates[i + 1].type)))) {
      if (const auto n = select_mix(gates + i, count - i, nullptr, emit, low_mask, dim)) {
        i += n - 1;
        continue;
      }
    }
    hit_plan(kHitSingle);
    switch (g.type) {
      case GateType::U3:
        launch_pair<Streaming, Layout>(amps, dim, g,
                    U3Op{matrix_entry(g, 0, 0), matrix_entry(g, 0, 1),
                         matrix_entry(g, 1, 0), matrix_entry(g, 1, 1)},
                    "U3 kernel launch", stream);
        break;
      case GateType::H:
        launch_pair<Streaming, Layout>(amps, dim, g, HOp{compqsim::coeff_half_c(g)}, "H kernel launch", stream);
        break;
      case GateType::RX:
        launch_pair<Streaming, Layout>(amps, dim, g,
                    RXOp{compqsim::coeff_half_c(g), compqsim::coeff_half_s(g)},
                    "RX kernel launch", stream);
        break;
      case GateType::RY:
        launch_pair<Streaming, Layout>(amps, dim, g,
                    RYOp{compqsim::coeff_half_c(g), compqsim::coeff_half_s(g)},
                    "RY kernel launch", stream);
        break;
      case GateType::X:
        launch_pair<Streaming, Layout>(amps, dim, g, XOp{}, "X kernel launch", stream);
        break;
      case GateType::Y:
        launch_pair<Streaming, Layout>(amps, dim, g, YOp{}, "Y kernel launch", stream);
        break;
      case GateType::RZ: {
        const auto lo = phase_low(g), hi = phase_high(g);
        if constexpr (Layout == WorkspaceLayout::kAoS) {
          if (vector_aos_eligible(amps, dim)) {
            const auto blocks = dim3(full_blocks(dim));
            const auto threads = dim3(kBlockThreads);
            if (g.q0 == 0) {
              diagonal_adjacent_kernel<Streaming, true><<<blocks, threads, 0, stream>>>(amps.aos, 1u, lo, hi);
            } else {
              diagonal_adjacent_kernel<Streaming, false><<<blocks, threads, 0, stream>>>(
                  amps.aos, static_cast<std::uint32_t>(g.mask0), lo, hi);
            }
            check_launch(hipGetLastError(), "RZ adjacent kernel launch");
            break;
          }
        }
        if constexpr (Layout == WorkspaceLayout::kSoA) {
          // The highest bit produces long contiguous ranges with the same phase.
          if (g.mask0 == dim / 2 && dim >= (std::uint64_t{1} << 22) && dim < (std::uint64_t{1} << 32)) {
            rz_linear_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
                amps, lo, hi);
            check_launch(hipGetLastError(), "RZ linear kernel launch");
            break;
          }
        }
        launch_pair<Streaming, Layout>(amps, dim, g, RZOp{lo, hi}, "RZ kernel launch", stream);
        break;
      }
      case GateType::Z:
      case GateType::S:
      case GateType::SDG:
      case GateType::T:
      case GateType::TDG:
      case GateType::P:
        launch_phase<Streaming, Layout>(amps, dim, g, stream);
        break;
      case GateType::CX:
      case GateType::CZ:
      case GateType::SWAP:
        launch_two_bit<Streaming, Layout>(amps, dim, g, stream);
        break;
      case GateType::I:
        // A workspace scale outside a closed phase run.
        scale_state(amps, dim, {coeff_phase_re(g), coeff_phase_im(g)}, stream, Layout);
        break;
    }
  }
}

}  // namespace

GatePlanHits take_gate_plan_hits() {
  GatePlanHits hits;
  hits.phase = g_plan_hits[kHitPhase].exchange(0, std::memory_order_relaxed);
  hits.permutation = g_plan_hits[kHitPermutation].exchange(0, std::memory_order_relaxed);
  hits.counted = g_plan_hits[kHitCounted].exchange(0, std::memory_order_relaxed);
  hits.axial = g_plan_hits[kHitAxial].exchange(0, std::memory_order_relaxed);
  hits.plain = g_plan_hits[kHitPlain].exchange(0, std::memory_order_relaxed);
  hits.mapped = g_plan_hits[kHitMapped].exchange(0, std::memory_order_relaxed);
  hits.duo = g_plan_hits[kHitDuo].exchange(0, std::memory_order_relaxed);
  hits.perm_mix = g_plan_hits[kHitPermMix].exchange(0, std::memory_order_relaxed);
  hits.single = g_plan_hits[kHitSingle].exchange(0, std::memory_order_relaxed);
  return hits;
}

void scale_state(ComplexView amps, std::uint64_t dim, std::complex<double> factor,
                 hipStream_t stream, WorkspaceLayout layout) {
  const auto f = make_float2(static_cast<float>(factor.real()), static_cast<float>(factor.imag()));
  const auto blocks = dim3(full_blocks(dim));
  if (layout == WorkspaceLayout::kSoA)
    scale_state_kernel<WorkspaceLayout::kSoA><<<blocks, dim3(kBlockThreads), 0, stream>>>(amps, dim, f);
  else
    scale_state_kernel<WorkspaceLayout::kAoS><<<blocks, dim3(kBlockThreads), 0, stream>>>(amps, dim, f);
  check_launch(hipGetLastError(), "scale kernel launch");
  return;
}

void apply_gates(ComplexView amps, std::size_t dim, const PreparedGate* gates, std::size_t count,
                 hipStream_t stream, WorkspaceLayout layout) {
  if (layout != WorkspaceLayout::kAoS && layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unknown gate workspace layout");
  check_apply_args(layout == WorkspaceLayout::kAoS ? static_cast<const void*>(amps.aos)
                                                : static_cast<const void*>(amps.real),
                   dim, gates, count);
  if (count == 0) return;
  if (layout == WorkspaceLayout::kSoA && (!amps.imaginary || amps.real == amps.imaginary))
    throw std::invalid_argument("compqsim: SoA gates require distinct real and imaginary planes");
  // Select once per gate sequence. Smaller states benefit from cached access.
  if (layout == WorkspaceLayout::kSoA)
    apply_gates_impl<false, WorkspaceLayout::kSoA>(amps, dim, gates, count, stream);
  else if (dim >= (std::uint64_t{1} << 24))
    apply_gates_impl<true, WorkspaceLayout::kAoS>(amps, dim, gates, count, stream);
  else
    apply_gates_impl<false, WorkspaceLayout::kAoS>(amps, dim, gates, count, stream);
  return;
}

void apply_gates(float2* amps, std::size_t dim, const PreparedGate* gates, std::size_t count,
                 hipStream_t stream) {
  apply_gates({amps, nullptr, nullptr}, dim, gates, count, stream, WorkspaceLayout::kAoS);
  return;
}

}  // namespace compqsim::backend::hip
