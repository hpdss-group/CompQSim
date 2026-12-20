// 门执行核分节片段:稀疏相位程序、tile 融合与 apply_gates_impl 统一派发。
// 由 executor.hip 在匿名命名空间内按序包含,不可独立包含。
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
SparsePhases pack_sparse_phases(const Program& program, std::uint32_t polarity) {
  SparsePhases terms{};
  for (unsigned t = 0; t < program.size; ++t) {
    const auto& term = program.terms[t];
    const auto mask = static_cast<std::uint32_t>(term.mask);
    if (!(program.skip_lo & (1u << t)))
      terms.terms[terms.size++] = {mask | polarity, term.lo.x, term.lo.y};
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
  // This bit varies within the tile but is absent from every phase mask.
  const auto x = k | (Packed ? 1u : high);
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
        const auto f = to_float2(high ? term.hi : term.lo);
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
  // term count. A free tile axis encodes inverted predicates.
  const auto dense = unsigned(__builtin_popcount(active & ~(program.skip_lo | program.skip_hi)));
  if (program.size >= 3 && dim >= 4 * kBlockThreads && dim <= (std::uint64_t{1} << 32) &&
      program.size + dense <= SparsePhases::capacity && 4 * dense <= program.size) {
    const bool packed = Layout == WorkspaceLayout::kAoS && (free_bits & 1) &&
                        reinterpret_cast<std::uintptr_t>(amps.aos) % alignof(float4) == 0;
    if (packed || unused) {
      auto available = static_cast<std::uint32_t>(unused) | (packed ? 1u : 0u);
      const auto high = 1u << (31 - __builtin_clz(available));
      const auto terms = pack_sparse_phases(program, packed ? 1u : high);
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
      hip_check(hipGetLastError(), "sparse phase run launch");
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
  hip_check(hipGetLastError(), "phase run launch");
  return;
}

__device__ __forceinline__ void apply_rotation(const MixProgram::Axis& op, float2& a, float2& b) {
  switch (op.type) {
    case GateType::H: HOp{op.a.x}(a, b); break;
    case GateType::RX: RXOp{op.a.x, op.a.y}.apply_rn(a, b); break;
    case GateType::RY: RYOp{op.a.x, op.a.y}.apply_rn(a, b); break;
    case GateType::U3:
      U3RoundedOp{U3Op{to_float2(op.a), to_float2(op.b), to_float2(op.c), to_float2(op.d)}}(a, b);
      break;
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
        tile[k] = diagonal_fma(to_float2(high ? term.hi : term.lo), tile[k]);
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
    if (op.phase == MixProgram::Phase::Both) a = diagonal_fma(to_float2(op.lo), a);
    if (op.phase != MixProgram::Phase::None) b = diagonal_fma(to_float2(op.hi), b);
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
    for (unsigned k = 0; k < lo; ++k) a = diagonal_fma(to_float2(c.factor), a);
    for (unsigned k = lo; k < c.size; ++k) b = diagonal_fma(to_float2(c.factor), b);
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
  const auto x = std::uint32_t(base | p.partner);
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
void launch_tile(ComplexView amps, std::size_t dim, const Program& p, hipStream_t stream,
                 GatePlanHitCounters* plan_hits) {
  if constexpr (std::is_same_v<Program, CountedMix>) hit_plan(kHitCounted, plan_hits);
  else if constexpr (std::is_same_v<Program, AxialMix>) hit_plan(kHitAxial, plan_hits);
  else if constexpr (std::is_same_v<Program, Duo>) hit_plan(kHitDuo, plan_hits);
  else if constexpr (std::is_same_v<Program, PermMix>) hit_plan(kHitPermMix, plan_hits);
  else if constexpr (std::is_same_v<Program, MappedMix>) hit_plan(kHitMapped, plan_hits);
  else hit_plan(kHitPlain, plan_hits);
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
        if constexpr (std::is_same_v<Program, AxialMix>) {
          // prepare_axial 对 width < 2 返回 0 且仅成功时 emit,故 AxialMix
          // 的 width 恒 >= 2;此处不可达。显式抛出而非静默丢门,以防将来
          // 新增发射路径破坏该不变式时无声算错。
          throw std::invalid_argument(
              "compqsim: AxialMix with width 1 violates the prepare_axial invariant");
        } else {
          mix_run_kernel<Streaming, Layout, 1><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets);
        }
        break;
      case 2: mix_run_kernel<Streaming, Layout, 2><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets); break;
      case 3: mix_run_kernel<Streaming, Layout, 3><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets); break;
      case 4: mix_run_kernel<Streaming, Layout, 4><<<grid, threads, 0, stream>>>(amps, dim, p, p.targets); break;
      default: throw std::invalid_argument("compqsim: unsupported mix width");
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
        q.terms[j] = {std::uint32_t(term.mask), lanes, to_float2(inv ? term.lo : term.hi)};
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
        program.phases = pack_sparse_phases(p, static_cast<std::uint32_t>(p.partner));
        mix_run_kernel<Streaming, Layout, 2><<<fusion_blocks(dim / 4), threads, 0, stream>>>(
            amps, dim, program, p.rotation.mask | p.partner);
        hip_check(hipGetLastError(), "shared phase mix launch");
        return;
      }
    }
    if constexpr (std::is_same_v<Program, PermMix>) {
      if (p.partner) {
        mix_run_kernel<Streaming, Layout, 2><<<fusion_blocks(dim / 4), threads, 0, stream>>>(
            amps, dim, p, p.rotation.mask | p.partner);
        hip_check(hipGetLastError(), "two-axis permutation mix launch");
        return;
      }
    }
    mix_run_kernel<Streaming, Layout, 1><<<fusion_blocks(dim / 2), threads, 0, stream>>>(
        amps, dim, p, p.rotation.mask);
  }
  hip_check(hipGetLastError(), "mix run launch");
  return;
}

// Walk the very same selectors for planning, in quarter-workspace passes.
// The planning instantiation submits nothing and cannot affect telemetry.
template <bool Streaming, WorkspaceLayout Layout, bool Estimate = false>
std::uint64_t apply_gates_impl(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                              std::size_t count, hipStream_t stream, GatePlanHitCounters* plan_hits) {
  std::uint64_t traffic = 0;
  constexpr unsigned low_mask = Layout == WorkspaceLayout::kAoS ? 7 : 15;
  const auto emit = [&](const auto& plan, std::size_t) {
    if constexpr (Estimate) traffic += 4;
    else launch_tile<Streaming, Layout>(amps, dim, plan, stream, plan_hits);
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
            if constexpr (Estimate) traffic += 4;
            else {
              hit_plan(kHitPhase, plan_hits);
              launch_phase_program<Streaming, Layout>(amps, dim, program, stream);
            }
          }
          i += length + extra - 1;
          continue;
        }
      }
      // Leave a whole X/CX run preceding a rotation available to the phase
      // matcher. A run longer than the phase lookahead cannot be claimed by
      // it (its scan stops at the lookahead), so fuse such a run from the
      // first gate in lookahead-bounded segments instead of executing the
      // excess singly while the remaining run shrinks to the lookahead.
      // Within the lookahead the phase attempt above already had first
      // refusal and only declines when no diagonal prefix closes in the
      // window, so a declined match fuses the permutation prefix now.
      const bool long_run = pure > PhaseProgram::lookahead;
      if (pure >= min_permutation &&
          (long_run || (pure <= PhaseProgram::lookahead &&
                        (pure > 2 || next_rotation == count ||
                         !mix_rotation(gates[next_rotation].type))))) {
        const auto segment = long_run ? PhaseProgram::lookahead : pure;
        if (const auto n = launch_permutation<Streaming, Layout, Estimate>(
                amps, dim, gates + i, segment, stream, traffic)) {
          if constexpr (!Estimate) hit_plan(kHitPermutation, plan_hits);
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
    if constexpr (Estimate) {
      const bool half = g.type == GateType::CX || g.type == GateType::SWAP ||
          (phase_rotation(g.type) && g.type != GateType::RZ && g.type != GateType::I);
      traffic += g.type == GateType::CZ ? 1 : (half ? 2 : 4);
      continue;
    }
    hit_plan(kHitSingle, plan_hits);
    switch (g.type) {
      case GateType::U3:
        launch_pair<Streaming, Layout>(amps, dim, g,
                    U3Op{to_float2(matrix_entry(g, 0, 0)), to_float2(matrix_entry(g, 0, 1)),
                         to_float2(matrix_entry(g, 1, 0)), to_float2(matrix_entry(g, 1, 1))},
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
              diagonal_adjacent_kernel<Streaming, true><<<blocks, threads, 0, stream>>>(
                    amps.aos, 1u, to_float2(lo), to_float2(hi));
            } else {
              diagonal_adjacent_kernel<Streaming, false><<<blocks, threads, 0, stream>>>(
                  amps.aos, static_cast<std::uint32_t>(g.mask0), to_float2(lo),
                  to_float2(hi));
            }
            hip_check(hipGetLastError(), "RZ adjacent kernel launch");
            break;
          }
        }
        if constexpr (Layout == WorkspaceLayout::kSoA) {
          // The highest bit produces long contiguous ranges with the same phase.
          if (g.mask0 == dim / 2 && dim >= (std::uint64_t{1} << 22) && dim < (std::uint64_t{1} << 32)) {
            rz_linear_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
                amps, to_float2(lo), to_float2(hi));
            hip_check(hipGetLastError(), "RZ linear kernel launch");
            break;
          }
        }
        launch_pair<Streaming, Layout>(amps, dim, g, RZOp{to_float2(lo), to_float2(hi)},
                                       "RZ kernel launch", stream);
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
  return traffic;
}
