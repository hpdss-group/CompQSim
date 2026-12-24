// 门执行核分节片段:单门/相位/双比特派发(launch_*)。
// 由 executor.hip 在匿名命名空间内按序包含,不可独立包含。
// Keep every 1-D launch below 2^32 work items. Wider workspaces use the
// 64-bit grid-stride kernels, including single gates left after fusion.
constexpr unsigned fusion_blocks(std::uint64_t workers) {
  const auto count = std::min(workers, std::uint64_t{1} << 31);
  return static_cast<unsigned>((count + kBlockThreads - 1) / kBlockThreads);
}
static_assert(fusion_blocks(std::uint64_t{1} << 34) * std::uint64_t{kBlockThreads} ==
              (std::uint64_t{1} << 31));

constexpr unsigned full_blocks(std::uint64_t dim) {
  return std::max(1u, fusion_blocks(dim / 2));
}

constexpr bool covers_lx_spans(std::uint64_t dim) {
  return std::uint64_t{full_blocks(dim)} * kLxSpanAmps >= dim;
}
static_assert(covers_lx_spans(std::uint64_t{1} << 32));
static_assert(!covers_lx_spans(std::uint64_t{1} << 33));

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
      hip_check(hipGetLastError(), what);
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
      hip_check(hipGetLastError(), what);
      return;
    }
  }
  if constexpr (Layout == WorkspaceLayout::kAoS && std::is_same_v<Op, U3Op>) {
    if (g.q0 == 0 && vector_aos_eligible(amps, dim)) {
      pair_adjacent_kernel<Streaming, Layout, U3RoundedOp><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, U3RoundedOp{op});
      hip_check(hipGetLastError(), what);
      return;
    }
  }
  if (independent_fma && g.q0 == 0 && vector_aligned &&
      dim >= (std::uint64_t{1} << 18) && dim <= (std::uint64_t{1} << 32)) {
    pair_adjacent_kernel<Streaming, Layout, Op><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, op);
    hip_check(hipGetLastError(), what);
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
      hip_check(hipGetLastError(), what);
      return;
    }
  }
  if (dim <= (std::uint64_t{1} << 16) &&
      (Layout == WorkspaceLayout::kAoS || g.q0 >= 2)) {
    pair_compact_kernel<Layout, Op><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, static_cast<std::uint32_t>(dim / 2), static_cast<std::uint32_t>(g.mask0), op);
    hip_check(hipGetLastError(), what);
    return;
  }
  pair_kernel<Layout, Op><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps, dim, g.mask0,
                                                                             op);
  hip_check(hipGetLastError(), what);
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

template <bool Streaming, WorkspaceLayout Layout>
void launch_phase(ComplexView amps, std::size_t dim, const PreparedGate& g, hipStream_t stream) {
  const float2 factor =
      make_float2(compqsim::coeff_phase_re(g), compqsim::coeff_phase_im(g));
  if constexpr (Layout == WorkspaceLayout::kAoS) {
    if (g.q0 == 1 && vector_aos_eligible(amps, dim)) {
      phase_bit_one_packet_kernel<Streaming><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps.aos, factor);
      hip_check(hipGetLastError(), "phase bit-one packets kernel launch");
      return;
    }
  }
  if (g.q0 == 0) {
    if constexpr (Layout == WorkspaceLayout::kAoS) {
      if (vector_aos_eligible(amps, dim)) {
        // Match the phase-select identity multiply, including its signed-zero behavior.
        diagonal_adjacent_kernel<Streaming, true, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
            amps.aos, 1u, float2{}, factor);
        hip_check(hipGetLastError(), "phase adjacent kernel launch");
        return;
      }
    }
    phase_select_kernel<Layout><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, dim, factor);
    hip_check(hipGetLastError(), "phase-select kernel launch");
  } else {
    const bool small = dim <= (std::uint64_t{1} << 16);
    const auto wide_bit = (dim <= (std::uint64_t{1} << 20) ? 3u : 4u) +
                          (Layout == WorkspaceLayout::kSoA);
    const bool wide = dim >= (std::uint64_t{1} << 20) && g.q0 >= wide_bit;
    if (dim <= (std::uint64_t{1} << 32) && (small || wide)) {
      const auto blocks = full_blocks(small ? dim : dim / 2);
      phase_compact_kernel<Streaming, Layout><<<dim3(blocks), dim3(kBlockThreads), 0, stream>>>(
          amps, static_cast<std::uint32_t>(dim / 2), static_cast<std::uint32_t>(g.mask0), factor);
      hip_check(hipGetLastError(), "phase compact kernel launch");
    } else {
      phase_kernel<Streaming, Layout><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, factor);
      hip_check(hipGetLastError(), "phase kernel launch");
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
      const auto launch_exchange_tile = [&](auto swap) {
        constexpr bool is_swap = decltype(swap)::value;
        const unsigned control = 1u << low;
        if (partner < kBlockThreads) {
          exchange_tile_kernel<Streaming, true, is_swap><<<blocks, threads, 0, stream>>>(amps.aos, control, partner);
        } else {
          exchange_tile_kernel<Streaming, false, is_swap><<<blocks, threads, 0, stream>>>(amps.aos, control, partner);
        }
        hip_check(hipGetLastError(), "tiled exchange launch");
      };
      // Preserve lane order for short 32-byte runs and for long streams
      // of 128-byte runs. Separated 64-byte runs favor compact indexing.
      if (g.type == GateType::SWAP && dim >= (std::uint64_t{1} << 24) &&
          (low == 2 || (low == 3 && high == low + 1) ||
           (low == 4 && dim > (std::uint64_t{1} << 24)))) {
        launch_exchange_tile(std::true_type{});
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
          hip_check(hipGetLastError(), "CX packet exchange");
          return;
        }
        // Group short contiguous runs into workgroup tiles.
        if ((control == 8u && dim > (std::uint64_t{1} << 22)) ||
            (control == 4u && g.q1 > 5 && dim >= (std::uint64_t{1} << 24))) {
          launch_exchange_tile(std::false_type{});
          return;
        }
      }
      // Four or eight consecutive active amplitudes. Removing the control
      // lowers any higher target by one bit, keeping the XOR within 32 lanes.
      if (g.type == GateType::CX && (g.q0 == 2 || g.q0 == 3) && g.q1 <= 5) {
        const auto below = static_cast<unsigned>(g.mask0 - 1u);
        const auto distance = static_cast<unsigned>(g.mask1) >> (g.q1 > g.q0);
        cx_active_lane_kernel<<<blocks, threads, 0, stream>>>(amps.aos, below, distance);
        hip_check(hipGetLastError(), "CX active lane kernel launch");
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
        hip_check(hipGetLastError(), "CX active packet kernel launch");
        return;
      }
      if (g.type == GateType::CX && g.q0 == 1 && g.q1 == 0) {
        controlled_packet_kernel<GateType::CX, true><<<blocks, threads, 0, stream>>>(amps.aos, 1u, 0u);
        hip_check(hipGetLastError(), "CX adjacent packet kernel launch");
        return;
      }
      if (g.type == GateType::CZ && low < 2 && high >= 2) {
        if (low == 1) {
          controlled_packet_kernel<GateType::CZ, true><<<half_grid, threads, 0, stream>>>(amps.aos, partner >> 1, 0u);
        } else {
          controlled_packet_kernel<GateType::CZ, false><<<half_grid, threads, 0, stream>>>(amps.aos, partner >> 1, 0u);
        }
        hip_check(hipGetLastError(), "CZ active packet kernel launch");
        return;
      }
      if (low < 2 && (g.type == GateType::SWAP || (g.type == GateType::CX && g.q0 == low))) {
        if (partner >= kBlockThreads && dim >= (std::uint64_t{1} << 24)) {
          if (g.type == GateType::SWAP) {
            exchange_select_kernel<true><<<blocks, threads, 0, stream>>>(amps.aos, 1u << low, partner);
          } else {
            exchange_select_kernel<false><<<blocks, threads, 0, stream>>>(amps.aos, 1u << low, partner);
          }
          hip_check(hipGetLastError(), "long-range register exchange");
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
        hip_check(hipGetLastError(), "low-bit wave kernel launch");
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
    hip_check(hipGetLastError(), "compact two-bit gate launch");
    return;
  }
  // The LDS exchange processes one span per block and has no grid-stride loop.
  const bool use_lx = low == 0 && upper_mask < kLxSpanAmps && covers_lx_spans(dim);
  if (g.type == GateType::CX) {
    if (use_lx && g.q0 == 0) {
      exchange_lx_kernel<Layout, false><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask1);
      hip_check(hipGetLastError(), "CX-lx kernel launch");
    } else if (g.q0 >= 6 && g.q1 >= 6 && dim >= (std::size_t{1} << 20)) {
      const std::uint64_t lower_bits = std::min(g.mask0, g.mask1) - 1;
      const std::uint64_t middle_bits = ((std::max(g.mask0, g.mask1) >> 1) - 1) ^ lower_bits;
      cx_compact_kernel<Streaming, Layout><<<dim3(full_blocks(dim / 2)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim / 4, g.mask0, g.mask1, lower_bits, middle_bits);
      hip_check(hipGetLastError(), "CX compact kernel launch");
    } else {
      exchange_kernel<Layout, false><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      hip_check(hipGetLastError(), "CX kernel launch");
    }
  } else if (g.type == GateType::CZ) {
    if ((g.mask0 | g.mask1) <= 5) {
      cz_kernel<Layout, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      hip_check(hipGetLastError(), "CZ-select kernel launch");
    } else {
      cz_kernel<Layout, false><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      hip_check(hipGetLastError(), "CZ kernel launch");
    }
  } else {
    if (use_lx) {
      exchange_lx_kernel<Layout, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, upper_mask);
      hip_check(hipGetLastError(), "SWAP-lx kernel launch");
    } else {
      exchange_kernel<Layout, true><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      hip_check(hipGetLastError(), "SWAP kernel launch");
    }
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}
