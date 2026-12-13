#pragma once

#include <algorithm>
#include <cstring>

#include "backend/hip/axial_program.hpp"
#include "backend/hip/tile_cost.hpp"
#include "backend/hip/permutation_program.hpp"

namespace compqsim::backend::hip {

// Closed phase programs only read index bits. A single rotation surrounded
// by phases therefore needs just one pair, regardless of the control count.
struct PhaseMix {
  static constexpr unsigned capacity = 16;
  static_assert(capacity < 32);
  MixProgram::Axis rotation;
  PhaseProgram::Term terms[capacity];
  unsigned before, size;
  std::uint64_t partner;

  // Share predicates only if a second pair can vary a high, unused index
  // bit. The packed selector reserves bit 31 to store its polarity.
  std::uint64_t shared_bit(std::size_t dim) const {
    if (size < 3 || dim > (std::uint64_t{1} << 31)) return 0;
    const auto active = (1u << size) - 1;
    if (((skip_lo | skip_hi) & active) != active) return 0;
    auto free = (dim - 1) & ~std::uint64_t{63} & ~rotation.mask;
    for (unsigned j = 0; j < size; ++j) free &= ~terms[j].mask;
    return free ? std::uint64_t{1} << (63 - __builtin_clzll(free)) : 0;
  }
  std::uint32_t skip_lo, skip_hi;

  void append(const PhaseProgram& p) {
    // The phase matcher can inspect entries past the last closed prefix.
    const auto valid = (1u << p.size) - 1;
    skip_lo |= (p.skip_lo & valid) << size;
    skip_hi |= (p.skip_hi & valid) << size;
    for (unsigned t = 0; t < p.size; ++t) terms[size++] = p.terms[t];
  }
};

// Two adjacent rotation/phase programs on distinct axes use one four-amplitude tile.
// split marks the second rotation. Its diagonal terms may also read the first axis.
struct Duo {
  static constexpr unsigned capacity = 8;
  PhaseMix left;
  MixProgram::Axis right;
  unsigned split;
};

inline std::size_t extend_phase_mix(const PreparedGate* gates, std::size_t count, Duo& p) {
  if (count < 4 || p.split >= Duo::capacity || !mix_rotation(gates->type) ||
      gates->mask0 == p.left.rotation.mask) return 0;
  MixProgram next{};
  if (prepare_mix_prefix(gates, count, next)) return 0;
  PhaseProgram suffix{};
  const auto k = prepare_phase_prefix(gates + 1, std::min(count - 1, PhaseProgram::lookahead), suffix);
  if (!k || p.split + suffix.size > Duo::capacity) return 0;
  p.left.append(suffix);
  p.right = next.axis[0];
  return 1 + k;
}

struct PermMix {
  MixProgram::Axis rotation;
  std::uint64_t partner;
  std::uint64_t control[2];
  bool first;
};

inline bool xor_gate(GateType type) {
  return type == GateType::CX || type == GateType::X;
}

// For a closed set of written wires, an affine suffix changes only where
// each result is stored. The tile still owns exactly its input addresses.
struct MappedMix : MixProgram {
  std::uint64_t parity[max_width], column[max_width];

  void append_flip(std::uint64_t src, std::uint64_t dst) {
    auto value = src;
    for (unsigned j = 0; j < width; ++j)
      if (axis[j].mask == src) value ^= parity[j];
    for (unsigned j = 0; j < width; ++j)
      if (axis[j].mask == dst) parity[j] ^= value;
  }

  void finish_columns() {
    for (unsigned i = 0; i < width; ++i) {
      const auto bit = axis[i].mask;
      column[i] = bit;
      for (unsigned j = 0; j < width; ++j)
        if (parity[j] & bit) column[i] ^= axis[j].mask;
    }
  }
};

// Two disjoint tiles can absorb a block-lower-triangular affine suffix.
// The first map passes the second tile's rotations untouched. The second
// map reads the *updated* first index, so substitute each inverse flip as
// the first map grows. X and CX are their own inverses.
inline std::size_t map_output(const PreparedGate* gates, std::size_t count,
                              MappedMix& first, MappedMix* second = nullptr) {
  std::size_t n = 0;
  while (n < count && xor_gate(gates[n].type)) {
    const auto& g = gates[n];
    const bool cx = g.type == GateType::CX;
    const auto dst = cx ? g.mask1 : g.mask0;
    const auto src = cx ? g.mask0 : PermutationProgram::one;
    if (dst & first.targets) {
      if (second) {
        if (src & second->targets) return 0;
        for (unsigned j = 0; j < second->width; ++j)
          if (second->parity[j] & dst) second->parity[j] ^= src;
      }
      first.append_flip(src, dst);
    } else if (second && (dst & second->targets)) {
      second->append_flip(src, dst);
    } else {
      break;
    }
    ++n;
  }
  // Do not split a longer permutation or an affine phase program.
  auto end = n;
  while (end < count && end - n < 3 && xor_gate(gates[end].type)) ++end;
  if (!n || end - n >= 3 || (end < count && phase_rotation(gates[end].type))) return 0;
  if (second) {
    if (end != n || n < 2) return 0;
    second->finish_columns();
  }
  first.finish_columns();
  return n;
}

// For independent controls, one XOR per written axis suffices. Test every
// original control: two cancelling reads may straddle a write to that bit.
inline bool gather_translation(const PreparedGate* run, std::size_t n, PermMix& p) {
  const auto axis = p.rotation.mask;
  std::uint64_t reads = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& g = run[i];
    const bool cx = g.type == GateType::CX;
    if (cx) reads |= g.mask0;
    const auto target = cx ? g.mask1 : g.mask0;
    if (target != axis) {
      if (p.first || (p.partner && target != p.partner)) return false;
      p.partner = target;
    }
    p.control[target != axis] ^= cx ? g.mask0 : PermutationProgram::one;
  }
  return (p.control[0] || p.control[1]) && !(reads & (axis | p.partner));
}

// A rotation followed by equal phase factors on XORs of its axis with
// independent control bits can be represented by two counts per pair.
struct CountedMix : MixProgram {
  // A third axis amortizes a second sweep. A fourth doubles the per-thread
  // tile again, including the variable-length phase loops on each pair.
  static constexpr unsigned axes = 3;
  static_assert(axes <= max_width);
  struct PhaseCount {
    std::uint32_t controls, flip;
    unsigned low, size;
    float2 factor;
  };
  PhaseCount phases[axes];
};

inline bool make_phase_count(const PhaseProgram& suffix, std::uint64_t axis, CountedMix::PhaseCount& p) {
  for (unsigned i = 0; i < suffix.size; ++i) {
    const auto& term = suffix.terms[i];
    if (!(term.mask & axis) || !(((suffix.skip_hi | suffix.skip_lo) >> i) & 1u)) return false;
    const auto control = static_cast<std::uint32_t>(term.mask ^ axis);
    if ((control & (control - 1)) || (control & p.controls)) return false;
    const bool inv = (suffix.skip_hi >> i) & 1u;
    const auto f = inv ? term.lo : term.hi;
    if (i && std::memcmp(&p.factor, &f, sizeof(f))) return false;
    p.factor = f;
    p.controls |= control;
    if (inv) {
      p.flip |= control;
      p.low += !control;
    }
  }
  p.size = suffix.size;
  return true;
}

inline bool starts_phase_tile(const PreparedGate* gates) {
  for (unsigned i = 1; i <= CountedMix::axes; ++i) {
    if (!mix_rotation(gates[i].type)) return gates[i].type == GateType::CX;
  }
  return false;
}

inline std::size_t prepare_counted(const PreparedGate* gates, std::size_t count, CountedMix& p) {
  std::size_t used = 0;
  while (p.width < CountedMix::axes && used < count) {
    const auto& g = gates[used];
    if (!mix_rotation(g.type) || (g.mask0 & p.targets)) break;
    PhaseProgram suffix{};
    const auto limit = std::min(count - used - 1, PhaseProgram::lookahead);
    const auto n = prepare_phase_prefix(gates + used + 1, limit, suffix);
    if (n) {
      if (!make_phase_count(suffix, g.mask0, p.phases[p.width])) break;
    } else if (limit && !mix_rotation(gates[used + 1].type)) {
      break;
    }
    set_rotation(p.axis[p.width++], g);
    p.targets |= g.mask0;
    used += 1 + n;
  }
  return p.width == CountedMix::axes && used > p.width ? used : 0;
}

// Compare a mixed prefix against shorter phase and rotation tiles. The
// first cut is irrevocable, the rest is reconsidered at the next index.
inline unsigned phase_cut(const PreparedGate* gates, std::size_t count, const CountedMix& p,
                          std::size_t used, unsigned low_mask, std::size_t dim) {
  constexpr unsigned depth = 4 * CountedMix::axes;
  std::uint64_t seen = p.targets;
  std::uint64_t bit[depth];
  unsigned terms[depth];
  unsigned n = p.width;
  for (unsigned i = 0; i < n; ++i) {
    bit[i] = p.axis[i].mask;
    terms[i] = p.phases[i].size;
  }
  while (n < depth && used < count && mix_rotation(gates[used].type)) {
    const auto axis = gates[used].mask0;
    if (seen & axis) break;
    ++used;
    const auto left = count - used;
    PhaseProgram suffix{};
    CountedMix::PhaseCount pc{};
    const auto k = prepare_phase_prefix(gates + used, std::min(left, PhaseProgram::lookahead), suffix);
    if (k ? !make_phase_count(suffix, axis, pc) : (left && !mix_rotation(gates[used].type))) break;
    bit[n] = axis;
    terms[n++] = pc.size;
    seen |= axis;
    used += k;
  }
  if (n == p.width) return n;
  const auto far = far_stream_mask(dim);
  // Relative prices in tile_cost units. Two axes share a short predicate
  // list. A counted tile instead pays a variable loop per phase factor.
  unsigned best[depth + 1], cut = p.width;
  best[n] = 0;
  for (unsigned i = n; i-- > 0;) {
    best[i] = ~0u;
    unsigned sum = 0;
    std::uint64_t mask = 0;
    for (unsigned w = 1; w <= std::min(n - i, MixProgram::max_width); ++w) {
      mask |= bit[i + w - 1];
      sum += terms[i + w - 1];
      const auto low = __builtin_popcountll(mask & low_mask);
      const auto high = __builtin_popcountll(mask & far);
      auto t = tile_cost(w, low, high);
      if (sum) {
        if (w == 1) {
          t = 62 + 6 * (std::max(4u, sum) - 4);
        } else if (w == 2 && terms[i] && terms[i + 1] && sum <= Duo::capacity) {
          t += 4 * (std::max(3u, sum) - 3);
        } else if (w == CountedMix::axes) {
          t = std::max(t, 50 + 4 * sum + 10 * (high == 3));
        } else continue;
      }
      if (t + best[i + w] <= best[i]) {
        best[i] = t + best[i + w];
        if (!i) cut = w;
      }
    }
  }
  return cut;
}

// Search within one validated gate batch. A leading closed phase
// has already been matched by the caller and is not included in the return
// length. Emit one tile or an ordered pair, with no intermediate gate vector.
template <typename Emit>
inline std::size_t select_mix(const PreparedGate* gates, std::size_t count,
                              const PhaseProgram* prefix, Emit&& emit, unsigned low_mask, std::size_t dim) {
  if (!count || (prefix && prefix->size > PhaseMix::capacity)) return 0;
  const bool first = !prefix && xor_gate(gates->type);
  if (first && (count < 2 || (count > 2 && (xor_gate(gates[2].type) ||
                                             phase_rotation(gates[2].type))))) return 0;
  const auto start = first ? 1u : 0u;
  if (!mix_rotation(gates[start].type)) return 0;

  // A plain rotation has a zero-cost diagonal. Only inspect a
  // mixed run when a controlled phase can start inside the tile.
  if (!prefix && !first && count >= CountedMix::axes + 3 &&
      dim <= (std::uint64_t{1} << 32) && starts_phase_tile(gates)) {
    CountedMix counted{};
    if (const auto n = prepare_counted(gates, count, counted)) {
      const auto w = phase_cut(gates, count, counted, n, low_mask, dim);
      if (w == CountedMix::axes) {
        emit(counted, n);
        return n;
      }
      if (!counted.phases[0].size) {
        MixProgram plain{};
        plain.width = w;
        for (unsigned j = 0; j < w; ++j) {
          plain.axis[j] = counted.axis[j];
          plain.targets |= plain.axis[j].mask;
        }
        emit(plain, w);
        return w;
      }
      if (w == 1) {
        PhaseProgram suffix{};
        const auto len = prepare_phase_prefix(gates + 1, std::min(count - 1, PhaseProgram::lookahead), suffix);
        if (suffix.size <= PhaseMix::capacity) count = len + 1;
        else {
          emit(counted, n);
          return n;
        }
      }
    }
  }
  if (!prefix && !first && count >= 4 && xor_gate(gates[1].type)) {
    AxialMix run{};
    if (const auto n = prepare_axial(gates, count, run)) {
      emit(run, n);
      return n;
    }
  }
  ExtendedMix mix{};
  const auto length = prepare_mix_prefix(gates + start, count - start, mix);
  if (length) {
    if (prefix) return 0;
    if (first) {
      const bool cx = gates->type == GateType::CX;
      if ((cx ? gates->mask1 : gates->mask0) != mix.axis[0].mask) return 0;
      mix.pre_control = cx ? gates->mask0 : PermutationProgram::one;
    }
    const auto used = choose_tile(gates + start, count - start, length, mix, low_mask, dim);
    bool extended = first;
    for (unsigned i = 0; i < mix.width; ++i) extended |= mix.axis[i].repeated;
    if (!extended && mix.width >= 2 && count - used >= 4 && mix_rotation(gates[used].type)) {
      MappedMix right{};
      const auto span = prepare_mix_prefix(gates + used, count - used, right);
      const auto tail = used + span;
      if (right.width >= 2 && !(right.targets & mix.targets) &&
          tail + 1 < count && xor_gate(gates[tail].type) && xor_gate(gates[tail + 1].type)) {
        bool repeated = false;
        for (unsigned i = 0; i < right.width; ++i) repeated |= right.axis[i].repeated;
        if (!repeated) {
          MappedMix left{};
          static_cast<MixProgram&>(left) = mix;
          if (const auto k = map_output(gates + tail, count - tail, left, &right)) {
            emit(left, used);
            emit(right, span + k);
            return tail + k;
          }
        }
      }
    }
    if (!extended && used < count && xor_gate(gates[used].type)) {
      MappedMix mapped{};
      static_cast<MixProgram&>(mapped) = mix;
      if (const auto k = map_output(gates + used, count - used, mapped)) {
        emit(mapped, used + k);
        return used + k;
      }
    }
    if (extended) emit(mix, used + start);
    else emit(static_cast<const MixProgram&>(mix), used);
    return used + start;
  }

  const auto* tail = gates + 1;
  const auto left = count - 1;
  std::size_t n = 0;
  if (!first) {
    while (n < left && n < PhaseProgram::lookahead && xor_gate(tail[n].type)) ++n;
  }
  const bool diagonal = n < left && phase_rotation(tail[n].type);
  if (prefix || (!first && diagonal)) {
    Duo program{};
    auto& p = program.left;
    p.rotation = mix.axis[0];
    if (prefix) p.append(*prefix);
    p.before = p.size;
    std::size_t used = 1;
    if (left >= 3 && diagonal && n < PhaseProgram::lookahead && p.size < PhaseMix::capacity) {
      PhaseProgram suffix{};
      const auto k = prepare_phase_prefix(tail, std::min(left, PhaseProgram::lookahead), suffix);
      if (k && p.size + suffix.size <= PhaseMix::capacity) {
        p.append(suffix);
        used += k;
      }
    }
    if (!p.size) return 0;
    program.split = p.size;
    if (const auto more = extend_phase_mix(gates + used, count - used, program)) {
      emit(program, used + more);
      return used + more;
    }
    p.partner = p.shared_bit(dim);
    // Above eight terms, merging the pass is worthwhile only if the
    // predicates can be amortized over two independent pairs.
    if (!p.partner && p.size > Duo::capacity) {
      if (!p.before || p.before > Duo::capacity) return 0;
      p.size = p.before;
      used = 1;
      p.partner = p.shared_bit(dim);
    }
    emit(p, used);
    return used;
  }

  if (!first && (!n || (n < left && xor_gate(tail[n].type)))) return 0;
  PermMix p{};
  p.rotation = mix.axis[0];
  p.first = first;
  if (!gather_translation(first ? gates : tail, first ? 1 : n, p)) return 0;
  const auto used = first ? 2 : 1 + n;
  emit(p, used);
  return used;
}

}  // namespace compqsim::backend::hip
