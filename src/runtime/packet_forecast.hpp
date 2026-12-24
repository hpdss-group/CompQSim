#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <vector>

#include "compression/error_control.hpp"
#include "compression/native_template_wire.hpp"
#include "memory/memory_manager.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim::schedule_cost {

struct Shape {
  unsigned block_bits;   // log2 of the projected computational-basis support
  unsigned within_bits;  // free coordinates within each supported block
  bool real;
  bool constant = false;
  double log_mean = 0., log_variance = 0.;
};

// A computational-basis coordinate is a parity of the free variables
// of the predicted support. Offsets change identities, not cardinality.
struct SupportImage {
  using Bits = std::uint64_t;
  std::array<Bits, kMaxQubits> rows{};

  Bits project(Bits mask) const {
    Bits result = 0;
    for (; mask; mask &= mask - 1) result ^= rows[__builtin_ctzll(mask)];
    return result;
  }

  struct Basis {
    std::array<Bits, 64> pivots{};

    Bits reduce(Bits row) const {
      while (row) {
        const auto pivot = pivots[__builtin_ctzll(row)];
        if (!pivot) break;
        row ^= pivot;
      }
      return row;
    }

    bool contains(Bits row) const { return reduce(row) == 0; }

    bool add(Bits row) {
      row = reduce(row);
      if (!row) return false;
      pivots[__builtin_ctzll(row)] = row;
      return true;
    }
  };

  unsigned dimensions(const std::vector<Bits>& masks) const {
    Basis basis;
    unsigned result = 0;
    for (auto mask : masks) result += basis.add(project(mask));
    return result;
  }
};

// Columns are independent Pauli constraints on the ideal prefix, initially
// Z_i. Signs only shift the affine support and do not affect its size. When
// a rotation is not Clifford, retain the commuting subspace. Neither this
// envelope nor its projection is a certificate for the lossy trajectory.
class Support {
  using Bits = std::uint64_t;
  std::array<Bits, kMaxQubits> x_{}, z_{};
  unsigned n_, rank_;
  bool real_ = true;
  Bits zero_, plus_ = 0, nonzero_bias_ = 0;
  std::array<double, kMaxQubits> bias_{};

  void restrict_to_kernel(Bits row) {
    if (!row) return;
    const Bits pivot = row & -row;
    for (unsigned i = 0; i < n_; ++i) {
      if (x_[i] & pivot) x_[i] ^= row;
      if (z_[i] & pivot) z_[i] ^= row;
    }
    --rank_;
  }

 public:
  explicit Support(unsigned n)
      : n_(n), rank_(n), zero_((Bits{1} << n) - 1), nonzero_bias_((Bits{1} << n) - 1) {
    bias_.fill(1.);
    for (unsigned i = 0; i < n; ++i) z_[i] = Bits{1} << i;
  }

  bool saturated() const noexcept {
    return rank_ == 0 && !real_ && !zero_ && !plus_ && !nonzero_bias_;
  }

  void apply(const GateOp& g) {
    if (g.type == GateType::I || saturated()) return;
    const auto a = g.qubits[0];
    const auto b = g.qubits.size() > 1 ? g.qubits[1] : a;
    constexpr double pi = 3.14159265358979323846;
    auto type = g.type;
    if (type == GateType::U3 && g.params[1] == 0. && g.params[2] == pi) {
      if (g.params[0] == pi / 2) type = GateType::H;
      if (g.params[0] == pi) type = GateType::X;
    }
    const Bits u = Bits{1} << a, v = Bits{1} << b;
    const bool was_zero = zero_ & u, was_plus = plus_ & u;
    // Track proven local |0> and |+> factors only. A uniform support
    // alone does not make a constant packet.
    zero_ &= ~u;
    plus_ &= ~u;
    const auto rotate = [&](double angle) {
      if (nonzero_bias_ & u) {
        bias_[a] *= std::abs(std::cos(angle));
        if (bias_[a] == 0.) nonzero_bias_ &= ~u;
      }
    };
    switch (type) {
      case GateType::I: break;
      case GateType::X: if (was_plus) plus_ |= u; break;
      case GateType::Z: if (was_zero) zero_ |= u; break;
      case GateType::Y: real_ = false; break;
      case GateType::H:
        if (was_zero) plus_ |= u;
        if (was_plus) zero_ |= u;
        bias_[a] = 0.;
        nonzero_bias_ &= ~u;
        std::swap(x_[a], z_[a]); break;
      case GateType::CX:
        if (was_zero) zero_ |= u;
        else if (!(plus_ & v)) zero_ &= ~v;
        else if (was_plus) plus_ |= u;
        x_[b] ^= x_[a]; z_[a] ^= z_[b]; break;
      case GateType::CZ:
        if (was_zero) zero_ |= u;
        else if (!(zero_ & v)) plus_ &= ~v;
        z_[b] ^= x_[a]; z_[a] ^= x_[b]; break;
      case GateType::SWAP:
        if (zero_ & v) zero_ |= u;
        if (plus_ & v) plus_ |= u;
        zero_ = (zero_ & ~v) | (was_zero ? v : 0);
        plus_ = (plus_ & ~v) | (was_plus ? v : 0);
        {
          const bool nz_a = (nonzero_bias_ & u) != 0;
          const bool nz_b = (nonzero_bias_ & v) != 0;
          nonzero_bias_ = (nonzero_bias_ & ~(u | v)) | (nz_b ? u : 0) | (nz_a ? v : 0);
        }
        std::swap(bias_[a], bias_[b]);
        std::swap(x_[a], x_[b]); std::swap(z_[a], z_[b]); break;
      case GateType::S: case GateType::SDG: z_[a] ^= x_[a]; real_ = false; break;
      case GateType::P: case GateType::RZ:
        if (g.params[0] == 0.) break;
        [[fallthrough]];
      case GateType::T: case GateType::TDG:
        restrict_to_kernel(x_[a]); real_ = false; break;
      case GateType::RX:
        rotate(g.params[0]);
        if (g.params[0] != 0.) { restrict_to_kernel(z_[a]); real_ = false; }
        break;
      case GateType::RY:
        rotate(g.params[0]);
        if (g.params[0] != 0.) restrict_to_kernel(x_[a] ^ z_[a]);
        break;
      case GateType::U3:
        rotate(g.params[0]);
        if (g.params[1] != 0. || g.params[2] != 0.) {
          restrict_to_kernel(x_[a]);
          real_ = false;
        }
        if (g.params[0] != 0.) restrict_to_kernel(x_[a] ^ z_[a]);
        break;
    }
  }

  // Keep only diagonal constraints. Each dependent row of Z supplies
  // one translation of the support. Transpose these translations once
  // so that all candidate rank and node parities can share this result.
  SupportImage image() const {
    if (rank_ == 0) {
      SupportImage result;
      for (unsigned q = 0; q < n_; ++q) result.rows[q] = Bits{1} << q;
      return result;
    }
    auto diagonal = *this;
    for (unsigned q = 0; q < n_; ++q) diagonal.restrict_to_kernel(diagonal.x_[q]);
    SupportImage result;
    std::array<Bits, kMaxQubits> pivots{}, paths{};
    for (unsigned q = 0; q < n_; ++q) {
      auto row = diagonal.z_[q];
      Bits path = Bits{1} << q;
      while (row) {
        const auto i = __builtin_ctzll(row);
        if (!pivots[i]) {
          pivots[i] = row;
          paths[i] = path;
          break;
        }
        row ^= pivots[i];
        path ^= paths[i];
      }
      if (row) continue;
      for (; path; path &= path - 1) result.rows[__builtin_ctzll(path)] |= Bits{1} << q;
    }
    return result;
  }

  // Number of varying coordinates after projecting out the selected bits.
  unsigned projected_bits(Bits hidden, unsigned* total_bits = nullptr) const {
    if (rank_ == 0) {
      if (total_bits) *total_bits = n_;
      return n_ - static_cast<unsigned>(__builtin_popcountll(hidden));
    }
    // A diagonal constraint is a combination in ker X. Constraints that
    // also vanish on Z_low restrict the block index alone.
    SupportImage::Basis basis;
    unsigned free = n_ - rank_;
    for (unsigned i = 0; i < n_; ++i) free += basis.add(x_[i]);
    if (total_bits) *total_bits = free;
    for (Bits bits = hidden; bits; bits &= bits - 1) free += basis.add(z_[__builtin_ctzll(bits)]);
    return free - std::bitset<64>(hidden).count();
  }

  Shape shape(unsigned b) const {
    const auto low = (Bits{1} << b) - 1;
    unsigned total = 0;
    const auto high = projected_bits(low, &total);
    Shape result{high, total - high, real_, (plus_ & low) == low};
    // For a binary factor with probabilities (1 +/- bias)/2, the two
    // log2 magnitudes relative to RMS give these moments. Permutations
    // preserve the histogram. Later mixing uses a factorized approximation.
    for (Bits m = nonzero_bias_; m; m &= m - 1) {
      const double t = bias_[__builtin_ctzll(m)];
      if (t == 0. || t >= 1.) continue;
      const double lo = .5 * std::log2(1. - t), hi = .5 * std::log2(1. + t);
      result.log_mean += .5 * (lo + hi);
      result.log_variance += .25 * (hi - lo) * (hi - lo);
    }
    return result;
  }
};

struct Footprint {
  double payload;    // expected serialized payload before host framing
  double resident;   // allocated payload slots, excluding host metadata
  double group;      // persistent bytes of one nonempty group before aliasing
  double temporary;  // replaceable scratch packets in a sparse mate group
};

struct PacketModel {
  double direction;

  // Fragmentation can pin most of a page until its last packet is gone.
  // Prefer individual slots if the per-rank pool cannot even accommodate
  // one dense component per block. Actual page admission stays local.
  bool allow_pages(memory::DeviceUsage usage, std::uint64_t held, std::uint64_t rank_blocks,
                   unsigned b = 16) const {
    if (!rank_blocks || held > usage.occupied_bytes) return false;
    const auto external = usage.occupied_bytes - held;
    if (external >= usage.budget_bytes) return false;
    const auto component = estimate({0, b, true}, b, false, false, true, b).group;
    return (usage.budget_bytes - external) / rank_blocks >= component;
  }

  Footprint estimate(const Shape& shape, unsigned width, bool alias, bool mate,
                     bool stress, unsigned b = 16) const {
    namespace wire = compression::template_wire;
    const std::uint64_t raw = std::uint64_t{8} << b;
    const double live = std::ldexp(1., shape.block_bits);
    const std::uint64_t local = std::uint64_t{1} << shape.within_bits;
    const auto per_group = std::uint64_t{1} << (width - b);
    const bool sparse = local <= wire::kMaxSparseEntries && direction > 0;
    std::uint64_t payload = raw;
    if (shape.constant && direction > 0.) {
      payload = wire::kConstantPacketBytes;
    } else if (sparse) {
      payload = wire::sparse_packet_bytes(static_cast<std::uint32_t>(local));
    } else if (direction > 0.) {
      // h^2 = 3 D / K, so a signed label at RMS size uses about
      // log2(1 + 1/sqrt(3 D/E)) bits. Estimate one BIT mask per 8
      // values; the stress case includes the three mask levels.
      double bits = std::ceil(std::log2(1. + 1. / std::sqrt(3. * direction)));
      if (!stress && shape.log_variance > 0.) {
        // Expected positive label width under a normal approximation
        // to log magnitude. The stress scenario keeps the full RMS price.
        const double m = bits + shape.log_mean, sd = std::sqrt(shape.log_variance);
        const double z = m / sd;
        bits = std::min(bits, .5 * m * std::erfc(-z / std::sqrt(2.)) +
                               sd * std::exp(-.5 * z * z) / std::sqrt(2. * 3.14159265358979323846));
      }
      const std::uint64_t scalars = shape.real ? 1 : 2;
      const std::uint64_t chunks = (b >= 12 ? std::uint64_t{1} << (b - 12) : 1) * scalars;
      const double density = std::ldexp(double(local), -int(b));
      const double masks = stress ? std::min(1., 8. * density) : 1. - std::pow(1. - density, 8);
      const double body = (stress ? 585. : 512.) * bits * masks;
      const double proposed = 16. + chunks * (2. + 6. + std::ceil(body));
      const std::uint64_t limit = raw * scalars / 2;
      payload = static_cast<std::uint64_t>(std::min<double>(double(limit), proposed));
    }
    const double copies = alias && !stress && live >= 2 ? live / 2 : 0;
    const double slot = memory::MemoryManager::round_capacity(payload);
    // A nominally empty batch in the mate can be persisted as Raw (e.g.
    // signed zeros) and dropped only when the completed group is aliased.
    const double transient = stress && mate && sparse ?
        std::max(0., per_group - live) * double(raw) : 0.;
    return {(live - copies) * double(payload), (live - copies) * slot,
            std::min(live, double(per_group)) * slot, transient};
  }
};

}  // namespace compqsim::schedule_cost
