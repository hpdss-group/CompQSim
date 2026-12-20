// Numeric summation bounds and per-stage local block upper bounds.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "planner/pauli_orbit_plan.hpp"
#include "compression/error_control.hpp"
#include "compression/numeric_bound.hpp"
#include "compression/quality/moments.hpp"
#include "compression/native_matrix.hpp"
#include "core/layout.hpp"
#include "runtime/distribution.hpp"

using namespace compqsim;

TEST_CASE("numeric bounds grow with geometry and cover double summation",
          "[numeric][bound]") {
  namespace cf = compqsim::compression;
  const auto base = cf::numeric_bound(16, 4096, 1);
  CHECK(base.energy_pad >= 0x1p-35L);
  CHECK(base.signed_pad > 0.L);
  CHECK(base.residual_pad > 0.L);
  CHECK(cf::numeric_bound(17, 4096, 1).energy_pad >= base.energy_pad);
  CHECK(cf::numeric_bound(16, 8192, 1).energy_pad >= base.energy_pad);
  CHECK(cf::numeric_bound(16, 4096, 8).energy_pad >= base.energy_pad);
  CHECK(cf::numeric_bound(16, 4096, 8).signed_pad >= base.signed_pad);
  CHECK(cf::numeric_bound(16, 4096, 8).residual_pad >= base.residual_pad);
  for (unsigned b = 1; b <= 27; ++b) {
    const auto bound = cf::numeric_bound(b, 65536, 8);
    CHECK(std::isfinite(bound.energy_pad));
    CHECK(std::isfinite(bound.signed_pad));
    CHECK(std::isfinite(bound.residual_pad));
    CHECK(bound.energy_pad >= 0x1p-35L);
    CHECK(bound.residual_pad >= 0x1p-44L);
  }

  // Deterministic long-double reference for positive and signed sums over one
  // block. The applied pads must bound any binary64 summation order.
  constexpr std::uint32_t b = 12;
  const std::size_t n = std::size_t{1} << b;
  std::vector<double> xs(2 * n), ys(2 * n);
  for (std::size_t i = 0; i < 2 * n; ++i) {
    const double sign = (i % 3 == 0) ? -1.0 : 1.0;
    xs[i] = sign * (0.5 + double(i % 97) / 128.0);
    ys[i] = (i % 5 == 0) ? -xs[i] * 0.75 : xs[i] * 1.0001 + double(int(i % 7) - 3) * 1e-4;
  }
  long double n_ref = 0.0L, o_ref = 0.0L, d_ref = 0.0L, e_ref = 0.0L;
  for (std::size_t i = 0; i < 2 * n; ++i) {
    const long double x = xs[i], y = ys[i];
    n_ref += x * x;
    o_ref += y * y;
    d_ref += x * y;
    e_ref += (y - x) * (y - x);
  }
  for (int ranks = 1; ranks <= 8; ++ranks) {
    const auto bound = cf::numeric_bound(b, 128, ranks);
    double n_d = 0.0, o_d = 0.0, d_d = 0.0, e_d = 0.0;
    for (std::size_t i = 0; i < 2 * n; ++i) {
      const double x = xs[i], y = ys[i];
      n_d += x * x;
      o_d += y * y;
      d_d += x * y;
      e_d += (y - x) * (y - x);
    }
    CHECK(std::abs(n_d - double(n_ref)) <= double(bound.energy_pad) * double(n_ref));
    CHECK(std::abs(o_d - double(o_ref)) <= double(bound.energy_pad) * double(o_ref));
    CHECK(std::abs(e_d - double(e_ref)) <= double(bound.energy_pad) * double(e_ref));
    const long double scale = std::sqrt(n_ref * o_ref);
    CHECK(std::abs(d_d - double(d_ref)) <= double(bound.signed_pad) * double(scale));

    // Near-zero residual scenario, built independently:
    // y = c*x + delta with ||delta|| << ||x||, split into two blocks.
    // The reference residual ||y - c_global*x||^2 is computed elementwise in
    // long double from the construction (never from moments.e); the
    // corrected double reduction must land within the residual pad of it.
    const std::complex<long double> c_true{0.9L, 0.3L};
    std::vector<std::complex<long double>> xs_ld(n), ys_ld(n);
    for (std::size_t i = 0; i < n; ++i) {
      xs_ld[i] = {xs[2 * i], xs[2 * i + 1]};
      const std::complex<long double> delta{
          (i % 7 == 0) ? 1e-4L : -3e-5L, (i % 5 == 0) ? 2e-5L : 1e-4L};
      ys_ld[i] = c_true * xs_ld[i] + delta;
    }
    long double dn = 0.0L, do_ = 0.0L, dd_re = 0.0L, dd_im = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
      dn += std::norm(xs_ld[i]);
      do_ += std::norm(ys_ld[i]);
      const auto d = std::conj(xs_ld[i]) * ys_ld[i];
      dd_re += d.real();
      dd_im += d.imag();
    }
    const std::complex<long double> c_ref = dn > 0.0L
        ? std::complex<long double>(dd_re, dd_im) / dn
        : std::complex<long double>{};
    long double ref_residual = 0.0L;
    for (std::size_t i = 0; i < n; ++i)
      ref_residual += std::norm(ys_ld[i] - c_ref * xs_ld[i]);
    REQUIRE(ref_residual / do_ < 1e-3L);  // genuinely near-zero scenario

    // Double-precision per-block measurements (the encoder's inputs),
    // summed exactly as reduce_quality does.
    std::vector<cf::BlockQuality> blocks;
    for (std::size_t half = 0; half < 2; ++half) {
      const std::size_t begin = half * n / 2, end = (half + 1) * n / 2;
      long double bn = 0.0L, bo = 0.0L, bdr = 0.0L, bdi = 0.0L, be = 0.0L;
      for (std::size_t i = begin; i < end; ++i) {
        bn += std::norm(xs_ld[i]);
        bo += std::norm(ys_ld[i]);
        const auto d = std::conj(xs_ld[i]) * ys_ld[i];
        bdr += d.real();
        bdi += d.imag();
        be += std::norm(ys_ld[i] - xs_ld[i]);
      }
      cf::BlockQuality block;
      block.moments = {double(bn), double(bo), double(bdr), double(bdi), double(be), 0};
      const std::complex<double> proj = bn > 0.0L
          ? std::complex<double>(double(bdr), double(bdi)) / double(bn)
          : std::complex<double>{};
      block.projection = proj;
      const std::complex<long double> proj_ld(proj.real(), proj.imag());
      long double bres = 0.0L, bor = 0.0L, boi = 0.0L;
      for (std::size_t i = begin; i < end; ++i) {
        const auto r = ys_ld[i] - proj_ld * xs_ld[i];
        bres += std::norm(r);
        const auto z = std::conj(xs_ld[i]) * r;
        bor += z.real();
        boi += z.imag();
      }
      block.residual = double(bres);
      block.residual_overlap = {double(bor), double(boi)};
      blocks.push_back(block);
    }
    double tn = 0.0, td_re = 0.0, td_im = 0.0;
    for (const auto& b : blocks) {
      tn += b.moments.n;
      td_re += b.moments.d_re;
      td_im += b.moments.d_im;
    }
    const std::complex<double> global_proj =
        tn > 0.0 ? std::complex<double>(td_re, td_im) / tn : std::complex<double>{};
    double corrected = 0.0;
    for (const auto& b : blocks) corrected += cf::corrected_residual(b, global_proj, bound);
    CHECK(std::isfinite(corrected));
    CHECK(corrected >= 0.0);
    const long double tol = bound.residual_pad * do_ + bound.signed_pad * do_;
    CHECK(std::abs(static_cast<long double>(corrected) - ref_residual) <= tol);
  }
}

TEST_CASE("stage block bound covers every rank across the geometry matrix",
          "[planner][bound]") {
  std::uint64_t combinations = 0;
  for (unsigned n = 1; n <= 32; ++n) {
    for (unsigned b = 1; b <= n; ++b) {
      const StateLayout layout(n, b);
      for (unsigned k = 0; k <= n - b; ++k) {
        std::vector<std::uint32_t> inner;
        for (unsigned j = 0; j < k; ++j) inner.push_back(b + j);
        const BlockGroupIterator it(layout, inner);
        const std::uint64_t groups = it.group_count();
        const std::uint64_t bpg = it.blocks_per_group();
        for (const int ranks : {1, 2, 3, 4, 8}) {
          const std::uint64_t bound = stage_block_bound(layout, inner, ranks);
          CHECK(bound == ((groups + static_cast<std::uint64_t>(ranks) - 1) /
                          static_cast<std::uint64_t>(ranks)) * bpg);
          std::uint64_t total = 0;
          for (int rank = 0; rank < ranks; ++rank) {
            const StageDistribution distribution(
                layout, inner,
                ordinary_stage_schedule(groups, ranks, ExecutorPolicy::kRoundRobin));
            const std::uint64_t held = distribution.held_count(rank);
            CHECK(bound >= held);
            total += held;
          }
          CHECK(total == layout.num_blocks());
          ++combinations;
        }
      }
    }
  }
  CHECK(combinations > 25000);
}

TEST_CASE("paired stage block bound matches max held count on non-power-of-two ranks",
          "[planner][bound]") {
  constexpr std::uint32_t b = 12;
  std::uint64_t exceeds_ordinary = 0;
  for (unsigned n : {16u, 18u, 20u}) {
    const StateLayout layout(n, b);
    for (unsigned inner_size = 1; inner_size <= 2; ++inner_size) {
      std::vector<std::uint32_t> inner;
      for (unsigned j = 0; j < inner_size; ++j) inner.push_back(b + j);
      // First outer bit: cross-group for every inner above.
      const pauli_orbit::Mask mask{std::uint64_t{1} << (b + inner_size), 0, 0, true};
      for (int ranks : {1, 2, 3, 4, 5, 6, 8}) {
        const auto decision = pauli_orbit::decide_stage_schedule(
            layout, inner, mask, ranks, ExecutorPolicy::kRoundRobin,
            compqsim::AliasMode::kFull);
        const auto bound = stage_block_bound(layout, inner, decision.schedule);
        const StageDistribution dist(layout, inner, decision.schedule);
        std::uint64_t max_held = 0;
        std::uint64_t total = 0;
        for (int r = 0; r < ranks; ++r) {
          const std::uint64_t held = dist.held_count(r);
          max_held = std::max(max_held, held);
          total += held;
        }
        CHECK(bound == max_held);
        CHECK(total == layout.num_blocks());
        const auto groups = decision.schedule.group_count;
        const auto pairs = groups / 2;
        const auto r = static_cast<std::uint64_t>(ranks);
        if (decision.schedule.pair &&
            2 * ((pairs + r - 1) / r) > (groups + r - 1) / r)
          ++exceeds_ordinary;
      }
    }
  }
  // Non-power-of-two ranks (3, 5, 6) with 2*ceil(pairs/R) > ceil(groups/R)
  // must actually be exercised, or the checks above would pass vacuously
  // under the old ordinary bound.
  CHECK(exceeds_ordinary > 0);
}

TEST_CASE("native capability matrix enforces the final geometry domain",
          "[planner][bound][matrix]") {
  Options options;
  options.codec = "native";
  std::uint32_t block_qubits = 16;
  CHECK(compression::validate_native_matrix(options, 32, block_qubits, 65536).ok);
  block_qubits = 10;  // blocks > 65536 allowed
  CHECK(compression::validate_native_matrix(options, 32, block_qubits, 1u << 22).ok);
  block_qubits = 16;
  CHECK(compression::validate_native_matrix(options, 34, block_qubits,
                                            std::uint64_t{1} << 18).ok);
  block_qubits = 28;  // widest native block in the current u32 formats
  CHECK(compression::validate_native_matrix(options, 59, block_qubits,
                                            std::uint64_t{1} << 31).ok);
  block_qubits = 16;
  CHECK_FALSE(compression::validate_native_matrix(options, 60, block_qubits,
                                                  std::uint64_t{1} << 44).ok);
  block_qubits = 29;  // above the native domain (needs u64 metadata)
  CHECK_FALSE(compression::validate_native_matrix(options, 32, block_qubits, 8).ok);
  block_qubits = 16;
  options.fidelity_error_budget = 0.0;
  CHECK_FALSE(compression::validate_native_matrix(options, 20, block_qubits, 16).ok);
  options.fidelity_error_budget = 0.001;
  CHECK_FALSE(compression::validate_native_matrix(options, 32, block_qubits, 0).ok);
  Options raw = options;
  raw.codec = "raw";
  block_qubits = 28;
  CHECK(compression::validate_native_matrix(raw, 32, block_qubits, 16).ok);
  CHECK_FALSE(compression::validate_native_matrix(raw, 32, 29, 8).ok);
  CHECK(compression::validate_native_matrix(raw, 63, 28, std::uint64_t{1} << 35).ok);
}
