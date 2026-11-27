#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include <hip/hip_runtime.h>

#include "backend/hip/complex_view.hpp"
#include "backend/hip/hip_error.hpp"
#include "communication/wire_format.hpp"
#include "compression/norm_gain.hpp"

namespace compqsim::b16_lowrank {

constexpr unsigned kSide = 256;
constexpr unsigned kPilotRows = 16;
constexpr unsigned kTeam = 32;
constexpr unsigned kPilotTeam = 16;
constexpr unsigned kMaxRank = 8;
constexpr unsigned kChoices = 3;
constexpr unsigned kMaxSamples = 32;
constexpr unsigned kHeaderBytes = 32;
constexpr unsigned kRanks[kChoices] = {2, 4, 8};

using backend::hip::ConstComplexView;

struct Moments {
  double n, q, error, delta_re, delta_im;
  double input_imaginary;
  unsigned nonfinite;
};

struct Offer {
  double direction = 0., norm_lo = 1., norm_hi = 1.;
  bool available = false;
};

struct Incumbent {
  std::uint64_t framed = 0;
  std::uint64_t payload = 0;
  std::string codec;
  compression::QualityMoments moments{};
};

struct Factors {
  float2 basis[kMaxRank][kSide];
  unsigned rank;
  bool real;
  double pilot_tail;
  double pilot_direction;
  unsigned pilot_rank;
};

struct Report {
  Moments moments[kChoices];
  Moments real[kChoices];
  unsigned rank;
  unsigned real_rank;
  bool real_evaluated;
};

struct Scratch {
  Factors factors;
  Moments rows[kSide][kChoices];
  Report reports[kMaxSamples];
};

__device__ inline float2 load(ConstComplexView input, unsigned i) {
  if (input.aos) return input.aos[i];
  return make_float2(input.real[i], input.imaginary[i]);
}

template<unsigned Width = kTeam, class T>
__device__ inline T team_sum(T x) {
  for (unsigned step = Width / 2; step; step /= 2)
    x += __shfl_down(x, step, Width);
  return x;
}

__device__ inline Moments team_sum(Moments x) {
  return {team_sum(x.n), team_sum(x.q), team_sum(x.error),
          team_sum(x.delta_re), team_sum(x.delta_im), team_sum(x.input_imaginary),
          team_sum(x.nonfinite)};
}

__device__ inline void add(Moments& sum, Moments x) {
  sum.n += x.n;
  sum.q += x.q;
  sum.error += x.error;
  sum.delta_re += x.delta_re;
  sum.delta_im += x.delta_im;
  sum.input_imaginary += x.input_imaginary;
  sum.nonfinite += x.nonfinite;
}

__device__ inline bool try_near_real(const Report& report, double direction) {
  const auto& m = report.moments[0];
  // For real q, the unconstrained minimum of ||x-q||²/||q||² is
  // ||Im(x)||²/||x||². Exactly-real inputs reuse the complex fit.
  return !m.nonfinite && m.input_imaginary > 0. &&
         m.input_imaginary <= direction * m.n * (1. + 0x1p-40);
}

template<bool Real>
__device__ inline float2 input_factor(ConstComplexView source, unsigned index) {
  const auto x = load(source, index);
  if constexpr (Real) return make_float2(x.x, 0.f);
  return x;
}

// Pick the strongest residual row in each Gram–Schmidt step. The row
// strata and offsets are known before reading amplitudes.
__device__ inline void build_basis(ConstComplexView source, std::uint32_t seed, Factors* out,
                                    bool real, bool automatic, double direction, bool estimate_rank = false) {
  __shared__ float2 residual[kPilotRows][kSide];
  __shared__ float2 current[kSide];
  __shared__ double energy[kPilotRows], imaginary[kPilotRows];
  __shared__ double normalizer;
  __shared__ double minimum;
  __shared__ double pilot_energy, removed_imaginary;
  __shared__ unsigned chosen;
  __shared__ bool real_fit;
  constexpr unsigned stride = kSide / kPilotRows;
  constexpr double fp32_energy_floor = 64. * 0x1p-46;
  const unsigned team = threadIdx.x / kPilotTeam;
  const unsigned lane = threadIdx.x % kPilotTeam;
  const unsigned row = stride * team + ((seed ^ (0x9e3779b9u * team)) % stride);
  double raw_energy = 0., raw_imaginary = 0.;
  for (unsigned j = lane; j < kSide; j += kPilotTeam) {
    auto value = load(source, row * kSide + j);
    if (automatic) {
      raw_energy += double(value.x) * value.x + double(value.y) * value.y;
      raw_imaginary += double(value.y) * value.y;
    } else if (real) {
      value.y = 0.f;
    }
    residual[team][j] = value;
  }
  if (automatic) {
    raw_energy = team_sum<kPilotTeam>(raw_energy);
    raw_imaginary = team_sum<kPilotTeam>(raw_imaginary);
    if (lane == 0) {
      energy[team] = raw_energy;
      imaginary[team] = raw_imaginary;
    }
  }
  if (threadIdx.x == 0) {
    out->rank = 0;
    if (estimate_rank) {
      out->pilot_rank = 0;
      out->pilot_direction = -1.;
    }
    minimum = 0.;
  }
  __syncthreads();
  if (automatic) {
    if (threadIdx.x == 0) {
      double imag = 0.;
      pilot_energy = 0.;
      for (unsigned i = 0; i < kPilotRows; ++i) {
        pilot_energy += energy[i];
        imag += imaginary[i];
      }
      real_fit = imag <= direction * pilot_energy;
      if (estimate_rank) removed_imaginary = real_fit ? imag : 0.;
      out->real = real_fit;
    }
    __syncthreads();
    if (real_fit)
      for (unsigned j = lane; j < kSide; j += kPilotTeam) residual[team][j].y = 0.f;
    __syncthreads();
  }

  for (unsigned k = 0; k < kMaxRank; ++k) {
    double row_energy = 0.;
    for (unsigned j = lane; j < kSide; j += kPilotTeam) {
      const auto v = residual[team][j];
      row_energy += double(v.x) * v.x + double(v.y) * v.y;
    }
    row_energy = team_sum<kPilotTeam>(row_energy);
    if (lane == 0) energy[team] = row_energy;
    __syncthreads();
    if (threadIdx.x == 0) {
      double best = minimum;
      double tail = 0.;
      chosen = kPilotRows;
      for (unsigned i = 0; i < kPilotRows; ++i) {
        if (estimate_rank) tail += energy[i];
        if (isfinite(energy[i]) && energy[i] > best) {
          best = energy[i];
          chosen = i;
        }
      }
      // Sampled energy steers work only. The full-state witness below still
      // has to certify the actual candidate and its FP32 arithmetic.
      if (estimate_rank && k && !(k & (k - 1)) && !out->pilot_rank &&
          pilot_energy > 0. && tail + removed_imaginary <= direction * pilot_energy) {
        out->pilot_rank = k;
        out->pilot_direction = (tail + removed_imaginary) / pilot_energy;
      }
      if (chosen != kPilotRows) {
        if (k == 0) minimum = best * fp32_energy_floor;
        normalizer = 1. / sqrt(best);
        out->rank = k + 1;
      }
    }
    __syncthreads();
    if (chosen == kPilotRows) break;

    if (threadIdx.x < kSide) {
      const auto v = residual[chosen][threadIdx.x];
      const auto normalized = make_float2(float(v.x * normalizer), float(v.y * normalizer));
      current[threadIdx.x] = normalized;
      out->basis[k][threadIdx.x] = normalized;
    }
    __syncthreads();
    double re = 0., im = 0.;
    for (unsigned j = lane; j < kSide; j += kPilotTeam) {
      const auto b = current[j];
      const auto v = residual[team][j];
      re += double(b.x) * v.x + double(b.y) * v.y;
      im += double(b.x) * v.y - double(b.y) * v.x;
    }
    re = team_sum<kPilotTeam>(re);
    im = team_sum<kPilotTeam>(im);
    re = __shfl(re, 0, kPilotTeam);
    im = __shfl(im, 0, kPilotTeam);
    for (unsigned j = lane; j < kSide; j += kPilotTeam) {
      const auto b = current[j];
      auto& v = residual[team][j];
      v = team == chosen ? make_float2(0.f, 0.f)
          : make_float2(float(double(v.x) - b.x * re + b.y * im),
                        float(double(v.y) - b.x * im - b.y * re));
    }
    __syncthreads();
  }
  if (automatic) {
    double tail = 0.;
    for (unsigned j = lane; j < kSide; j += kPilotTeam) {
      const auto v = residual[team][j];
      tail += double(v.x) * v.x + double(v.y) * v.y;
    }
    tail = team_sum<kPilotTeam>(tail);
    if (lane == 0) energy[team] = tail;
    __syncthreads();
    if (threadIdx.x == 0) {
      tail = 0.;
      for (unsigned i = 0; i < kPilotRows; ++i) tail += energy[i];
      out->pilot_tail = pilot_energy > 0. ? tail / pilot_energy : 1.;
      if (estimate_rank && !out->pilot_rank && pilot_energy > 0.) {
        out->pilot_direction = (tail + removed_imaginary) / pilot_energy;
        if (out->rank && tail + removed_imaginary <= direction * pilot_energy)
          out->pilot_rank = out->rank;
      }
    }
  }
}

template<bool Real>
__global__ __launch_bounds__(kPilotRows * kPilotTeam)
void prepare_basis(ConstComplexView source, std::uint32_t seed, Scratch* scratch,
                   unsigned sample, double direction) {
  if constexpr (Real)
    if (!try_near_real(scratch->reports[sample], direction)) return;
  build_basis(source, seed, &scratch->factors, Real, false, direction);
}

__device__ inline float2 append_factor(float2 q, float2 basis, float2 coefficient, bool real) {
  if (real) return make_float2(fmaf(basis.x, coefficient.x, q.x), 0.f);
  return make_float2(
      fmaf(-basis.y, coefficient.y, fmaf(basis.x, coefficient.x, q.x)),
      fmaf(basis.y, coefficient.x, fmaf(basis.x, coefficient.y, q.y)));
}

__device__ inline Moments measure(float2 x, float2 q) {
  if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(q.x) || !isfinite(q.y))
    return {0., 0., 0., 0., 0., 0., 1u};
  const double xr = x.x, xi = x.y, qr = q.x, qi = q.y;
  const double er = qr - xr, ei = qi - xi;
  return {xr * xr + xi * xi, qr * qr + qi * qi, er * er + ei * ei,
          xr * er + xi * ei, xr * ei - xi * er, xi * xi, 0u};
}

// Each team computes one complex FP32 coefficient. Then each column
// evaluates the actual FP32 summation order of all three rank prefixes.
template<bool Real>
__global__ void evaluate_rows(ConstComplexView source, Scratch* scratch,
                              unsigned sample, double direction) {
  __shared__ float2 coefficients[kMaxRank];
  __shared__ Moments sub[kChoices][kMaxRank];
  if constexpr (Real)
    if (!try_near_real(scratch->reports[sample], direction)) return;
  const auto& factors = scratch->factors;
  const unsigned row = blockIdx.x;
  const unsigned column = threadIdx.x;
  const unsigned team = column / kTeam;
  const unsigned lane = column % kTeam;
  double re = 0., im = 0.;
  if (team < factors.rank) {
    for (unsigned j = lane; j < kSide; j += kTeam) {
      const auto x = input_factor<Real>(source, row * kSide + j);
      const auto b = factors.basis[team][j];
      re += double(b.x) * x.x + double(b.y) * x.y;
      im += double(b.x) * x.y - double(b.y) * x.x;
    }
  }
  re = team_sum(re);
  im = team_sum(im);
  if (lane == 0) coefficients[team] = make_float2(float(re), float(im));
  __syncthreads();

  const auto x = load(source, row * kSide + column);
  auto q = make_float2(0.f, 0.f);
  unsigned index = 0;
  for (unsigned k = 0; k < kMaxRank; ++k) {
    if (k < factors.rank) {
      const auto b = factors.basis[k][column];
      const auto c = coefficients[k];
      q = append_factor(q, b, c, Real);
    }
    if (k == 1 || k == 3 || k == 7) {
      const auto value = team_sum(measure(x, q));
      if (lane == 0) sub[index][team] = value;
      ++index;
    }
  }
  __syncthreads();
  if (column < kChoices) {
    Moments total{};
    for (unsigned i = 0; i < kMaxRank; ++i) add(total, sub[column][i]);
    scratch->rows[row][column] = total;
  }
}

template<bool Real>
__global__ void finish_block(Scratch* scratch, unsigned sample, double direction) {
  __shared__ Moments sub[kMaxRank];
  auto& report = scratch->reports[sample];
  if constexpr (Real)
    if (!try_near_real(report, direction)) return;
  const unsigned rank_index = blockIdx.x;
  const unsigned row = threadIdx.x;
  const auto value = team_sum(scratch->rows[row][rank_index]);
  if (row % kTeam == 0) sub[row / kTeam] = value;
  __syncthreads();
  if (row == 0) {
    Moments total{};
    for (unsigned i = 0; i < kMaxRank; ++i) add(total, sub[i]);
    if constexpr (Real) {
      report.real[rank_index] = total;
      if (rank_index == 0) {
        report.real_rank = scratch->factors.rank;
        report.real_evaluated = true;
      }
    } else {
      report.moments[rank_index] = total;
      if (rank_index == 0) {
        report.rank = scratch->factors.rank;
        report.real_evaluated = false;
      }
    }
  }
}

class Probe {
 public:
  static unsigned sample_limit() {
    static const unsigned value = [] {
      const auto* enabled = std::getenv("COMPQSIM_B16_LOWRANK_PROBE");
      if (!enabled || std::string_view(enabled) != "1") return 0u;
      const auto* requested = std::getenv("COMPQSIM_B16_LOWRANK_BLOCKS");
      if (!requested) return 8u;
      char* end = nullptr;
      const auto parsed = std::strtoul(requested, &end, 10);
      if (end == requested || *end || parsed == 0 || parsed > kMaxSamples)
        throw std::invalid_argument("compqsim: b16 low-rank probe requires 1–32 sample blocks");
      return static_cast<unsigned>(parsed);
    }();
    return value;
  }

  static constexpr std::size_t required_bytes() { return sizeof(Scratch); }
  std::size_t device_bytes() const { return scratch_ ? required_bytes() : 0; }

  void declare_offer(std::size_t stage, double direction, double norm_lo, double norm_hi) {
    declared_stage_ = stage;
    const bool available = std::isfinite(direction) && direction >= 0. && direction < 1. &&
        std::isfinite(norm_lo) && norm_lo > 0. && norm_lo <= 1. &&
        std::isfinite(norm_hi) && norm_hi >= 1.;
    declared_ = {direction, norm_lo, norm_hi, available};
  }

  void begin(std::size_t stage, std::uint64_t blocks, unsigned limit, double tau) {
    if (active_) throw std::logic_error("compqsim: unfinished b16 low-rank diagnostic");
    if (!blocks || !limit) return;
    if (!scratch_)
      hip_check(hipMalloc(reinterpret_cast<void**>(&scratch_), required_bytes()),
                "allocate b16 low-rank probe");
    stage_ = stage;
    tau_ = tau;
    offer_ = declared_stage_ == stage ? declared_ : Offer{};
    count_ = static_cast<unsigned>(std::min<std::uint64_t>(blocks, limit));
    seen_.fill(false);
    incumbent_ = {};
    ids_[0] = 0;
    // Keep one explicitly reported origin block and stratify the remainder.
    for (unsigned i = 1; i < count_; ++i)
      ids_[i] = 1 + (std::uint64_t(2 * i - 1) * (blocks - 1)) / (2 * (count_ - 1));
    active_ = true;
  }

  template<class Id, class View>
  void observe(const Id* ids, std::size_t count, View view, hipStream_t stream) {
    if (!active_) return;
    for (std::size_t offset = 0; offset < count; ++offset) {
      const auto id = std::uint64_t(ids[offset]);
      const auto sample = sample_for(id);
      if (sample == count_ || seen_[sample]) continue;
      const auto input = view(offset);
      const auto seed = static_cast<std::uint32_t>(id ^ (id >> 32) ^ (stage_ * 0x85ebca6bu));
      launch<false>(input, seed, sample, stream);
      if (offer_.available && offer_.direction > 0.)
        launch<true>(input, seed, sample, stream);
      hip_check(hipGetLastError(), "launch b16 low-rank probe");
      seen_[sample] = true;
    }
  }

  void record_packet(std::uint64_t id, const compression::BlockMeta& meta,
                     const compression::QualityMoments& moments) {
    if (!active_) return;
    const auto sample = sample_for(id);
    if (sample == count_ || !seen_[sample]) return;
    auto& row = incumbent_[sample];
    row.payload = meta.payload_len;
    row.framed = communication::envelope_header_size(meta) + row.payload;
    row.codec = meta.codec;
    row.moments = moments;
  }

  void finish(hipStream_t stream) {
    if (!active_) return;
    active_ = false;
    const auto measured = std::count(seen_.begin(), seen_.begin() + count_, true);
    const auto matched = std::count_if(incumbent_.begin(), incumbent_.begin() + count_,
                                      [](const auto& row) { return row.framed != 0; });
    std::fprintf(stderr, "B16_LOWRANK_STAGE stage=%zu attempt=0 selected=%u measured=%zu matched=%zu "
                 "pilot_rows=%u trial_tau=%.17g offer_available=%d direction_cap=%.17g "
                 "norm_lo=%.17g norm_hi=%.17g\n",
                 stage_, count_, static_cast<std::size_t>(measured), static_cast<std::size_t>(matched),
                 kPilotRows, tau_, int(offer_.available), offer_.direction, offer_.norm_lo, offer_.norm_hi);
    if (!measured) return;
    std::array<Report, kMaxSamples> reports{};
    // Allocated once and reused; only reports from observed slots are read.
    hip_check(hipMemcpyAsync(reports.data(), scratch_->reports, count_ * sizeof(Report),
                             hipMemcpyDeviceToHost, stream), "read b16 low-rank moments");
    hip_check(hipStreamSynchronize(stream), "finish b16 low-rank probe");
    for (unsigned i = 0; i < count_; ++i) {
      if (!seen_[i]) continue;
      const auto& report = reports[i];
      for (unsigned k = 0; k < kChoices; ++k) {
        const auto complex = report.moments[k];
        print(i, kRanks[k], report.rank, complex, false);
        if (report.real_evaluated)
          print(i, kRanks[k], report.real_rank, report.real[k], true);
        else if (!complex.nonfinite && complex.n > 0. && complex.input_imaginary == 0.)
          print(i, kRanks[k], report.rank, complex, true);
      }
    }
  }

  void release() noexcept {
    if (scratch_) static_cast<void>(hipFree(scratch_));
    scratch_ = nullptr;
    active_ = false;
  }

 private:
  unsigned sample_for(std::uint64_t id) const {
    const auto end = ids_.begin() + count_;
    const auto found = std::lower_bound(ids_.begin(), end, id);
    return found != end && *found == id ? static_cast<unsigned>(found - ids_.begin()) : count_;
  }

  template<bool Real>
  void launch(ConstComplexView input, std::uint32_t seed, unsigned sample, hipStream_t stream) {
    hipLaunchKernelGGL((prepare_basis<Real>), dim3(1), dim3(kPilotRows * kPilotTeam), 0, stream,
                       input, seed, scratch_, sample, offer_.direction);
    hipLaunchKernelGGL((evaluate_rows<Real>), dim3(kSide), dim3(kSide), 0, stream,
                       input, scratch_, sample, offer_.direction);
    hipLaunchKernelGGL((finish_block<Real>), dim3(kChoices), dim3(kSide), 0, stream,
                       scratch_, sample, offer_.direction);
  }

  bool passes_offer(double n, double q, double error) const {
    if (!offer_.available || !std::isfinite(n) || !std::isfinite(q) ||
        !std::isfinite(error) || error < 0. || n < 0. || q < 0.) return false;
    if (error == 0. && n == q) return true;
    if (!(n > 0. && q > 0.)) return false;
    constexpr long double pad = 64.L * std::numeric_limits<double>::epsilon();
    const long double ratio = static_cast<long double>(q) / n;
    return error <= static_cast<long double>(offer_.direction) * q * (1.L - pad) &&
           ratio >= offer_.norm_lo * (1.L + pad) && ratio <= offer_.norm_hi * (1.L - pad);
  }

  void print(unsigned sample, unsigned target, unsigned available, Moments m, bool real) const {
    const auto rank = std::min(target, available);
    const auto payload = kHeaderBytes + 2 * kSide * rank * (real ? sizeof(float) : sizeof(float2));
    const auto framed = payload + communication::kEnvelopePrefixSize;
    const auto raw = kSide * kSide * sizeof(float2);
    double distortion = std::numeric_limits<double>::quiet_NaN();
    double relative = distortion, norm_ratio = distortion, projective = distortion;
    bool valid = false;
    if (m.nonfinite == 0 && m.n > 0. && m.q > 0.) {
      const long double projected = (static_cast<long double>(m.delta_re) * m.delta_re +
                                     static_cast<long double>(m.delta_im) * m.delta_im) / m.n;
      const long double residual = m.error - projected;
      const auto tolerance = 64.L * std::numeric_limits<double>::epsilon() * (m.error + projected);
      valid = residual >= -tolerance && residual <= m.q + tolerance;
      if (valid) {
        projective = static_cast<double>(std::clamp(residual, 0.L, static_cast<long double>(m.q)));
        distortion = projective / m.q;
      }
      relative = m.error / m.n;
      norm_ratio = m.q / m.n;
    } else if (m.nonfinite == 0 && m.n == 0. && m.q == 0.) {
      distortion = relative = norm_ratio = projective = 0.;
      valid = true;
    } else if (m.nonfinite == 0 && m.n > 0.) {
      relative = m.error / m.n;
      norm_ratio = m.q / m.n;
    }
    const double direction = m.q > 0. ? m.error / m.q : (m.n == 0. ? 0. : INFINITY);
    const bool offered = valid && passes_offer(m.n, m.q, m.error);
    double centered_direction = std::numeric_limits<double>::quiet_NaN();
    double centered_lo = centered_direction, centered_hi = centered_direction;
    float gain = 1.f;
    bool centered_offered = false;
    if (offer_.available && valid && !offered && m.n > 0. && m.q > 0.) {
      compression::StageQuality quality{};
      quality.moments = {m.n, m.q, m.n + m.delta_re, m.delta_im, m.error, m.nonfinite};
      quality.residual = projective;
      quality.alpha = std::asin(std::sqrt(distortion));
      quality.log_norm = std::log(norm_ratio);
      quality.relative_l2 = std::sqrt(relative);
      quality.valid = true;
      const auto centered = compression::make_norm_gain_quality(quality, kSide * kSide);
      if (centered.valid) {
        centered_direction = std::nextafter(centered.relative_l2_upper * centered.relative_l2_upper /
            std::exp(centered.log_norm_lower), std::numeric_limits<double>::infinity());
        centered_lo = std::nextafter(std::exp(centered.log_norm_lower), 0.);
        centered_hi = std::nextafter(std::exp(centered.log_norm_upper), INFINITY);
        gain = centered.gain;
        centered_offered = gain != 1.f && centered_direction <= offer_.direction &&
            centered_lo >= offer_.norm_lo && centered_hi <= offer_.norm_hi;
      }
    }
    const auto& incumbent = incumbent_[sample];
    const auto& actual = incumbent.moments;
    const bool cheaper = incumbent.framed && framed < incumbent.framed;
    const auto savings = incumbent.framed
        ? static_cast<long long>(incumbent.framed) - static_cast<long long>(framed) : 0LL;
    const auto actual_direction = actual.o > 0. ? actual.e / actual.o : (actual.n == 0. ? 0. : INFINITY);
    const auto actual_norm = actual.n > 0. ? actual.o / actual.n : 0.;
    const bool incumbent_offered = incumbent.framed && !actual.nonfinite &&
        passes_offer(actual.n, actual.o, actual.e);
    std::fprintf(stderr,
                 "B16_LOWRANK stage=%zu attempt=0 block=%llu origin=%d repr=%s rank=%u used_rank=%u model_rank=%u "
                 "valid=%d nonfinite=%u input_energy=%.17g output_energy=%.17g error_energy=%.17g "
                 "relative_error_squared=%.17g projective_residual=%.17g distortion=%.17g "
                 "norm_ratio=%.17g input_imaginary_energy=%.17g factor_payload_bytes=%zu "
                 "candidate_framed_bytes=%zu raw_block_bytes=%zu incumbent_codec=%s "
                 "incumbent_payload_bytes=%llu incumbent_framed_bytes=%llu saved_bytes=%lld "
                 "incumbent_direction=%.17g incumbent_norm_ratio=%.17g incumbent_offer_pass=%d "
                 "offer_available=%d direction_cap=%.17g norm_lo=%.17g norm_hi=%.17g "
                 "direction=%.17g offer_pass=%d recentered_gain=%.9g recentered_direction_upper=%.17g "
                 "recentered_norm_lo=%.17g recentered_norm_hi=%.17g recentered_offer_pass=%d "
                 "cheaper=%d winning=%d\n",
                 stage_, static_cast<unsigned long long>(ids_[sample]), int(sample == 0),
                 real ? "real" : "complex", target, rank, available,
                 int(valid), m.nonfinite, m.n, m.q, m.error, relative, projective, distortion,
                 norm_ratio, m.input_imaginary, payload, framed, raw,
                 incumbent.framed ? incumbent.codec.c_str() : "missing",
                 static_cast<unsigned long long>(incumbent.payload),
                 static_cast<unsigned long long>(incumbent.framed), savings,
                 actual_direction, actual_norm, int(incumbent_offered),
                 int(offer_.available), offer_.direction, offer_.norm_lo, offer_.norm_hi,
                 direction, int(offered), double(gain), centered_direction, centered_lo, centered_hi,
                 int(centered_offered), int(cheaper), int(cheaper && (offered || centered_offered)));
  }

  Scratch* scratch_ = nullptr;
  std::array<std::uint64_t, kMaxSamples> ids_{};
  std::array<bool, kMaxSamples> seen_{};
  std::array<Incumbent, kMaxSamples> incumbent_{};
  std::size_t stage_ = 0;
  std::size_t declared_stage_ = std::numeric_limits<std::size_t>::max();
  Offer declared_{}, offer_{};
  double tau_ = 0.;
  unsigned count_ = 0;
  bool active_ = false;
};

}  // namespace compqsim::b16_lowrank
