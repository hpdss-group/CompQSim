// Shared basis, reconstruction and quality primitives for the b16 low-rank codec.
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

struct Factors {
  float2 basis[kMaxRank][kSide];
  unsigned rank;
  bool real;
  double pilot_tail;
  double pilot_direction;
  unsigned pilot_rank;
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

}  // namespace compqsim::b16_lowrank
