#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace compq_template {

inline constexpr unsigned kMaxSparse = 8;

struct Moments {
  double n, q, mr, mi, e;
};

struct Anchor {
  std::uint32_t index;
  float2 value;
};

struct ConstantProposal {
  Moments moments;
  float2 centroid;
};

struct SparseProposal {
  double input_energy;
  unsigned count;
  Anchor anchors[kMaxSparse];
  double prefix_energy[kMaxSparse];
  double prefix_residual[kMaxSparse];
};

struct BlockProposals {
  ConstantProposal constant;
  SparseProposal sparse;
  std::uint32_t valid;
  std::uint32_t nonzero;
  std::uint32_t constant_exact;
};

__host__ __device__ inline Moments sparse_prefix(const SparseProposal& candidate, unsigned keep) {
  keep = keep < candidate.count ? keep : candidate.count;
  if (!keep) return {candidate.input_energy, 0., 0., 0., candidate.input_energy};
  const auto energy = candidate.prefix_energy[keep - 1];
  return {candidate.input_energy, energy, energy, 0., candidate.prefix_residual[keep - 1]};
}

namespace detail {

constexpr unsigned kThreads = 128;
constexpr std::uint32_t kNoIndex = UINT32_MAX;

struct RankedIndex {
  double energy;
  std::uint32_t index;
};

struct InputMoments {
  double energy, real, imaginary;
  unsigned invalid, nonzero, all_equal;
};

struct Residuals {
  double constant, sparse;
};

__device__ inline bool precedes(RankedIndex first, RankedIndex second) {
  return first.energy > second.energy ||
      (first.energy == second.energy && first.index < second.index);
}

__device__ inline void keep_anchor(RankedIndex (&top)[kMaxSparse], RankedIndex entry) {
  if (!precedes(entry, top[kMaxSparse - 1])) return;
  unsigned index = kMaxSparse - 1;
  while (index && precedes(entry, top[index - 1])) {
    top[index] = top[index - 1];
    --index;
  }
  top[index] = entry;
}

__device__ inline void merge_anchors(RankedIndex* left, const RankedIndex* right) {
  RankedIndex merged[kMaxSparse];
  unsigned l = 0, r = 0;
  for (unsigned i = 0; i < kMaxSparse; ++i) {
    merged[i] = precedes(left[l], right[r]) ? left[l++] : right[r++];
  }
  for (unsigned i = 0; i < kMaxSparse; ++i) left[i] = merged[i];
}

static __global__ void propose(const float2* input, BlockProposals* output,
                               unsigned amplitudes, const unsigned* viable) {
  __shared__ RankedIndex top[kThreads][kMaxSparse];
  __shared__ InputMoments moments[kThreads];
  __shared__ Residuals residuals[kThreads];
  __shared__ float2 centroid;

  const unsigned lane = threadIdx.x;
  const auto* source = input + std::size_t(blockIdx.x) * amplitudes;
  auto* block = output + blockIdx.x;
  // Screened-out blocks (viable==0) still need the first pass for
  // valid/nonzero/input_energy; screened zero blocks (viable==2) skip
  // even that -- the screen already proved every component zero.
  if (viable && viable[blockIdx.x] == 2u) {
    if (!lane) {
      *block = {};
      block->valid = 1;
    }
    return;
  }
  RankedIndex local[kMaxSparse];
  for (auto& anchor : local) anchor = {0., kNoIndex};
  InputMoments sum{};
  sum.all_equal = 1;
  const float2 first = source[0];
  for (unsigned i = lane; i < amplitudes; i += kThreads) {
    const auto value = source[i];
    const double real = value.x, imaginary = value.y;
    if (!isfinite(real) || !isfinite(imaginary)) {
      sum.invalid = 1;
      continue;
    }
    // Numeric equality against the first amplitude (-0 == +0). This is
    // the exact Constant admission test; the packet stores first itself.
    if (!(value.x == first.x && value.y == first.y)) sum.all_equal = 0;
    const double energy = real * real + imaginary * imaginary;
    sum.real += real;
    sum.imaginary += imaginary;
    sum.energy += energy;
    if (energy > 0.) {
      ++sum.nonzero;
      keep_anchor(local, {energy, i});
    }
  }
  for (unsigned i = 0; i < kMaxSparse; ++i) top[lane][i] = local[i];
  moments[lane] = sum;
  __syncthreads();

  for (unsigned half = kThreads / 2; half; half /= 2) {
    if (lane < half) {
      merge_anchors(top[lane], top[lane + half]);
      const auto other = moments[lane + half];
      auto& current = moments[lane];
      current.energy += other.energy;
      current.real += other.real;
      current.imaginary += other.imaginary;
      current.invalid |= other.invalid;
      current.nonzero += other.nonzero;
      current.all_equal &= other.all_equal;
    }
    __syncthreads();
  }

  const auto full = moments[0];
  if (full.invalid || !full.nonzero) {
    if (!lane) {
      *block = {};
      block->valid = !full.invalid;
    }
    return;
  }
  if (viable && !viable[blockIdx.x]) {
    // Constant/sparse residuals cannot pass for this block (screen
    // proof); skip the second pass and report only the summary the
    // host needs to reach the phase-fit nomination.
    if (!lane) {
      *block = {};
      block->valid = 1;
      block->nonzero = full.nonzero;
      block->sparse.input_energy = full.energy;
    }
    return;
  }
  if (!lane) {
    // Exact constant blocks store the first amplitude itself, never a
    // rounded centroid; the mean remains only as the (inadmissible)
    // proposal value for non-constant blocks until Commit 3 removes it.
    centroid = full.all_equal ? first
                              : make_float2(float(full.real / amplitudes),
                                            float(full.imaginary / amplitudes));
  }
  __syncthreads();

  const auto count = full.nonzero < kMaxSparse ? full.nonzero : kMaxSparse;
  unsigned retained_here[kMaxSparse], retained_count = 0;
  for (unsigned i = 0; i < count; ++i) {
    const auto index = top[0][i].index;
    if (index % kThreads == lane) retained_here[retained_count++] = index;
  }
  const double cx = centroid.x, cy = centroid.y;
  Residuals error{};
  for (unsigned i = lane; i < amplitudes; i += kThreads) {
    const auto value = source[i];
    const double x = value.x, y = value.y;
    const double dx = x - cx, dy = y - cy;
    error.constant += dx * dx + dy * dy;
    if (full.nonzero > kMaxSparse) {
      bool kept = false;
      for (unsigned j = 0; j < retained_count; ++j) kept |= i == retained_here[j];
      if (!kept) error.sparse += x * x + y * y;
    }
  }
  residuals[lane] = error;
  __syncthreads();
  for (unsigned half = kThreads / 2; half; half /= 2) {
    if (lane < half) {
      residuals[lane].constant += residuals[lane + half].constant;
      residuals[lane].sparse += residuals[lane + half].sparse;
    }
    __syncthreads();
  }
  if (lane) return;

  *block = {};
  block->valid = 1;
  block->nonzero = full.nonzero;
  block->constant_exact = full.all_equal;
  block->constant = {{full.energy, double(amplitudes) * (cx * cx + cy * cy),
                      full.real * cx + full.imaginary * cy, full.real * cy - full.imaginary * cx,
                      residuals[0].constant}, centroid};
  auto& sparse = block->sparse;
  sparse.count = count;
  double kept = 0.;
  for (unsigned i = 0; i < count; ++i) {
    const auto rank = top[0][i];
    sparse.anchors[i] = {rank.index, source[rank.index]};
    kept += rank.energy;
    sparse.prefix_energy[i] = kept;
  }
  // Summing dropped anchors into the discarded tail avoids cancellation
  // from subtracting nearly equal squared norms for one or a few anchors.
  double tail = residuals[0].sparse;
  for (unsigned i = count; i > 0; --i) {
    sparse.prefix_residual[i - 1] = tail;
    tail += top[0][i - 1].energy;
  }
  sparse.input_energy = full.energy;
}

}  // namespace detail

inline void launch_sparse_constant(const float2* input, unsigned blocks, BlockProposals* output,
                                   hipStream_t stream, unsigned amplitudes,
                                   const unsigned* viable = nullptr) {
  if (!blocks) return;
  hipLaunchKernelGGL(detail::propose, dim3(blocks), dim3(detail::kThreads), 0, stream, input, output,
                     amplitudes, viable);
}

}  // namespace compq_template
