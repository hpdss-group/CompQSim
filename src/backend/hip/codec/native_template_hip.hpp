#pragma once

#include "backend/hip/codec/engine/batch_backend.hpp"
#include "backend/hip/codec/native_template_screen.hpp"
#include "compression/block_format.hpp"
#include "compression/native_template_wire.hpp"

namespace compq_template {
namespace wire = compqsim::compression::template_wire;

struct ProductCandidate {
  wire::ProductTerm shape;
  unsigned exact;
  unsigned valid;
  double n, o, d_re, d_im, e;
  unsigned nonfinite;
};

struct Selection {
  wire::Kind kind;
  unsigned count, size;
  wire::Complex32 constant;
  wire::SparseEntry sparse[wire::kMaxSparseEntries];
  wire::ProductTerm product;
  unsigned lossy_product;
};

struct ReloadItem {
  const unsigned char* packet;
  unsigned size;
  unsigned representation;  // compression::Representation as unsigned
  compqsim::backend::hip::ComplexView output;
};

inline constexpr std::size_t kTemplateBatchPackets =
    compqsim::backend::hip::native_codec::detail::batch_max_packets;

struct TemplateBatch {
  ReloadItem items[kTemplateBatchPackets];
};
static_assert(sizeof(TemplateBatch) <= 4096, "template batch exceeds kernel parameter budget");

namespace device {

constexpr unsigned kThreads = 128;
constexpr unsigned kByteValues = 256;

__device__ inline float2 multiply(float2 a, float2 b) {
  return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

// Byte-sliced factor tables for up to 32 index bits (structure geometry
// caps at 28 bits, i.e. 4 slices); slices beyond the actual block width
// are never read by basis().
using Tables = float2[4][kByteValues];

__device__ inline unsigned byte_count(unsigned amplitudes) {
  unsigned bits = 0;
  while ((1u << bits) < amplitudes) ++bits;
  return (bits + 7u) / 8u;
}

// Slice h covers index bits [8h, 8h+8). The pivot xor is applied before
// restricting to this slice's free bits, so bits outside the slice never
// leak a factor into this table entry.
__device__ inline void generate_tables(const wire::ProductTerm& term, Tables& tables,
                                       unsigned bytes, unsigned free_mask) {
  for (unsigned work = threadIdx.x; work < bytes * kByteValues; work += blockDim.x) {
    const unsigned high = work / kByteValues;
    const unsigned shift = 8u * high;
    const unsigned slice = (0xffu << shift) & free_mask;
    unsigned bits = ((work % kByteValues) << shift ^ term.pivot_mask) & slice;
    float2 f = make_float2(1.f, 0.f);
    while (bits) {
      const unsigned bit = unsigned(__ffs(bits)) - 1u;
      const auto factor = term.factors[bit];
      f = multiply(f, make_float2(factor.real, factor.imag));
      bits &= bits - 1u;
    }
    tables[high][work % kByteValues] = f;
  }
  __syncthreads();
}

__device__ inline float2 basis(const wire::ProductTerm& term, const Tables& tables, unsigned i,
                               unsigned bytes) {
  if ((i & term.support_mask) != term.support_value) return make_float2(0.f, 0.f);
  float2 value = tables[0][i & 255u];
  if (bytes > 1u) value = multiply(value, tables[1][(i >> 8u) & 255u]);
  if (bytes > 2u) value = multiply(value, tables[2][(i >> 16u) & 255u]);
  if (bytes > 3u) value = multiply(value, tables[3][(i >> 24u) & 255u]);
  return value;
}

__device__ inline float2 evaluate(const wire::ProductTerm& term, const Tables& tables, unsigned i,
                                  unsigned bytes) {
  const float2 c = make_float2(term.coefficient.real, term.coefficient.imag);
  return multiply(c, basis(term, tables, i, bytes));
}

struct FitAcc {
  double g, hre, him;
  double n, o, dre, dim, e;
  unsigned nonfinite, mismatch;
};

__device__ inline FitAcc add(FitAcc a, FitAcc b) {
  return {a.g + b.g, a.hre + b.hre, a.him + b.him,
          a.n + b.n, a.o + b.o, a.dre + b.dre, a.dim + b.dim, a.e + b.e,
          a.nonfinite + b.nonfinite, a.mismatch | b.mismatch};
}

template<class T>
__device__ inline void reduce(T* lanes, T local) {
  lanes[threadIdx.x] = local;
  __syncthreads();
  for (unsigned offset = kThreads / 2; offset; offset /= 2) {
    if (threadIdx.x < offset) lanes[threadIdx.x] = add(lanes[threadIdx.x], lanes[threadIdx.x + offset]);
    __syncthreads();
  }
}

__device__ inline unsigned free_mask_of(const wire::ProductTerm& term, unsigned amplitudes) {
  return (amplitudes - 1u) & ~term.support_mask;
}

// Single-product least-squares fit: pass 1 solves the scalar coefficient
// in FP64 from the FP32-decoded-order basis values; pass 2 re-evaluates
// with the written coefficient through the same evaluate() the decoder
// uses and directly reduces the error moments and the exact mismatch.
static __global__ void fit(const float2* input, const wire::ProductTerm* terms, const unsigned* needed,
                           ProductCandidate* output, unsigned amplitudes) {
  const unsigned block = blockIdx.x, lane = threadIdx.x;
  if (!needed[block]) return;
  const wire::ProductTerm term = terms[block];
  const unsigned bytes = byte_count(amplitudes);
  const unsigned free_mask = free_mask_of(term, amplitudes);
  __shared__ Tables tables;
  __shared__ FitAcc rows[kThreads];
  __shared__ wire::ProductTerm selected;
  __shared__ unsigned solvable;
  generate_tables(term, tables, bytes, free_mask);
  const auto* x = input + std::size_t(block) * amplitudes;
  FitAcc acc{};
  for (unsigned i = lane; i < amplitudes; i += kThreads) {
    const float2 u = basis(term, tables, i, bytes);
    const double a = u.x, b = u.y;
    const double xr = x[i].x, xi = x[i].y;
    acc.g += a * a + b * b;
    acc.hre += a * xr + b * xi;
    acc.him += a * xi - b * xr;
  }
  reduce(rows, acc);
  if (!lane) {
    selected = term;
    const FitAcc total = rows[0];
    const float cr = float(total.hre / total.g);
    const float ci = float(total.him / total.g);
    solvable = total.g > 0.0 && isfinite(total.g) && isfinite(total.hre) && isfinite(total.him) &&
               isfinite(cr) && isfinite(ci) ? 1u : 0u;
    selected.coefficient = {cr, ci};
  }
  __syncthreads();
  if (!solvable) {
    if (!lane) output[block] = {};
    return;
  }
  FitAcc moments{};
  for (unsigned i = lane; i < amplitudes; i += kThreads) {
    const float2 q = evaluate(selected, tables, i, bytes);
    const double xr = x[i].x, xi = x[i].y;
    const double qr = q.x, qi = q.y;
    if (q.x != x[i].x || q.y != x[i].y) moments.mismatch = 1;
    if (!isfinite(qr) || !isfinite(qi) || !isfinite(xr) || !isfinite(xi)) moments.nonfinite += 1;
    const double dr = qr - xr, di = qi - xi;
    moments.n += xr * xr + xi * xi;
    moments.o += qr * qr + qi * qi;
    moments.dre += xr * qr + xi * qi;
    moments.dim += xr * qi - xi * qr;
    moments.e += dr * dr + di * di;
  }
  reduce(rows, moments);
  if (!lane) {
    const FitAcc total = rows[0];
    output[block] = {selected,
                     (solvable && total.mismatch == 0 && total.nonfinite == 0) ? 1u : 0u,
                     solvable,
                     total.n, total.o, total.dre, total.dim, total.e,
                     total.nonfinite};
  }
}

struct Alpha {
  double re, im;
};

struct ResidualOut {
  double residual;
  double ov_re, ov_im;
  unsigned nonfinite;
};

struct ResidualAcc {
  double residual, ov_re, ov_im;
  unsigned nonfinite;
};

__device__ inline ResidualAcc add(ResidualAcc a, ResidualAcc b) {
  return {a.residual + b.residual, a.ov_re + b.ov_re, a.ov_im + b.ov_im,
          a.nonfinite + b.nonfinite};
}

// Pass 3 (selected lossy products only): direct FP64 reduction of
// r = y - alpha*x with alpha = D/N read from the pass-2 moments. The
// masked Selection rows already on device carry each term and flag.
static __global__ void product_residual(const float2* input, const Selection* selections,
                                        const Alpha* alphas, ResidualOut* output,
                                        unsigned amplitudes) {
  const unsigned block = blockIdx.x, lane = threadIdx.x;
  const Selection& row = selections[block];
  if (!row.size || row.kind != wire::Kind::Product || !row.lossy_product) return;
  const unsigned bytes = byte_count(amplitudes);
  const unsigned free_mask = free_mask_of(row.product, amplitudes);
  __shared__ Tables tables;
  __shared__ ResidualAcc rows[kThreads];
  generate_tables(row.product, tables, bytes, free_mask);
  const double ar = alphas[block].re, ai = alphas[block].im;
  const auto* x = input + std::size_t(block) * amplitudes;
  ResidualAcc acc{};
  for (unsigned i = lane; i < amplitudes; i += kThreads) {
    const float2 q = evaluate(row.product, tables, i, bytes);
    const double xr = x[i].x, xi = x[i].y;
    const double rr = double(q.x) - (ar * xr - ai * xi);
    const double ri = double(q.y) - (ar * xi + ai * xr);
    if (!isfinite(rr) || !isfinite(ri) || !isfinite(q.x) || !isfinite(q.y)) acc.nonfinite += 1;
    acc.residual += rr * rr + ri * ri;
    acc.ov_re += xr * rr + xi * ri;
    acc.ov_im += xr * ri - xi * rr;
  }
  reduce(rows, acc);
  if (!lane) {
    const ResidualAcc total = rows[0];
    output[block] = {total.residual, total.ov_re, total.ov_im, total.nonfinite};
  }
}

static __global__ void pack(const Selection* selections, unsigned count, unsigned char* out,
                            unsigned stride, unsigned* faults, unsigned amplitudes) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || !selections[i].size) return;
  const auto& row = selections[i];
  auto* p = out + std::size_t(i) * stride;
  std::size_t stored = 0;
  switch (row.kind) {
    case wire::Kind::Constant: stored = wire::pack_constant(p, stride, amplitudes, row.constant); break;
    case wire::Kind::Sparse: stored = wire::pack_sparse(p, stride, amplitudes, row.sparse, row.count); break;
    case wire::Kind::Product: stored = wire::pack_product(p, stride, amplitudes, row.product); break;
    default: break;
  }
  if (stored != row.size) atomicAdd(faults, 1u);
}

// Collect the complete nonzero set of every selected Sparse slot, in
// ascending index order, directly into its Selection row. Runs only
// for slots the caller has already chosen (common scan counted the
// nonzeros; exactness is the count bound plus this complete sweep).
static __global__ void collect_sparse(const float2* input, Selection* selections,
                                      unsigned amplitudes, unsigned* faults) {
  const unsigned block = blockIdx.x;
  Selection& row = selections[block];
  if (row.kind != wire::Kind::Sparse || !row.size) return;
  __shared__ wire::SparseEntry entries[wire::kMaxSparseEntries];
  __shared__ unsigned count;
  __shared__ unsigned overflow;
  if (!threadIdx.x) {
    count = 0;
    overflow = 0;
  }
  __syncthreads();
  const auto* source = input + std::size_t(block) * amplitudes;
  for (unsigned i = threadIdx.x; i < amplitudes; i += blockDim.x) {
    const float2 value = source[i];
    if (value.x != 0.f || value.y != 0.f) {
      const unsigned at = atomicAdd(&count, 1u);
      if (at < wire::kMaxSparseEntries) {
        entries[at] = {i, {value.x, value.y}};
      } else {
        atomicOr(&overflow, 1u);
      }
    }
  }
  __syncthreads();
  if (!threadIdx.x) {
    if (overflow || count != row.count) {
      atomicAdd(faults, 1u);
      return;
    }
    for (unsigned a = 1; a < count; ++a) {
      const auto entry = entries[a];
      unsigned b = a;
      while (b && entries[b - 1].index > entry.index) {
        entries[b] = entries[b - 1];
        --b;
      }
      entries[b] = entry;
    }
    for (unsigned j = 0; j < count; ++j) row.sparse[j] = entries[j];
  }
}

template<unsigned kReloadTiles, compqsim::WorkspaceLayout Layout>
static __global__ void reload(TemplateBatch batch, unsigned* reported, unsigned amplitudes) {
  const auto& item = batch.items[blockIdx.x];
  __shared__ wire::PacketView packet;
  __shared__ unsigned ok;
  __shared__ wire::ProductTerm term;
  __shared__ Tables tables;
  __shared__ wire::Complex32 constant;
  __shared__ wire::SparseEntry sparse[wire::kMaxSparseEntries];
  if (!threadIdx.x) {
    ok = wire::parse_packet(item.packet, item.size, amplitudes, packet) ? 1u : 0u;
    if (ok) {
      const auto rep = static_cast<compqsim::compression::Representation>(item.representation);
      if (rep == compqsim::compression::Representation::kLossyProduct) {
        ok = packet.kind == wire::Kind::Product ? 1u : 0u;
      } else if (rep == compqsim::compression::Representation::kStructural) {
        ok = (packet.kind == wire::Kind::Constant || packet.kind == wire::Kind::Sparse ||
              packet.kind == wire::Kind::Product) ? 1u : 0u;
      } else {
        ok = 0;
      }
    }
    if (!ok) {
      if (blockIdx.y == 0) atomicAdd(&reported[blockIdx.x], 1u);
    } else if (packet.kind == wire::Kind::Constant) {
      constant = wire::read_constant(packet);
    } else if (packet.kind == wire::Kind::Product) {
      term = wire::read_product(packet);
    } else {
      for (unsigned j = 0; j < packet.count; ++j) sparse[j] = wire::read_sparse(packet, j);
    }
  }
  __syncthreads();
  if (!ok) return;
  const unsigned span = amplitudes / kReloadTiles;
  const unsigned begin = blockIdx.y * span;
  const unsigned bytes = byte_count(amplitudes);
  if (packet.kind == wire::Kind::Sparse) {
    for (unsigned i = begin + threadIdx.x; i < begin + span; i += blockDim.x)
      compqsim::backend::hip::store<Layout>(item.output, i, make_float2(0.f, 0.f));
    __syncthreads();
    if (threadIdx.x < packet.count) {
      const auto entry = sparse[threadIdx.x];
      if (entry.index >= begin && entry.index < begin + span)
        compqsim::backend::hip::store<Layout>(item.output, entry.index, make_float2(entry.value.real, entry.value.imag));
    }
    return;
  }
  if (packet.kind == wire::Kind::Product)
    generate_tables(term, tables, bytes, free_mask_of(term, amplitudes));
  for (unsigned i = begin + threadIdx.x; i < begin + span; i += blockDim.x) {
    float2 q = make_float2(0.f, 0.f);
    if (packet.kind == wire::Kind::Product) q = evaluate(term, tables, i, bytes);
    else q = make_float2(constant.real, constant.imag);
    compqsim::backend::hip::store<Layout>(item.output, i, q);
  }
}

}  // namespace device
}  // namespace compq_template
