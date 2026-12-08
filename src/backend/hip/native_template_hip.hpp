#pragma once

#include "backend/hip/native_template_sparse.hpp"
#include "backend/hip/native_template_screen.hpp"
#include "compression/native_template_wire.hpp"

namespace compq_template {
namespace wire = compqsim::compression::template_wire;

struct Recipe {
  unsigned count;
  wire::PhaseTerm terms[2];
};

struct PhaseCandidate {
  Recipe shape;
  Moments quality;
};

struct Selection {
  wire::Kind kind;
  unsigned count, size;
  wire::Complex32 constant;
  wire::SparseEntry sparse[kMaxSparse];
  Recipe phase;
};

struct ReloadItem {
  const unsigned char* packet;
  unsigned size;
  float2* output;
};

namespace device {

constexpr unsigned kThreads = 128;
constexpr unsigned kByteValues = 256;

__device__ inline float2 multiply(float2 a, float2 b) {
  return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

using Tables = float2[2][2][kByteValues];

__device__ inline void generate_tables(const Recipe& recipe, Tables& tables) {
  for (unsigned work = threadIdx.x; work < recipe.count * 2u * kByteValues; work += blockDim.x) {
    const unsigned term = work / (2u * kByteValues);
    const unsigned high = (work / kByteValues) % 2u;
    auto bits = (work % kByteValues) << (8u * high);
    bits &= recipe.terms[term].rot_mask;
    float2 f = make_float2(1.f, 0.f);
    while (bits) {
      const unsigned bit = unsigned(__ffs(bits)) - 1u;
      const auto factor = recipe.terms[term].factors[bit];
      f = multiply(f, make_float2(factor.real, factor.imag));
      bits &= bits - 1u;
    }
    tables[term][high][work % kByteValues] = f;
  }
  __syncthreads();
}

__device__ inline float2 basis(const Recipe& recipe, const Tables& tables, unsigned term, unsigned i) {
  const auto& t = recipe.terms[term];
  if ((i & t.support_mask) != t.support_value) return make_float2(0.f, 0.f);
  return multiply(tables[term][0][i & 255u], tables[term][1][i >> 8u]);
}

__device__ inline float2 evaluate(const Recipe& recipe, const Tables& tables, unsigned i) {
  float2 q = make_float2(0.f, 0.f);
  for (unsigned j = 0; j < recipe.count; ++j) {
    const auto a = recipe.terms[j].coefficient;
    const float2 b = multiply(make_float2(a.real, a.imag), basis(recipe, tables, j, i));
    q.x += b.x;
    q.y += b.y;
  }
  return q;
}

struct Gram {
  double g0, g1, gr, gi, r0, i0, r1, i1;
};

__device__ inline Gram add(Gram a, Gram b) {
  return {a.g0 + b.g0, a.g1 + b.g1, a.gr + b.gr, a.gi + b.gi,
          a.r0 + b.r0, a.i0 + b.i0, a.r1 + b.r1, a.i1 + b.i1};
}

__device__ inline Moments add(Moments a, Moments b) {
  return {a.n + b.n, a.q + b.q, a.mr + b.mr, a.mi + b.mi, a.e + b.e};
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


__device__ inline bool simple_accepts(Moments m, double direction,
                                     double norm_lo, double norm_hi) {
  if (!(m.n > 0.) || !isfinite(m.n) || !isfinite(m.q) || !isfinite(m.mr) ||
      !isfinite(m.mi) || !isfinite(m.e)) return false;
  const double q = m.e == 0. && m.q > 0. ? m.n : m.q;
  return q > 0. && m.e / q <= direction && q >= norm_lo * m.n && q <= norm_hi * m.n;
}

template<bool Conditional = false>
static __global__ void fit(const float2* input, const Recipe* recipes, const unsigned* needed,
                           PhaseCandidate* output, const BlockProposals* proposals = nullptr,
                           double direction = 0., double norm_lo = 0., double norm_hi = 0.) {
  const unsigned block = blockIdx.x, lane = threadIdx.x;
  const auto& recipe = recipes[block];
  if constexpr (Conditional) {
    __shared__ bool compute;
    if (!lane) {
      const auto& row = proposals[block];
      compute = recipe.count && row.valid && row.nonzero &&
                !simple_accepts(row.constant.moments, direction, norm_lo, norm_hi);
      for (unsigned k = 1; compute && k <= row.sparse.count; ++k)
        compute = !simple_accepts(sparse_prefix(row.sparse, k), direction, norm_lo, norm_hi);
      if (!compute) output[block].shape.count = 0;
    }
    __syncthreads();
    if (!compute) return;
  } else if (!needed[block]) return;
  __shared__ Tables tables;
  __shared__ Gram rows[kThreads];
  __shared__ Moments moments[kThreads];
  __shared__ Recipe selected;
  generate_tables(recipe, tables);
  const auto* x = input + std::size_t(block) * kBlockComplex;
  Gram gram{};
  for (unsigned i = lane; i < kBlockComplex; i += kThreads) {
    const auto f0 = basis(recipe, tables, 0, i);
    const auto f1 = recipe.count == 2 ? basis(recipe, tables, 1, i) : make_float2(0.f, 0.f);
    const double a = f0.x, b = f0.y, c = f1.x, d = f1.y;
    const double u = x[i].x, v = x[i].y;
    gram = add(gram, {a*a + b*b, c*c + d*d, a*c + b*d, a*d - b*c,
                      a*u + b*v, a*v - b*u, c*u + d*v, c*v - d*u});
  }
  reduce(rows, gram);
  if (!lane) {
    selected = recipe;
    const auto g = rows[0];
    const double determinant = g.g0*g.g1 - g.gr*g.gr - g.gi*g.gi;
    if (recipe.count == 2 && determinant > 1e-10*g.g0*g.g1) {
      selected.terms[0].coefficient = {
          float((g.g1*g.r0 - g.gr*g.r1 + g.gi*g.i1)/determinant),
          float((g.g1*g.i0 - g.gr*g.i1 - g.gi*g.r1)/determinant)};
      selected.terms[1].coefficient = {
          float((g.g0*g.r1 - g.gr*g.r0 - g.gi*g.i0)/determinant),
          float((g.g0*g.i1 - g.gr*g.i0 + g.gi*g.r0)/determinant)};
    } else {
      // Duplicate local columns need only the first term. Every legal mask has support.
      selected.count = 1;
      selected.terms[0].coefficient = {float(g.r0/g.g0), float(g.i0/g.g0)};
    }
  }
  __syncthreads();
  Moments result{};
  for (unsigned i = lane; i < kBlockComplex; i += kThreads) {
    const float2 q = evaluate(selected, tables, i);
    const double a = x[i].x, b = x[i].y, c = q.x, d = q.y;
    result = add(result, {a*a + b*b, c*c + d*d, a*c + b*d, a*d - b*c,
                         (a-c)*(a-c) + (b-d)*(b-d)});
  }
  reduce(moments, result);
  if (!lane) output[block] = {selected, moments[0]};
}

static __global__ void pack(const Selection* selections, unsigned count, unsigned char* out,
                            unsigned stride, unsigned* faults) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || !selections[i].size) return;
  const auto& row = selections[i];
  auto* p = out + std::size_t(i) * stride;
  std::size_t stored = 0;
  switch (row.kind) {
    case wire::Kind::Constant: stored = wire::pack_constant(p, stride, kBlockComplex, row.constant); break;
    case wire::Kind::Sparse: stored = wire::pack_sparse(p, stride, kBlockComplex, row.sparse, row.count); break;
    case wire::Kind::Phase: stored = wire::pack_phase(p, stride, kBlockComplex, row.phase.terms, row.phase.count); break;
    default: break;
  }
  if (stored != row.size) atomicAdd(faults, 1u);
}

static __global__ void reload(const ReloadItem* items, unsigned* faults) {
  const auto& item = items[blockIdx.x];
  __shared__ wire::PacketView packet;
  __shared__ unsigned ok;
  __shared__ Recipe recipe;
  __shared__ Tables tables;
  __shared__ wire::Complex32 constant;
  __shared__ wire::SparseEntry sparse[kMaxSparse];
  if (!threadIdx.x) {
    ok = wire::parse_packet(item.packet, item.size, kBlockComplex, packet);
    if (!ok) atomicAdd(faults, 1u);
    else if (packet.kind == wire::Kind::Constant) constant = wire::read_constant(packet);
    else if (packet.kind == wire::Kind::Phase) {
      recipe.count = packet.count;
      for (unsigned j = 0; j < recipe.count; ++j) recipe.terms[j] = wire::read_phase(packet, j);
    } else {
      for (unsigned j = 0; j < packet.count; ++j) sparse[j] = wire::read_sparse(packet, j);
    }
  }
  __syncthreads();
  if (!ok) return;
  if (packet.kind == wire::Kind::Phase) generate_tables(recipe, tables);
  for (unsigned i = threadIdx.x; i < kBlockComplex; i += blockDim.x) {
    float2 q = make_float2(0.f, 0.f);
    if (packet.kind == wire::Kind::Phase) q = evaluate(recipe, tables, i);
    else if (packet.kind == wire::Kind::Constant) q = make_float2(constant.real, constant.imag);
    else {
      for (unsigned j = 0; j < packet.count; ++j)
        if (sparse[j].index == i) q = make_float2(sparse[j].value.real, sparse[j].value.imag);
    }
    item.output[i] = q;
  }
}

}  // namespace device
}  // namespace compq_template
