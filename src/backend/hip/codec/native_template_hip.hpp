#pragma once

#include "backend/hip/codec/native_template_screen.hpp"
#include "compression/native_template_wire.hpp"

namespace compq_template {
namespace wire = compqsim::compression::template_wire;

struct Recipe {
  unsigned count;
  wire::PhaseTerm terms[2];
};

struct Moments {
  double n, q, mr, mi, e;
};

struct PhaseCandidate {
  Recipe shape;
  Moments quality;
  unsigned exact;
};

struct Selection {
  wire::Kind kind;
  unsigned count, size;
  wire::Complex32 constant;
  wire::SparseEntry sparse[wire::kMaxSparseEntries];
  Recipe phase;
};

struct ReloadItem {
  const unsigned char* packet;
  unsigned size;
  compqsim::backend::hip::ComplexView output;
};

namespace device {

constexpr unsigned kThreads = 128;
constexpr unsigned kByteValues = 256;

__device__ inline float2 multiply(float2 a, float2 b) {
  return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

// Byte-sliced factor tables for up to 32 index bits (structure geometry
// caps at 27 bits, i.e. 4 slices); slices beyond the actual block width
// are never read by basis().
using Tables = float2[2][4][kByteValues];

__device__ inline unsigned byte_count(unsigned amplitudes) {
  unsigned bits = 0;
  while ((1u << bits) < amplitudes) ++bits;
  return (bits + 7u) / 8u;
}

__device__ inline void generate_tables(const Recipe& recipe, Tables& tables, unsigned bytes) {
  for (unsigned work = threadIdx.x; work < recipe.count * bytes * kByteValues; work += blockDim.x) {
    const unsigned term = work / (bytes * kByteValues);
    const unsigned high = (work / kByteValues) % bytes;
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

__device__ inline float2 basis(const Recipe& recipe, const Tables& tables, unsigned term, unsigned i,
                               unsigned bytes) {
  const auto& t = recipe.terms[term];
  if ((i & t.support_mask) != t.support_value) return make_float2(0.f, 0.f);
  float2 value = tables[term][0][i & 255u];
  if (bytes > 1u) value = multiply(value, tables[term][1][(i >> 8u) & 255u]);
  if (bytes > 2u) value = multiply(value, tables[term][2][(i >> 16u) & 255u]);
  if (bytes > 3u) value = multiply(value, tables[term][3][(i >> 24u) & 255u]);
  return value;
}

__device__ inline float2 evaluate(const Recipe& recipe, const Tables& tables, unsigned i,
                                  unsigned bytes) {
  float2 q = make_float2(0.f, 0.f);
  for (unsigned j = 0; j < recipe.count; ++j) {
    const auto a = recipe.terms[j].coefficient;
    const float2 b = multiply(make_float2(a.real, a.imag), basis(recipe, tables, j, i, bytes));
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


static __global__ void fit(const float2* input, const Recipe* recipes, const unsigned* needed,
                           PhaseCandidate* output, unsigned amplitudes) {
  const unsigned block = blockIdx.x, lane = threadIdx.x;
  if (!needed[block]) return;
  const auto& recipe = recipes[block];
  const unsigned bytes = byte_count(amplitudes);
  __shared__ Tables tables;
  __shared__ Gram rows[kThreads];
  __shared__ Moments moments[kThreads];
  __shared__ Recipe selected;
  __shared__ unsigned any_mismatch;
  if (!lane) any_mismatch = 0;
  __syncthreads();
  generate_tables(recipe, tables, bytes);
  const auto* x = input + std::size_t(block) * amplitudes;
  Gram gram{};
  for (unsigned i = lane; i < amplitudes; i += kThreads) {
    const auto f0 = basis(recipe, tables, 0, i, bytes);
    const auto f1 = recipe.count == 2 ? basis(recipe, tables, 1, i, bytes) : make_float2(0.f, 0.f);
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
  for (unsigned i = lane; i < amplitudes; i += kThreads) {
    const float2 q = evaluate(selected, tables, i, bytes);
    const double a = x[i].x, b = x[i].y, c = q.x, d = q.y;
    result = add(result, {a*a + b*b, c*c + d*d, a*c + b*d, a*d - b*c,
                         (a-c)*(a-c) + (b-d)*(b-d)});
    // Exact admission: the decoder evaluates through this same FP32
    // path, so per-component numeric equality here proves the packet
    // reconstructs the input exactly (no tolerance).
    if (q.x != x[i].x || q.y != x[i].y) atomicOr(&any_mismatch, 1u);
  }
  reduce(moments, result);
  if (!lane) output[block] = {selected, moments[0], any_mismatch == 0u ? 1u : 0u};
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
    case wire::Kind::Phase: stored = wire::pack_phase(p, stride, amplitudes, row.phase.terms, row.phase.count); break;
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
static __global__ void reload(const ReloadItem* items, unsigned* faults, unsigned amplitudes) {
  const auto& item = items[blockIdx.x];
  __shared__ wire::PacketView packet;
  __shared__ unsigned ok;
  __shared__ Recipe recipe;
  __shared__ Tables tables;
  __shared__ wire::Complex32 constant;
  __shared__ wire::SparseEntry sparse[wire::kMaxSparseEntries];
  if (!threadIdx.x) {
    ok = wire::parse_packet(item.packet, item.size, amplitudes, packet);
    if (!ok) {
      if (blockIdx.y == 0) atomicAdd(faults, 1u);
    }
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
  if (packet.kind == wire::Kind::Phase) generate_tables(recipe, tables, bytes);
  for (unsigned i = begin + threadIdx.x; i < begin + span; i += blockDim.x) {
    float2 q = make_float2(0.f, 0.f);
    if (packet.kind == wire::Kind::Phase) q = evaluate(recipe, tables, i, bytes);
    else q = make_float2(constant.real, constant.imag);
    compqsim::backend::hip::store<Layout>(item.output, i, q);
  }
}

}  // namespace device
}  // namespace compq_template
