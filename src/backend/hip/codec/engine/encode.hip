#include "batch_backend.hpp"
#include "preview_moments.hpp"
#include "dither_grid.hpp"
#include "rate_probe.hpp"
#include "full_chunk_encode.hpp"

#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <sys/random.h>

namespace compqsim::backend::hip::native_codec::detail {

// The proof assumes independent uniform bytes at this entropy boundary.
// Linux supplies bytes from its initialized kernel CSPRNG.
static void read_dither_entropy(void* output, std::size_t size) {
  auto* cursor = static_cast<unsigned char*>(output);
  while (size) {
    const auto result = ::getrandom(cursor, size, 0);
    if (result < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "dither getrandom");
    }
    if (result == 0) throw std::runtime_error("dither getrandom returned no bytes");
    const auto read = static_cast<std::size_t>(result);
    cursor += read;
    size -= read;
  }
}

static void draw_dither_keys(std::uint32_t (&keys)[2]) {
  constexpr std::uint32_t p = 0x7fffffffu;
  read_dither_entropy(keys, sizeof(keys));
  for (auto& key : keys) {
    key &= p;
    while (key == p) {
      read_dither_entropy(&key, sizeof(key));
      key &= p;
    }
  }
}

namespace {

constexpr unsigned kDitherScanTiles = 16;
constexpr unsigned kDitherScanThreads = 256;
constexpr unsigned kDitherPacketBytes = batch_preview_values * sizeof(float);
static_assert(batch_preview_values % (2 * kDitherScanTiles) == 0);
static_assert(kDitherPacketBytes % CS == 0 && kDitherPacketBytes >= kDitherScanTiles * sizeof(unsigned));
static_assert(kDitherScanTiles == 16);

__global__ void scan_dither_tiles(const float* input, std::size_t input_stride,
                                   unsigned char* scratch) {
  constexpr unsigned pairs_per_tile = batch_preview_values / (2 * kDitherScanTiles);
  // Consecutive workgroups scan adjacent tiles of the same packet.
  const unsigned packet = blockIdx.y, tile = blockIdx.x;
  const unsigned first = pairs_per_tile * tile;
  const auto* slot = reinterpret_cast<const unsigned char*>(input) + packet * input_stride;
  const auto* aligned = static_cast<const float*>(__builtin_assume_aligned(slot, alignof(float2)));
  unsigned flags = 0;
  for (unsigned pair = first + threadIdx.x; pair < first + pairs_per_tile; pair += blockDim.x) {
    float2 value;
    __builtin_memcpy(&value, aligned + 2 * pair, sizeof(value));
    flags |= (value.x == 0.f ? 1u : 4u) | (value.y == 0.f ? 2u : 8u);
  }
  __shared__ unsigned waves[kDitherScanThreads / 32];
  flags = unsigned(__ballot(flags & 1u) != 0) | (unsigned(__ballot(flags & 2u) != 0) << 1) |
          (unsigned(__ballot(flags & 4u) != 0) << 2) | (unsigned(__ballot(flags & 8u) != 0) << 3);
  if (threadIdx.x % warpSize == 0) waves[threadIdx.x / warpSize] = flags;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned wave = 1; wave < blockDim.x / warpSize; ++wave) flags |= waves[wave];
    reinterpret_cast<unsigned*>(scratch + packet * input_stride)[tile] = flags;
  }
}

// The block selecting a predictor also publishes its packet header.
// Each subgroup reduces the same tile flags, with no cross-block dependency.
struct DitherScan {
  const unsigned char* scratch;
  unsigned char* packets;
  std::size_t packet_stride;
  unsigned a, b;
  std::uint64_t support;
};

__device__ inline DGrid prepare_dither_header(DitherScan scan, std::size_t input_stride) {
  const unsigned packet = blockIdx.x;
  unsigned flags;
  if (scan.support) {
    flags = unsigned(scan.support >> (4 * packet)) & 15u;
  } else {
    const auto* partial = reinterpret_cast<const unsigned*>(scan.scratch + packet * input_stride);
    flags = partial[threadIdx.x % kDitherScanTiles];
    for (unsigned d = kDitherScanTiles / 2; d; d >>= 1)
      flags |= __shfl_xor(flags, d, kDitherScanTiles);
  }
  const bool any_zero_even = flags & 1u, any_zero_odd = flags & 2u;
  const bool any_active_even = flags & 4u, any_active_odd = flags & 8u;
  const unsigned zero_mode = !any_zero_even && !any_active_odd ? dgrid_odd_zero :
      !any_zero_odd && !any_active_even ? dgrid_even_zero :
      any_zero_even || any_zero_odd ? dgrid_mixed : 0u;
  const unsigned origin = dgrid_mod(static_cast<unsigned long long>(scan.a) *
                                    (packet * batch_preview_values) + scan.b);
  if (!threadIdx.x) {
    auto* dst = reinterpret_cast<unsigned*>(scan.packets + packet * scan.packet_stride);
    dst[0] = dgrid_on | zero_mode | kDitherPacketBytes;
    dst[1] = scan.a;
    dst[3] = origin;
  }
  return {scan.a, origin, true, zero_mode == dgrid_mixed,
          zero_mode & (dgrid_odd_zero | dgrid_even_zero)};
}

struct RicePair {
  unsigned re, im;
  bool valid;
};

struct RiceCoefficient { int re, im; };

__device__ inline unsigned rice_partner_anchor(unsigned pair, unsigned bit) {
  const auto low = (1u << bit) - 1;
  return ((pair & ~low) << 1) | (pair & low);
}

__device__ inline bool rice_is_pair(RicePair a, RicePair b) {
  return max(max(a.re, a.im), max(b.re, b.im)) < batch_escape;
}

__device__ inline RicePair rice_complex_word(const unsigned* labels, unsigned complex) {
  return {labels[2 * complex], labels[2 * complex + 1], true};
}

__device__ RicePair rice_pair_residual(RicePair a, RicePair b, RiceCoefficient model) {
  if (!rice_is_pair(a, b)) return b;
  const int ar = rice_signed(a.re), ai = rice_signed(a.im);
  const int re = rice_signed(b.re) - rice_predict_round(model.re * ar - model.im * ai);
  const int im = rice_signed(b.im) - rice_predict_round(model.re * ai + model.im * ar);
  const auto rz = dgrid_zz(re), iz = dgrid_zz(im);
  return {rz, iz, max(rz, iz) < batch_escape};
}

__device__ inline int rice_coefficient(double dot, double scale) {
  return int(fmin(127., fmax(-127., rint(dot * scale))));
}

__device__ RiceCoefficient rice_fit_pair(RicePair a, RicePair b, bool train, unsigned lane) {
  long long norm = 0, re = 0, im = 0;
  if (train && rice_is_pair(a, b)) {
    const long long ar = rice_signed(a.re), ai = rice_signed(a.im);
    const long long br = rice_signed(b.re), bi = rice_signed(b.im);
    norm = ar * ar + ai * ai;
    re = ar * br + ai * bi;
    im = ar * bi - ai * br;
  }
  // Only even lanes train the model. XOR distances down to 2
  // reduce the 16 training pairs without mixing in validation lanes.
  for (int d = 16; d >= 2; d >>= 1) {
    norm += __shfl_xor(norm, d, 32);
    re += __shfl_xor(re, d, 32);
    im += __shfl_xor(im, d, 32);
  }
  int cre = 0, cim = 0;
  if (lane == 0 && norm > 0) {
    const auto gain = 32.0 / double(norm);
    cre = rice_coefficient(double(re), gain);
    cim = rice_coefficient(double(im), gain);
  }
  return {__shfl(cre, 0, 32), __shfl(cim, 0, 32)};
}

// The block nomination reads only four groups of eight pairs per candidate
// bit. Match the FP32 QABS expression before fitting; an escape is ineligible.
__device__ unsigned rice_qabs_sample(float input, float inv_step, float step, float bound) {
  const float scaled = input * inv_step;
  // The model ignores escaped pairs. This check keeps cast-to-int in range.
  if (!(fabsf(scaled) < float(1u << 22))) return batch_escape;
  const int bin = int(roundf(scaled));
  if (bin >= (1 << 22) || bin <= -(1 << 22) || fabsf(input - bin * step) > bound)
    return batch_escape;
  return dgrid_zz(bin);
}

__global__ void rice_nominate(const float* input, std::size_t stride, float bound,
                              int* models, RateInputWindow direct,
                              DitherScan scan = {}) {
  const auto dg = scan.packets ? prepare_dither_header(scan, stride) : DGrid{};
  if (!models) return;  // Header only for dithered batches without prediction.
  const unsigned lane = threadIdx.x & 31u;
  const unsigned bit = threadIdx.x / 32;
  const unsigned group = 16 + 64 * (lane / 8);
  const unsigned pair = ((lane & 7u) * 13 + group) & 127u;
  const auto anchor = rice_partner_anchor(pair, bit);
  const auto partner = anchor | (1u << bit);
  const auto* values = direct.blocks[blockIdx.x] ? direct.blocks[blockIdx.x] :
      reinterpret_cast<const float*>(reinterpret_cast<const byte*>(input) + blockIdx.x * stride);
  const auto* data = values + group * batch_rice_group;
  const float step = 2 * bound;
  const float inverse = 0.5f / bound;
  const auto word = [&](unsigned j) {
    return dg.on ? dgrid_word(data[j], step, dg, group * batch_rice_group + j)
                 : rice_qabs_sample(data[j], inverse, step, bound);
  };
  const RicePair a{word(2*anchor),word(2*anchor+1),true};
  const RicePair b{word(2*partner),word(2*partner+1),true};
  const auto model = rice_fit_pair(a, b, !(lane & 1u), lane);
  // Each score changes by at most the L1 norm of the rounded prediction.
  // The sum over 16 held-out pairs is bounded by 16*2*254*2^22/32.
  static_assert(16LL * 2 * 254 * (1 << 22) / 32 < (1LL << 31));
  int gain = 0;
  if ((lane & 1u) && rice_is_pair(a, b)) {
    const auto residual = rice_pair_residual(a, b, model);
    gain = abs(rice_signed(b.re)) + abs(rice_signed(b.im)) -
           abs(rice_signed(residual.re)) - abs(rice_signed(residual.im));
  }
  // Pool only odd lanes, which hold the validation scores.
  for (int d = 16; d >= 2; d >>= 1) gain += __shfl_xor(gain, d, 32);
  __shared__ int scores[8];
  if (lane == 1) scores[bit] = gain;
  __syncthreads();
  if (!threadIdx.x) {
    int best = 0;
    unsigned selected = batch_rice_no_prediction;
    for (unsigned i = 0; i < 8; ++i) {
      if (scores[i] > best) {
        best = scores[i];
        selected = i;
      }
    }
    models[blockIdx.x] = selected;
  }
}

__device__ bool rice_group_model(const unsigned* words, unsigned lane, unsigned bit, unsigned k,
                                 RiceCoefficient& model) {
  // Three 16-lane groups compute norm, real dot and imaginary dot in
  // parallel. Each reads the same eight training pairs, real terms
  // first and imaginary terms second. Lanes 48..63 validate the fit.
  const unsigned sample = lane < 48 ? 7 + 17 * (lane & 7u) : 11 + 16 * (lane & 7u);
  const unsigned anchor = rice_partner_anchor(sample, bit);
  const auto a = rice_complex_word(words, anchor);
  const auto b = rice_complex_word(words, anchor | (1u << bit));
  const bool imag = (lane & 8u) != 0;
  const bool cross = (lane & 32u) != 0;
  const int x = rice_signed(imag ? a.im : a.re);
  const int y = lane < 16 ? x : rice_signed(imag != cross ? b.im : b.re);
  // Each signed label has magnitude <= 2^22. The 16 products and
  // every partial sum fit exactly in binary64 (magnitude <= 2^48).
  static_assert(batch_escape == (1u << 23));
  // Division is unchanged. Each dot has 16 signed products.
  // When both components fit the bound the reduction needs one register.
  static_assert(16LL * 11584 * 11584 < (1LL << 31));
  const bool use = lane < 48 && rice_is_pair(a, b);
  double dot;
  if (!__ballot(use && max(abs(x), abs(y)) > 11584)) {
    const int term = use ? x * y : 0;
    dot = double(rice_row_sum(cross && imag ? -term : term));
  } else {
    const double product = use ? double(x) * double(y) : 0.;
    dot = cross && imag ? -product : product;
    for (int d = 8; d; d >>= 1) dot += __shfl_xor(dot, d, 16);
  }
  const double norm = __shfl(dot, 0, 64);
  int coefficient = 0;
  if (norm > 0) {
    const auto gain = 32.0 / double(norm);
    coefficient = rice_coefficient(dot, gain);
  }
#if COMPQSIM_NATIVE_WAVE64 && __has_builtin(__builtin_amdgcn_readlane)
  model = {int(__builtin_amdgcn_readlane(coefficient, 16)),
           int(__builtin_amdgcn_readlane(coefficient, 32))};
#else
  model = {__shfl(coefficient, 16, 64), __shfl(coefficient, 32, 64)};
#endif
  // The last 16 lanes already hold two copies of each validation
  // pair. Evaluate real and imaginary quotient differences concurrently.
  int saved = 0;
  if (lane >= 48 && rice_is_pair(a, b)) {
    const unsigned target = imag ? b.im : b.re;
    const int other = rice_signed(imag ? a.re : a.im);
    const int prediction = model.re * x + (imag ? model.im : -model.im) * other;
    const auto residual = dgrid_zz(rice_signed(target) - rice_predict_round(prediction));
    saved = int(target >> k) - int(residual >> k);
  }
  saved = rice_row_sum(saved);
#if COMPQSIM_NATIVE_WAVE64 && __has_builtin(__builtin_amdgcn_readlane)
  return int(__builtin_amdgcn_readlane(saved, 48)) >= 2;
#else
  return __shfl(saved, 48, 64) >= 2;
#endif
}

// At the center k the 512 quotients sum to < 1024. Even at k=22
// the remainder and unary fields together occupy at most 1600 bytes.
// The selected code cannot be longer. Escapes are written off-chip.
constexpr unsigned kRiceBodyBytes = 1600;
constexpr unsigned kQuoteBytes = TPB * sizeof(unsigned);
static_assert(batch_rice_groups * (kRiceBodyBytes + 6*batch_rice_group + 6) < (1u << 16));
static_assert(batch_rice_groups * kRiceBodyBytes <= CS);

struct RicePlan {
  unsigned k, escapes, unary, wire_offset, scratch_offset;
  unsigned model_bit;
  RiceCoefficient model;
};

// Each octet OR holds one flag per bit plane. Equal adjacent bitmap
// bytes have identical flags in all eight columns, regardless of the
// fixed bit permutation inside a byte. Count changes without transposing.
__device__ inline unsigned octet_or(unsigned x) {
#if COMPQSIM_NATIVE_WAVE64 && __has_builtin(__builtin_amdgcn_mov_dpp)
  x |= __builtin_amdgcn_mov_dpp(x, 0xb1, 15, 15, false);
  x |= __builtin_amdgcn_mov_dpp(x, 0x4e, 15, 15, false);
  x |= __builtin_amdgcn_mov_dpp(x, 0x141, 15, 15, false);
#else
  for (unsigned delta = 1; delta < 8; delta <<= 1) x |= __shfl_xor(x, delta, 8);
#endif
  return x;
}

__device__ inline void stock_changes(unsigned* bitmap, unsigned* wave_bytes, unsigned word) {
  const unsigned tid = threadIdx.x;
  // The first row follows the last row of the next higher bit plane.
  // Shifting also supplies the initial zero at the top plane.
  const unsigned prior = bitmap[(tid - 8) & (TPB - 1)] >> unsigned(tid < 8);
  const auto changes = octet_or(word ^ prior);
  // Each octet owns eight identical copies. Retire the reads of the
  // previous row before reusing the primary masks in place.
  __syncthreads();
  bitmap[tid] = changes;
  const unsigned total = rice_wave_sum(__popc(word) + (tid & 7 ? 0u : __popc(changes)));
  if (!(tid & 63)) wave_bytes[tid / 64] = total;
}

// At the second level there are eight rows per plane; at the last, one.
__device__ inline unsigned finish_stock(const unsigned* layer, const unsigned* wave_bytes) {
  const unsigned lane = threadIdx.x;
  const unsigned word = layer[8 * lane + (lane & 7)];
  const unsigned prior = __shfl(word, (lane - 8) & 63, 64) >> unsigned(lane < 8);
  const auto changes = octet_or(word ^ prior);
  unsigned last = changes ^ (changes >> 1);
  for (int delta = 8; delta < 64; delta <<= 1) last |= __shfl_xor(last, delta, 64);
  const unsigned subtotal = lane < 8 ? wave_bytes[lane] : 0;
  const unsigned upper = (lane & 7 ? 0u : __popc(changes)) + (lane ? 0u : __popc(last));
  const auto total = rice_wave_sum(subtotal + upper);
  return total ? min(unsigned(CS), total + 6) : 2;
}

// The predictor only reads partners from shared memory. Local labels
// remain in registers from the common load through the selected emission.
__device__ inline bool try_prediction(const unsigned* group_words, unsigned lane, unsigned bit,
                                      RiceCoefficient& model, RiceQuote& best,
                                      unsigned (&selected)[8]) {
  if (bit >= batch_rice_no_prediction || !rice_group_model(group_words, lane, bit, best.k, model))
    return false;
  unsigned residual[8], residual_sum = 0;
  bool valid = true;
  const unsigned delta = 1u << bit;
  if (bit < 2) {
    // Four consecutive pairs live in this lane. Bit 0 maps a->b, c->d;
    // bit 1 maps a->c, b->d. Neither needs another shared read.
    const RicePair a{selected[0], selected[1], true};
    const RicePair b{selected[2], selected[3], true};
    const RicePair c{selected[4], selected[5], true};
    const RicePair d{selected[6], selected[7], true};
    const auto one = rice_pair_residual(a, bit ? c : b, model);
    const auto two = rice_pair_residual(bit ? b : c, d, model);
    valid = one.valid && two.valid;
    residual[0] = a.re;
    residual[1] = a.im;
    residual[2] = bit ? b.re : one.re;
    residual[3] = bit ? b.im : one.im;
    residual[4] = bit ? one.re : c.re;
    residual[5] = bit ? one.im : c.im;
    residual[6] = two.re;
    residual[7] = two.im;
  } else {
    for (unsigned j = 0; j < 8; ++j) residual[j] = selected[j];
    if ((lane * 4) & delta) {
      const auto* peers = group_words + ((lane * 8) ^ (2 * delta));
      for (unsigned i = 0; i < 4; ++i) {
        const auto pair = rice_pair_residual(rice_complex_word(peers, i),
            {selected[2*i], selected[2*i+1], true}, model);
        valid &= pair.valid;
        residual[2*i] = pair.re;
        residual[2*i+1] = pair.im;
      }
    }
  }
  if (__ballot(!valid)) return false;
  for (auto& word : residual) {
    if (word >= batch_escape) word = 0;
    residual_sum += word;
  }
  const auto quote = rice_quote_labels(residual, rice_wave_sum(residual_sum));
  if (quote.bytes + 3 >= best.bytes ||
      !rice_predict_range_safe(quote.k, quote.unary, model.re, model.im)) return false;
  best = quote;
  // Literal positions always pass through unchanged.
  for (unsigned i = 0; i < 8; ++i)
    if (selected[i] < batch_escape) selected[i] = residual[i];
  return true;
}

struct RateChoice {
  unsigned stock = 0, rice = CS;
  bool predicted = false;
  unsigned selected[8];
  __device__ unsigned bytes() const { return min(stock, rice); }
};

template <bool Predict>
__device__ RateChoice capture_quote(const unsigned* words, byte* scratch, RicePlan* plans,
                                     unsigned bit) {
  static_assert(TPB == 512 && CS == 16384 && batch_rice_groups == 8);
  __shared__ unsigned waves[8], stock_bytes, rice_bytes;
  __shared__ bool predicted;
  auto* primary = reinterpret_cast<unsigned*>(scratch);
  const unsigned tid = threadIdx.x;
  const unsigned group = tid / 64;
  const unsigned lane = threadIdx.x & 63u;
  RateChoice choice;
  const auto* data = words + group * batch_rice_group + 8 * lane;
  unsigned merged = 0;
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    choice.selected[j] = data[j];
    merged |= choice.selected[j];
  }
  primary[tid] = merged;
  // batch_escape is a power of two. Stock's existing OR tells the
  // entire wave if any label needs special handling.
  static_assert(batch_escape == (1u << 23));
  unsigned escapes = 0;
  unsigned labels[8];
  for (unsigned j = 0; j < 8; ++j) labels[j] = choice.selected[j];
  if (__ballot(merged >= batch_escape)) {
    for (auto& v : labels) {
      const bool literal = v >= batch_escape;
      escapes += literal;
      if (literal) v = 0;
    }
    escapes = rice_wave_sum(escapes);
  }
  unsigned sum = 0;
  for (const auto v : labels) sum += v;
  auto best = rice_quote_labels(labels, rice_wave_sum(sum));
  __syncthreads();
  stock_changes(primary, waves, merged);
  unsigned picked = batch_rice_no_prediction;
  RiceCoefficient model{};
  if constexpr (Predict) {
    if (try_prediction(words + group * batch_rice_group, lane, bit, model, best, choice.selected))
      picked = bit;
  }
  // Keep the predictor count in the upper 16 bits. Even the largest
  // escaped packet fits in the lower 16 (see the bound above).
  if (!lane) {
    unsigned wire = best.bytes + rice_header_bytes(escapes);
    if (picked < batch_rice_no_prediction) wire += (1u << 16) + 3;
    plans[group] = {best.k, escapes, best.unary, wire, group * (kRiceBodyBytes / 4), picked, model};
  }
  __syncthreads();
  // Waves 0 and 1 finish in parallel. No path waits for the other
  // codec's length until the final selection barrier.
  if (tid < 64) {
    const auto bytes = finish_stock(primary, waves);
    if (!tid) stock_bytes = bytes;
  } else if (tid < 128) {
    const unsigned length = lane < 8 ? plans[lane].wire_offset : 0;
    auto prefix = length;
    for (int d = 1; d < 8; d <<= 1) {
      const auto earlier = __shfl_up(prefix, d, 64);
      if (lane >= unsigned(d)) prefix += earlier;
    }
    if (lane < 8) plans[lane].wire_offset = batch_rice_directory + ((prefix - length) & 0xffffu);
    if (lane == 7) {
      rice_bytes = batch_rice_directory + (prefix & 0xffffu);
      predicted = (prefix >> 16) != 0;
    }
  }
  __syncthreads();
  choice.stock = stock_bytes;
  if (stock_bytes != CS && stock_bytes > batch_rice_min) {
    choice.rice = rice_bytes;
    choice.predicted = Predict && predicted;
  }
  return choice;
}

__global__ __launch_bounds__(TPB) void rate_probe_kernel(RateInputWindow inputs,
    float half, const int* topology, unsigned* sampled_bytes) {
  __shared__ long long work[(CS + kQuoteBytes) / sizeof(long long)];
  __shared__ RicePlan plans[batch_rice_groups];
  auto* base = reinterpret_cast<byte*>(work);
  auto* scratch = base + CS;
  const unsigned block = blockIdx.y;
  const unsigned sample = blockIdx.x;
  auto hash = 0x9e3779b9u * (1u + 17u * block + sample + 11u);
  hash ^= hash >> 16;
  const unsigned chunk = sample * 8u + hash % 8u;
  constexpr int scalars = CS / sizeof(float);
  const auto* source = inputs.blocks[block] + chunk * scalars;
  int extent = CS;
  d_QABS_4(extent, reinterpret_cast<const byte*>(source), base, half);
  __syncthreads();
  const auto* words = reinterpret_cast<const unsigned*>(base);
  const auto bit = unsigned(topology[block]);
  const auto near = capture_quote<true>(words, scratch, plans, bit);
  if (!threadIdx.x) sampled_bytes[4u * block + sample] = near.bytes();
}

// Reduce one 16 KiB chunk before the entropy encoder reuses temp.
// First reduce within waves, then assign one subgroup to each moment.
__device__ inline void reduce_chunk(Reduction sums, double* temp, Reduction* dst) {
  constexpr unsigned width = COMPQSIM_NATIVE_WAVE64 ? 64 : 32;
  constexpr unsigned waves = TPB / width;
  constexpr unsigned fields = Reduction::kCenteredFields;
  static_assert((fields + 1) * waves <= TPB && width % waves == 0);
  const unsigned tid = threadIdx.x;
  unsigned bad = unsigned(sums.flags[0]);
#pragma unroll
  for (int d = width / 2; d; d >>= 1) {
#pragma unroll
    for (double& v : sums.value) v += __shfl_down(v, d, width);
    bad += __shfl_down(bad, d, width);
  }
  if (tid % width == 0) {
#pragma unroll
    for (unsigned j = 0; j < fields; ++j) temp[j * waves + tid / width] = sums.value[j];
    temp[fields * waves + tid / width] = bad;
  }
  __syncthreads();
  if (tid < waves * (fields + 1)) {
    const unsigned field = tid / waves;
    double part = temp[tid];
#pragma unroll
    for (int d = waves / 2; d; d >>= 1) part += __shfl_down(part, d, waves);
    if (tid % waves == 0) {
      if (field < fields) {
        dst->value[field] = part;
      } else {
        dst->flags[0] = unsigned(part);
        dst->flags[1] = dst->flags[2] = dst->flags[3] = 0;
      }
    }
  }
  __syncthreads();
}

template <bool Preview, bool Rice, bool Predict, bool Whole>
__global__ __launch_bounds__(TPB) void encode_chunks(
    const float* input, unsigned char* scratch, unsigned char* packets, int bytes,
    std::size_t input_stride, std::size_t packet_stride, float bound, float* preview,
    int* stock_chunks, const int* predictor_models, bool shifted, Reduction* partials) {
  constexpr bool small = Whole && COMPQSIM_NATIVE_WAVE64;
  // Only the full BIT/RZE path has no second consumer of the labels.
  static_assert((!Preview || Whole) && (!Rice || Preview) && (!Predict || Rice));
  constexpr bool direct = small && !Preview;
  static_assert(CS == 16384 && TPB == 512 && batch_rice_groups == 8 &&
                batch_rice_group == 512 && batch_escape == (1u << 23));
  // The final quote barrier retires all reads of the shared labels.
  // The selected labels stay in registers, so Rice can recycle that slab.
  constexpr int side = 2472;
  static_assert(kQuoteBytes <= side && side % 8 == 0);
  __shared__ long long work[(small ? CS + side : 3 * CS) / sizeof(long long)];
  auto* out = reinterpret_cast<byte*>(work);
  auto* in = out + CS;
  auto* temp = small ? in : in + CS;
  const int chunk = blockIdx.x;
  const std::size_t packet = blockIdx.y;
  const int base = chunk * CS;
  const int raw_size = Whole ? CS : min(CS, bytes - base);
  const auto* source = reinterpret_cast<const byte*>(input) + packet * input_stride + base;
  const auto* source_words = reinterpret_cast<const unsigned long long*>(source);
  int stored = raw_size;
  const auto dg = Preview && shifted ? dgrid_read(packets + packet * packet_stride) : DGrid{};
  float* preview_chunk = nullptr;
  if (preview)
    preview_chunk = reinterpret_cast<float*>(reinterpret_cast<byte*>(preview) + packet * input_stride + base);
  Reduction sums{};
  if (dg.on) {
    auto* labels = reinterpret_cast<unsigned long long*>(out);
    const auto quantize = [&](DGrid grid) {
      // Adjacent real/imaginary slots share the first phase calculation.
      const double slope = double(grid.a);
      const double origin = double(grid.b) + .5;
      for (int i = threadIdx.x; i < raw_size / 8; i += TPB) {
        const auto pair = source_words[i];
        const unsigned j = base / sizeof(float) + 2u * i;
        float2 value;
        const double phase = fma(double(j), slope, origin);
        const auto re = dgrid_quantize(__uint_as_float(unsigned(pair)), 2 * bound, grid, j,
                                       dgrid_phase_offset(phase), &value.x);
        const auto im = dgrid_quantize(__uint_as_float(unsigned(pair >> 32)), 2 * bound, grid, j + 1,
                                       dgrid_phase_offset(phase + slope), &value.y);
        labels[i] = re | (static_cast<unsigned long long>(im) << 32);
        if (preview_chunk) __builtin_memcpy(preview_chunk + 2 * i, &value, sizeof(value));
        if (partials)
          add_moment<false, true>(sums, make_float2(__uint_as_float(unsigned(pair)),
                                                  __uint_as_float(unsigned(pair >> 32))), value);
      }
    };
    // The packet scan has already ruled out zeros in both components.
    if (!dg.mixed && !dg.zero_component)
      quantize({dg.a, dg.b, true, false, 0});
    else
      quantize(dg);
  } else if constexpr (!direct) {
    d_QABS_4(stored, source, out, bound);
  }
  if constexpr (!direct) __syncthreads();

  if constexpr (Preview) {
    if (!dg.on) {
      const auto* selected = reinterpret_cast<const unsigned*>(out);
      for (int i = threadIdx.x; i < raw_size / 8; i += TPB) {
        const auto j = unsigned(base / sizeof(float)) + 2u * i;
        const float2 value = make_float2(dgrid_value(selected[2 * i], 2 * bound, dg, j),
                                        dgrid_value(selected[2 * i + 1], 2 * bound, dg, j + 1));
        if (preview_chunk) __builtin_memcpy(preview_chunk + 2 * i, &value, sizeof(value));
        if (partials) add_moment<false, true>(sums, reinterpret_cast<const float2*>(source)[i], value);
      }
      __syncthreads();
    }
    if (partials) {
      static_assert((Reduction::kCenteredFields + 1) * (TPB / 32) * sizeof(double) <= side);
      reduce_chunk(sums, reinterpret_cast<double*>(temp), partials + packet * gridDim.x + chunk);
    }
  }
  bool force_raw = false;
  if constexpr (Rice) {
    const auto* labels = reinterpret_cast<const unsigned*>(out);
    const auto bit = Predict ? unsigned(predictor_models[packet]) : batch_rice_no_prediction;
    __shared__ RicePlan plans[batch_rice_groups];
    const auto choice = capture_quote<Predict>(labels, temp, plans, bit);
    force_raw = choice.stock == CS;
    if (!force_raw && choice.rice < choice.stock) {
      auto* destination = scratch + packet * input_stride + base;
      rice_emit_chunk<Predict>(labels, plans, reinterpret_cast<unsigned*>(out), destination, choice.selected);
      if (!threadIdx.x) {
        stock_chunks[packet * gridDim.x + chunk] = choice.stock | (choice.predicted ? 0x8000 : 0);
        reinterpret_cast<unsigned short*>(packets + packet * packet_stride + 16)[chunk] =
            choice.rice | batch_rice_bit;
      }
      return;
    }
  }
  bool compressed = false;
  if (!force_raw) {
#if COMPQSIM_NATIVE_WAVE64
    if constexpr (small) {
      compressed = full_chunk::encode<direct>(
          out, reinterpret_cast<int*>(temp), stored, reinterpret_cast<const float*>(source), bound);
    } else
#endif
    {
      d_BIT_4(stored, out, in);
      __syncthreads();
      compressed = d_RZE_1(stored, in, out, temp) && stored < raw_size;
    }
    __syncthreads();
  }

  const auto* staged = compressed ? out : source;
  if (!compressed) stored = raw_size;
  auto* destination = scratch + packet * input_stride + base;
  const auto* staged_words = reinterpret_cast<const unsigned long long*>(staged);
  auto* destination_words = reinterpret_cast<unsigned long long*>(destination);
  for (int i = threadIdx.x; i < stored / 8; i += TPB)
    destination_words[i] = staged_words[i];
  const int stored_tail = stored & 7;
  if (int(threadIdx.x) < stored_tail)
    destination[stored - stored_tail + threadIdx.x] = staged[stored - stored_tail + threadIdx.x];
  if constexpr (Preview) {
    // The raw directory entry makes normal decompression copy the input.
    if (!compressed && preview_chunk) {
      auto* preview_words = reinterpret_cast<unsigned long long*>(preview_chunk);
      for (int i = threadIdx.x; i < raw_size / 8; i += TPB) preview_words[i] = source_words[i];
    }
  }
  if (!threadIdx.x) {
    if constexpr (Rice) stock_chunks[packet * gridDim.x + chunk] = stored;
    reinterpret_cast<unsigned short*>(packets + packet * packet_stride + 16)[chunk] = stored;
  }
}

}  // namespace

void encode_batch_chunks(const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, float bound, hipStream_t stream, float* preview, int* stock_chunks,
                         int* predictor_models, bool enable_dither_grid,
                         std::uint64_t support, Reduction* partials) {
  const dim3 grid(chunks, count);
  const bool shifted = enable_dither_grid && (preview || partials);
  DitherScan scan{};
  if (shifted) {
    std::uint32_t keys[2];
    draw_dither_keys(keys);
    scan = {scratch, packets, packet_stride, keys[0], keys[1], count <= 16 ? support : 0};
    if (!scan.support) {
      scan_dither_tiles<<<dim3(kDitherScanTiles, count), kDitherScanThreads, 0, stream>>>(
          input, input_stride, scratch);
      checked(hipGetLastError());
    }
  }
  // BatchCodecF32 only accepts previews for full 512 KiB slots.
  // Unpreviewed batches can also include a final partial chunk.
  const bool predict = stock_chunks && predictor_models &&
                       bytes == int(batch_max_values * sizeof(float));
  if (predict || shifted) {
    rice_nominate<<<count, 256, 0, stream>>>(input, input_stride, bound,
        predict ? predictor_models : nullptr, {}, scan);
    checked(hipGetLastError());
  }
  if (predict) {
    encode_chunks<true, true, true, true><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, preview, stock_chunks, predictor_models, shifted, partials);
  } else if (stock_chunks)
    encode_chunks<true, true, false, true><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, preview, stock_chunks, nullptr, shifted, partials);
  else if (preview || partials)
    encode_chunks<true, false, false, true><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, preview, nullptr, nullptr, shifted, partials);
  else if (bytes % CS == 0)
    encode_chunks<false, false, false, true><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, nullptr, nullptr, nullptr, shifted, partials);
  else
    encode_chunks<false, false, false, false><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, nullptr, nullptr, nullptr, shifted, partials);
  checked(hipGetLastError());
}

void submit_rate_probe(RateInputWindow inputs, unsigned count, float half,
                       int* topology, unsigned* sampled_bytes, hipStream_t stream) {
  rice_nominate<<<count, 256, 0, stream>>>(nullptr, 0, half, topology, inputs);
  checked(hipGetLastError());
  rate_probe_kernel<<<dim3(4, count), TPB, 0, stream>>>(inputs, half, topology, sampled_bytes);
  checked(hipGetLastError());
}

}  // namespace compqsim::backend::hip::native_codec::detail
