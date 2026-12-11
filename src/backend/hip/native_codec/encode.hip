#include "batch_backend.hpp"
#include "dither_grid.hpp"
#include "rate_probe.hpp"
#include "raw_primitives.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <system_error>
#include <sys/random.h>

namespace compqsim::backend::hip::native_codec::detail {


static thread_local bool dither_grid_scope = false;
void set_dither_grid_scope(bool value) { dither_grid_scope=value; }
bool in_dither_grid_scope() { return dither_grid_scope; }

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

struct DitherInvocationCount {
  unsigned long long batches=0,packets=0;
  ~DitherInvocationCount(){if(batches) std::fprintf(stderr,"COMPQSIM_DITHER_PACK batches=%llu packets=%llu key_source=getrandom\n",batches,packets);}
};
static thread_local DitherInvocationCount dither_calls;

namespace {

constexpr unsigned kDitherScanTiles = 16;
constexpr unsigned kDitherScanThreads = 256;
constexpr unsigned kDitherHeaderThreads = 64;
constexpr unsigned kDitherPacketBytes = batch_preview_values * sizeof(float);
static_assert(batch_preview_values % (2 * kDitherScanTiles) == 0);
static_assert(kDitherPacketBytes % CS == 0 && kDitherPacketBytes >= kDitherScanTiles * sizeof(unsigned));
static_assert(batch_max_packets <= kDitherHeaderThreads);

__global__ void scan_dither_tiles(const float* input, std::size_t input_stride,
                                   unsigned char* scratch) {
  constexpr unsigned pairs_per_tile = batch_preview_values / (2 * kDitherScanTiles);
  const unsigned packet = blockIdx.x, tile = blockIdx.y;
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
  for (unsigned distance = warpSize / 2; distance; distance >>= 1)
    flags |= __shfl_xor(flags, distance);
  if (threadIdx.x % warpSize == 0) waves[threadIdx.x / warpSize] = flags;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned wave = 1; wave < blockDim.x / warpSize; ++wave) flags |= waves[wave];
    reinterpret_cast<unsigned*>(scratch + packet * input_stride)[tile] = flags;
  }
}

__global__ void finish_dither_headers(const unsigned char* scratch, std::size_t input_stride,
    unsigned char* packets, std::size_t stride, unsigned count, unsigned a, unsigned b) {
  const unsigned packet = threadIdx.x;
  if (packet >= count) return;
  const auto* partial = reinterpret_cast<const unsigned*>(scratch + packet * input_stride);
  unsigned flags = partial[0];
  for (unsigned tile = 1; tile < kDitherScanTiles; ++tile) flags |= partial[tile];
  const bool any_zero_even = flags & 1u, any_zero_odd = flags & 2u;
  const bool any_active_even = flags & 4u, any_active_odd = flags & 8u;
  const unsigned zero_mode = !any_zero_even && !any_active_odd ? dgrid_odd_zero :
      !any_zero_odd && !any_active_even ? dgrid_even_zero :
      any_zero_even || any_zero_odd ? dgrid_mixed : 0u;
  auto* dst = reinterpret_cast<unsigned*>(packets + packet * stride);
  dst[0] = dgrid_on | zero_mode | kDitherPacketBytes;
  dst[1] = a;
  dst[3] = dgrid_mod(static_cast<unsigned long long>(a) * (packet * batch_preview_values) + b);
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

__device__ inline unsigned rice_zigzag(int value) {
  return (unsigned(value) << 1) ^ (value < 0 ? ~0u : 0u);
}

__device__ RicePair rice_pair_residual(RicePair a, RicePair b, RiceCoefficient model) {
  if (!rice_is_pair(a, b)) return b;
  const int ar = rice_signed(a.re), ai = rice_signed(a.im);
  const int re = rice_signed(b.re) - rice_predict_round(model.re * ar - model.im * ai);
  const int im = rice_signed(b.im) - rice_predict_round(model.re * ai + model.im * ar);
  const auto rz = rice_zigzag(re), iz = rice_zigzag(im);
  return {rz, iz, max(rz, iz) < batch_escape};
}

template <unsigned Width>
__device__ long long rice_predict_sum(long long value) {
  for (unsigned delta = Width / 2; delta; delta >>= 1)
    value += __shfl_xor(value, delta, Width);
  return value;
}

template <unsigned Width>
__device__ RiceCoefficient rice_fit_pair(RicePair a, RicePair b, bool train, unsigned lane) {
  long long norm = 0, re = 0, im = 0;
  if (train && rice_is_pair(a, b)) {
    const long long ar = rice_signed(a.re), ai = rice_signed(a.im);
    const long long br = rice_signed(b.re), bi = rice_signed(b.im);
    norm = ar * ar + ai * ai;
    re = ar * br + ai * bi;
    im = ar * bi - ai * br;
  }
  norm = rice_predict_sum<Width>(norm);
  re = rice_predict_sum<Width>(re);
  im = rice_predict_sum<Width>(im);
  int cre = 0, cim = 0;
  if (lane == 0 && norm > 0) {
    const auto gain = 32.0 / double(norm);
    cre = int(fmin(127., fmax(-127., rint(double(re) * gain))));
    cim = int(fmin(127., fmax(-127., rint(double(im) * gain))));
  }
  return {__shfl(cre, 0, Width), __shfl(cim, 0, Width)};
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
  return rice_zigzag(bin);
}

__global__ void rice_nominate(const float* input, std::size_t stride, float bound,
                              int* models, RateInputWindow direct,
                              const unsigned char* shifted_packets = nullptr,
                              std::size_t shifted_stride = 0) {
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
  const auto dg=shifted_packets?dgrid_read(shifted_packets+blockIdx.x*shifted_stride):DGrid{};
  const auto word=[&](unsigned j){return dg.on?dgrid_word(data[j],step,dg,group*batch_rice_group+j):rice_qabs_sample(data[j],inverse,step,bound);};
  const RicePair a{word(2*anchor),word(2*anchor+1),true};
  const RicePair b{word(2*partner),word(2*partner+1),true};
  const auto model = rice_fit_pair<32>(a, b, !(lane & 1u), lane);
  long long gain = 0;
  if ((lane & 1u) && rice_is_pair(a, b)) {
    const auto residual = rice_pair_residual(a, b, model);
    gain = abs(rice_signed(b.re)) + abs(rice_signed(b.im)) -
           abs(rice_signed(residual.re)) - abs(rice_signed(residual.im));
  }
  gain = rice_predict_sum<32>(gain);
  __shared__ long long scores[8];
  if (!lane) scores[bit] = gain;
  __syncthreads();
  if (!threadIdx.x) {
    long long best = 0;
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
  RicePair a{}, b{};
  if (lane < 8) {
    const auto anchor = rice_partner_anchor(7 + 17 * lane, bit);
    a = rice_complex_word(words, anchor);
    b = rice_complex_word(words, anchor | (1u << bit));
  }
  model = rice_fit_pair<64>(a, b, lane < 8, lane);
  long long saved = 0;
  if (lane < 8) {
    const auto anchor = rice_partner_anchor(11 + 16 * lane, bit);
    a = rice_complex_word(words, anchor);
    b = rice_complex_word(words, anchor | (1u << bit));
    const auto residual = rice_pair_residual(a, b, model);
    if (rice_is_pair(a, b))
      saved = int(b.re >> k) + int(b.im >> k) - int(residual.re >> k) - int(residual.im >> k);
  }
  return rice_predict_sum<64>(saved) * 16 > 24;
}

__device__ void rice_lane_words(const unsigned* words, unsigned lane, unsigned bit, RiceCoefficient model,
                               unsigned (&values)[8], bool& valid) {
  const unsigned first = 4 * lane;
  valid = true;
  for (unsigned i = 0; i < 4; ++i) {
    const auto index = first + i;
    auto pair = rice_complex_word(words, index);
    if (bit < batch_rice_no_prediction && (index & (1u << bit))) {
      const auto anchor = rice_complex_word(words, index ^ (1u << bit));
      pair = rice_pair_residual(anchor, pair, model);
      valid &= pair.valid;
    }
    values[2 * i] = pair.re;
    values[2 * i + 1] = pair.im;
  }
}

struct RicePlan {
  unsigned k, escapes, unary, wire_offset, scratch_offset;
  unsigned model_bit;
  RiceCoefficient model;
};

// BIT emits one byte for each plane of eight QABS labels. Its byte is
// nonzero exactly when the corresponding bit in the octet OR is set. Form
// the stock primary RZE bitmap directly without materializing BIT output.
__device__ int stock_chunk_quote(const unsigned* labels, byte* bitmap, unsigned* wave_totals) {
  const unsigned lane = threadIdx.x;
  const unsigned wave = lane / 64, sublane = lane % 64;
  // BIT writes its four octet bytes in reversed order per 32-label tile.
  const auto* octet = labels + 8 * (lane ^ 3u);
  unsigned mask = 0;
  for (unsigned i = 0; i < 8; ++i) mask |= octet[i];
  unsigned active = mask;
  for (unsigned delta = 32; delta; delta >>= 1) active |= __shfl_xor(active, delta, 64);
  const int high = active ? 31 - __clz(active) : -1;
  auto* primary = reinterpret_cast<unsigned long long*>(bitmap);
  for (int bit = 31; bit >= 0; --bit) {
    const auto flags = bit <= high ? __ballot((mask >> bit) & 1u) : 0ull;
    if (sublane == 0) primary[(31 - bit) * (TPB / 64) + wave] = flags;
  }
  unsigned bytes = __popc(mask);
  __syncthreads();
  unsigned length = CS / 8;
  for (int level = 0; level < 3; ++level) {
    if (lane < length / 8) {
      const auto* source = bitmap + 8 * lane;
      auto old = lane ? source[-1] : 0;
      unsigned flags = 0;
      for (unsigned j = 0; j < 8; ++j) {
        const auto next = source[j];
        flags |= unsigned(next != old) << j;
        old = next;
      }
      bitmap[length + lane] = flags;
      bytes += __popc(flags);
    }
    __syncthreads();
    bitmap += length;
    length /= 8;
  }
  const auto subtotal = rice_wave_sum(bytes);
  if ((lane & 63u) == 0) wave_totals[lane / 64] = subtotal;
  __syncthreads();
  if (lane == 0) {
    unsigned total = 0;
    for (int i = 0; i < TPB / 64; ++i) total += wave_totals[i];
    wave_totals[0] = total ? min(unsigned(CS), total + 6) : 2;
  }
  __syncthreads();
  return wave_totals[0];
}

template <bool Predict>
__device__ unsigned rice_chunk_quote(const unsigned* words, RicePlan* plans, unsigned* total,
                                     unsigned bit, bool* predicted) {
  const unsigned group = threadIdx.x / 64;
  const unsigned lane = threadIdx.x & 63u;
  const auto* data = words + group * batch_rice_group + 8 * lane;
  unsigned labels[8];
  unsigned sum = 0, escapes = 0;
  for (unsigned j = 0; j < 8; ++j) {
    const auto word = data[j];
    const bool escaped = word >= batch_escape;
    labels[j] = escaped ? 0 : word;
    sum += labels[j];
    escapes += escaped;
  }
  sum = rice_wave_sum(sum);
  escapes = rice_wave_sum(escapes);
  // The integer mean brackets the exact optimum in three adjacent k.
  auto best = rice_quote_labels(labels, sum);
  unsigned picked = batch_rice_no_prediction;
  RiceCoefficient model{};
  if constexpr (Predict) {
    const auto* group_words = words + group * batch_rice_group;
    if (bit < batch_rice_no_prediction && rice_group_model(group_words, lane, bit, best.k, model)) {
      unsigned residual[8], residual_sum = 0;
      bool valid;
      rice_lane_words(group_words, lane, bit, model, residual, valid);
      if (!__ballot(!valid)) {
        for (auto& word : residual) {
          if (word >= batch_escape) word = 0;
          residual_sum += word;
        }
        const auto quote = rice_quote_labels(residual, rice_wave_sum(residual_sum));
        if (quote.bytes + 3 < best.bytes && rice_predict_range_safe(quote.k, quote.unary, model.re, model.im)) {
          best = quote;
          picked = bit;
        }
      }
    }
  }
  if (lane == 0) plans[group] = {best.k, escapes, best.unary, 0, 0, picked, model};
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned pos = batch_rice_directory, scratch_pos = 0;
    if constexpr (Predict) *predicted = false;
    for (int g = 0; g < batch_rice_groups; ++g) {
      auto& p = plans[g];
      rice_layout(p, pos, scratch_pos);
      if constexpr (Predict) {
        if (p.model_bit < batch_rice_no_prediction) {
          pos += 3;
          *predicted = true;
        }
      }
    }
    *total = pos;
  }
  __syncthreads();
  return *total;
}

template <bool Predict>
__device__ void rice_emit(const unsigned* words, const RicePlan* plans, unsigned* scratch, byte* packet) {
  rice_emit_chunk<Predict>(words, plans, scratch, packet,
      [](const unsigned* group_words, unsigned lane, const RicePlan& plan, unsigned (&values)[8]) {
        bool valid;
        rice_lane_words(group_words, lane, plan.model_bit, plan.model, values, valid);
      });
}


struct RateChoice {
  unsigned stock = 0, rice = CS;
  bool predicted = false;
  __device__ unsigned bytes() const { return min(stock, rice); }
};

template <bool Rice, bool Predict>
__device__ RateChoice capture_quote(const unsigned* words, byte* scratch, RicePlan* plans,
                                     unsigned bit) {
  __shared__ unsigned waves[TPB / 64], rice_bytes;
  __shared__ bool predicted;
  RateChoice choice;
  choice.stock = stock_chunk_quote(words, scratch, waves);
  if constexpr (Rice) {
    if (choice.stock != CS && choice.stock > batch_rice_min) {
      choice.rice = rice_chunk_quote<Predict>(words, plans, &rice_bytes, bit, &predicted);
      choice.predicted = Predict && predicted;
    }
  }
  __syncthreads();
  return choice;
}

__global__ __launch_bounds__(TPB) void rate_probe_kernel(RateInputWindow inputs,
    float half, const int* topology, unsigned* sampled_bytes) {
  __shared__ long long work[3 * (CS / sizeof(long long))];
  __shared__ RicePlan plans[batch_rice_groups];
  auto* base = reinterpret_cast<byte*>(work);
  auto* proposed = base + CS;
  auto* scratch = proposed + CS;
  const unsigned block = blockIdx.y;
  const unsigned sample = blockIdx.x;
  auto hash = 0x9e3779b9u * (1u + 17u * block + sample + 11u);
  hash ^= hash >> 16;
  const unsigned chunk = sample * 8u + hash % 8u;
  constexpr int scalars = CS / sizeof(float);
  const auto* source = inputs.blocks[block] + chunk * scalars;
  auto* loaded = reinterpret_cast<unsigned*>(proposed);
  auto* words = reinterpret_cast<unsigned*>(base);
  for (int i = threadIdx.x; i < scalars; i += TPB) loaded[i] = __float_as_uint(source[i]);
  __syncthreads();
  int extent = CS;
  d_QABS_4(extent, proposed, base, half, INFINITY);
  __syncthreads();
  const auto bit = unsigned(topology[block]);
  const auto near = capture_quote<true, true>(words, scratch, plans, bit);
  if (!threadIdx.x) sampled_bytes[4u * block + sample] = near.bytes();
}

template <bool Preview, bool Rice, bool Predict>
__global__ __launch_bounds__(TPB) void encode_chunks(
    const float* input, unsigned char* scratch, unsigned char* packets, int bytes,
    std::size_t input_stride, std::size_t packet_stride, float bound, float* preview,
    int* stock_chunks, const int* predictor_models, bool shifted) {
  __shared__ long long work[3 * (CS / sizeof(long long))];
  auto* in = reinterpret_cast<byte*>(work);
  auto* out = in + CS;
  auto* temp = out + CS;
  const int chunk = blockIdx.x;
  const std::size_t packet = blockIdx.y;
  const int base = chunk * CS;
  const int raw_size = min(CS, bytes - base);
  const auto* source = reinterpret_cast<const byte*>(input) + packet * input_stride + base;
  const auto* source_words = reinterpret_cast<const unsigned long long*>(source);
  int stored = raw_size;
  byte* swap = in; in = out; out = swap;
  const auto dg = Preview && shifted ? dgrid_read(packets + packet * packet_stride) : DGrid{};
  const int tail = raw_size & 7;
  if (dg.on) {
    auto* labels = reinterpret_cast<unsigned*>(out);
    const auto quantize = [&](unsigned j, float x) {
      labels[j] = dgrid_word(x, 2 * bound, dg, base / sizeof(float) + j);
    };
    for (int i = threadIdx.x; i < raw_size / 8; i += TPB) {
      const auto pair = source_words[i];
      quantize(2u * i, __uint_as_float(unsigned(pair)));
      quantize(2u * i + 1u, __uint_as_float(unsigned(pair >> 32)));
    }
  } else {
    auto* words = reinterpret_cast<unsigned long long*>(in);
    for (int i = threadIdx.x; i < raw_size / 8; i += TPB) words[i] = source_words[i];
    if (int(threadIdx.x) < tail)
      in[raw_size - tail + threadIdx.x] = source[raw_size - tail + threadIdx.x];
    __syncthreads();
    d_QABS_4(stored, in, out, bound, INFINITY);
  }
  __syncthreads();

  float* preview_chunk = nullptr;
  if constexpr (Preview) {
    preview_chunk = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(preview) +
                                             packet * input_stride + base);
    const auto* selected = reinterpret_cast<const int*>(out);
    const float step = 2 * bound;
    for (int i = threadIdx.x; i < raw_size / int(sizeof(float)); i += TPB)
      preview_chunk[i] = dgrid_value(selected[i], step, dg,base/sizeof(float)+i);
    __syncthreads();
  }

  bool force_raw = false;
  if constexpr (Rice) {

    if (raw_size == CS) {
      const auto* labels = reinterpret_cast<const unsigned*>(out);
      const auto bit = Predict ? unsigned(predictor_models[packet]) : batch_rice_no_prediction;
      __shared__ RicePlan plans[batch_rice_groups];
      const auto choice = capture_quote<true, Predict>(labels, temp, plans, bit);
      force_raw = choice.stock == CS;
      if (!force_raw && choice.rice < choice.stock) {
        auto* destination = scratch + packet * input_stride + base;
        rice_emit<Predict>(labels, plans, reinterpret_cast<unsigned*>(in), destination);
        if (!threadIdx.x) {
          stock_chunks[packet * gridDim.x + chunk] = choice.stock | (choice.predicted ? 0x8000 : 0);
          reinterpret_cast<unsigned short*>(packets + packet * packet_stride + 16)[chunk] =
              choice.rice | batch_rice_bit;
        }
        return;
      }
    }
  }
  bool compressed = false;
  if (!force_raw) {
    swap = in; in = out; out = swap;
    d_BIT_4(stored, in, out);
    __syncthreads();
    swap = in; in = out; out = swap;
    compressed = d_RZE_1(stored, in, out, temp) && stored < raw_size;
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
    if (!compressed) {
      auto* preview_words = reinterpret_cast<unsigned long long*>(preview_chunk);
      for (int i = threadIdx.x; i < raw_size / 8; i += TPB) preview_words[i] = source_words[i];
      if (int(threadIdx.x) < tail)
        reinterpret_cast<unsigned char*>(preview_chunk)[raw_size - tail + threadIdx.x] =
            source[raw_size - tail + threadIdx.x];
    }
  }
  if (!threadIdx.x) {
    if constexpr (Rice) stock_chunks[packet * gridDim.x + chunk] = stored;
    reinterpret_cast<unsigned short*>(packets + packet * packet_stride + 16)[chunk] = stored;
  }
  return;
}

}  // namespace

void encode_batch_chunks(const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, float bound, hipStream_t stream, float* preview, int* stock_chunks, int* predictor_models) {
  const dim3 grid(chunks, count);
  const bool shifted=dither_grid_scope && preview;
  if(shifted){
    std::uint32_t keys[2];
    draw_dither_keys(keys);
    const unsigned a = keys[0], b = keys[1];
    // Preview slots hold complete chunks. Their scratch prefixes are idle until encode_chunks.
    scan_dither_tiles<<<dim3(count, kDitherScanTiles), kDitherScanThreads, 0, stream>>>(input, input_stride, scratch);
    checked(hipGetLastError());
    finish_dither_headers<<<1, kDitherHeaderThreads, 0, stream>>>(scratch, input_stride, packets, packet_stride,
                                                                  count, a, b);
    checked(hipGetLastError());
    ++dither_calls.batches;
    dither_calls.packets += count;
  }
  if (stock_chunks && predictor_models && bytes == int(batch_max_values * sizeof(float))) {
    rice_nominate<<<count, 256, 0, stream>>>(input, input_stride, bound, predictor_models, {},shifted?packets:nullptr,packet_stride);
    checked(hipGetLastError());
    encode_chunks<true, true, true><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, preview, stock_chunks, predictor_models, shifted);
  } else if (stock_chunks)
    encode_chunks<true, true, false><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, preview, stock_chunks, nullptr, shifted);
  else if (preview)
    encode_chunks<true, false, false><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, preview, nullptr, nullptr, shifted);
  else
    encode_chunks<false, false, false><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bound, nullptr, nullptr, nullptr, shifted);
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
