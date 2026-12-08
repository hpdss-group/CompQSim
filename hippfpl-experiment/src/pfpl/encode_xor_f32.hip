#define HIPPFPL_LIBRARY_CODEC 2
#include "../f32_abs_comp_gpu.hip"
#include "backend.hpp"
#include "batch_backend.hpp"
#include <hippfpl/rate_probe.hpp>
#include <cfloat>
#include <hippfpl/dither_grid.hpp>
#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <sys/random.h>
#include <cstdio>

namespace hippfpl::detail {
void encode_xor(const float* input, int bytes, void* packet, int* stored,
                  int* carry, int blocks, float bound) {
  d_reset<<<1, 1>>>();
  checked(hipGetLastError());
  checked(hipMemset(carry, 0, ((bytes + CS - 1) / CS) * sizeof(int)));
  d_encode<<<blocks, TPB>>>(reinterpret_cast<const byte*>(input), bytes,
      static_cast<byte*>(packet), stored, carry, bound,
      std::numeric_limits<float>::infinity());
  checked(hipGetLastError());
}
}  // namespace hippfpl::detail

namespace hippfpl::detail {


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
__global__ void initialize_dither_headers(const float* input, std::size_t input_stride,
     unsigned char* packets, std::size_t stride, unsigned bytes, unsigned a, unsigned b) {
  const unsigned p=blockIdx.x, count=bytes/sizeof(float);
  const auto* in=reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(input)+p*input_stride);
  bool zero_even=false, zero_odd=false, active_even=false, active_odd=false;
  for (unsigned pair=2*threadIdx.x; pair+1<count; pair+=2*blockDim.x) {
    const bool even=(in[pair]==0.f), odd=(in[pair+1]==0.f);
    zero_even|=even;
    zero_odd|=odd;
    active_even|=!even;
    active_odd|=!odd;
  }
  const bool any_zero_even=__syncthreads_or(zero_even);
  const bool any_zero_odd=__syncthreads_or(zero_odd);
  const bool any_active_even=__syncthreads_or(active_even);
  const bool any_active_odd=__syncthreads_or(active_odd);
  const unsigned zero_mode=!any_zero_even && !any_active_odd ? dgrid_odd_zero :
      !any_zero_odd && !any_active_even ? dgrid_even_zero :
      any_zero_even || any_zero_odd ? dgrid_mixed : 0u;
  if (!threadIdx.x) {
    auto* dst=reinterpret_cast<unsigned*>(packets+p*stride);
    dst[0]=dgrid_on | zero_mode | bytes;
    dst[1]=a;
    dst[3]=dgrid_mod(static_cast<unsigned long long>(a)*(p*count)+b);
  }
}
static thread_local double capture_bit_plane_price = 0.;
static thread_local bool capture_bit_plane_guard = false;
static thread_local std::uint64_t* rate_literals = nullptr;
void set_rate_literals(std::uint64_t* flags) { rate_literals = flags; }
void set_capture_bit_plane_price(double price) { capture_bit_plane_price = price; }
void set_capture_bit_plane_guard(bool enabled) { capture_bit_plane_guard = enabled; }

__device__ double shape_bit_planes(unsigned* words, const float* source, int count,
                                   float step, double price, DGrid dg={}, unsigned first=0) {
  double spent = 0.;
  for (int group = threadIdx.x; group < count / 8; group += blockDim.x) {
    auto* selected = words + 8 * group;
    unsigned mask = 0;
    for (int i = 0; i < 8; ++i) mask |= selected[i];
    if (!mask || mask >= batch_escape) continue;
    const unsigned cap = (1u << (31 - __clz(mask))) - 1u;
    double error = 0., actual = 0.;
    unsigned proposed[8];
    for (int i = 0; i < 8; ++i) {
      const auto word = selected[i];
      if (dgrid_zero_slot(dg,first+8*group+i) || (dg.on && dg.mixed && word==0)) {
        proposed[i]=0;
        continue;
      }
      const unsigned shift=unsigned(dg.on && dg.mixed);
      const int old=rice_signed(word-shift);
      const unsigned limit=cap>shift ? cap-shift : 0;
      const unsigned magnitude=min(unsigned(abs(old)), (limit+unsigned(old<0))/2);
      const int changed=old<0 ? -int(magnitude) : int(magnitude);
      proposed[i]=cap<shift ? 0u : ((unsigned(changed)<<1)^(changed<0 ? ~0u : 0u))+shift;
      const unsigned index=first+8*group+i;
      const double nearest=dgrid_value(word,step,dg,index);
      const double rebuilt=dgrid_value(proposed[i],step,dg,index);
      const double delta=rebuilt-nearest;
      const double amount=delta*(2.*(nearest-source[8*group+i])+delta);
      error+=fmax(0.,amount);
      actual+=amount;
    }
    if (error <= price) {
      for (int i = 0; i < 8; ++i) selected[i] = proposed[i];
      spent += actual;
    }
  }
  return spent;
}

namespace {

static_assert(CS == batch_chunk_bytes);

// Same inverse as d_iQABS_4, applied before the selected integer words are
// transposed. The signed zigzag is written without an overflowing shift.
inline __device__ float reconstruct_selected_word(int bin, float step) {
  if (static_cast<unsigned>(bin) >= (1u << 23)) return __int_as_float(bin);
  return ((bin >> 1) ^ -(bin & 1)) * step;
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


struct DeviceBudgetGrid {
  BudgetGridDecision decision;
  float half[2], correction;
  std::size_t nearest_bytes;
  unsigned active;
};

template <unsigned Phase>
__device__ inline float budget_grid_half(const DeviceBudgetGrid* grid, unsigned lane) {
  if constexpr (Phase == 1) return grid->active == 1 ? grid->half[lane] : 0.f;
  if constexpr (Phase == 2) return grid->active == 2 ? grid->correction : 0.f;
  return 0.f;
}

template <class Bounds, unsigned Phase = 0>
__global__ void rice_nominate(const float* input, std::size_t stride, Bounds bounds, int* models, RateInputWindow direct,
                              const DeviceBudgetGrid* grid = nullptr, const unsigned char* shifted_packets=nullptr, std::size_t shifted_stride=0) {
  const auto probe_half = budget_grid_half<Phase>(grid, blockIdx.y);
  if constexpr (Phase != 0)
    if (!(probe_half > 0.f)) return;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned bit = threadIdx.x / 32;
  const unsigned group = 16 + 64 * (lane / 8);
  const unsigned pair = ((lane & 7u) * 13 + group) & 127u;
  const auto anchor = rice_partner_anchor(pair, bit);
  const auto partner = anchor | (1u << bit);
  const auto* values = direct.blocks[blockIdx.x] ? direct.blocks[blockIdx.x] :
      reinterpret_cast<const float*>(reinterpret_cast<const byte*>(input) + blockIdx.x * stride);
  const auto* data = values + group * batch_rice_group;
  const float bound = Phase ? probe_half : batch_packet_bound(bounds, blockIdx.x);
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
    models[blockIdx.x + (Phase == 1 ? blockIdx.y * gridDim.x : 0)] = selected;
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

struct RiceQuote { unsigned k, unary, bytes; };

__device__ RiceQuote rice_quote_labels(const unsigned (&labels)[8], unsigned sum) {
  const int center = sum ? 31 - __clz(sum) - 9 : 0;
  RiceQuote best{0, 0, ~0u};
  for (int delta = -1; delta <= 1; ++delta) {
    const auto k = unsigned(max(0, min(22, center + delta)));
    unsigned quotient = 0;
    for (unsigned j = 0; j < 8; ++j) quotient += labels[j] >> k;
    quotient = rice_wave_sum(quotient);
    const auto unary = (batch_rice_group + quotient + 7) / 8;
    const auto bytes = batch_rice_group * k / 8 + unary;
    if (bytes <= best.bytes) best = {k, unary, bytes};
  }
  return best;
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
      p.wire_offset = pos;
      p.scratch_offset = scratch_pos;
      if constexpr (Predict) {
        if (p.model_bit < batch_rice_no_prediction) {
          pos += 3;
          *predicted = true;
        }
      }
      pos += 1 + (p.escapes ? 2 + 6 * p.escapes : 0) + batch_rice_group * p.k / 8 + p.unary;
      scratch_pos += batch_rice_group * p.k / 32 + (p.unary + 3) / 4;
    }
    *total = pos;
  }
  __syncthreads();
  return *total;
}

template <bool Predict>
__device__ void rice_emit(const unsigned* words, const RicePlan* plans, unsigned* scratch, byte* packet) {
  const unsigned group = threadIdx.x / 64;
  const unsigned lane = threadIdx.x & 63u;
  const auto p = plans[group];
  const auto* data = words + group * batch_rice_group + 8 * lane;
  auto* packed = scratch + p.scratch_offset;
  auto* unary = packed + batch_rice_group * p.k / 32;
  const unsigned words_used = batch_rice_group * p.k / 32 + (p.unary + 3) / 4;
  for (unsigned j = lane; j < words_used; j += 64) packed[j] = 0;
  unsigned values[8];
  bool predicted = false;
  if constexpr (Predict) predicted = p.model_bit < batch_rice_no_prediction;
  if (predicted) {
    bool valid;
    rice_lane_words(words + group * batch_rice_group, lane, p.model_bit, p.model, values, valid);
  } else {
    for (unsigned j = 0; j < 8; ++j) values[j] = data[j];
  }
  unsigned bits = 0, escapes = 0;
  for (unsigned j = 0; j < 8; ++j) {
    const bool escaped = values[j] >= batch_escape;
    bits += 1 + (escaped ? 0 : (values[j] >> p.k));
    escapes += escaped;
  }
  auto bit = rice_wave_prefix(bits, lane) - bits;
  auto escape = rice_wave_prefix(escapes, lane) - escapes;
  auto* group_wire = packet + p.wire_offset;
  auto* metadata = group_wire + 1 + (predicted ? 3 : 0);
  auto* remainder = metadata + (p.escapes ? 2 : 0);
  auto* escapes_wire = remainder + batch_rice_group * p.k / 8 + p.unary;
  if (lane == 0) {
    rice_put16(packet + 2 * group, p.wire_offset);
    group_wire[0] = p.k | (p.escapes ? 0x80u : 0) | (predicted ? batch_rice_predict : 0);
    if (predicted) {
      group_wire[1] = p.model_bit;
      group_wire[2] = static_cast<unsigned char>(p.model.re);
      group_wire[3] = static_cast<unsigned char>(p.model.im);
    }
    if (p.escapes) rice_put16(metadata, p.escapes);
  }
  __syncthreads();
  for (unsigned j = 0; j < 8; ++j) {
    const auto symbol = 8 * lane + j;
    auto value = values[j];
    if (value >= batch_escape) {
      rice_put16(escapes_wire + 6 * escape, symbol);
      rice_put32(escapes_wire + 6 * escape + 2, value);
      ++escape;
      value = 0;
    }
    bit += value >> p.k;
    atomicOr(unary + bit / 32, 1u << (bit % 32));
    ++bit;
    if (p.k && value) {
      value &= (1u << p.k) - 1;
      const auto start = symbol * p.k;
      atomicOr(packed + start / 32, value << (start % 32));
      if (start % 32 + p.k > 32) atomicOr(packed + start / 32 + 1, value >> (32 - start % 32));
    }
  }
  __syncthreads();
  const auto* body = reinterpret_cast<const byte*>(packed);
  for (unsigned j = lane; j < batch_rice_group * p.k / 8 + p.unary; j += 64) remainder[j] = body[j];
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
  // Consumers may use the same quote buffers for the other candidate.
  __syncthreads();
  return choice;
}

__device__ double capture_sum(double value, double* partial) {
  for (unsigned width = 32; width; width >>= 1) value += __shfl_xor(value, width, 64);
  if (!(threadIdx.x & 63u)) partial[threadIdx.x / 64] = value;
  __syncthreads();
  double result = 0.;
  for (unsigned w = 0; w < TPB / 64; ++w) result += partial[w];
  __syncthreads();
  return result;
}

__device__ bool useful_shape(RateChoice base, RateChoice shaped, double spent, double price) {
  return shaped.bytes() < base.bytes() && spent <= price * (base.bytes() - shaped.bytes());
}

template <unsigned Phase = 0>
__global__ __launch_bounds__(TPB) void rate_probe_kernel(RateInputWindow inputs, float half, double error_per_byte,
                                   const int* topology, RateChunkSample* samples,
                                   const DeviceBudgetGrid* grid = nullptr) {
  if constexpr (Phase != 0) {
    half = budget_grid_half<Phase>(grid, blockIdx.z);
    if (!(half > 0.f)) return;
    if constexpr (Phase == 1)
      if (!blockIdx.z) error_per_byte = 0.;
  }
  const unsigned offset = Phase == 1 ? blockIdx.z * gridDim.y : 0;
  __shared__ long long work[3 * (CS / sizeof(long long))];
  __shared__ double partial[TPB / 64];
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
  const auto bit = unsigned(topology[offset + block]);
  const auto near = capture_quote<true, true>(words, scratch, plans, bit);
  double error = 0.;
  for (int i = threadIdx.x; i < scalars; i += TPB) {
    loaded[i] = words[i];
    const double delta = double(source[i]) - reconstruct_selected_word(words[i], 2.f * half);
    error += delta * delta;
  }
  error = capture_sum(error, partial);
  const double near_error = near.stock == CS ? 0. : error;
  auto chosen = near;
  double additional = 0.;
  if (near.stock < CS && error_per_byte > 0.) {
    const double spent = shape_bit_planes(loaded, source, scalars, 2.f * half, error_per_byte);
    const double total = capture_sum(spent, partial);
    const auto shaped = capture_quote<true, true>(loaded, scratch, plans, bit);
    if (useful_shape(near, shaped, total, error_per_byte)) {
      chosen = shaped;
      additional = total;
    }
  }
  RateChunkSample record{near_error, near_error + additional, error, {}, near.bytes(), chosen.bytes()};
  for (unsigned j = 0; j < 4; ++j) {
    const auto stratum = 4u * sample + j;
    auto mixed = 0x9e3779b9u * (1u + 17u * block + stratum + (11u ^ 0xD3u));
    mixed ^= mixed >> 16;
    const auto group = stratum * 16u + mixed % 16u;
    const auto* dispersed = inputs.blocks[block] + group * batch_rice_group;
    double res = 0.;
    for (int i = threadIdx.x; i < batch_rice_group; i += TPB) {
      const float x = dispersed[i];
      const auto label = rice_qabs_sample(x, .5f / half, 2.f * half, half);
      if (label >= batch_escape) continue;
      const double difference = double(x) - reconstruct_selected_word(label, 2.f * half);
      res += difference * difference;
    }
    record.dispersed_grid_errors[j] = capture_sum(res, partial);
  }
  if (!threadIdx.x) samples[4u * (offset + block) + sample] = record;
}


// Temporarily store per-chunk Rice plans behind the actual packet directory.
// The payload is copied here only after the emit kernel has read every plan.
__device__ RicePlan* cached_rice_plans(byte* packet, unsigned chunks, unsigned chunk) {
  const auto prefix = (16u + 2u * chunks + 7u) & ~7u;
  return reinterpret_cast<RicePlan*>(packet + prefix) + chunk * batch_rice_groups;
}


__device__ void copy_deferred_wire(byte* destination, const byte* source, int bytes) {
  if (!(reinterpret_cast<std::uintptr_t>(destination) & 7u)) {
    auto* output_words = reinterpret_cast<unsigned long long*>(destination);
    const auto* input_words = reinterpret_cast<const unsigned long long*>(source);
    for (int i = threadIdx.x; i < bytes / 8; i += TPB) output_words[i] = input_words[i];
    const int tail = bytes & 7;
    if (int(threadIdx.x) < tail)
      destination[bytes - tail + threadIdx.x] = source[bytes - tail + threadIdx.x];
  } else {
    for (int i = threadIdx.x; i < bytes; i += TPB) destination[i] = source[i];
  }
}

__device__ RicePlan* direct_rice_plans(void* plans, unsigned chunks, std::size_t packet,
                                       unsigned chunk) {
  static_assert(sizeof(RicePlan) == batch_deferred_rice_plan_bytes);
  return static_cast<RicePlan*>(plans) + (packet * chunks + chunk) * batch_rice_groups;
}

template <bool Predict, bool Direct = false>
__global__ __launch_bounds__(TPB) void emit_cached_chunks(
    unsigned char* scratch, unsigned char* packets, int bytes, int chunks,
    std::size_t input_stride, std::size_t packet_stride, const int* sizes,
    const int* offsets = nullptr, void* rice_plans = nullptr) {
  const auto packet = std::size_t(blockIdx.y);
  const auto encoded = sizes[packet];
  const auto extent = encoded & batch_rice_size_mask;
  if (!extent || (encoded & (1 << 26)) || extent + 8 >= bytes) return;
  auto* packet_bytes = packets + packet * packet_stride;
  const auto entry = reinterpret_cast<const unsigned short*>(packet_bytes + 16)[blockIdx.x];
  const int length = entry & batch_extent_mask;
  auto* saved = scratch + packet * input_stride + blockIdx.x * CS;
  auto* destination = saved;
  if constexpr (Direct) destination = packet_bytes + offsets[packet * chunks + blockIdx.x];
  if (length == CS) {
    if constexpr (Direct) copy_deferred_wire(destination, saved, CS);
    return;
  }

  __shared__ long long work[3 * (CS / sizeof(long long))];
  auto* labels = reinterpret_cast<byte*>(work);
  auto* temporary = labels + CS;
  auto* transformed = temporary + CS;
  auto* selected = reinterpret_cast<unsigned long long*>(labels);
  const auto* saved_words = reinterpret_cast<const unsigned long long*>(saved);
  for (int i = threadIdx.x; i < CS / int(sizeof(long long)); i += TPB) selected[i] = saved_words[i];
  __syncthreads();
  if (entry & batch_rice_bit) {
    const auto* plan = Direct ? direct_rice_plans(rice_plans, chunks, packet, blockIdx.x)
                             : cached_rice_plans(packet_bytes, chunks, blockIdx.x);
    rice_emit<Predict>(reinterpret_cast<const unsigned*>(labels), plan,
                       reinterpret_cast<unsigned*>(temporary), destination);
    return;
  }

  int stored = CS;
  d_BIT_4(stored, labels, transformed, temporary);
  __syncthreads();
  const bool compressed = d_RZE_1(stored, transformed, labels, temporary);
  __syncthreads();
  if (!compressed || stored != length) __builtin_trap();
  copy_deferred_wire(destination, labels, stored);
}


struct WindowRatePartial {
  double nearest, squares, correction, correction_squares, byte_spread;
  std::size_t bytes;
};

struct WindowRate { double loss, radius, byte_spread; std::size_t bytes; };

__device__ WindowRate window_rate(const RateChunkSample* samples, unsigned count, bool shaped,
                                  double energy, WindowRatePartial* partial) {
  const unsigned lane = threadIdx.x;
  if (lane < count) {
    WindowRatePartial row{};
    double squares = 0., correction_squares = 0., byte_sum = 0., byte_squares = 0.;
    for (unsigned j = 0; j < 4; ++j) {
      const auto& sample = samples[4 * lane + j];
      const double difference = double(sample.near_bytes) - double(sample.selected_bytes);
      byte_sum += difference;
      byte_squares += difference * difference;
      const double extra = (shaped ? sample.selected_error : sample.near_error) -
                           sample.uncompressed_grid_error;
      row.correction += extra;
      correction_squares += extra * extra;
      for (double residual : sample.dispersed_grid_errors) {
        row.nearest += residual;
        squares += residual * residual;
      }
      row.bytes += shaped ? sample.selected_bytes : sample.near_bytes;
    }
    row.squares = (16. / 15.) * fmax(0., squares - row.nearest * row.nearest / 16.);
    row.correction_squares = (4. / 3.) * fmax(0., correction_squares - row.correction * row.correction / 4.);
    row.byte_spread = (4. / 3.) * fmax(0., byte_squares - byte_sum * byte_sum / 4.);
    partial[lane] = row;
  }
  __syncthreads();
  WindowRate result{};
  if (!lane) {
    WindowRatePartial total{};
    for (unsigned i = 0; i < count; ++i) {
      const auto& row = partial[i];
      total.nearest += row.nearest;
      total.squares += row.squares;
      total.correction += row.correction;
      total.correction_squares += row.correction_squares;
      total.byte_spread += row.byte_spread;
      total.bytes += row.bytes;
    }
    result = {(16. * total.nearest + 8. * total.correction) / energy,
               sqrt(256. * total.squares + 64. * total.correction_squares) / energy,
               total.byte_spread, total.bytes};
  }
  __syncthreads();
  return result;
}

__device__ float fit_budget_half(WindowRate measured, float probe, double target) {
  const double upper = measured.loss + 2. * measured.radius;
  if (!(upper > 0.)) return 0.f;
  const double requested = double(probe) * sqrt(target / upper);
  if (!(requested > 0.) || !isfinite(requested) || requested > FLT_MAX) return 0.f;
  float half = float(requested);
  if (double(half) > requested) half = nextafterf(half, 0.f);
  return half >= FLT_MIN && isfinite(2.f * half) && isfinite(.5f / half) ? half : 0.f;
}

__global__ void choose_budget_seed(const RateChunkSample* samples, unsigned count, float seed,
                                   double energy, double target, DeviceBudgetGrid* grid) {
  __shared__ WindowRatePartial partial[RateInputWindow::capacity];
  const auto nearest = window_rate(samples, count, false, energy, partial);
  const auto shaped = window_rate(samples, count, true, energy, partial);
  if (threadIdx.x) return;
  const float nearest_half = fit_budget_half(nearest, seed, target);
  grid->decision = {nearest_half > 0.f ? nearest_half : seed, 0., 1, 0, 0};
  grid->active = 0;
  if (shaped.bytes >= nearest.bytes ||
      double(nearest.bytes - shaped.bytes) <= 2. * sqrt(shaped.byte_spread)) return;
  const float shaped_half = fit_budget_half(shaped, seed, target);
  if (!(nearest_half > 0.f && shaped_half > 0.f)) return;
  grid->half[0] = nearest_half;
  grid->half[1] = shaped_half;
  grid->active = 1;
}

__global__ void choose_budget_refit(const RateChunkSample* samples, unsigned count, double price,
                                    double energy, double target, DeviceBudgetGrid* grid) {
  if (grid->active != 1) return;
  __shared__ WindowRatePartial partial[RateInputWindow::capacity];
  const auto nearest = window_rate(samples, count, false, energy, partial);
  const auto shaped = window_rate(samples + 4 * count, count, true, energy, partial);
  if (threadIdx.x) return;
  grid->active = 0;
  grid->decision.probes += 2;
  grid->decision.paired = 1;
  if (shaped.bytes >= nearest.bytes) return;
  if (shaped.loss + shaped.radius <= target) {
    grid->decision.half = grid->half[1];
    grid->decision.price = price;
    return;
  }
  const auto correction = fit_budget_half(shaped, grid->half[1], target);
  if (!(correction > 0.)) {
    grid->decision.half = 0.f;
    return;
  }
  if (correction >= grid->half[1]) return;
  grid->correction = correction;
  grid->nearest_bytes = nearest.bytes;
  grid->active = 2;
}

__global__ void choose_budget_correction(const RateChunkSample* samples, unsigned count, double price,
                                         double energy, DeviceBudgetGrid* grid) {
  if (grid->active != 2) return;
  __shared__ WindowRatePartial partial[RateInputWindow::capacity];
  const auto shaped = window_rate(samples, count, true, energy, partial);
  if (threadIdx.x) return;
  ++grid->decision.probes;
  grid->decision.corrected = 1;
  if (shaped.bytes < grid->nearest_bytes) {
    grid->decision.half = grid->correction;
    grid->decision.price = price;
  }
}

template <bool Xor, bool Preview, bool Rice, bool Predict, class Bounds,
          bool Deferred = false>
__global__ __launch_bounds__(TPB) void encode_chunks(
    const float* input, unsigned char* scratch, unsigned char* packets, int bytes,
    std::size_t input_stride, std::size_t packet_stride, Bounds bounds, float* preview, int* stock_chunks, const int* predictor_models, double bit_plane_price, bool bit_plane_guard, std::uint64_t* literals, void* rice_plans = nullptr, bool shifted=false) {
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
  auto* words = reinterpret_cast<unsigned long long*>(out);
  for (int i = threadIdx.x; i < raw_size / 8; i += TPB) words[i] = source_words[i];
  const int tail = raw_size & 7;
  if (int(threadIdx.x) < tail)
    out[raw_size - tail + threadIdx.x] = source[raw_size - tail + threadIdx.x];
  __syncthreads();

  int stored = raw_size;
  byte* swap = in; in = out; out = swap;
  const auto bound = batch_packet_bound(bounds, packet);
  const auto dg=shifted?dgrid_read(packets+packet*packet_stride):DGrid{};
  if(dg.on){
    for(unsigned j=threadIdx.x; j<raw_size/sizeof(float); j+=blockDim.x)
      reinterpret_cast<unsigned*>(out)[j]=dgrid_word(reinterpret_cast<const float*>(in)[j],2*bound,dg,base/sizeof(float)+j);
  }else d_QABS_4(stored, in, out, bound, INFINITY);
  __syncthreads();

  __shared__ RicePlan retained_plans[2][batch_rice_groups];
  __shared__ double rate_partial[TPB / 64];
  RateChoice retained;
  unsigned retained_index = 0;
  const bool retain_quote = bit_plane_price > 0. && raw_size == CS && bit_plane_guard;
  if (retain_quote) {
    const auto* base_words = reinterpret_cast<const unsigned*>(out);
    auto* alternate = reinterpret_cast<unsigned*>(in);
    const auto bit = Predict ? unsigned(predictor_models[packet]) : batch_rice_no_prediction;
    retained = capture_quote<Rice, Predict>(base_words, temp, retained_plans[0], bit);
    if (retained.stock < CS) {
      for (int i = threadIdx.x; i < CS / int(sizeof(float)); i += TPB) alternate[i] = base_words[i];
      __syncthreads();
      const auto local = shape_bit_planes(alternate, reinterpret_cast<const float*>(source),
                                         CS / int(sizeof(float)), 2 * bound, bit_plane_price,dg,base/sizeof(float));
      const auto extra = capture_sum(local, rate_partial);
      const auto shaped = capture_quote<Rice, Predict>(alternate, temp, retained_plans[1], bit);
      if (useful_shape(retained, shaped, extra, bit_plane_price)) {
        retained = shaped;
        retained_index = 1;
        swap = in; in = out; out = swap;
      }
    }
    __syncthreads();
  } else if (bit_plane_price > 0. && raw_size == CS) {
    shape_bit_planes(reinterpret_cast<unsigned*>(out), reinterpret_cast<const float*>(source),
                     raw_size / int(sizeof(float)), 2 * bound, bit_plane_price,dg,base/sizeof(float));
    __syncthreads();
  }
  float* preview_chunk = nullptr;
  if constexpr (Preview) {
    preview_chunk = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(preview) +
                                             packet * input_stride + base);
    const auto* selected = reinterpret_cast<const int*>(out);
    const float step = 2 * bound;
    for (int i = threadIdx.x; i < raw_size / int(sizeof(float)); i += TPB) {
      preview_chunk[i] = dgrid_value(selected[i], step, dg,base/sizeof(float)+i);
      if (literals && raw_size == CS) {
        const std::uint64_t mask = __ballot(static_cast<unsigned>(selected[i]) >= batch_escape);
        if (!(threadIdx.x & 63u)) {
          const auto word = (packet * input_stride + base) / (sizeof(float) * 64) + i / 64;
          literals[word] = mask;
        }
      }
    }
    __syncthreads();
  }

  if constexpr (Deferred) {
    static_assert(!Xor && Preview && Rice);
    const auto* labels = reinterpret_cast<const unsigned*>(out);
    const auto bit = Predict ? unsigned(predictor_models[packet]) : batch_rice_no_prediction;
    const auto* plans = retained_plans[retained_index];
    const auto choice = retain_quote ? retained :
        capture_quote<true, Predict>(labels, temp, retained_plans[retained_index], bit);
    const bool rice = choice.rice < choice.stock;
    const bool raw = choice.stock == CS;
    auto* packet_bytes = packets + packet * packet_stride;
    auto* destination = reinterpret_cast<unsigned long long*>(scratch + packet * input_stride + base);
    const auto* selected = raw ? source_words : reinterpret_cast<const unsigned long long*>(out);
    auto* preview_words = reinterpret_cast<unsigned long long*>(preview_chunk);
    for (int i = threadIdx.x; i < CS / int(sizeof(long long)); i += TPB) {
      destination[i] = selected[i];
      if (raw) preview_words[i] = selected[i];
    }
    if (rice && threadIdx.x < batch_rice_groups) {
      auto* destination_plans = rice_plans ? direct_rice_plans(rice_plans, gridDim.x, packet, chunk)
          : cached_rice_plans(packet_bytes, gridDim.x, chunk);
      destination_plans[threadIdx.x] = plans[threadIdx.x];
    }
    if (!threadIdx.x) {
      stock_chunks[packet * gridDim.x + chunk] = choice.stock | (rice && choice.predicted ? 0x8000 : 0);
      reinterpret_cast<unsigned short*>(packet_bytes + 16)[chunk] =
          (rice ? choice.rice | batch_rice_bit : choice.stock);
    }
    return;
  }
  if constexpr (Xor) {
    swap = in; in = out; out = swap;
    d_XOR_4(stored, in, out, temp);
    __syncthreads();
  }
  bool force_raw = false;
  if constexpr (Rice) {

    if (raw_size == CS) {
      const auto* labels = reinterpret_cast<const unsigned*>(out);
      const auto bit = Predict ? unsigned(predictor_models[packet]) : batch_rice_no_prediction;
      auto* plans = retained_plans[retained_index];
      const auto choice = retain_quote ? retained : capture_quote<true, Predict>(labels, temp, plans, bit);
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
    d_BIT_4(stored, in, out, temp);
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

template <class Bounds>
void launch_batch_chunks(bool use_xor, const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, const Bounds& bounds, hipStream_t stream, float* preview, int* stock_chunks, int* predictor_models, bool deferred, void* rice_plans) {
  const dim3 grid(chunks, count);
  const bool shifted=dither_grid_scope && preview && !use_xor;
  if(shifted){
    std::uint32_t keys[2];
    draw_dither_keys(keys);
    const unsigned a = keys[0], b = keys[1];
    initialize_dither_headers<<<count,256,0,stream>>>(input,input_stride,packets,packet_stride,bytes,a,b);
    checked(hipGetLastError()); ++dither_calls.batches; dither_calls.packets+=count;
  }
  if (deferred && predictor_models) {
    rice_nominate<Bounds><<<count, 256, 0, stream>>>(input, input_stride, bounds, predictor_models, {},nullptr,shifted?packets:nullptr,packet_stride);
    checked(hipGetLastError());
    encode_chunks<false, true, true, true, Bounds, true><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bounds, preview, stock_chunks,
        predictor_models, capture_bit_plane_price, capture_bit_plane_guard, rate_literals, rice_plans,shifted);
  } else if (deferred) {
    encode_chunks<false, true, true, false, Bounds, true><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bounds, preview, stock_chunks,
        nullptr, capture_bit_plane_price, capture_bit_plane_guard, rate_literals, rice_plans,shifted);
  } else if (stock_chunks && predictor_models && bytes == int(batch_max_values * sizeof(float))) {
    rice_nominate<Bounds><<<count, 256, 0, stream>>>(input, input_stride, bounds, predictor_models, {},nullptr,shifted?packets:nullptr,packet_stride);
    checked(hipGetLastError());
    encode_chunks<false, true, true, true, Bounds><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bounds, preview, stock_chunks, predictor_models, !use_xor && preview ? capture_bit_plane_price : 0., capture_bit_plane_guard, rate_literals,nullptr,shifted);
  } else if (stock_chunks)
    encode_chunks<false, true, true, false, Bounds><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bounds, preview, stock_chunks, nullptr, !use_xor && preview ? capture_bit_plane_price : 0., capture_bit_plane_guard, rate_literals,nullptr,shifted);
  else if (preview)
    encode_chunks<false, true, false, false, Bounds><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bounds, preview, nullptr, nullptr, !use_xor && preview ? capture_bit_plane_price : 0., capture_bit_plane_guard, rate_literals,nullptr,shifted);
  else if (use_xor)
    encode_chunks<true, false, false, false, Bounds><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bounds, nullptr, nullptr, nullptr, !use_xor && preview ? capture_bit_plane_price : 0., capture_bit_plane_guard, rate_literals,nullptr,shifted);
  else
    encode_chunks<false, false, false, false, Bounds><<<grid, TPB, 0, stream>>>(
        input, scratch, packets, bytes, input_stride, packet_stride, bounds, nullptr, nullptr, nullptr, !use_xor && preview ? capture_bit_plane_price : 0., capture_bit_plane_guard, rate_literals,nullptr,shifted);
  checked(hipGetLastError());
}

}  // namespace


__device__ float real_route_normalize(double requested) {
  if (!(requested>0.) || !isfinite(requested) || requested>FLT_MAX) return 0.f;
  float half=float(requested);
  if (double(half)>requested) half=nextafterf(half,0.f);
  return half>=FLT_MIN && isfinite(half*2.f) && isfinite(.5f/half) ? half : 0.f;
}

__device__ float real_route_causal_half(RealRouteOffer offer, unsigned blocks,
                                       double energy, unsigned active, bool generic) {
  // V2 is scoped to exact real input. Its target norm is inside the same
  // corridor that will be used by the native Real reconstruction.
  const double target=energy*fmin(fmax(1.,offer.norm_lo),offer.norm_hi);
  const double radial=sqrt(target)-sqrt(energy);
  const double budget=offer.direction*target-radial*radial;
  if (!(budget>0.)) return 0.f;
  const double minimum=fmax(double(FLT_MIN),sqrt(energy)/(2.*0x1p31*(1.-0x1p-18)));
  const float real=real_route_normalize(fmax(minimum,sqrt(3.*budget/active)));
  if (!generic || !(real>0.f)) return real;

  double mass=energy;
  if (offer.mass_mode && offer.stage_amplitudes && offer.stage_energy>0.) {
    constexpr double complex_per_block=16.*(CS/sizeof(float));
    const double count=offer.mass_mode==1 ? double(active) : 2.*complex_per_block*blocks;
    mass=offer.stage_energy*count/(2.*double(offer.stage_amplitudes));
  }
  const double stock_direction=fmin(nextafter(1.,0.),offer.direction*mass/energy);
  const float stock=real_route_normalize(sqrt(3.*stock_direction*energy/active));
  // Comparing with a finer stock grid systematically favors Real. Give
  // the stock forecast the wider of both initial grids before screening.
  return stock>0.f ? fmaxf(real,stock) : 0.f;
}

// Two disjoint, block-dependent samples. Each Real chunk covers precisely
// the same amplitudes as the corresponding two interleaved stock chunks.
__global__ __launch_bounds__(TPB) void real_route_probe(const float* values, unsigned blocks,
    RealRouteOffer offer, const RealRouteInput* input, RealRouteChunk* output) {
  __shared__ float half;
  const unsigned lane=threadIdx.x, block=blockIdx.y, record=blockIdx.x;
  auto& result=output[block*real_route_records+record];
  if (!lane) {
    double energy=0., imaginary=0.;
    unsigned active=0, template_viable=0;
    for (unsigned i=0;i<blocks;++i) {
      energy+=input[i].norm;
      imaginary+=input[i].imag;
      active+=input[i].live;
      template_viable|=input[i].viable;
    }
    half=0.f;
    if (energy>0. && isfinite(energy) && imaginary==0. && active && !template_viable && input[block].live) {
      const double seed=offer.causal_grids
          ? real_route_causal_half(offer,blocks,energy,active,record%3u!=0u)
          : sqrt(3.*offer.direction*energy/active);
      if (seed>=FLT_MIN && seed<=FLT_MAX/2.f && sqrt(energy)*(.5f/float(seed))<0x1p31*(1.-0x1p-20))
        half=float(seed);
    }
  }
  __syncthreads();
  if (half==0.f) {
    if (!lane) result={0u,0u,0.f};
    return;
  }

  constexpr unsigned count=CS/sizeof(float), complex_count=16u*count;
  const unsigned sample=record/3u, kind=record%3u;
  const unsigned chunk=(5u*block+3u)%8u+8u*sample;
  const auto* data=values+2u*std::size_t(block)*complex_count;
  __shared__ unsigned long long work[2 * (CS / sizeof(unsigned long long))];
  auto* source=reinterpret_cast<float*>(work);
  auto* labels=reinterpret_cast<unsigned*>(source+count);
  unsigned live=0;
  for (unsigned i=lane;i<count;i+=TPB) {
    const auto x=kind ? data[(2u*chunk+kind-1u)*count+i] : data[2u*(chunk*count+i)];
    source[i]=x;
    live|=__float_as_uint(x)&0x7fffffffu;
  }
  if (!__syncthreads_or(live!=0u)) {
    if (!lane) result={2u,1u,half};
    return;
  }
  int extent=CS;
  d_QABS_4(extent,reinterpret_cast<byte*>(source),reinterpret_cast<byte*>(labels),half,INFINITY);
  __syncthreads();
  // The BIT transition bitmap fits in the original-value half of LDS.
  auto* scratch=reinterpret_cast<byte*>(source);
  if (kind) {
    // Native stock can also choose Rice. This probe keeps all labels on the
    // same seed and uses the ordinary nonpredictive Rice quote.
    __shared__ RicePlan plans[batch_rice_groups];
    const auto rate=capture_quote<true,false>(labels,scratch,plans,batch_rice_no_prediction);
    if (!lane) result={rate.bytes(),1u,half};
  } else {
    __shared__ unsigned waves[TPB/64];
    const auto rate=stock_chunk_quote(labels,scratch,waves);
    if (!lane) result={unsigned(rate),1u,half};
  }
}

void submit_real_route(const float* values, unsigned blocks, RealRouteOffer offer,
                       const RealRouteInput* input, RealRouteChunk* output, hipStream_t stream) {
  real_route_probe<<<dim3(real_route_records,blocks),TPB,0,stream>>>(
      values,blocks,offer,input,output);
  checked(hipGetLastError());
}

void submit_rate_probe(RateInputWindow inputs, unsigned count, float half, double error_per_byte,
                       int* topology, RateChunkSample* samples, hipStream_t stream) {
  rice_nominate<float><<<count, 256, 0, stream>>>(nullptr, 0, half, topology, inputs);
  checked(hipGetLastError());
  rate_probe_kernel<0><<<dim3(4, count), TPB, 0, stream>>>(inputs, half, error_per_byte, topology, samples);
  checked(hipGetLastError());
}


std::size_t budget_grid_scratch_bytes(unsigned count) {
  return sizeof(DeviceBudgetGrid) + count * (8 * sizeof(RateChunkSample) + 2 * sizeof(int));
}

void submit_budget_grid(RateInputWindow inputs, unsigned count, float seed, double price,
                        double energy, double target, void* scratch,
                        BudgetGridDecision* host, hipStream_t stream) {
  static_assert(alignof(DeviceBudgetGrid) >= alignof(RateChunkSample));
  auto* grid = static_cast<DeviceBudgetGrid*>(scratch);
  auto* samples = reinterpret_cast<RateChunkSample*>(grid + 1);
  auto* topology = reinterpret_cast<int*>(samples + 8 * count);

  submit_rate_probe(inputs, count, seed, price, topology, samples, stream);
  choose_budget_seed<<<1, RateInputWindow::capacity, 0, stream>>>(samples, count, seed, energy,
                                                                  target, grid);
  rice_nominate<float, 1><<<dim3(count, 2), 256, 0, stream>>>(nullptr, 0, 0.f, topology, inputs, grid);
  rate_probe_kernel<1><<<dim3(4, count, 2), TPB, 0, stream>>>(inputs, 0.f, price, topology, samples, grid);
  choose_budget_refit<<<1, RateInputWindow::capacity, 0, stream>>>(samples, count, price, energy, target, grid);
  rice_nominate<float, 2><<<count, 256, 0, stream>>>(nullptr, 0, 0.f, topology, inputs, grid);
  rate_probe_kernel<2><<<dim3(4, count), TPB, 0, stream>>>(inputs, 0.f, price, topology, samples, grid);
  choose_budget_correction<<<1, RateInputWindow::capacity, 0, stream>>>(samples, count, price, energy, grid);
  checked(hipGetLastError());
  checked(hipMemcpyAsync(host, &grid->decision, sizeof(*host), hipMemcpyDeviceToHost, stream));
}

void encode_batch_chunks(bool use_xor, const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, float eb, hipStream_t stream, float* preview, int* stock_chunks, int* predictor_models, bool deferred, void* rice_plans) {
  launch_batch_chunks(use_xor, input, scratch, packets, bytes, chunks,
                      input_stride, packet_stride, count, eb, stream, preview, stock_chunks, predictor_models, deferred, rice_plans);
}

void encode_batch_chunks(bool use_xor, const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, const BatchPacketBounds& bounds, hipStream_t stream, float* preview, int* stock_chunks, int* predictor_models, bool deferred, void* rice_plans) {
  launch_batch_chunks(use_xor, input, scratch, packets, bytes, chunks,
                      input_stride, packet_stride, count, bounds, stream, preview, stock_chunks, predictor_models, deferred, rice_plans);
}


void emit_deferred_chunks(unsigned char* scratch, unsigned char* packets, int bytes, int chunks,
                          std::size_t input_stride, std::size_t packet_stride, unsigned count,
                          const int* sizes, bool predict, hipStream_t stream) {
  const dim3 grid(chunks, count);
  if (predict)
    emit_cached_chunks<true><<<grid, TPB, 0, stream>>>(
        scratch, packets, bytes, chunks, input_stride, packet_stride, sizes);
  else
    emit_cached_chunks<false><<<grid, TPB, 0, stream>>>(
        scratch, packets, bytes, chunks, input_stride, packet_stride, sizes);
  checked(hipGetLastError());
}


void emit_deferred_direct_chunks(unsigned char* scratch, unsigned char* packets, int bytes, int chunks,
                                std::size_t input_stride, std::size_t packet_stride, unsigned count,
                                const int* sizes, const int* offsets, void* rice_plans, bool predict,
                                hipStream_t stream) {
  const dim3 grid(chunks, count);
  if (predict)
    emit_cached_chunks<true, true><<<grid, TPB, 0, stream>>>(
        scratch, packets, bytes, chunks, input_stride, packet_stride, sizes, offsets, rice_plans);
  else
    emit_cached_chunks<false, true><<<grid, TPB, 0, stream>>>(
        scratch, packets, bytes, chunks, input_stride, packet_stride, sizes, offsets, rice_plans);
  checked(hipGetLastError());
}

}  // namespace hippfpl::detail
