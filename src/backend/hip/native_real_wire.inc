// Included inside the native Pair codec's private namespace. The representative
// workspace holds exactly one FP32 real for every original complex amplitude.
namespace real_codec {
namespace wire = compression::real_wire;

constexpr unsigned threads = 256;
constexpr std::uint64_t invalid_stock_quote = std::numeric_limits<std::uint64_t>::max();
static_assert(kIn == wire::amplitudes && wire::raw_bytes == pair::kBlockBytes);
static_assert(pair::kStride >= wire::raw_bytes + wire::gain_bytes);

struct Stats {
  unsigned windows = 0, eligible = 0, kept = 0, replaced_pair = 0;
  unsigned exact_real = 0, quality_fallback = 0, rate_fallback = 0;
  unsigned direction_only = 0, norm_only = 0, direction_and_norm = 0;
  unsigned previews = 0, packs = 0, stock_quotes = 0, stock_cached = 0;
  unsigned direct_windows = 0, direct_no_budget = 0, direct_range = 0;
  unsigned direct_first_pass = 0, direct_grid_refined = 0, direct_norm_refined = 0;
  unsigned direct_corrected_pass = 0, direct_kept = 0;
  unsigned joint_attempts = 0, joint_no_interval = 0, joint_remeasured = 0;
  unsigned joint_pass = 0, joint_measure_rejected = 0, joint_v3_fallback = 0, joint_kept = 0;
  unsigned gain_measured = 0, gain_pass = 0, gain_kept = 0;
  unsigned gain_audit_rejected = 0, gain_audit_ideal = 0, gain_audit_fp32 = 0, gain_audit_shorter = 0;
  unsigned local_tried = 0, local_pass = 0, local_kept = 0, local_raw_blocks = 0;
  unsigned grid_tried = 0, grid_nonwire = 0, grid_gain = 0, grid_feasible = 0, grid_kept = 0;
  unsigned grid_multi_tried = 0, grid_multi_blocks = 0, grid_multi_feasible = 0;
  unsigned grid_multi_kept = 0, grid_multi_kept_blocks = 0;
  unsigned grid_after_missing = 0, grid_after_quality = 0, grid_after_rate = 0;
  std::uint64_t stored = 0, saved = 0;
  double ms = 0.;
};

static __global__ void gather(const float2* source, float* real, std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) real[i] = source[i].x;
}

// Match generate_labels exactly while reading the AoS input only once.
static __global__ __launch_bounds__(TPB) void gather_labels(
    const float2* source, float* real, unsigned* labels, float bound) {
  __shared__ unsigned long long workspace[2 * (CS / sizeof(unsigned long long))];
  auto* original = reinterpret_cast<float*>(workspace);
  auto* symbols = reinterpret_cast<unsigned*>(original + pair::kChunkScalars);
  const auto start = std::size_t(blockIdx.x) * pair::kChunkScalars;
  for (unsigned i = threadIdx.x; i < pair::kChunkScalars; i += TPB) {
    const float value = source[start + i].x;
    original[i] = value;
    real[start + i] = value;
  }
  __syncthreads();
  int extent = CS;
  d_QABS_4(extent, reinterpret_cast<byte*>(original), reinterpret_cast<byte*>(symbols), bound,
           std::numeric_limits<float>::infinity());
  __syncthreads();
  for (unsigned i = threadIdx.x; i < pair::kChunkScalars; i += TPB) labels[start + i] = symbols[i];
}

// Translate the label quote to the same per-chunk and whole-block choices
// made by native_pair_pfpl::make_headers. Only the winning candidate is packed.
static __global__ void preview_layout(const native_pair_rate::Chunk* quote, pair::Chunk* chunks,
                                     pair::Block* sizes, unsigned* raw_chunks) {
  const auto base = blockIdx.x * pair::kChunksPerBlock;
  unsigned end = pair::kNativeHeaderBytes, nonzero = 0, raw_mask = 0;
  for (unsigned i = 0; i < pair::kChunksPerBlock; ++i) {
    const auto row = quote[base + i];
    chunks[base + i] = {row.bytes, row.live, end};
    end += row.bytes;
    nonzero |= row.live;
    raw_mask |= unsigned(row.bytes == CS) << i;
  }
  raw_chunks[blockIdx.x] = raw_mask;
  if (!nonzero) sizes[blockIdx.x] = {0u, pair::zero_block};
  else if (end + pinned::kParameterBytes >= pair::kBlockBytes)
    sizes[blockIdx.x] = {pair::kBlockBytes, pair::raw_block};
  else sizes[blockIdx.x] = {end, pair::native_block};
}

static __global__ void check_chunk_modes(const pair::Chunk* chunks, const pair::Block* sizes,
                                        const unsigned* raw_chunks, unsigned* faults) {
  if (sizes[blockIdx.x].kind != pair::native_block) return;
  const auto base = blockIdx.x * pair::kChunksPerBlock;
  unsigned raw_mask = 0;
  for (unsigned i = 0; i < pair::kChunksPerBlock; ++i)
    raw_mask |= unsigned(chunks[base + i].length == CS) << i;
  if (raw_mask != raw_chunks[blockIdx.x]) atomicOr(faults, 1u);
}

template<bool CollectCross, bool Scale = false>
static __global__ void measure(const float2* source, const float* real, const unsigned* labels,
                               const pair::Chunk* chunks, const pair::Block* sizes,
                               float bound, Initial* output, double* lattice_energy, float gain) {
  const unsigned lane = threadIdx.x;
  const auto first = std::size_t(blockIdx.x) * kIn;
  const bool measure_lattice = lattice_energy && sizes[blockIdx.x].kind == pair::native_block;
  double lattice = 0.;
  double cross = 0.;
  Initial local{};
  for (unsigned i = lane; i < kIn; i += threads) {
    const auto at = first + i;
    auto q = pair::accepted_scalar(real, labels, chunks, sizes, at, bound);
    if constexpr (Scale) q *= gain;
    const auto x = source[at];
    observe(local, x, make_float2(q, 0.f));
    if (measure_lattice && chunks[at / pair::kChunkScalars].length != CS && labels[at] < pinned::kEscape) {
      lattice += double(q) * q;
      if constexpr (CollectCross) cross += (double(q) - x.x) * q;
    }
  }
  __shared__ Initial sums[threads];
  __shared__ double lattices[threads];
  __shared__ double crosses[CollectCross ? threads : 1];
  sums[lane] = local;
  if (measure_lattice) lattices[lane] = lattice;
  if constexpr (CollectCross) {
    if (measure_lattice) crosses[lane] = cross;
  }
  __syncthreads();
  for (unsigned stride = threads / 2; stride; stride /= 2) {
    if (lane < stride) {
      sums[lane] = add(sums[lane], sums[lane + stride]);
      if (measure_lattice) lattices[lane] += lattices[lane + stride];
      if constexpr (CollectCross) {
        if (measure_lattice) crosses[lane] += crosses[lane + stride];
      }
    }
    __syncthreads();
  }
  if (!lane) {
    output[blockIdx.x] = sums[0];
    if (lattice_energy) {
      lattice_energy[blockIdx.x] = measure_lattice ? lattices[0] : 0.;
      if constexpr (CollectCross)
        lattice_energy[gridDim.x + blockIdx.x] = measure_lattice ? crosses[0] : 0.;
    }
  }
}

static __global__ void prepare_reload(const Reload* items, unsigned count, float* real,
                                     pair::DecodeItem* decoded) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto item = items[i];
  const auto kind = item.length == wire::raw_bytes ? pair::raw_block : pair::native_block;
  decoded[i] = {item.packet, real + std::size_t(i) * kIn, {item.length, kind}, item.bound};
}

static __global__ void scatter(const Reload* items, const float* real, unsigned* failures) {
  if (*failures) return;
  const auto block = blockIdx.x;
  const auto item = items[block];
  const auto* source = real + std::size_t(block) * kIn;
  if (item.real_gain) {
    const auto bits = unsigned(pair::read_word(item.packet + item.length, wire::gain_bytes));
    if (bits < 0x00800000u || bits >= 0x7f800000u) {
      if (!threadIdx.x) atomicOr(failures, 1u);
      return;
    }
    const float gain = __uint_as_float(bits);
    for (unsigned i = threadIdx.x; i < kIn; i += threads)
      item.output[i] = make_float2(source[i] * gain, 0.f);
  } else {
    for (unsigned i = threadIdx.x; i < kIn; i += threads) item.output[i] = make_float2(source[i], 0.f);
  }
}

static __global__ void append_gain(const pair::Block* sizes, byte* packets, float gain) {
  const auto block = blockIdx.x;
  const auto size = sizes[block].stored;
  if (!size) return;
  auto* target = packets + std::size_t(block) * pair::kStride + size;
  const auto bits = __float_as_uint(gain);
  for (unsigned i = 0; i < wire::gain_bytes; ++i) target[i] = byte(bits >> (8u * i));
}

static __global__ void write_raw_real(const unsigned* selected, const float* real, byte* packets) {
  const auto block = blockIdx.x;
  if (!selected[block]) return;
  const auto* source = real + std::size_t(block) * kIn;
  auto* target = reinterpret_cast<float*>(packets + std::size_t(block) * pair::kStride);
  for (unsigned i = threadIdx.x; i < kIn; i += threads) target[i] = source[i];
}

template<class State>
std::uint64_t quote_stock(State& p, const float2* source, unsigned blocks, float bound) {
  ++p.real_stats.stock_quotes;
  const auto chunks = blocks * pinned::kChunksPerBlock;
  hipLaunchKernelGGL(native_pair_rate::quote_chunks, dim3(chunks), dim3(TPB), 0, p.queue,
                     reinterpret_cast<const float*>(source), nullptr, bound, p.quotes.data);
  pinned::check(hipGetLastError());
  p.get(p.host_quotes.data(), p.quotes.data, chunks);
  p.wait();
  std::uint64_t bytes = 0;
  for (unsigned i = 0; i < blocks; ++i) {
    const auto* begin = p.host_quotes.data() + i * pinned::kChunksPerBlock;
    const auto* end = begin + pinned::kChunksPerBlock;
    if (std::any_of(begin, end, [](auto chunk) { return chunk.live > 1; })) return invalid_stock_quote;
    const auto stock = quoted_nested(begin, pinned::kChunksPerBlock);
    bytes += pinned::kEnvelopeBytes + stock +
        (stock && stock != pinned::kBlockBytes ? pinned::kParameterBytes : 0);
  }
  return bytes;
}

inline bool label_range(double source_norm, float bound) {
  return std::sqrt(source_norm) * double(.5f / bound) < 0x1p31 * (1. - 0x1p-20);
}

inline double minimum_grid(double source_norm) {
  // Guard the rounded reciprocal and the signed integer conversion in QABS.
  return std::max(double(std::numeric_limits<float>::min()),
                  std::sqrt(source_norm) / (2. * 0x1p31 * (1. - 0x1p-18)));
}

struct RealPreview { Initial total; double lattice, lattice_cross; std::uint64_t bytes; };

// Let t be the fractional change in grid pitch. Only the native integer
// labels move, so Q(t)=Q+L(2t+t²) and E(t)=E+2Bt+Lt², where B is the
// real error's overlap with the movable part. The modeled E(t)-D Q(t)
// is a convex quadratic. Intersect its roots with the norm corridor and
// favor preserving the input norm within that joint interval.
inline bool joint_bound(const RealPreview& preview, NativePairCodec::Offer offer, float bound, float& revised) {
  const long double n = preview.total.n, q = preview.total.m.q, e = preview.total.m.e;
  const long double l = preview.lattice, cross = preview.lattice_cross, d = offer.direction;
  if (!(n > 0.L && q >= l && l > 0.L && e >= 0.L && d > 0.L && d < 1.L &&
        offer.norm_lo > 0. && offer.norm_hi >= offer.norm_lo) ||
      !std::isfinite(n) || !std::isfinite(q) || !std::isfinite(e) || !std::isfinite(cross) ||
      !std::isfinite(offer.norm_hi)) return false;

  const auto a = (1.L - d) * l;
  const auto b = cross - d * l;
  const auto c = e - d * q;
  const auto delta = std::fma(-a, c, b * b);
  if (delta < 0.L || !std::isfinite(delta)) return false;
  const auto root = -b - std::copysign(std::sqrt(delta), b);
  const auto first = root / a;
  const auto second = root != 0.L ? c / root : first;
  const auto direction_lo = std::min(first, second), direction_hi = std::max(first, second);
  const auto norm_lo = n * offer.norm_lo, norm_hi = n * offer.norm_hi;
  if (!(norm_hi > q - l)) return false;
  const auto norm_shift = [&](long double target) {
    const auto rel = (target - q) / l;
    return rel <= -1.L ? -1.L : rel / (std::sqrt(1.L + rel) + 1.L);
  };
  auto lo = std::max(direction_lo, norm_shift(norm_lo));
  auto hi = std::min(direction_hi, norm_shift(norm_hi));
  if (!(hi >= lo && hi > -1.L)) return false;

  // Leave room for the final FP32 multiply at a radial endpoint when the
  // intersection allows it. The following device measure is authoritative.
  const auto margin = std::min((norm_hi - norm_lo) / 4.L,
                               n * (2.L * std::numeric_limits<float>::epsilon()));
  const auto inside_lo = std::max(lo, norm_shift(norm_lo + margin));
  const auto inside_hi = std::min(hi, norm_shift(norm_hi - margin));
  if (inside_lo <= inside_hi) {
    lo = inside_lo;
    hi = inside_hi;
  }
  const auto step_lo = bound * (1.L + lo), step_hi = bound * (1.L + hi);
  const auto norm_target = norm_shift(std::clamp(n, norm_lo, norm_hi));
  const auto selected = bound * (1.L + std::clamp(norm_target, lo, hi));
  if (!normalize_bound(double(selected), revised)) return false;
  if (revised < step_lo) revised = std::nextafter(revised, std::numeric_limits<float>::infinity());
  return revised != bound && revised >= step_lo && revised <= step_hi && std::isfinite(2.f * revised);
}

// Propose the closest adjustment into the interior of the norm corridor, and
// test the additive certificate before scheduling a device measurement.
inline float propose_gain(Initial m, NativePairCodec::Offer offer) {
  if (!(m.n > 0. && m.m.q > 0. && offer.norm_lo > 0. && offer.norm_hi >= offer.norm_lo)) return 1.f;
  const double ratio = m.m.q / m.n;
  if (!std::isfinite(ratio) || (ratio >= offer.norm_lo && ratio <= offer.norm_hi)) return 1.f;
  const double margin = std::min((offer.norm_hi - offer.norm_lo) / 4.,
                                 4. * std::numeric_limits<float>::epsilon());
  const auto target = std::clamp(ratio, offer.norm_lo + margin, offer.norm_hi - margin);
  const float gain = float(std::sqrt(target / ratio));
  if (gain == 1.f || !(gain >= std::numeric_limits<float>::min()) || !std::isfinite(gain)) return 1.f;
  const double g = gain, shift = g - 1.;
  const double scaled_error = g*g*m.m.e + 2.*g*shift*(m.m.mr - m.n) + shift*shift*m.n;
  return scaled_error <= offer.direction * (g*g*m.m.q) ? gain : 1.f;
}

// On a rejected candidate, measure whether the same labels would pass with the
// E/Q-minimizing gain. This does not change the persisted packet selection.
inline float audit_gain(Initial m, NativePairCodec::Offer offer) {
  if (!(m.n > 0. && m.m.q > 0. && m.m.mr > 0. &&
        offer.norm_lo > 0. && offer.norm_hi >= offer.norm_lo)) return 1.f;
  const double ratio = m.m.q / m.n;
  const double margin = std::min((offer.norm_hi - offer.norm_lo) / 4.,
                                 4. * std::numeric_limits<float>::epsilon());
  const double gain = std::clamp(m.n / m.m.mr,
      std::sqrt((offer.norm_lo + margin) / ratio), std::sqrt((offer.norm_hi - margin) / ratio));
  if (!std::isfinite(gain) || !(gain >= std::numeric_limits<float>::min()) ||
      gain > std::numeric_limits<float>::max()) return 1.f;
  const double shift = gain - 1.;
  const double error = gain*gain*m.m.e + 2.*gain*shift*(m.m.mr - m.n) + shift*shift*m.n;
  return error <= offer.direction * gain*gain*m.m.q ? float(gain) : 1.f;
}

// The existing Pair projection reads the entire input, even on shape rejection.
// Its realness statistics are steering only. Accepted labels and chunk modes
// below determine the quality of the actually persisted real packet.
#include "backend/hip/native_real_local_grid_repair.inc"

template<class State>
bool encode(State& p, const float2* source, unsigned blocks, double stock_bound, bool incumbent) {
  auto& stats = p.real_stats;
  ++stats.windows;
  const bool preview = p.real_preview;
  const bool direct = p.real_direct;
  const bool joint = p.real_joint;
  Initial observed{};
  if (preview) {
    observed.n = p.real_source_n;
    observed.imag_energy = p.real_source_imag;
    observed.active = p.real_source_active;
  } else {
    for (unsigned i = 0; i < blocks; ++i) observed = add(observed, p.host_totals[i]);
  }
  if (!(observed.n > 0.) || !std::isfinite(observed.n) || !std::isfinite(observed.imag_energy) ||
      observed.imag_energy > p.offer.direction * p.offer.norm_hi * observed.n * (1. + 2e-10))
    return false;
  ++stats.eligible;
  stats.exact_real += observed.imag_energy == 0.;
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] { return std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - start).count(); };
  const auto reject = [&](unsigned& counter) { ++counter; stats.ms += elapsed(); return false; };

  float stock_grid = 0.f;
  const bool stock_grid_valid = normalize_bound(stock_bound, stock_grid);
  float bound = stock_grid;
  double target_norm = 0., real_budget = 0., grid_floor = 0.;
  if (direct) {
    ++stats.direct_windows;
    target_norm = std::clamp(1., p.offer.norm_lo, p.offer.norm_hi) * observed.n;
    const double real_norm = std::max(0., observed.n - observed.imag_energy);
    const double radial = std::sqrt(target_norm) - std::sqrt(real_norm);
    real_budget = p.offer.direction * target_norm - observed.imag_energy - radial * radial;
    if (!(real_budget > 0.) || !observed.active) return reject(stats.direct_no_budget);
    // QABS spacing is 2*bound. A uniform cell has mean squared error bound^2/3.
    // Nonzero real support is at most observed.active. This model only proposes a grid.
    grid_floor = minimum_grid(observed.n);
    const double model_grid = std::sqrt(3. * real_budget / double(observed.active));
    if (!normalize_bound(std::max(model_grid, grid_floor), bound) || !label_range(observed.n, bound))
      return reject(stats.direct_range);
  } else if (!stock_grid_valid) return reject(stats.rate_fallback);
  std::uint64_t stock_bytes = preview ? p.real_stock_quote : 0u;
  if (stock_bytes) ++stats.stock_cached;
  // The energy gives a conservative upper bound on every scalar before
  // quantization. When it proves the int32 label range, defer an uncached
  // stock quote until the real candidate is feasible and beats Pair.
  if (!direct && !stock_bytes && (!preview || !label_range(observed.n, stock_grid)))
    stock_bytes = quote_stock(p, source, blocks, stock_grid);
  if (!direct && stock_bytes == invalid_stock_quote) return reject(stats.rate_fallback);

  std::uint64_t incumbent_bytes = invalid_stock_quote;
  if (incumbent) {
    incumbent_bytes = 0;
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& meta = p.results[i].meta;
      incumbent_bytes += pinned::kEnvelopeBytes + meta.payload_len +
          (std::holds_alternative<compression::InterleavedParams>(meta.params) ? pinned::kParameterBytes : 0);
    }
  }

  auto* real = reinterpret_cast<float*>(p.reps.data);
  const auto scalars = std::size_t(blocks) * kIn;
  const auto pack = [&] {
    ++stats.packs;
    pair::pack_labels(real, p.labels.data, blocks, bound, p.scratch.data, p.chunks.data,
                      p.sizes.data, p.nested.data, p.queue);
  };
  const auto preview_labels = [&] {
    ++stats.previews;
    const auto chunks = blocks * pair::kChunksPerBlock;
    hipLaunchKernelGGL(gather_labels, dim3(chunks), dim3(TPB), 0, p.queue,
                       source, real, p.labels.data, bound);
    hipLaunchKernelGGL(native_pair_rate::quote_chunks, dim3(chunks), dim3(TPB), 0, p.queue,
                       real, p.labels.data, bound, p.quotes.data);
    hipLaunchKernelGGL(preview_layout, dim3(blocks), dim3(1), 0, p.queue,
                       p.quotes.data, p.chunks.data, p.sizes.data, p.bits.data);
    pinned::check(hipGetLastError());
  };
  if (preview) {
    preview_labels();
  } else {
    hipLaunchKernelGGL(gather, dim3((scalars + threads - 1) / threads), dim3(threads), 0, p.queue,
                       source, real, scalars);
    pinned::check(hipGetLastError());
    pinned::generate_labels(real, scalars, bound, p.labels.data, p.queue);
    pack();
  }
  float measured_bound = bound, measured_gain = 1.f;
  const auto read_preview = [&](bool collect_lattice, bool collect_cross = false, float gain = 1.f) {
    measured_bound = bound;
    measured_gain = gain;
    // Reuse Pair's idle pilot buffers for the two scalar arrays.
    if (collect_cross) {
      hipLaunchKernelGGL(measure<true>, dim3(blocks), dim3(threads), 0, p.queue,
                         source, real, p.labels.data, p.chunks.data, p.sizes.data, bound, p.reduced.data,
                         p.pilot.data, 1.f);
    } else if (gain != 1.f) {
      hipLaunchKernelGGL((measure<false, true>), dim3(blocks), dim3(threads), 0, p.queue,
                         source, real, p.labels.data, p.chunks.data, p.sizes.data, bound, p.reduced.data,
                         nullptr, gain);
    } else {
      hipLaunchKernelGGL(measure<false>, dim3(blocks), dim3(threads), 0, p.queue,
                         source, real, p.labels.data, p.chunks.data, p.sizes.data, bound, p.reduced.data,
                         collect_lattice ? p.pilot.data : nullptr, 1.f);
    }
    pinned::check(hipGetLastError());
    p.get(p.host_totals.data(), p.reduced.data, blocks);
    p.get(p.host_sizes.data(), p.sizes.data, blocks);
    if (collect_lattice) p.get(p.host_pilot.data(), p.pilot.data, (collect_cross ? 2u : 1u) * blocks);
    p.wait();

    RealPreview value{};
    for (unsigned i = 0; i < blocks; ++i) {
      value.total = add(value.total, p.host_totals[i]);
      if (collect_lattice) value.lattice += p.host_pilot[i];
      if (collect_cross) value.lattice_cross += p.host_pilot[blocks + i];
      const auto& size = p.host_sizes[i];
      value.bytes += pinned::kEnvelopeBytes + size.stored +
          (size.kind != pair::zero_block ? pinned::kParameterBytes : 0);
    }
    return value;
  };
  const auto feasible = [&](const Initial& total) {
    return std::isfinite(total.m.mr) && std::isfinite(total.m.mi) && accepts(total, p.offer);
  };
  auto candidate = read_preview(direct,joint);
  bool joint_corrected = false;
  if (direct && feasible(candidate.total)) {
    ++stats.direct_first_pass;
  } else if (direct) {
    if (joint && candidate.bytes < incumbent_bytes && (!stock_bytes || candidate.bytes < stock_bytes)) {
      ++stats.joint_attempts;
      float revised = 0.f;
      if (joint_bound(candidate, p.offer, bound, revised)) {
        const auto original_bound = bound;
        bound = revised;
        ++stats.joint_remeasured;
        const auto measured = read_preview(false);
        if (feasible(measured.total)) {
          candidate = measured;
          joint_corrected = true;
          ++stats.joint_pass;
          ++stats.direct_corrected_pass;
        } else {
          bound = original_bound;
          ++stats.joint_measure_rejected;
        }
      } else {
        ++stats.joint_no_interval;
      }
      if (!joint_corrected) ++stats.joint_v3_fallback;
    }
    const bool direction_bad = !(distortion(candidate.total) <= p.offer.direction);
    const bool norm_bad = !(candidate.total.m.q >= p.offer.norm_lo * candidate.total.n &&
                            candidate.total.m.q <= p.offer.norm_hi * candidate.total.n);
    if (!joint_corrected && direction_bad) {
      // Use the measured error to tighten the pitch once. The next measured preview
      // still decides feasibility because rounding error need not vary monotonically.
      const double real_error = candidate.total.m.e - observed.imag_energy;
      if (real_error > real_budget && std::isfinite(real_error)) {
        const double proposal = double(bound) * std::sqrt(real_budget / real_error);
        float revised = 0.f;
        if (proposal >= grid_floor && normalize_bound(proposal, revised) && revised < bound &&
            label_range(observed.n, revised)) {
          ++stats.direct_grid_refined;
          bound = revised;
          preview_labels();
          candidate = read_preview(false);
          if (feasible(candidate.total)) ++stats.direct_corrected_pass;
        }
      }
    } else if (!joint_corrected && norm_bad && candidate.lattice > 0.) {
      // Raw chunks and escaped FP32 labels are fixed. Only integer labels respond
      // to a pitch adjustment. Re-measure their actual FP32 products before packing.
      const double fixed_norm = std::max(0., candidate.total.m.q - candidate.lattice);
      if (target_norm > fixed_norm) {
        const double proposal = double(bound) * std::sqrt((target_norm - fixed_norm) / candidate.lattice);
        float revised = 0.f;
        if (normalize_bound(proposal, revised) && revised != bound) {
          ++stats.direct_norm_refined;
          bound = revised;
          candidate = read_preview(false);
          if (feasible(candidate.total)) ++stats.direct_corrected_pass;
        }
      }
    }
  }
  float packet_gain = 1.f;
  std::vector<unsigned> raw_blocks;
  unsigned raw_count = 0;
  if (!feasible(candidate.total) && observed.imag_energy == 0. && p.real_gain) {
    const float gain = propose_gain(candidate.total, p.offer);
    if (gain != 1.f) {
      ++stats.gain_measured;
      auto scaled = read_preview(false, false, gain);
      if (feasible(scaled.total)) {
        ++stats.gain_pass;
        for (unsigned i = 0; i < blocks; ++i)
          if (p.host_sizes[i].stored) scaled.bytes += wire::gain_bytes;
        candidate = scaled;
        packet_gain = gain;
      }
    }
  }
  LocalGridBatch repaired{};
  bool local_grid_selected = false;
  if (!feasible(candidate.total) && observed.imag_energy == 0. && p.real_local_grid) {
    if (measured_bound != bound || measured_gain != 1.f) candidate = read_preview(false);
    const auto worthwhile = [&](std::uint64_t bytes) {
      if (bytes >= incumbent_bytes || !stock_grid_valid) return false;
      if (!stock_bytes) stock_bytes = quote_stock(p, source, blocks, stock_grid);
      return stock_bytes != invalid_stock_quote && bytes < stock_bytes;
    };
    if (!feasible(candidate.total))
      local_grid_selected = try_local_grid(p, source, real, blocks, bound, candidate, repaired, worthwhile);
  }
  if (!feasible(candidate.total) && observed.imag_energy == 0. && p.real_local_raw &&
      blocks > 1 && p.offer.norm_lo <= 1. && p.offer.norm_hi >= 1.) {
    ++stats.local_tried;
    if (measured_bound != bound || measured_gain != 1.f) candidate = read_preview(false);
    auto localized = candidate;
    localized.total = {};
    raw_blocks.resize(blocks);
    for (unsigned i = 0; i < blocks; ++i) {
      auto part = p.host_totals[i];
      if (part.n > 0. && !feasible(part)) {
        raw_blocks[i] = 1;
        ++raw_count;
        const auto size = p.host_sizes[i].stored;
        localized.bytes += wire::raw_bytes - size + (size == 0 ? pinned::kParameterBytes : 0u);
        part.m = {part.n, part.n, 0., 0.};
      }
      localized.total = add(localized.total, part);
    }
    if (raw_count && raw_count < blocks && feasible(localized.total)) {
      ++stats.local_pass;
      candidate = localized;
    } else {
      raw_blocks.clear();
      raw_count = 0;
    }
  }
  const auto& total = candidate.total;
  const auto stored_bytes = candidate.bytes;
  if (!feasible(total)) {
    if (p.real_gain_audit && observed.imag_energy == 0.) {
      ++stats.gain_audit_rejected;
      const float gain = audit_gain(total, p.offer);
      if (gain != 1.f) {
        ++stats.gain_audit_ideal;
        auto trial = read_preview(false, false, gain);
        if (feasible(trial.total)) {
          ++stats.gain_audit_fp32;
          for (unsigned i = 0; i < blocks; ++i)
            if (p.host_sizes[i].stored) trial.bytes += wire::gain_bytes;
          const auto stock = stock_bytes ? stock_bytes :
              (stock_grid_valid ? quote_stock(p, source, blocks, stock_grid) : invalid_stock_quote);
          if (stock != invalid_stock_quote && trial.bytes < std::min(stock, incumbent_bytes))
            ++stats.gain_audit_shorter;
        }
      }
    }
    const bool direction_bad = !(distortion(total) <= p.offer.direction);
    const bool norm_bad = !(total.m.q >= p.offer.norm_lo * total.n && total.m.q <= p.offer.norm_hi * total.n);
    if (direction_bad && !norm_bad) ++stats.direction_only;
    if (!direction_bad && norm_bad) ++stats.norm_only;
    if (direction_bad && norm_bad) ++stats.direction_and_norm;
    return reject(stats.quality_fallback);
  }
  if (stored_bytes >= incumbent_bytes) return reject(stats.rate_fallback);
  if (!stock_grid_valid) return reject(stats.rate_fallback);
  if (!stock_bytes) stock_bytes = quote_stock(p, source, blocks, stock_grid);
  if (stock_bytes == invalid_stock_quote) return reject(stats.rate_fallback);
  const auto baseline_bytes = std::min(stock_bytes, incumbent_bytes);
  if (stored_bytes >= baseline_bytes) return reject(stats.rate_fallback);

  if (preview) {
    for (unsigned i = 0; i < blocks; ++i) p.expected[i] = p.host_sizes[i].stored;
    pack();
    pinned::check(hipMemsetAsync(p.failures.data, 0, sizeof(unsigned), p.queue));
    hipLaunchKernelGGL(check_chunk_modes, dim3(blocks), dim3(1), 0, p.queue,
                       p.chunks.data, p.sizes.data, p.bits.data, p.failures.data);
    pinned::check(hipGetLastError());
    unsigned faults = 0;
    p.get(&faults, p.failures.data, 1);
    p.get(p.host_sizes.data(), p.sizes.data, blocks);
    p.wait();
    if (faults) throw std::runtime_error("compqsim: real label preview disagrees with raw chunk modes");
    for (unsigned i = 0; i < blocks; ++i)
      if (p.expected[i] != p.host_sizes[i].stored)
        throw std::runtime_error("compqsim: real byte quote disagrees with BIT/RZE packet");
  }

  if (packet_gain != 1.f) {
    hipLaunchKernelGGL(append_gain, dim3(blocks), dim3(1), 0, p.queue,
                       p.sizes.data, p.nested.data, packet_gain);
    pinned::check(hipGetLastError());
    ++stats.gain_kept;
  }
  if (raw_count) {
    pinned::check(hipMemcpyAsync(p.bits.data, raw_blocks.data(), blocks * sizeof(unsigned),
                                 hipMemcpyHostToDevice, p.queue));
    hipLaunchKernelGGL(write_raw_real, dim3(blocks), dim3(threads), 0, p.queue,
                       p.bits.data, real, p.nested.data);
    pinned::check(hipGetLastError());
    p.wait();
    ++stats.local_kept;
    stats.local_raw_blocks += raw_count;
  }
  if (local_grid_selected) install_local_grid(p, repaired);
  const auto duration = elapsed();
  const auto prior_ms = incumbent ? p.results[0].stats.compress_ms : 0.;
  for (unsigned i = 0; i < blocks; ++i) {
    auto size = p.host_sizes[i];
    if (raw_count && raw_blocks[i]) {
      size = {wire::raw_bytes, pair::raw_block};
      auto& local = p.host_totals[i];
      local.m = {local.n, local.n, 0., 0.};
    }
    auto& out = p.results[i];
    out = {};
    out.meta.layout = compression::PayloadLayout::kAoS;
    out.meta.amplitude_count = kIn;
    if (size.kind == pair::zero_block) {
      out.meta.codec = compression::kCodecZero;
      out.meta.params = compression::ZeroParams{};
    } else {
      const auto* local = local_grid_selected ? repaired.find(i) : nullptr;
      const bool scaled = (local ? local->gain : packet_gain) != 1.f;
      out.meta.codec = scaled ? compression::kCodecRealScaled : compression::kCodecReal;
      out.meta.payload_len = size.stored + (scaled ? wire::gain_bytes : 0u);
      out.meta.params = compression::InterleavedParams{double(local ? local->bound : bound)};
      out.device_payload = p.nested.data + std::size_t(i) * pair::kStride;
      out.stats.native_compress_calls = 1;
      out.stats.native_streams = 1;
    }
    out.quality = quality(p.host_totals[i]);
    out.stats.prepared_quality = true;
    out.stats.compress_ms = i ? 0. : prior_ms + duration;
  }
  ++stats.kept;
  stats.direct_kept += direct;
  stats.joint_kept += joint_corrected;
  stats.replaced_pair += incumbent;
  stats.stored += stored_bytes;
  stats.saved += baseline_bytes - stored_bytes;
  stats.ms += duration;
  return true;
}

template<class State>
void decode(State& p, const NativeDecodeItem* items, unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    const auto& item = items[i];
    if (!compression::is_real_projection_codec(item.meta->codec) || !item.output.aos)
      throw std::invalid_argument("compqsim: invalid real-only reload batch");
    const bool scaled = item.meta->codec == compression::kCodecRealScaled;
    const unsigned gain_bytes = scaled ? wire::gain_bytes : 0u;
    if (item.meta->payload_len < wire::minimum_bytes + gain_bytes)
      throw std::invalid_argument("compqsim: truncated real-only reload packet");
    p.host_reload[i] = {static_cast<const byte*>(item.device_payload), item.meta->payload_len - gain_bytes,
        float(std::get<compression::InterleavedParams>(item.meta->params).error_bound), item.output.aos, scaled};
  }
  pinned::check(hipMemcpyAsync(p.reload.data, p.host_reload.data(), count * sizeof(Reload),
                              hipMemcpyHostToDevice, p.queue));
  pinned::check(hipMemsetAsync(p.failures.data, 0, sizeof(unsigned), p.queue));
  auto* real = reinterpret_cast<float*>(p.reps.data);
  hipLaunchKernelGGL(prepare_reload, dim3((count + threads - 1) / threads), dim3(threads), 0, p.queue,
                     p.reload.data, count, real, p.decode_items.data);
  pinned::check(hipGetLastError());
  pair::decode(p.decode_items.data, count, p.failures.data, p.queue);
  hipLaunchKernelGGL(scatter, dim3(count), dim3(threads), 0, p.queue, p.reload.data, real, p.failures.data);
  pinned::check(hipGetLastError());
  unsigned failures = 0;
  p.get(&failures, p.failures.data, 1);
  p.wait();
  if (failures) throw std::runtime_error("compqsim: real-only packet failed normal reload");
}

inline void report(Stats& stats) {
  if (!stats.windows) return;
  if (stats.grid_tried)
    std::fprintf(stderr, "REAL_GRID_REPAIR windows=%u tried=%u nonwire=%u gain=%u feasible=%u kept=%u "
                 "multi_tried=%u multi_blocks=%u multi_feasible=%u multi_kept=%u multi_kept_blocks=%u "
                 "after_missing=%u after_quality=%u after_rate=%u\n",
                 stats.windows, stats.grid_tried, stats.grid_nonwire, stats.grid_gain,
                 stats.grid_feasible, stats.grid_kept, stats.grid_multi_tried, stats.grid_multi_blocks,
                 stats.grid_multi_feasible, stats.grid_multi_kept, stats.grid_multi_kept_blocks,
                 stats.grid_after_missing, stats.grid_after_quality, stats.grid_after_rate);
  std::fprintf(stderr, "REAL_ENCODE windows=%u eligible=%u exact_real=%u kept=%u replaced_pair=%u "
      "quality_fallback=%u rate_fallback=%u direction_only=%u norm_only=%u direction_and_norm=%u "
      "previews=%u packs=%u stock_quotes=%u stock_cached=%u "
      "direct_windows=%u direct_no_budget=%u direct_range=%u direct_first_pass=%u "
      "direct_grid_refined=%u direct_norm_refined=%u direct_corrected_pass=%u direct_kept=%u "
      "joint_attempts=%u joint_no_interval=%u joint_remeasured=%u joint_pass=%u "
      "joint_measure_rejected=%u joint_v3_fallback=%u joint_kept=%u "
      "stored=%llu saved=%llu ms=%.6f gain_measured=%u gain_pass=%u gain_kept=%u "
      "local_tried=%u local_pass=%u local_kept=%u local_raw_blocks=%u "
      "gain_audit_rejected=%u gain_audit_ideal=%u gain_audit_fp32=%u gain_audit_shorter=%u "
      "validation_decodes=0\n",
      stats.windows, stats.eligible, stats.exact_real, stats.kept, stats.replaced_pair,
      stats.quality_fallback, stats.rate_fallback, stats.direction_only, stats.norm_only,
      stats.direction_and_norm, stats.previews, stats.packs, stats.stock_quotes, stats.stock_cached,
      stats.direct_windows, stats.direct_no_budget, stats.direct_range, stats.direct_first_pass,
      stats.direct_grid_refined, stats.direct_norm_refined, stats.direct_corrected_pass, stats.direct_kept,
      stats.joint_attempts, stats.joint_no_interval, stats.joint_remeasured, stats.joint_pass,
      stats.joint_measure_rejected, stats.joint_v3_fallback, stats.joint_kept,
      static_cast<unsigned long long>(stats.stored),
      static_cast<unsigned long long>(stats.saved), stats.ms,
      stats.gain_measured, stats.gain_pass, stats.gain_kept, stats.local_tried, stats.local_pass,
      stats.local_kept, stats.local_raw_blocks, stats.gain_audit_rejected,
      stats.gain_audit_ideal, stats.gain_audit_fp32, stats.gain_audit_shorter);
  stats = {};
}

}  // namespace real_codec
