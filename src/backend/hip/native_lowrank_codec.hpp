#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backend/hip/native_b16_lowrank_probe.hpp"
#include "backend/hip/planar_codec.hpp"
#include "backend/hip/planar_device_buffer.hpp"
#include "compression/native_lowrank_wire.hpp"

namespace compqsim::b16_lowrank {

namespace wire = compression::lowrank_wire;

struct Candidate {
  const void* device_payload = nullptr;
  std::size_t payload_bytes = 0;
  compression::BlockQuality quality{};
  unsigned rank = 0;
  bool real = false;
  float gain = 1.f;
  std::size_t incumbent_bytes = 0;
  explicit operator bool() const noexcept { return device_payload != nullptr; }
};

struct FrontWork {
  unsigned seen = 0, screened = 0, quoted = 0, price_miss = 0, fit = 0;
  unsigned price_eligible = 0, deferred = 0, ranked_batches = 0, swaps = 0;
  std::uint64_t selected_savings = 0, visit_savings = 0;
  unsigned holdout_scored = 0, holdout_invalid = 0, holdout_swaps = 0;
  unsigned holdout_rejected = 0;
  double holdout_ms = 0., holdout_expected = 0., bytes_expected = 0.;
};

enum class FitOrder { visit, batch, stage };

namespace codec_detail {

constexpr unsigned kPrefixes = 4;
constexpr unsigned kReloadCapacity = 32;
constexpr std::size_t kMaxEncodeCapacity = 64;
constexpr std::size_t kFrame = communication::kEnvelopePrefixSize;
constexpr std::size_t kStride = wire::kMaxPacketBytes;

struct Input {
  ConstComplexView view;
  std::size_t incumbent;
  std::uint32_t seed;
};

struct FrontScreen {
  unsigned rank;
  bool real;
  unsigned max_rank;
  double pilot_direction;
};

struct FitQuote {
  std::size_t slot, savings;
  double expected;
};

struct Model {
  Moments moments[kPrefixes];
  double holdout[kPrefixes];
  unsigned rank;
  bool real, viable;
};

struct Choice {
  double project_re, project_im;
  float gain;
  unsigned rank;
};

struct ExactQuality {
  Moments base;
  double residual, residual_re, residual_im;
};

struct Reload {
  const unsigned char* packet;
  std::size_t length;
  backend::hip::ComplexView output;
};

struct BlockScratch {
  Factors factors;
  float2 coefficients[kSide][kMaxRank];
  Moments rows[kSide][kPrefixes];
  ExactQuality exact_rows[kSide];
  bool viable;
};

static_assert(kSide == wire::kSide && kMaxRank == wire::kMaxRank);

__host__ __device__ inline unsigned prefix_rank(unsigned index) { return 1u << index; }

__host__ __device__ inline wire::Kind kind_for(bool real) {
  return real ? wire::Kind::Real : wire::Kind::Complex;
}

__device__ inline float2 scale(float2 value, float gain) {
  if (gain == 1.f) return value;
  return make_float2(__fmul_rn(value.x, gain), __fmul_rn(value.y, gain));
}

static __global__ __launch_bounds__(kPilotRows * kPilotTeam)
void make_models(const Input* inputs, BlockScratch* slots, double direction) {
  const unsigned i = blockIdx.x;
  const auto input = inputs[i];
  auto& slot = slots[i];
  if (threadIdx.x == 0) slot.viable = false;
  if (input.incumbent <= kFrame + wire::packet_bytes(wire::Kind::Real, 1)) return;
  build_basis(input.view, input.seed, &slot.factors, false, true, direction);
  if (threadIdx.x == 0) {
    const auto& f = slot.factors;
    // A sampled tail estimate gates work, so a miss keeps the incumbent.
    // The sampled area is 1/16 of the block. Actual full-block moments,
    // including any omitted imaginary energy, certify retained packets.
    slot.viable = f.rank && f.pilot_tail <= direction * (kSide / kPilotRows) &&
        input.incumbent > kFrame + wire::packet_bytes(kind_for(f.real), 1);
  }
}

static __global__ __launch_bounds__(kPilotRows * kPilotTeam)
void screen_front(const Input* inputs, BlockScratch* slots, FrontScreen* screens, double direction) {
  const auto i = blockIdx.x;
  const auto& input = inputs[i];
  auto& slot = slots[i];
  build_basis(input.view, input.seed, &slot.factors, false, true, direction, true);
  if (threadIdx.x == 0) {
    const auto& f = slot.factors;
    screens[i] = {f.pilot_rank, f.real, f.rank, f.pilot_direction};
    slot.viable = f.pilot_rank != 0;
  }
}

static __global__ void filter_front(const Input* inputs, BlockScratch* slots, unsigned count) {
  const auto i = threadIdx.x;
  if (i < count && !inputs[i].incumbent) slots[i].viable = false;
}

static __global__ void filter_audit(const Input* inputs, BlockScratch* slots, unsigned count) {
  const auto i = threadIdx.x;
  if (i < count) slots[i].viable = inputs[i].incumbent != 0 && slots[i].factors.rank != 0;
}

__device__ inline unsigned holdout_row(std::uint32_t seed,unsigned sample) {
  constexpr auto stride=kSide/kPilotRows;
  const auto training=(seed ^ (0x9e3779b9u*sample))%stride;
  return stride*sample+(training+stride/2)%stride;
}

__device__ inline float2 project_row_coefficient(ConstComplexView source,const Factors& factors,
                                                 unsigned row,unsigned team,unsigned lane,unsigned rank) {
  double re=0., im=0.;
  if (team<rank) {
    for (unsigned j=lane;j<kSide;j+=kTeam) {
      const auto x=load(source,row*kSide+j);
      const auto b=factors.basis[team][j];
      if (factors.real) {
        re+=double(b.x)*x.x;
      } else {
        re+=double(b.x)*x.x+double(b.y)*x.y;
        im+=double(b.x)*x.y-double(b.y)*x.x;
      }
    }
  }
  return make_float2(float(team_sum(re)),float(team_sum(im)));
}

static __global__ void evaluate_models(const Input* inputs, BlockScratch* slots) {
  __shared__ float2 coefficients[kMaxRank];
  __shared__ Moments partial[kPrefixes][kMaxRank];
  const unsigned i = blockIdx.y, row = blockIdx.x, column = threadIdx.x;
  auto& slot = slots[i];
  if (!slot.viable) return;
  const auto source = inputs[i].view;
  const auto& f = slot.factors;
  const unsigned team = column / kTeam, lane = column % kTeam;
  const auto coefficient=project_row_coefficient(source,f,row,team,lane,f.rank);
  if (lane == 0) {
    coefficients[team] = coefficient;
    slot.coefficients[row][team] = coefficient;
  }
  __syncthreads();

  const auto x = load(source, row * kSide + column);
  auto q = make_float2(0.f, 0.f);
  unsigned prefix = 0;
  for (unsigned k = 0; k < kMaxRank; ++k) {
    if (k < f.rank) q = append_factor(q, f.basis[k][column], coefficients[k], f.real);
    if (k + 1 == prefix_rank(prefix)) {
      const auto stat = team_sum(measure(x, q));
      if (lane == 0) partial[prefix][team] = stat;
      ++prefix;
    }
  }
  __syncthreads();
  if (column < kPrefixes) {
    Moments total{};
    for (unsigned team_id = 0; team_id < kMaxRank; ++team_id)
      add(total, partial[column][team_id]);
    slot.rows[row][column] = total;
  }
}

// Price-eligible blocks use the suggested prefix on the 16 held-out rows.
// The row scratch will be overwritten by the chosen full fits.
static __global__ void score_holdout_rows(const Input* inputs,BlockScratch* slots,const FrontScreen* screens) {
  const unsigned i=blockIdx.y, sample=blockIdx.x, col=threadIdx.x;
  if (!inputs[i].incumbent) return;
  auto& slot=slots[i];
  const auto& f=slot.factors;
  const auto rank=screens[i].rank;
  const auto row=holdout_row(inputs[i].seed,sample);
  const auto source=inputs[i].view;
  const unsigned team=col/kTeam, lane=col%kTeam;
  __shared__ float2 coefficients[kMaxRank];
  __shared__ double partial_n[kMaxRank], partial_error[kMaxRank];
  const auto c=project_row_coefficient(source,f,row,team,lane,rank);
  if (lane==0) coefficients[team]=c;
  __syncthreads();
  auto q=make_float2(0.f,0.f);
  for (unsigned k=0;k<rank;++k) q=append_factor(q,f.basis[k][col],coefficients[k],f.real);
  const auto x=load(source,row*kSide+col);
  const auto dx=double(q.x)-x.x, dy=double(q.y)-x.y;
  const auto n=team_sum(double(x.x)*x.x+double(x.y)*x.y);
  const auto error=team_sum(dx*dx+dy*dy);
  if (lane==0) {
    partial_n[team]=n;
    partial_error[team]=error;
  }
  __syncthreads();
  if (col==0) {
    Moments m{};
    for (unsigned k=0;k<kMaxRank;++k) {
      m.n+=partial_n[k];
      m.error+=partial_error[k];
    }
    slot.rows[sample][0]=m;
  }
}

static __global__ void score_holdout(const Input* inputs,const BlockScratch* slots,double* ratios) {
  const unsigned i=blockIdx.x, lane=threadIdx.x;
  if (!inputs[i].incumbent) return;
  const auto m=slots[i].rows[lane][0];
  const auto n=team_sum<kPilotRows>(m.n), error=team_sum<kPilotRows>(m.error);
  if (lane==0) ratios[i]=n>0. && isfinite(n) && isfinite(error) ? error/n : -1.;
}

static __global__ void reduce_models(const BlockScratch* slots, Model* models) {
  __shared__ Moments partial[kMaxRank];
  const unsigned i = blockIdx.y, prefix = blockIdx.x, row = threadIdx.x;
  const auto& slot = slots[i];
  if (!slot.viable) {
    if (row == 0 && prefix == 0) models[i].viable = false;
    return;
  }
  const auto stat = team_sum(slot.rows[row][prefix]);
  if (row % kTeam == 0) partial[row / kTeam] = stat;
  __syncthreads();
  if (row == 0) {
    Moments total{};
    for (unsigned team = 0; team < kMaxRank; ++team) add(total, partial[team]);
    models[i].moments[prefix] = total;
    if (prefix == 0) {
      models[i].rank = slot.factors.rank;
      models[i].real = slot.factors.real;
      models[i].viable = true;
    }
  }
}

// Score the existing real/complex basis using disjoint, equally spaced rows.
// The full reduction uses all rows, but this statistic reads only 16 of them.
static __global__ void reduce_holdout(const Input* inputs, const BlockScratch* slots, Model* models) {
  const unsigned i=blockIdx.y, prefix=blockIdx.x, lane=threadIdx.x;
  if (!slots[i].viable) return;
  const auto row=holdout_row(inputs[i].seed,lane);
  const auto m=slots[i].rows[row][prefix];
  const auto n=team_sum<kPilotRows>(m.n), error=team_sum<kPilotRows>(m.error);
  if (lane==0) models[i].holdout[prefix]=n>0. && isfinite(n) && isfinite(error) ? error/n : -1.;
}

__device__ inline void add_exact(ExactQuality& sum, ExactQuality value) {
  add(sum.base, value.base);
  sum.residual += value.residual;
  sum.residual_re += value.residual_re;
  sum.residual_im += value.residual_im;
}

__device__ inline ExactQuality sum_exact(ExactQuality value) {
  return {team_sum(value.base), team_sum(value.residual),
          team_sum(value.residual_re), team_sum(value.residual_im)};
}

static __global__ void evaluate_chosen(const Input* inputs, BlockScratch* slots,
                                       const Choice* choices) {
  __shared__ float2 coefficient[kMaxRank];
  __shared__ ExactQuality partial[kMaxRank];
  const unsigned i = blockIdx.y, row = blockIdx.x, column = threadIdx.x;
  const auto choice = choices[i];
  if (choice.rank == 0) return;
  auto& slot = slots[i];
  const unsigned lane = column % kTeam;
  if (column < choice.rank) coefficient[column] = slot.coefficients[row][column];
  __syncthreads();
  auto q = make_float2(0.f, 0.f);
  for (unsigned k = 0; k < choice.rank; ++k)
    q = append_factor(q, slot.factors.basis[k][column], coefficient[k], slot.factors.real);
  q = scale(q, choice.gain);
  const auto x = load(inputs[i].view, row * kSide + column);
  const auto m = measure(x, q);
  ExactQuality local{m, 0., 0., 0.};
  if (!m.nonfinite) {
    const double xr = x.x, xi = x.y;
    // Subtract the difference from identity first for small residuals.
    const double da = choice.project_re - 1.;
    const double db = choice.project_im;
    const double er = (double(q.x) - xr) - da * xr + db * xi;
    const double ei = (double(q.y) - xi) - da * xi - db * xr;
    local.residual = er * er + ei * ei;
    local.residual_re = xr * er + xi * ei;
    local.residual_im = xr * ei - xi * er;
  }
  local = sum_exact(local);
  if (lane == 0) partial[column / kTeam] = local;
  __syncthreads();
  if (column == 0) {
    ExactQuality total{};
    for (unsigned team = 0; team < kMaxRank; ++team) add_exact(total, partial[team]);
    slot.exact_rows[row] = total;
  }
}

static __global__ void reduce_chosen(const BlockScratch* slots, const Choice* choices,
                                     ExactQuality* output) {
  __shared__ ExactQuality partial[kMaxRank];
  const unsigned i = blockIdx.x, row = threadIdx.x;
  if (!choices[i].rank) return;
  const auto stat = sum_exact(slots[i].exact_rows[row]);
  if (row % kTeam == 0) partial[row / kTeam] = stat;
  __syncthreads();
  if (row == 0) {
    ExactQuality total{};
    for (unsigned team = 0; team < kMaxRank; ++team) add_exact(total, partial[team]);
    output[i] = total;
  }
}

__device__ inline void store_factor(unsigned char* at, float2 value, bool real) {
  wire::store_f32(at, value.x);
  if (!real) wire::store_f32(at + sizeof(float), value.y);
}

__device__ inline float2 load_factor(const unsigned char* at, bool real) {
  return make_float2(wire::load_f32(at), real ? 0.f : wire::load_f32(at + sizeof(float)));
}

static __global__ void emit_packets(const BlockScratch* slots, const Choice* selected,
                                     unsigned char* packets, unsigned* faults) {
  const unsigned i = blockIdx.x;
  const auto choice = selected[i];
  if (!choice.rank) return;
  const auto& slot = slots[i];
  const auto kind = kind_for(slot.factors.real);
  auto* packet = packets + i * kStride;
  __shared__ bool valid;
  if (threadIdx.x == 0)
    valid = wire::write_header(packet, kStride, kind, choice.rank, choice.gain);
  __syncthreads();
  if (!valid) {
    if (threadIdx.x == 0) atomicAdd(faults, 1u);
    return;
  }
  const unsigned index = threadIdx.x;
  for (unsigned k = 0; k < choice.rank; ++k) {
    store_factor(packet + wire::basis_offset(kind, k, index), slot.factors.basis[k][index],
                 slot.factors.real);
    store_factor(packet + wire::coefficient_offset(kind, choice.rank, index, k),
                 slot.coefficients[index][k], slot.factors.real);
  }
}

static __global__ void reload_packets(const Reload* items, unsigned* faults) {
  __shared__ wire::Kind kind;
  __shared__ unsigned rank;
  __shared__ float gain;
  __shared__ float2 coefficients[kMaxRank];
  __shared__ bool valid;
  const auto item = items[blockIdx.y];
  const unsigned row = blockIdx.x, column = threadIdx.x;
  if (column == 0) {
    wire::Header header{};
    valid = wire::read_header(item.packet, item.length, header);
    if (valid) {
      kind = header.kind;
      rank = header.rank;
      gain = header.gain;
    } else if (row == 0) {
      atomicAdd(faults, 1u);
    }
  }
  __syncthreads();
  if (!valid) return;
  const bool real = kind == wire::Kind::Real;
  if (column < rank) {
    const auto offset = wire::coefficient_offset(kind, rank, row, column);
    coefficients[column] = load_factor(item.packet + offset, real);
  }
  __syncthreads();
  auto q = make_float2(0.f, 0.f);
  for (unsigned k = 0; k < rank; ++k) {
    const auto offset = wire::basis_offset(kind, k, column);
    q = append_factor(q, load_factor(item.packet + offset, real), coefficients[k], real);
  }
  q = scale(q, gain);
  if (!isfinite(q.x) || !isfinite(q.y)) atomicAdd(faults, 1u);
  const unsigned offset = row * kSide + column;
  if (item.output.aos) {
    item.output.aos[offset] = q;
  } else {
    item.output.real[offset] = q.x;
    item.output.imaginary[offset] = q.y;
  }
}

inline bool valid_offer(Offer offer) {
  return std::isfinite(offer.direction) && offer.direction >= 0. && offer.direction < 1. &&
      std::isfinite(offer.norm_lo) && offer.norm_lo > 0. && offer.norm_lo <= 1. &&
      std::isfinite(offer.norm_hi) && offer.norm_hi >= 1.;
}

inline bool accepts(Moments m, Offer offer) {
  if (m.nonfinite || !(m.n > 0. && m.q > 0. && m.error >= 0.) ||
      !std::isfinite(m.n) || !std::isfinite(m.q) || !std::isfinite(m.error) ||
      !std::isfinite(m.delta_re) || !std::isfinite(m.delta_im)) return false;
  if (m.error == 0. && m.n == m.q) return true;
  constexpr long double pad = 64.L * std::numeric_limits<double>::epsilon();
  const long double ratio = static_cast<long double>(m.q) / m.n;
  return m.error <= static_cast<long double>(offer.direction) * m.q * (1.L - pad) &&
      ratio >= offer.norm_lo * (1.L + pad) && ratio <= offer.norm_hi * (1.L - pad);
}

inline float nominate_gain(Moments m, Offer offer) {
  if (accepts(m, offer)) return 1.f;
  if (m.nonfinite || !(m.n > 0. && m.q > 0. && m.error >= 0.)) return 0.f;
  const long double p = (static_cast<long double>(m.delta_re) * m.delta_re +
                         static_cast<long double>(m.delta_im) * m.delta_im) / m.n;
  const long double residual = m.error - p;
  const auto pad = 64.L * std::numeric_limits<double>::epsilon() * (m.error + p);
  if (!(residual >= -pad && residual <= m.q + pad)) return 0.f;
  compression::StageQuality raw{};
  raw.moments = {m.n, m.q, m.n + m.delta_re, m.delta_im, m.error, m.nonfinite};
  raw.residual = static_cast<double>(std::clamp(residual, 0.L, static_cast<long double>(m.q)));
  raw.alpha = std::asin(std::sqrt(raw.residual / m.q));
  raw.log_norm = std::log(m.q / m.n);
  raw.relative_l2 = std::sqrt(m.error / m.n);
  raw.valid = true;
  const auto scaled = compression::make_norm_gain_quality(raw, wire::kAmplitudes);
  if (!scaled.valid || scaled.gain == 1.f || scaled.log_norm_lower < std::log(offer.norm_lo) ||
      scaled.log_norm_upper > std::log(offer.norm_hi)) return 0.f;
  const auto l2 = static_cast<long double>(scaled.relative_l2_upper);
  return l2 * l2 <= offer.direction * std::exp(static_cast<long double>(scaled.log_norm_lower))
      ? scaled.gain : 0.f;
}

inline Choice choose_model(const Model& model,std::size_t price,Offer offer) {
  if (!model.viable) return {};
  for (unsigned index=0;index<kPrefixes;++index) {
    const auto rank=std::min(model.rank,prefix_rank(index));
    const auto payload=wire::packet_bytes(kind_for(model.real),rank);
    if (payload+kFrame>=price) break;
    const auto m=model.moments[index];
    const auto gain=nominate_gain(m,offer);
    if (gain>0.f)
      return {gain*(1.+m.delta_re/m.n),gain*m.delta_im/m.n,gain,rank};
    if (rank==model.rank) break;
  }
  return {};
}

inline bool valid_exact(ExactQuality measured,Offer offer) {
  return accepts(measured.base,offer) && std::isfinite(measured.residual) &&
         std::isfinite(measured.residual_re) && std::isfinite(measured.residual_im);
}

inline compression::BlockQuality exact_quality(ExactQuality observed, Choice choice) {
  const auto m = observed.base;
  compression::BlockQuality q{};
  if (m.error == 0. && m.n == m.q) {
    q.moments = {m.n, m.n, m.n, 0., 0., m.nonfinite};
    q.projection = {1., 0.};
  } else {
    q.moments = {m.n, m.q, m.n + m.delta_re, m.delta_im, m.error, m.nonfinite};
    q.projection = {choice.project_re, choice.project_im};
    q.residual = observed.residual;
    q.residual_overlap = {observed.residual_re, observed.residual_im};
  }
  return q;
}

}  // namespace codec_detail

class Codec {
 public:
  explicit Codec(std::size_t capacity, bool front = false, bool holdout_score = false,
                 double holdout_gate = 0.)
      : capacity_(capacity <= codec_detail::kMaxEncodeCapacity ? capacity : 0), front_(front),
      holdout_score_(holdout_score && front), holdout_gate_(front ? holdout_gate : 0.),
      host_inputs_(capacity_), models_(capacity_), choices_(capacity_), exact_(capacity_) {
    if (!capacity_) throw std::invalid_argument("compqsim: invalid low-rank codec capacity");
    results_.reserve(capacity_);
    inputs_.allocate(capacity_ * sizeof(codec_detail::Input));
    slots_.allocate(capacity_ * sizeof(codec_detail::BlockScratch));
    reduced_.allocate(capacity_ * sizeof(codec_detail::Model));
    selected_.allocate(capacity_ * sizeof(codec_detail::Choice));
    final_.allocate(capacity_ * sizeof(codec_detail::ExactQuality));
    packets_.allocate(capacity_ * codec_detail::kStride);
    reload_.allocate(codec_detail::kReloadCapacity * sizeof(codec_detail::Reload));
    faults_.allocate(sizeof(unsigned));
    if (front_) screens_.allocate(capacity_ * sizeof(codec_detail::FrontScreen));
    if (holdout_score_ || holdout_gate_ > 0.) holdout_ratios_.allocate(capacity_ * sizeof(double));
  }

  static std::uint64_t device_bytes(std::size_t capacity, bool front = false, bool holdout = false) {
    using namespace codec_detail;
    return capacity * (sizeof(Input) + sizeof(BlockScratch) + sizeof(Model) + sizeof(Choice) +
        sizeof(ExactQuality) + kStride + (front ? sizeof(FrontScreen) : 0) +
        (front && holdout ? sizeof(double) : 0)) +
        kReloadCapacity * sizeof(Reload) + sizeof(unsigned);
  }

  static std::uint64_t host_bytes(std::size_t capacity) {
    using namespace codec_detail;
    return sizeof(Codec) + capacity *
        (sizeof(Input) + sizeof(Model) + sizeof(Choice) + sizeof(ExactQuality) + sizeof(Candidate));
  }

  std::uint64_t device_bytes() const noexcept {
    return device_bytes(capacity_,front_,holdout_score_ || holdout_gate_ > 0.);
  }
  std::uint64_t host_bytes() const noexcept { return host_bytes(capacity_); }

  // The returned packet slots stay valid until the next prepare on the same
  // stream, ordered after the caller's enqueued persist of these results.
  const std::vector<Candidate>& prepare(const std::vector<ConstComplexView>& views,
      const std::vector<std::size_t>& incumbent_framed_bytes,
      Offer offer, hipStream_t stream, std::uint32_t seed = 0) {
    if (views.size() != incumbent_framed_bytes.size())
      throw std::invalid_argument("compqsim: low-rank quote extent mismatch");
    return prepare_views(views.data(), incumbent_framed_bytes.data(), views.size(), offer, stream, seed);
  }

  const Candidate& prepare(ConstComplexView view, std::size_t incumbent_framed_bytes,
                           Offer offer, hipStream_t stream, std::uint32_t seed = 0) {
    return prepare_views(&view, &incumbent_framed_bytes, 1, offer, stream, seed)[0];
  }

  // Quote the selected inputs only. A price of zero means the known stock
  // quote is unavailable or cannot beat the encoding eligibility checks.
  template<class Quote>
  const std::vector<Candidate>& prepare_front(const std::vector<ConstComplexView>& views,
      unsigned fit_limit, FitOrder order, Offer offer, hipStream_t stream, Quote&& quote, FrontWork& work) {
    using namespace codec_detail;
    const auto count=views.size();
    if (!front_ || count > capacity_) throw std::invalid_argument("compqsim: invalid front extent");
    results_.assign(count, {});
    if (!count || !fit_limit || !valid_offer(offer)) return results_;
    std::array<FrontScreen,kMaxEncodeCapacity> screens{};
    std::array<unsigned char,kMaxEncodeCapacity> eligible{};
    std::array<std::size_t,kMaxEncodeCapacity> prices{};
    for (std::size_t i=0;i<count;++i) {
      if (!views[i].aos)
        throw std::invalid_argument("compqsim: invalid interleaved low-rank front input");
      host_inputs_[i] = {views[i],0,0};
      choices_[i] = {};
    }
    put(inputs_,host_inputs_.data(),count,stream);
    hipLaunchKernelGGL(screen_front,dim3(unsigned(count)),dim3(kPilotRows*kPilotTeam),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_),ptr<FrontScreen>(screens_),offer.direction);
    hip_check(hipGetLastError(),"launch low-rank screen");
    get(screens.data(),screens_,count,stream);
    hip_check(hipStreamSynchronize(stream),"finish low-rank screen");
    work.seen += unsigned(count);
    unsigned eligible_count=0;
    for (std::size_t i=0;i<count;++i) {
      eligible[i] = screens[i].rank != 0;
      eligible_count += eligible[i];
    }
    work.screened += eligible_count;
    if (!eligible_count) return results_;
    quote(views,eligible.data(),prices.data());
    work.quoted += eligible_count;
    std::array<FitQuote,kMaxEncodeCapacity> positive{};
    unsigned positive_count=0;
    for (std::size_t i=0;i<count;++i) {
      if (!eligible[i]) continue;
      const auto& screen=screens[i];
      const auto lowrank_bytes=kFrame+wire::packet_bytes(kind_for(screen.real),screen.rank);
      if (prices[i]<=lowrank_bytes) {
        prices[i]=0;
        ++work.price_miss;
      } else {
        const auto savings=prices[i]-lowrank_bytes;
        positive[positive_count++]={i,savings,double(savings)};
      }
    }
    work.price_eligible += positive_count;
    if (holdout_gate_ > 0. && positive_count) {
      positive_count=score_quotes(positive.data(),positive_count,count,offer,stream,work,prices.data());
    }
    const auto fitted=std::min(positive_count,fit_limit);
    work.deferred += positive_count-fitted;
    for (unsigned i=0;i<fitted;++i) work.visit_savings+=positive[i].savings;
    if (order!=FitOrder::visit && fitted && fitted<positive_count) {
      const auto last_visit_slot=positive[fitted-1].slot;
      std::partial_sort(positive.begin(),positive.begin()+fitted,positive.begin()+positive_count,
          [](const FitQuote& a,const FitQuote& b) {
            return a.savings==b.savings ? a.slot<b.slot : a.savings>b.savings;
          });
      if (holdout_score_ && !(holdout_gate_ > 0.)) {
        score_quotes(positive.data(),positive_count,count,offer,stream,work);
        std::array<bool,kMaxEncodeCapacity> bytes_selected{};
        for (unsigned i=0;i<fitted;++i) {
          bytes_selected[positive[i].slot]=true;
          work.bytes_expected+=positive[i].expected;
        }
        std::partial_sort(positive.begin(),positive.begin()+fitted,positive.begin()+positive_count,
            [](const FitQuote& a,const FitQuote& b) {
              if (a.expected!=b.expected) return a.expected>b.expected;
              return a.savings==b.savings ? a.slot<b.slot : a.savings>b.savings;
            });
        for (unsigned i=0;i<fitted;++i) {
          work.holdout_swaps+=!bytes_selected[positive[i].slot];
          work.holdout_expected+=positive[i].expected;
        }
      }
      ++work.ranked_batches;
      work.swaps+=unsigned(std::count_if(positive.begin(),positive.begin()+fitted,
          [last_visit_slot](const FitQuote& candidate) { return candidate.slot>last_visit_slot; }));
    }
    for (unsigned i=0;i<positive_count;++i) {
      const auto slot=positive[i].slot;
      if (i<fitted) {
        host_inputs_[slot].incumbent=prices[slot];
        work.selected_savings+=positive[i].savings;
      } else {
        prices[slot]=0;
      }
    }
    work.fit += fitted;
    if (!fitted) return results_;
    put(inputs_,host_inputs_.data(),count,stream);
    hipLaunchKernelGGL(filter_front,dim3(1),dim3(kMaxEncodeCapacity),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_),unsigned(count));
    return evaluate_and_emit(prices.data(),count,offer,stream);
  }

  // Audit current inputs before production selection. Both screen outcomes
  // get a fixed sample per batch, including when the production cap is spent.
  template<class Quote>
  void audit_front(const std::vector<ConstComplexView>& views,const BlockId* ids,
                   std::size_t stage,Offer offer,hipStream_t stream,Quote&& quote) {
    using namespace codec_detail;
    const auto count=views.size();
    if (!front_ || count>capacity_ || !ids) throw std::invalid_argument("compqsim: invalid low-rank audit inputs");
    if (!count || !valid_offer(offer)) return;
    std::array<FrontScreen,kMaxEncodeCapacity> screens{};
    std::array<unsigned,kMaxEncodeCapacity> order{};
    std::array<std::uint64_t,kMaxEncodeCapacity> hashes{};
    std::array<unsigned char,kMaxEncodeCapacity> sampled{};
    std::array<std::size_t,kMaxEncodeCapacity> prices{};
    for (unsigned i=0;i<count;++i) {
      host_inputs_[i]={views[i],0,0};
      choices_[i]={};
      order[i]=i;
      auto h=std::uint64_t(ids[i])+(std::uint64_t(stage)+1)*0x9e3779b97f4a7c15ull;
      h=(h^(h>>30))*0xbf58476d1ce4e5b9ull;
      h=(h^(h>>27))*0x94d049bb133111ebull;
      hashes[i]=h^(h>>31);
    }
    put(inputs_,host_inputs_.data(),count,stream);
    hipLaunchKernelGGL(screen_front,dim3(unsigned(count)),dim3(kPilotRows*kPilotTeam),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_),ptr<FrontScreen>(screens_),offer.direction);
    hip_check(hipGetLastError(),"launch low-rank audit screen");
    get(screens.data(),screens_,count,stream);
    hip_check(hipStreamSynchronize(stream),"finish low-rank audit screen");

    std::sort(order.begin(),order.begin()+count,[&](unsigned a,unsigned b) { return hashes[a]<hashes[b]; });
    unsigned groups[2]{}, draws[2]{};
    for (std::size_t j=0;j<count;++j) {
      const auto i=order[j];
      const auto group=unsigned(screens[i].rank!=0);
      ++groups[group];
      if (draws[group]<2) {
        ++draws[group];
        sampled[i]=1;
        host_inputs_[i].incumbent=1;
      }
    }
    quote(views,sampled.data(),prices.data());
    put(inputs_,host_inputs_.data(),count,stream);
    hipLaunchKernelGGL(filter_audit,dim3(1),dim3(kMaxEncodeCapacity),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_),unsigned(count));
    hipLaunchKernelGGL(evaluate_models,dim3(kSide,unsigned(count)),dim3(kSide),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_));
    hipLaunchKernelGGL(reduce_models,dim3(kPrefixes,unsigned(count)),dim3(kSide),0,stream,
                       ptr<BlockScratch>(slots_),ptr<Model>(reduced_));
    hipLaunchKernelGGL(reduce_holdout,dim3(kPrefixes,unsigned(count)),dim3(kPilotRows),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_),ptr<Model>(reduced_));
    hip_check(hipGetLastError(),"launch low-rank audit model");
    get(models_.data(),reduced_,count,stream);
    hip_check(hipStreamSynchronize(stream),"finish low-rank audit model");
    bool have_choice=false;
    for (std::size_t i=0;i<count;++i) {
      choices_[i]=choose_model(models_[i],std::numeric_limits<std::size_t>::max(),offer);
      have_choice|=choices_[i].rank!=0;
    }
    if (have_choice) {
      put(selected_,choices_.data(),count,stream);
      hipLaunchKernelGGL(evaluate_chosen,dim3(kSide,unsigned(count)),dim3(kSide),0,stream,
                         ptr<Input>(inputs_),ptr<BlockScratch>(slots_),ptr<Choice>(selected_));
      hipLaunchKernelGGL(reduce_chosen,dim3(unsigned(count)),dim3(kSide),0,stream,
                         ptr<BlockScratch>(slots_),ptr<Choice>(selected_),ptr<ExactQuality>(final_));
      hip_check(hipGetLastError(),"launch low-rank audit quality");
      get(exact_.data(),final_,count,stream);
      hip_check(hipStreamSynchronize(stream),"finish low-rank audit quality");
    }
    for (std::size_t i=0;i<count;++i) {
      if (!sampled[i]) continue;
      const auto& screen=screens[i];
      const auto& model=models_[i];
      const auto rank=screen.rank ? screen.rank : screen.max_rank;
      const auto full_rank=choices_[i].rank;
      const auto pass=full_rank && valid_exact(exact_[i],offer);
      const auto payload=pass ? kFrame+wire::packet_bytes(kind_for(model.real),full_rank) : 0;
      unsigned index=0;
      while (index+1<kPrefixes && prefix_rank(index)<rank) ++index;
      const auto m=model.viable ? model.moments[index] : Moments{};
      const auto full_direction=m.q>0. && std::isfinite(m.error) ? m.error/m.q : -1.;
      const auto holdout=model.viable ? model.holdout[index] : -1.;
      const auto group=unsigned(screen.rank!=0);
      const auto* reason=pass ? "pass" : !model.viable ? "no_basis" : full_rank ? "fp32_recheck" : "model";
      std::fprintf(stderr,"LOWRANK_TAIL stage=%zu block=%llu group_size=%u draw_size=%u pilot_rank=%u "
                   "rank=%u real=%u direction=%.17g pilot=%.17g holdout=%.17g full_direction=%.17g "
                   "quality_pass=%u rate_pass=%u price=%zu payload=%zu full_rank=%u reason=%s\n",
                   stage,static_cast<unsigned long long>(ids[i]),groups[group],draws[group],screen.rank,
                   rank,unsigned(screen.real),offer.direction,screen.pilot_direction,holdout,full_direction,
                   unsigned(pass),unsigned(pass && payload<prices[i]),prices[i],payload,full_rank,reason);
    }
  }

  void decode(const backend::hip::NativeDecodeItem* items, std::size_t count, hipStream_t stream) {
    using namespace codec_detail;
    for (std::size_t offset = 0; offset < count;) {
      const auto length = std::min<std::size_t>(kReloadCapacity, count - offset);
      for (std::size_t i = 0; i < length; ++i) {
        const auto& item = items[offset + i];
        if (!item.meta || item.meta->codec != compression::kCodecLowRank || !item.device_payload ||
            item.meta->amplitude_count != wire::kAmplitudes ||
            item.meta->payload_len < wire::kMinPacketBytes || item.meta->payload_len > kStride ||
            (!item.output.aos && (!item.output.real || !item.output.imaginary)))
          throw std::invalid_argument("compqsim: malformed low-rank reload descriptor");
        host_reload_[i] = {static_cast<const unsigned char*>(item.device_payload),
                           item.meta->payload_len, item.output};
      }
      clear_faults(stream);
      put(reload_, host_reload_, length, stream);
      hipLaunchKernelGGL(reload_packets, dim3(kSide, unsigned(length)), dim3(kSide), 0, stream,
                         ptr<Reload>(reload_), ptr<unsigned>(faults_));
      hip_check(hipGetLastError(), "launch low-rank reload");
      check_faults(stream, "compqsim: invalid low-rank factor packet");
      offset += length;
    }
  }

 private:
  unsigned score_quotes(codec_detail::FitQuote* quotes,unsigned count,std::size_t blocks,Offer offer,
                        hipStream_t stream,FrontWork& work,std::size_t* gate_prices=nullptr) {
    using namespace codec_detail;
    const auto start=std::chrono::steady_clock::now();
    std::array<double,kMaxEncodeCapacity> ratios{};
    for (unsigned i=0;i<count;++i) host_inputs_[quotes[i].slot].incumbent=1;
    put(inputs_,host_inputs_.data(),blocks,stream);
    hipLaunchKernelGGL(score_holdout_rows,dim3(kPilotRows,unsigned(blocks)),dim3(kSide),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_),ptr<FrontScreen>(screens_));
    hipLaunchKernelGGL(score_holdout,dim3(unsigned(blocks)),dim3(kPilotRows),0,stream,
                       ptr<Input>(inputs_),ptr<BlockScratch>(slots_),ptr<double>(holdout_ratios_));
    hip_check(hipGetLastError(),"launch low-rank held-out score");
    get(ratios.data(),holdout_ratios_,blocks,stream);
    hip_check(hipStreamSynchronize(stream),"finish low-rank held-out score");
    unsigned retained=0;
    for (unsigned i=0;i<count;++i) {
      auto& candidate=quotes[i];
      host_inputs_[candidate.slot].incumbent=0;
      const auto ratio=ratios[candidate.slot];
      const bool valid=ratio>=0. && std::isfinite(ratio);
      if (!valid) ++work.holdout_invalid;
      if (gate_prices) {
        // The sampled model only steers work. The exact offer still certifies all emitted packets.
        if (valid && offer.direction > 0. && ratio / offer.direction > holdout_gate_) {
          gate_prices[candidate.slot]=0;
          continue;
        }
        quotes[retained++]=candidate;
      } else if (valid) {
        candidate.expected*=offer.direction/(offer.direction+ratio);
      }
    }
    work.holdout_scored+=count;
    work.holdout_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    if (!gate_prices) return count;
    work.holdout_rejected+=count-retained;
    return retained;
  }

  template<class T> static T* ptr(backend::hip::DeviceBuffer& buffer) {
    return static_cast<T*>(buffer.data);
  }

  template<class T> static void put(backend::hip::DeviceBuffer& buffer, const T* data,
                                    std::size_t count, hipStream_t stream) {
    hip_check(hipMemcpyAsync(buffer.data, data, count * sizeof(T), hipMemcpyHostToDevice, stream),
              "copy low-rank descriptors");
  }

  template<class T> static void get(T* data, backend::hip::DeviceBuffer& buffer, std::size_t count,
                                    hipStream_t stream) {
    hip_check(hipMemcpyAsync(data, buffer.data, count * sizeof(T), hipMemcpyDeviceToHost, stream),
              "read low-rank moments");
  }

  void clear_faults(hipStream_t stream) {
    hip_check(hipMemsetAsync(faults_.data, 0, sizeof(unsigned), stream), "clear low-rank faults");
  }

  void check_faults(hipStream_t stream, const char* message) {
    unsigned faults = 0;
    get(&faults, faults_, 1, stream);
    hip_check(hipStreamSynchronize(stream), "finish low-rank device path");
    if (faults) throw std::runtime_error(message);
  }

  const std::vector<Candidate>& prepare_views(const ConstComplexView* views,
      const std::size_t* incumbent_bytes, std::size_t count, Offer offer, hipStream_t stream,
      std::uint32_t seed) {
    using namespace codec_detail;
    if (count > capacity_) throw std::invalid_argument("compqsim: low-rank encode exceeds capacity");
    results_.assign(count, {});
    if (!count || !valid_offer(offer)) return results_;
    bool possible = false;
    for (std::size_t i = 0; i < count; ++i) {
      const auto view = views[i];
      if (!view.aos && (!view.real || !view.imaginary))
        throw std::invalid_argument("compqsim: invalid low-rank input");
      host_inputs_[i] = {view, incumbent_bytes[i], seed + static_cast<std::uint32_t>(i)};
      possible |= incumbent_bytes[i] > kFrame + wire::packet_bytes(wire::Kind::Real, 1);
      choices_[i] = {};
    }
    if (!possible) return results_;
    put(inputs_, host_inputs_.data(), count, stream);
    hipLaunchKernelGGL(make_models, dim3(unsigned(count)), dim3(kPilotRows * kPilotTeam), 0, stream,
                       ptr<Input>(inputs_), ptr<BlockScratch>(slots_), offer.direction);
    return evaluate_and_emit(incumbent_bytes,count,offer,stream);
  }

  const std::vector<Candidate>& evaluate_and_emit(const std::size_t* incumbent_bytes,
      std::size_t count, Offer offer, hipStream_t stream) {
    using namespace codec_detail;
    hipLaunchKernelGGL(evaluate_models, dim3(kSide, unsigned(count)), dim3(kSide), 0, stream,
                       ptr<Input>(inputs_), ptr<BlockScratch>(slots_));
    hipLaunchKernelGGL(reduce_models, dim3(kPrefixes, unsigned(count)), dim3(kSide), 0, stream,
                       ptr<BlockScratch>(slots_), ptr<Model>(reduced_));
    hip_check(hipGetLastError(), "launch low-rank factor model");
    get(models_.data(), reduced_, count, stream);
    hip_check(hipStreamSynchronize(stream), "finish low-rank factor models");
    unsigned selected = 0;
    for (std::size_t i = 0; i < count; ++i) {
      choices_[i]=choose_model(models_[i],incumbent_bytes[i],offer);
      selected+=choices_[i].rank!=0;
    }
    if (!selected) return results_;
    put(selected_, choices_.data(), count, stream);
    hipLaunchKernelGGL(evaluate_chosen, dim3(kSide, unsigned(count)), dim3(kSide), 0, stream,
                       ptr<Input>(inputs_), ptr<BlockScratch>(slots_), ptr<Choice>(selected_));
    hipLaunchKernelGGL(reduce_chosen, dim3(unsigned(count)), dim3(kSide), 0, stream,
                       ptr<BlockScratch>(slots_), ptr<Choice>(selected_), ptr<ExactQuality>(final_));
    hip_check(hipGetLastError(), "launch low-rank encode quality");
    get(exact_.data(), final_, count, stream);
    hip_check(hipStreamSynchronize(stream), "finish low-rank encode quality");
    for (std::size_t i = 0; i < count; ++i) {
      auto& choice = choices_[i];
      if (!choice.rank) continue;
      const auto observed = exact_[i];
      if (!valid_exact(observed,offer)) {
        choice = {};
        --selected;
        continue;
      }
      const auto real = models_[i].real;
      results_[i] = {ptr<unsigned char>(packets_) + i * kStride,
                     wire::packet_bytes(kind_for(real), choice.rank), exact_quality(observed, choice),
                     choice.rank, real, choice.gain, incumbent_bytes[i]};
    }
    if (!selected) return results_;
    clear_faults(stream);
    put(selected_, choices_.data(), count, stream);
    hipLaunchKernelGGL(emit_packets, dim3(unsigned(count)), dim3(kSide), 0, stream,
                       ptr<BlockScratch>(slots_), ptr<Choice>(selected_),
                       ptr<unsigned char>(packets_), ptr<unsigned>(faults_));
    hip_check(hipGetLastError(), "launch low-rank packet emit");
    check_faults(stream, "compqsim: cannot emit selected low-rank factors");
    return results_;
  }

  std::size_t capacity_;
  bool front_, holdout_score_;
  double holdout_gate_;
  std::vector<codec_detail::Input> host_inputs_;
  std::vector<codec_detail::Model> models_;
  std::vector<codec_detail::Choice> choices_;
  std::vector<codec_detail::ExactQuality> exact_;
  std::vector<Candidate> results_;
  codec_detail::Reload host_reload_[codec_detail::kReloadCapacity]{};
  backend::hip::DeviceBuffer inputs_, slots_, reduced_, selected_, final_, packets_, reload_, faults_, screens_, holdout_ratios_;
};

}  // namespace compqsim::b16_lowrank
