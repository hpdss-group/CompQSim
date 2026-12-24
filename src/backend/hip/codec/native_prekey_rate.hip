#include "backend/hip/codec/native_structure_codec_internal.hpp"
#include "backend/hip/codec/native_bit_rate.hpp"
#include "backend/hip/codec/native_real_codec.hpp"
#include "backend/hip/codec/native_template_hip.hpp"
#include "backend/hip/codec/engine/dither_entropy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace compqsim::backend::hip::native_structure_detail {
namespace {
namespace real = native_real_codec;
namespace pinned = native_codec::bit_packets;
namespace pattern = compq_template;
using native_codec::detail::byte;
using native_codec::detail::CS;
using native_codec::detail::TPB;

// Data-only rate estimates. These scratch labels and offsets never enter a
// packet, its quality certificate, or either production key stream.

struct SharedRoutePitch {
  float real=0.f,stock=0.f;
};

struct RealRouteOffer {
  double direction, norm_lo, stage_energy;
  std::uint64_t stage_amplitudes;
};

SharedRoutePitch shared_route_pitch(RealRouteOffer offer,unsigned blocks,
                                   double norm,std::uint64_t active,long double affine,
                                   NativeStructureCodec::Offer real_offer,unsigned amplitudes) {
  if (!active || !std::isfinite(norm) || !(norm>0.)) return {};
  SharedRoutePitch plan;
  if (!real_codec::real_dither_pitch(norm,active,real_offer,plan.real)) plan.real=0.f;

  const long double slots=static_cast<long double>(blocks)*amplitudes;
  const long double slot_energy=offer.stage_amplitudes
      ? static_cast<long double>(offer.stage_energy)*slots/offer.stage_amplitudes : 0.L;
  long double mass=norm;
  if (offer.stage_amplitudes && offer.stage_energy>0.)
    mass=slot_energy;
  const double target=std::min(std::nextafter(1.,0.),double(offer.direction*mass/norm));
  const auto stock_cap=std::min(static_cast<long double>(target)*norm*offer.norm_lo,
      (affine>0.L ? affine : static_cast<long double>(offer.direction))*norm+std::max(0.L,real_offer.credit));
  const auto support=static_cast<long double>(active);
  const auto moment=compression::dither_second_moment(support);
  if (stock_cap>0.L) normalize_bound(double(std::sqrt(stock_cap/moment)),plan.stock);
  return plan;
}

__device__ unsigned shared_label_rate(const unsigned* labels,
                                      unsigned* bit_scratch,real::RicePlan* rice,unsigned* rice_extent) {
  const auto bits=native_bit_rate::quote_label_bytes(labels,bit_scratch);
  return bits>real::batch_rice_min && bits<CS
      ? min(bits,real::rice_chunk_quote(labels,rice,rice_extent)) : bits;
}

__global__ __launch_bounds__(TPB) void shared_rate_v2_probe(const float2* source,
    SharedRoutePitch pitch,const pattern::BlockFeatures* input,
    compqsim::backend::hip::native_codec::detail::RealRouteChunk* output,
    unsigned amplitudes,unsigned chunks) {
  using namespace compqsim::backend::hip::native_codec::detail;
  constexpr unsigned count=real::kChunkScalars;
  const auto ix=blockIdx.x,block=ix/real_route_records,record=ix%real_route_records;
  const auto sample=record/3u,kind=record%3u;
  const bool stock=kind!=0u;
  const float half=stock ? pitch.stock : pitch.real;
  if (!input[block].active_components || !(half>0.f)) {
    if (!threadIdx.x) output[ix]={2u,unsigned(half>0.f)};
    return;
  }

  // Two disjoint fixed positions per block. Fixed probe keys in the shifted
  // arm spread the thresholds without observing either production key.
  unsigned chunk=(5u*block+3u)%8u+8u*sample;
  if (chunks) chunk%=chunks;
  const std::size_t first=std::size_t(block)*amplitudes+std::size_t(chunk)*count;
  const bool dense=input[block].active_components==amplitudes;
  DGrid probe{sample ? 1306047253u : 815729377u,
              sample ? 413185561u : 795842697u,true,!stock || !dense,
              stock && dense ? dgrid_odd_zero : 0u};
  __shared__ unsigned words[count],bit_scratch[native_bit_rate::kQuoteScratchWords];
  __shared__ real::RicePlan rice[real::batch_rice_groups];
  __shared__ unsigned rice_extent;
  for (unsigned i=threadIdx.x;i<count;i+=TPB) {
    const auto coord=stock ? 2u*first+(kind-1u)*count+i : first+i;
    const auto x=stock && (coord&1u) ? 0.f : source[stock ? coord/2u : coord].x;
    words[i]=dgrid_word(x,2.f*half,probe,coord);
  }
  __syncthreads();
  // The deterministic Real carrier uses BIT/RZE. Generic also permits Rice.
  auto bytes=shared_label_rate(words,bit_scratch,rice,&rice_extent);
  // The Real carrier permits unmixed only for a block with no original zeros.
  if (!stock && dense) {
    __syncthreads();
    for (unsigned i=threadIdx.x;i<count;i+=TPB)
      if (words[i] && words[i]<0x800000u) --words[i];
    __syncthreads();
    bytes=min(bytes,shared_label_rate(words,bit_scratch,rice,&rice_extent));
  }
  if (!threadIdx.x) output[ix]={bytes,1u};
}

// Window-level shared-rate choice over eligible pure-real rows (generalized
// to any Geometry g): prevents fragmenting a pure-real window into tiny
// per-block Real runs followed by a redundant Generic pass.
inline bool window_prefers_real(const std::vector<pattern::BlockFeatures>& rows,
    unsigned blocks,
    const compqsim::backend::hip::native_codec::detail::RealRouteChunk* quotes,
    real::Geometry g) {
  constexpr auto records=compqsim::backend::hip::native_codec::detail::real_route_records;
  constexpr auto samples=compqsim::backend::hip::native_codec::detail::real_route_samples;
  const double scale=double(g.chunks)/double(samples);
  const unsigned stock_header=16u+2u*(2u*g.amplitudes/4096u);
  const std::uint64_t stock_cap=2ull*g.block_bytes;
  std::uint64_t real_total=0,stock_total=0;
  for (unsigned i=0;i<blocks && i<rows.size();++i) {
    if (!rows[i].active_components || !rows[i].is_real) continue;
    double real_est=g.header_bytes,stock_est=stock_header;
    for (unsigned j=0;j<samples;++j) {
      const auto* probe=quotes+std::size_t(i)*records+3u*j;
      if (!probe[0].valid || !probe[1].valid || !probe[2].valid || probe[0].bytes>=CS)
        return false;
      real_est+=scale*probe[0].bytes;
      stock_est+=scale*(probe[1].bytes+probe[2].bytes);
    }
    real_total+=std::min<std::uint64_t>(std::uint64_t(real_est),g.block_bytes);
    stock_total+=std::min<std::uint64_t>(std::uint64_t(stock_est),stock_cap);
  }
  return real_total>0 && real_total<stock_total;
}


// The structure dispatcher shares one ordered screening pass between route
// selection and the template codec, scanning up to `span` contiguous windows
// ahead in one launch so follow-on windows reuse host features with zero sync.
template <class T>
struct PinnedHost {
  T* data_ = nullptr;
  std::size_t size_ = 0;

  PinnedHost() = default;
  explicit PinnedHost(std::size_t n) : size_(n) {
    if (n) {
      pinned::check(hipHostMalloc(reinterpret_cast<void**>(&data_), n * sizeof(T),
                                  hipHostMallocDefault));
    }
  }
  ~PinnedHost() {
    if (data_) static_cast<void>(hipHostFree(data_));
  }
  PinnedHost(const PinnedHost&) = delete;
  PinnedHost& operator=(const PinnedHost&) = delete;
  PinnedHost(PinnedHost&& o) noexcept : data_(o.data_), size_(o.size_) {
    o.data_ = nullptr;
    o.size_ = 0;
  }
  PinnedHost& operator=(PinnedHost&& o) noexcept {
    if (this != &o) {
      if (data_) static_cast<void>(hipHostFree(data_));
      data_ = o.data_;
      size_ = o.size_;
      o.data_ = nullptr;
      o.size_ = 0;
    }
    return *this;
  }
  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  T* begin() noexcept { return data_; }
  const T* begin() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
};

struct RealPrekeyRoute {
  using Chunk = native_codec::detail::RealRouteChunk;
  static constexpr auto records = native_codec::detail::real_route_records;
  static constexpr unsigned span = 16;

  RealPrekeyRoute(std::size_t count, hipStream_t queue, unsigned amplitudes)
      : energy_rows(span * count), probe_rows(count),
        screen_partials(span * count * pattern::screen_detail::kTiles),
        queue(queue), amplitudes_(amplitudes), host_energy(span * count),
        quotes(count * records), host_quotes(count * records) {}

  static std::uint64_t device_bytes(std::size_t count) {
    return count * (records * sizeof(Chunk) +
                    (span + 1) * sizeof(pattern::BlockFeatures) +
                    span * pattern::screen_detail::kTiles *
                        sizeof(pattern::screen_detail::Accumulator));
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return count * (span * sizeof(pattern::BlockFeatures) + records * sizeof(Chunk));
  }

  bool can_quote() const { return !host_energy.empty(); }

  void reset() {
    expected_ = nullptr;
    next_ = 0;
    end_ = 0;
    first_ = 0;
  }

  struct Screen {
    Initial input{};
    // Per-block shared-scan features, retained for template nomination
    // and per-block Real nomination.
    std::vector<pattern::BlockFeatures> rows;
  };

  void submit_screen(const float2* source, std::size_t count) {
    expected_ = nullptr;
    next_ = 0;
    end_ = 0;
    first_ = 0;
    if (!source || !count || host_energy.empty()) return;
    end_ = static_cast<unsigned>(std::min(host_energy.size(), count));
    pattern::launch_feature_scan(source, end_, energy_rows.data, queue, amplitudes_, screen_partials.data);
    pinned::check(hipGetLastError());
    copy(host_energy.data(), energy_rows.data, end_);
    expected_ = source;
  }

  void prefetch(const float2* source, std::size_t blocks) {
    submit_screen(source, blocks);
  }

  Screen screen(const float2* source, unsigned blocks, std::size_t consecutive) {
    Screen result;
    if (host_energy.empty() || !blocks) return result;
    const bool hit = consecutive && source == expected_ && blocks <= end_ - next_;
    if (!hit) submit_screen(source, std::max(consecutive, std::size_t(blocks)));
    if (!next_) pinned::check(hipStreamSynchronize(queue));
    first_ = next_;
    next_ += blocks;
    expected_ = consecutive ? source + std::size_t(blocks) * amplitudes_ : nullptr;
    result.rows.assign(host_energy.begin() + first_, host_energy.begin() + first_ + blocks);
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& row = result.rows[i];
      result.input.n += row.norm;
      result.input.imaginary_bits |= row.is_real ? 0u : 1u;
      result.input.active += row.active_components;
    }
    return result;
  }

  // Whole-window Real nomination: the shared-probe pitch decides for the
  // window as a whole (window_prefers_real aggregates every pure-real
  // block's probe records), and the result selects all pure-real live
  // blocks or none. Despite the per-block return mask, decisions are NOT
  // independent per block: one incompressible real block can keep the
  // whole window on Stock. (Historical name quote_per_block was renamed
  // because it promised the opposite; behavior is unchanged.)
  std::vector<char> quote_real_window(const float2* source, unsigned blocks,
                                    NativeStructureCodec::Offer offer,
                                    Initial input,
                                    const std::vector<pattern::BlockFeatures>& rows,
                                    bool all_unmasked = false) {
    // No purely-real live block: skip the probe launch entirely instead
    // of sampling blocks that can never take the Real route.
    bool any_pure_real = false;
    for (unsigned i = 0; i < blocks && i < rows.size(); ++i)
      any_pure_real |= rows[i].active_components && rows[i].is_real;
    if (!any_pure_real) return std::vector<char>(blocks, 0);
    const RealRouteOffer route_offer{offer.direction, offer.norm_lo, stage_energy, stage_amplitudes};
    const auto pitch = shared_route_pitch(route_offer, blocks, input.n, input.active,
                                          stock_affine_direction, offer, amplitudes_);
    // Only pay for the rate probe where either carrier can plausibly win.
    // The pitch comparison never changes the quality allowance.
    if (pitch.real > 0.f && pitch.stock > 0.f) {
      if (pitch.stock <= 2. * pitch.real) {
        std::vector<char> selected(blocks, 0);
        for (unsigned i = 0; i < blocks && i < rows.size(); ++i)
          selected[i] = char(rows[i].active_components && rows[i].is_real);
        return selected;
      }
      if (pitch.stock >= 4. * pitch.real) return std::vector<char>(blocks, 0);
    }
    const pattern::BlockFeatures* dev_rows = nullptr;
    if (all_unmasked && first_ + blocks <= end_) {
      dev_rows = energy_rows.data + first_;
    } else {
      pinned::check(hipMemcpyAsync(probe_rows.data, rows.data(), blocks * sizeof(pattern::BlockFeatures), hipMemcpyHostToDevice, queue));
      dev_rows = probe_rows.data;
    }
    const dim3 samples(blocks * records);
    hipLaunchKernelGGL(shared_rate_v2_probe, samples, dim3(TPB), 0, queue,
                       source, pitch, dev_rows, quotes.data, amplitudes_,
                       real::geometry_for(amplitudes_).chunks);
    pinned::check(hipGetLastError());
    copy(host_quotes.data(), quotes.data, blocks * records);
    pinned::check(hipStreamSynchronize(queue));
    std::vector<char> selected(blocks, 0);
    const auto g = real::geometry_for(amplitudes_);
    if (window_prefers_real(rows, blocks, host_quotes.data(), g)) {
      for (unsigned i = 0; i < blocks && i < rows.size(); ++i)
        selected[i] = char(rows[i].active_components && rows[i].is_real);
    }
    return selected;
  }

  double stage_energy=0.;
  std::uint64_t stage_amplitudes=0;
  long double stock_affine_direction=0.L;
  pinned::Device<pattern::BlockFeatures> energy_rows;
  pinned::Device<pattern::BlockFeatures> probe_rows;
  pinned::Device<pattern::screen_detail::Accumulator> screen_partials;

 private:
  template<class T> void copy(T* host, const T* device, std::size_t count) const {
    pinned::check(hipMemcpyAsync(host,device,count*sizeof(T),hipMemcpyDeviceToHost,queue));
  }

  hipStream_t queue;
  unsigned amplitudes_;
  const float2* expected_ = nullptr;
  unsigned next_ = 0, end_ = 0;
  unsigned first_ = 0;
  PinnedHost<pattern::BlockFeatures> host_energy;
  pinned::Device<Chunk> quotes;
  PinnedHost<Chunk> host_quotes;
};

}  // namespace

struct RealPrekeyRouteBox::Impl : RealPrekeyRoute {
  using RealPrekeyRoute::RealPrekeyRoute;
};

RealPrekeyRouteBox::RealPrekeyRouteBox(std::size_t count, hipStream_t queue, unsigned amplitudes)
    : impl_(std::make_unique<Impl>(count, queue, amplitudes)) {}
RealPrekeyRouteBox::~RealPrekeyRouteBox() = default;

std::uint64_t RealPrekeyRouteBox::device_bytes(std::size_t count) {
  return RealPrekeyRoute::device_bytes(count);
}
std::uint64_t RealPrekeyRouteBox::host_bytes(std::size_t count) {
  return RealPrekeyRoute::host_bytes(count);
}
bool RealPrekeyRouteBox::can_quote() const { return impl_->can_quote(); }
void RealPrekeyRouteBox::reset() { impl_->reset(); }
void RealPrekeyRouteBox::set_stock_affine_direction(long double direction) {
  impl_->stock_affine_direction = direction;
}
void RealPrekeyRouteBox::set_stage_budget(double energy, std::uint64_t amplitudes) {
  impl_->stage_energy = energy;
  impl_->stage_amplitudes = amplitudes;
}
PrekeyScreenResult RealPrekeyRouteBox::screen(const float2* source, unsigned blocks,
                                              std::size_t consecutive) {
  auto r = impl_->screen(source, blocks, consecutive);
  return {r.input, std::move(r.rows)};
}
void RealPrekeyRouteBox::prefetch(const float2* input, std::size_t blocks) {
  impl_->prefetch(input, blocks);
}
std::vector<char> RealPrekeyRouteBox::quote_real_window(
    const float2* source, unsigned blocks, NativeStructureCodec::Offer offer,
    Initial input, const std::vector<compq_template::BlockFeatures>& rows,
    bool all_unmasked) {
  return impl_->quote_real_window(source, blocks, offer, input, rows, all_unmasked);
}

}  // namespace compqsim::backend::hip::native_structure_detail
