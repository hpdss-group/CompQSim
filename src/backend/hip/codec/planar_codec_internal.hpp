#pragma once
// PlanarCodec::Impl 内部类声明与辅助数据结构(供 codec 多编译单元共享)。
#include "compression/quality/pitch_nomination.hpp"
#include "compression/quality/moments.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "compression/native_packet.hpp"
#include "compression/envelope_format.hpp"
#include "backend/hip/codec/planar_bound.hpp"
#include "backend/hip/codec/planar_device_buffer.hpp"
#include "backend/hip/codec/planar_native_batch.hpp"
#include "backend/hip/codec/planar_native_reload.hpp"
#include "backend/hip/codec/planar_reduction.hpp"
#include "backend/hip/codec/planar_quality.hpp"
#include "backend/hip/codec/planar_selection.hpp"
#include "backend/hip/codec/planar_codec_nominate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace compqsim::backend::hip {

namespace native_codec {
class BatchCodecF32;
struct CheckedPreview;
struct BatchQuality;
}  // namespace native_codec

using compression::BlockQuality;

struct PreparedPacketCheck {
  bool invalid_header = false;
};

inline PreparedPacketCheck unpack_prepared_check(const Reduction& measured) {
  return {bool(measured.flags[1])};
}

struct PreviewReadback {
  native_codec::CheckedPreview* host = nullptr;
  native_codec::CheckedPreview* device = nullptr;
  PreviewReadback() = default;
  PreviewReadback(const PreviewReadback&) = delete;
  PreviewReadback& operator=(const PreviewReadback&) = delete;
  ~PreviewReadback() {
    if (host) static_cast<void>(hipHostFree(host));
  }
  void allocate(std::size_t count);
};

struct PreparedBlock {
  ConstComplexView input{};
  Reduction scan{};
  BlockQuality quality{};
  int packet_index = -1;
  PreparedPacketCheck packet_check{};
  bool has_scan = false;
  bool quality_ready = false;
  bool external = false;
  compression::unified_window::Moments external_moments{};
  double bound = 0.;
  bool multichunk_native = false;
  std::optional<compression::BlockQuality> exact_quality_cache;
  bool multichunk_assembled = false;
  std::uint32_t multichunk_length = 0;
  float multichunk_bound = 0.f;
  double scan_ms = 0.0, encode_ms = 0.0, decode_ms = 0.0, quality_ms = 0.0;
};

void launch_pack_planes(unsigned grid, unsigned threads, hipStream_t stream,
                        ConstComplexView input, std::size_t n, float2* output);
void launch_unpack_planes(unsigned grid, unsigned threads, hipStream_t stream,
                          const float2* input, std::size_t n, ComplexView output);

struct NativeQualityView {
  ConstComplexView original;
  const float2* reconstructed;
};
template<std::size_t Width>
struct NativeQualityViews {
  NativeQualityView blocks[Width]{};
};

struct NativePreparedInput {
  const unsigned char* packet;
  std::size_t bytes;
  double bound;
};
template<std::size_t Width>
struct NativePreparedInputs {
  NativePreparedInput packets[Width]{};
};

struct PlanarCodec::Impl {
  compression::Representation codec;
  std::size_t n;
  std::size_t chunk_amplitudes;
  std::uint32_t chunk_count;
  bool multichunk;
  WorkspaceLayout workspace_layout;
  std::size_t native_values;
  const std::size_t batch_width;
  hipStream_t stream;
  int device = 0;
  unsigned blocks;
  const bool dither_key_replay_;
  std::uint64_t dither_replay_position_ = 0;
  std::uint64_t* dither_replay_position() noexcept;
  std::uint64_t total_bytes = 0, host_bytes = 0;
  DeviceBuffer trial, packets, concat, reduction;
  DeviceBuffer chunk_buffer, chunk_decoded, generic_payload, batch_scratch;
  std::array<PreparedBlock, PlanarCodec::kNativeBatchBlocks> prepared;
  struct StreamEntry {
    std::size_t logical = 0;
    std::uint32_t chunk = 0;
    ConstComplexView input{};
    int packet_index = -1;
    std::size_t slot = 0;
    std::size_t length = 0;
    bool packet_invalid = false;
  };
  std::array<StreamEntry, PlanarCodec::kNativeBatchBlocks> streams_{};
  std::size_t stream_count_ = 0;
  std::size_t prepared_count = 0, next_prepared = 0;
  PreparedBlock* current_prepared = nullptr;
  std::unique_ptr<native_codec::BatchCodecF32> scalar;
  NativeProducerFence reload_ready, encode_ready;
  PreviewReadback preview;
  std::array<std::unique_ptr<NativeBatchSlot>, kWorkerSlots> batch_slots;
  PlanarWindowBudget window_budget;
  long double unified_window_budget = 0.;
  bool unified_allows(long double n, long double q, long double error) const;
  float credit_safe_half = 0.f;
  Impl(compression::Representation name, std::size_t count, hipStream_t producing_stream,
       WorkspaceLayout working_layout, std::size_t width, bool dither_replay = false);
  ~Impl();
  void require_device() const;
  Reduction* partial() { return static_cast<Reduction*>(reduction.data); }
  Reduction* reduced() { return partial() + blocks; }
  float* trial_plane() { return static_cast<float*>(trial.data); }
  Reduction read_result();
  Reduction finish_reduction();
  template <WorkspaceLayout InputLayout>
  BlockQuality exact_quality(ConstComplexView input);
  BlockQuality exact_quality(ConstComplexView input);
  const void* pack_raw(ConstComplexView input, std::size_t count);
  template<std::size_t Width>
  double scan_encode_batch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch);
  native_codec::BatchQuality quality_output(std::size_t base, std::size_t count);
  void submit_certificate(const NativeBatchSlot& slot, std::size_t base, float bound,
                          hipStream_t queue);
  void collect_certificates(std::size_t streams, bool fused);
  const float* prepare_pfpl_raw_input(NativeBatchSlot& slot);
  std::size_t prepare_batch_impl(const std::vector<ConstComplexView>& inputs, double bound,
                                 void (*after_submit)(void*), void* user,
                                 const Reduction* density_scans = nullptr,
                                 const NativeInputStats* screened = nullptr,
                                 bool stagger_workers = false);
  using RateNomination = compqsim::backend::hip::RateNomination;
  using NominationTerms = compqsim::backend::hip::NominationTerms;
  NominationTerms nomination_terms(long double energy, long double support,
                                   long double count);
  template<std::size_t Width>
  RateNomination nominate_rate_pitch(const std::vector<ConstComplexView>& inputs,
                                     DeviceBuffer& scratch,
                                     const NativeInputStats* screened = nullptr) {
    if (inputs.size() > PlanarCodec::kNativeBatchBlocks) return {};
    // The scan at unit pitch is only for current-window energy and support.
    // Actual integer-range guards use the eventual selected pitch.
    if (screened) {
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        auto& scan = prepared[i].scan;
        scan = {};
        scan.value[0] = screened[i].norm;
        scan.value[1] = screened[i].live;
        scan.flags[0] = !std::isfinite(screened[i].norm);
        scan.flags[2] = screened[i].support_flags & 1u;
        prepared[i].has_scan = true;
      }
    } else {
      scan_encode_batch<Width>(inputs, scratch);
    }
    long double energy = 0., support = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& s = prepared[i].scan;
      if (s.flags[0] || s.flags[1]) return {};
      energy += s.value[0];
      support += s.value[1];
    }
    if (!(energy > 0. && support > 0.)) return {};
    const auto terms = nomination_terms(energy, support, 2.L * n * inputs.size());
    const double target = terms.target;
    const auto density = terms.density;
    normalize_bound(terms.credit_safe_request, credit_safe_half);
    // The seed-feasibility check still gates the nomination even though the
    // legacy seed return path below is gone.
    float seed = 0.f;
    if (!normalize_bound(double(std::sqrt(3.L * density)), seed)) return {};
    (void)seed;

    const long double q_lower = window_budget.norm_lo;
    const long double nominal_cap = target * energy * q_lower;
    const long double error_cap = std::min(nominal_cap, unified_window_budget);
    // Ideal continuous dither. For half-step h, sum(e_i^2) has mean
    // K*h^2/3 and variance 4*K*h^4/45. The nomination includes the
    // one-sided 5% second-moment allowance. The packet still has to pass
    // both actual quality checks, including the FP32 reconstruction.
    const long double second_moment = compression::dither_second_moment(support);
    float half = 0.f, safe = 0.f;
    normalize_bound(double(std::sqrt(nominal_cap/support)), safe);
    if (!(error_cap > 0.L) ||
        !normalize_bound(double(std::sqrt(error_cap/second_moment)), half)) return {};
    return {half, safe};
  }
  bool certify_budget_window();
  struct BudgetHandoff {
    void (*callback)(void*);
    void* user;

    static void after_first_submit(void* opaque) {
      auto& handoff = *static_cast<BudgetHandoff*>(opaque);
      const auto callback = handoff.callback;
      if (!callback) return;
      handoff.callback = nullptr;
      callback(handoff.user);
    }
  };
  compression::unified_window::Moments budget_actual;
  bool check_budget_output = false;
  RateNomination nominate_single_scan(const Reduction& scan);
  bool valid_window_budget() const noexcept;
  void upload_multichunk_directory(const std::vector<std::uint32_t>& offsets, float bound,
                                   std::size_t header_bytes, const char* upload_label,
                                   const char* sync_label);
  void append_multichunk_stream(StreamEntry& entry);
  std::size_t submit_and_finish_multichunk_slots(float eb, bool preview_geometry,
                                                 void (*early_submit)(void*),
                                                 void* submit_user);
  template <typename Attempt>
  bool try_rate_pitch_schedule(const RateNomination& plan, Attempt&& attempt) {
    float last_half = plan.half;
    if (attempt(plan.half)) return true;
    if (plan.safe > 0.f && plan.safe < plan.half) {
      last_half = plan.safe;
      if (attempt(plan.safe)) return true;
    }
    if (credit_safe_half > 0.f && credit_safe_half < last_half) {
      return attempt(credit_safe_half);
    }
    return false;
  }
  template <std::size_t Width>
  void measure_multichunk_moments_and_headers(std::size_t candidate_count,
                                              const NativePreparedInputs<Width>& header_inputs,
                                              const NativeQualityViews<Width>& views,
                                              std::array<Reduction, Width>& moment_rows,
                                              std::array<Reduction, Width>& header_rows);
  template <std::size_t Width>
  void measure_multichunk_residuals(std::size_t candidate_count,
                                    const NativeQualityViews<Width>& views,
                                    const std::array<QualityReduction, Width>& projected,
                                    std::array<Reduction, Width>& tail_rows);
  std::size_t prepare_multichunk_batch(const std::vector<ConstComplexView>& inputs,
                                       const PlanarWindowBudget& budget,
                                       void (*after_submit)(void*), void* user);
  std::size_t prepare_multichunk_batched(const std::vector<ConstComplexView>& inputs,
                                         const PlanarWindowBudget& budget,
                                         void (*after_submit)(void*), void* user);
  std::size_t prepare_multichunk_single_split(const std::vector<ConstComplexView>& inputs,
                                              const PlanarWindowBudget& budget,
                                              void (*after_submit)(void*), void* user);
  std::size_t prepare_budget_batch(const std::vector<ConstComplexView>& inputs,
                                   const PlanarWindowBudget& budget,
                                   void (*after_submit)(void*), void* user,
                                   const NativeInputStats* screened = nullptr,
                                   bool stagger_workers = false);
  const NativeBatchSlot& prepared_slot(std::size_t index) const;
  const NativeBatchSlot& prepared_slot() const;
  Reduction scan_exact_input(ConstComplexView input);
  void decompress_plane(std::size_t length, double eb, float* output);
  struct PreparedOutcome {
    enum class Kind { kZero, kRaw, kNative, kMultichunkNative };
    Kind kind = Kind::kRaw;
    compression::BlockMeta meta;
    std::size_t wire_bytes = 0;
    std::optional<compression::BlockQuality> quality;
    int packet_index = -1;          // valid for kNative
    bool native_attempted = false;  // length validated; compress call counted
    bool quality_checked = false;   // measured-quality gate reached
    bool abs_rejected = false;      // nonfinite moments flipped native to Raw
  };
  PreparedOutcome resolve_outcome(PreparedBlock& block, std::size_t index,
                                  bool with_moments, const Reduction& scan);
  PreparedOutcome prepared_outcome(std::size_t index, bool with_moments);
  PlanarEncodeResult raw_cached(ConstComplexView input, PlanarEncodeStats stats,
                                PreparedBlock& block);
  void budget_advance(const compression::unified_window::Moments& step,
                      std::optional<compression::unified_window::Moments>* final_moments);
  void skip_prepared(std::size_t index);
  PlanarEncodeResult finish_prepared(PreparedBlock& block);
  PlanarEncodeResult raw(ConstComplexView input, PlanarEncodeStats stats, bool fallback = true);
};

}  // namespace compqsim::backend::hip
