// HIP-free quality reduction and whole-stage compression acceptance.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace compqsim::compression {

enum class ControlMode { kExact, kRms, kFidelityModel };

// All sums use FP64. n/o are squared norms, d=<input,output>, e=||output-input||².
// These five sums and nonfinite are additive across blocks/ranks.
struct QualityMoments {
  double n = 0.0;
  double o = 0.0;
  double d_re = 0.0;
  double d_im = 0.0;
  double e = 0.0;
  std::uint64_t nonfinite = 0;
};

struct BlockQuality {
  QualityMoments moments;
  // Scalars that enter the retained dither quantizer, excluding native Raw
  // chunks, scalar escapes and preserved PTD2 zeros. A quantized scalar can
  // still happen to reconstruct exactly. Raw/zero output has known zero
  // participation; non-dither paths are unknown.
  std::uint64_t response_scalars = 0;
  bool response_scalars_known = false;
  std::complex<double> projection{};       // local d/n; zero when n==0
  double residual = 0.0;                   // ||output-projection*input||²
  std::complex<double> residual_overlap{}; // <input,output-projection*input>
};

struct StageQuality {
  QualityMoments moments;
  std::uint64_t response_scalars = 0;
  bool response_scalars_known = false;
  double residual = 0.0;
  double alpha = 0.0;
  double log_norm = 0.0;
  double relative_l2 = 0.0;
  bool valid = false;
  // Interval for the real FP32 reconstruction multiplication. Raw trials use
  // the measured log_norm as both endpoints.
  bool norm_interval = false;
  double log_norm_lower = 0.0;
  double log_norm_upper = 0.0;
};

// CPU measurement helpers; FP32 inputs are promoted before multiplication.
BlockQuality measure_block_quality(const std::complex<float>* input,
                                   const std::complex<float>* output,
                                   std::size_t count);
BlockQuality measure_block_quality(const std::complex<double>* input,
                                   const std::complex<double>* output,
                                   std::size_t count);

// After global reduction of moments, use cglobal=d/n and sum this correction.
// The cross term preserves correctness when local projection rounding leaves
// a nonzero <input,residual>; no subtraction of nearly equal squared norms.
double corrected_residual(const BlockQuality& block,
                          std::complex<double> global_projection);
StageQuality finish_quality(const QualityMoments& global_moments,
                            double global_residual);
StageQuality summarize_quality(const std::vector<BlockQuality>& blocks);

struct TrialProposal {
  std::size_t stage = 0;  // zero based; only commit advances this index
  unsigned attempt = 0;  // attempts 0..5 are lossy; attempt 6 is exact
  double tau = 0.0;
  double factor = 0.0;
  double delta = 0.0;
  bool exact = true;

  // Zero streams or an unrepresentable positive tolerance are kept exact.
  double native_tolerance(double component_norm_squared,
                          std::size_t component_count) const;
};

class ErrorController {
 public:
  ErrorController(ControlMode mode, double rms_tolerance,
                  double fidelity_target, std::size_t stage_count,
                  bool gentle_rejection = false, bool normalize_proposals = false);

  TrialProposal proposal() const;
  bool accepts(const StageQuality& candidate) const;
  // A rejected candidate only changes the next proposal, never the ledger.
  // Exact failure is terminal. A new proposal still requires a real round trip.
  void reject(const StageQuality& candidate);
  // Explicit compensated response; the caller must apply the newly measured
  // gain on every retry selected by this model. corrected.alpha includes the
  // fixed angle_roundoff, and corrected must carry its gain norm interval.
  // False means unavailable and leaves factor, attempt and ledger unchanged.
  // True only changes the next proposal; it never accepts an unmeasured state.
  bool reject_compensated(const StageQuality& corrected,
                          double angle_roundoff = 0.0);
  // Changes only a live lossy H proposal. The new factor is not an acceptance
  // decision; candidates still require a real round trip and the same ledger.
  void set_trial_factor(double factor);
  // Research recovery: no representable smaller ABS remains. No ledger debit.
  void require_exact_fallback();
  // Optional CPU forecast for the first proposal after commit(). Uses the last
  // measured error direction and the new cumulative ledger; it neither mutates
  // the controller nor certifies an unmeasured candidate. The returned factor
  // accounts for tau's change in RMS proposals. Unusable forecasts retain the
  // current factor, including exact/zero-error and completed-stage boundaries.
  // calibrated is ABS-only: reserve the remaining-stage terminal budget without
  // assuming future positive norm drift, with bounded extra growth at the end.
  double predict_next_factor(const StageQuality& accepted_quality,
                             const TrialProposal& accepted_proposal,
                             bool absolute, bool calibrated = false,
                             double response_scale = 1.0) const;
  // response_scale maps physical ABS to the forecast error amplitude, e.g.
  // sqrt(next_participation_upper / measured_participation). It affects only
  // proposal parameters, never the measured quality or accumulated ledger.
  // ABS-only forecast for a candidate that will actually retain its gain.
  // Does not change the original raw/always API or its response selection.
  // Zero explicitly denotes an unavailable forecast, including zero response.
  double predict_compensated_factor(const StageQuality& corrected,
                                   const TrialProposal& accepted_proposal,
                                   double angle_roundoff = 0.0,
                                   double response_scale = 1.0) const;
  // Rechecks acceptance; the caller publishes the accepted transaction before
  // advancing this ledger. Failed/retried attempts are never committed here.
  void commit(const StageQuality& candidate);

  bool complete() const noexcept { return completed_stages_ == stage_count_; }
  std::size_t completed_stages() const noexcept { return completed_stages_; }
  double used_angle() const noexcept { return used_angle_; }
  double used_log_norm() const noexcept { return used_log_norm_; }
  double used_log_norm_lower() const noexcept { return used_log_norm_lower_; }
  double used_log_norm_upper() const noexcept { return used_log_norm_upper_; }
  // Research angular allowance only: the ledger retains measured angles while
  // acceptance and forecasts evaluate their once-scaled budget equivalent.
  // Exact and RMS controllers retain their original semantics.
  double angle_usage_ratio() const noexcept;
  double budget_angle(double actual_angle) const noexcept;

 private:
  bool satisfies_lower_budget(double lower_log_overlap, double delta) const;
  bool accepts_increment(double alpha, double log_norm) const;
  bool accepts_interval(double alpha, double lower, double upper) const;
  double model_scale(const StageQuality& candidate) const;

  ControlMode mode_;
  double rms_tolerance_;
  double loss_;
  double angle_cap_;
  std::size_t stage_count_;
  bool gentle_rejection_;
  bool normalize_proposals_;
  std::size_t completed_stages_ = 0;
  unsigned attempt_ = 0;
  double used_angle_ = 0.0;
  double used_log_norm_ = 0.0;
  double used_log_norm_lower_ = 0.0;
  double used_log_norm_upper_ = 0.0;
  double factor_ = 1.5;
};

}  // namespace compqsim::compression
