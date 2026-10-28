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
  std::complex<double> projection{};       // local d/n; zero when n==0
  double residual = 0.0;                   // ||output-projection*input||²
  std::complex<double> residual_overlap{}; // <input,output-projection*input>
};

struct StageQuality {
  QualityMoments moments;
  double residual = 0.0;
  double alpha = 0.0;
  double log_norm = 0.0;
  double relative_l2 = 0.0;
  bool valid = false;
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
                  bool gentle_rejection = false);

  TrialProposal proposal() const;
  bool accepts(const StageQuality& candidate) const;
  // A rejected candidate only changes the next proposal, never the ledger.
  // Exact failure is terminal. A new proposal still requires a real round trip.
  void reject(const StageQuality& candidate);
  // Changes only a live lossy H proposal. The new factor is not an acceptance
  // decision; candidates still require a real round trip and the same ledger.
  void set_trial_factor(double factor);
  // Optional CPU forecast for the first proposal after commit(). Uses the last
  // measured error direction and the new cumulative ledger; it neither mutates
  // the controller nor certifies an unmeasured candidate. The returned factor
  // accounts for tau's change in RMS proposals. Unusable forecasts retain the
  // current factor, including exact/zero-error and completed-stage boundaries.
  // calibrated is ABS-only: reserve the remaining-stage terminal budget without
  // assuming future positive norm drift, with bounded extra growth at the end.
  double predict_next_factor(const StageQuality& accepted_quality,
                             const TrialProposal& accepted_proposal,
                             bool absolute, bool calibrated = false) const;
  // Rechecks acceptance; the caller publishes the accepted transaction before
  // advancing this ledger. Failed/retried attempts are never committed here.
  void commit(const StageQuality& candidate);

  bool complete() const noexcept { return completed_stages_ == stage_count_; }
  std::size_t completed_stages() const noexcept { return completed_stages_; }
  double used_angle() const noexcept { return used_angle_; }
  double used_log_norm() const noexcept { return used_log_norm_; }

 private:
  bool accepts_increment(double alpha, double log_norm) const;
  double model_scale(const StageQuality& candidate) const;

  ControlMode mode_;
  double rms_tolerance_;
  double loss_;
  double angle_cap_;
  std::size_t stage_count_;
  bool gentle_rejection_;
  std::size_t completed_stages_ = 0;
  unsigned attempt_ = 0;
  double used_angle_ = 0.0;
  double used_log_norm_ = 0.0;
  double factor_ = 1.5;
};

}  // namespace compqsim::compression
