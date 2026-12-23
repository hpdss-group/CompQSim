// HIP-free quality reduction and whole-stage compression acceptance.
#pragma once

#include <compqsim/options.hpp>

#include "compression/numeric_bound.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace compqsim::compression {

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

inline bool valid_quality_moments(const QualityMoments& m) {
  return m.nonfinite == 0 && std::isfinite(m.n) && m.n >= 0.0 &&
         std::isfinite(m.o) && m.o >= 0.0 && std::isfinite(m.d_re) &&
         std::isfinite(m.d_im) && std::isfinite(m.e) && m.e >= 0.0;
}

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
  // Interval for the real FP32 reconstruction multiplication. Raw trials use
  // the measured log_norm as both endpoints.
  bool norm_interval = false;
  double log_norm_lower = 0.0;
  double log_norm_upper = 0.0;
};

// After global reduction of moments, use cglobal=d/n and sum this correction.
// The cross term preserves correctness when local projection rounding leaves
// a nonzero <input,residual>; no subtraction of nearly equal squared norms.
double corrected_residual(const BlockQuality& block,
                          std::complex<double> global_projection,
                          const NumericBound& bound);
StageQuality finish_quality(const QualityMoments& global_moments,
                            double global_residual,
                            const NumericBound& bound);

struct TrialProposal {
  std::size_t stage = 0;  // zero based; only commit advances this index
  double tau = 0.0;
  double delta = 0.0;
  bool exact = true;
};

class ErrorController {
 public:
  ErrorController(double fidelity_error_budget,
                  std::size_t stage_count,
                  FidelityStrategy strategy = FidelityStrategy::kTriangle);

  TrialProposal proposal() const;
  bool accepts(const StageQuality& candidate) const;
  // Rechecks acceptance; the caller publishes the accepted transaction before
  // advancing this ledger. Rejected candidates leave the ledger intact.
  void commit(const StageQuality& candidate);

  FidelityStrategy strategy() const noexcept { return strategy_; }

  bool complete() const noexcept { return completed_stages_ == stage_count_; }
  // 测试观测面(生产路径以 complete() 判定完成)。
  std::size_t completed_stages() const noexcept { return completed_stages_; }
  double used_angle() const noexcept { return used_angle_; }
  double used_log_norm_lower() const noexcept { return used_log_norm_lower_; }
  double used_log_norm_upper() const noexcept { return used_log_norm_upper_; }

 private:
  double stage_loss_limit() const noexcept;
  bool satisfies_lower_budget(double lower_log_overlap, double delta) const;
  bool accepts_interval(double alpha, double lower, double upper) const;

  FidelityStrategy strategy_;
  double loss_;
  double angle_cap_;
  std::size_t stage_count_;
  std::size_t completed_stages_ = 0;
  double used_angle_ = 0.0;
  double used_log_norm_lower_ = 0.0;
  double used_log_norm_upper_ = 0.0;
};

}  // namespace compqsim::compression
