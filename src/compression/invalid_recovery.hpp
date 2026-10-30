#pragma once

#include "compression/compensated_response.hpp"

namespace compqsim::compression {

// Failure of a measured candidate is distinct from an unavailable predictor.
enum class InvalidQualityReason : unsigned {
  kNone, kInputNorm, kZeroOutput, kNonfiniteMoments, kGeometry, kGain
};

inline const char* invalid_quality_reason_name(InvalidQualityReason reason) {
  switch (reason) {
    case InvalidQualityReason::kNone: return "none";
    case InvalidQualityReason::kInputNorm: return "invalid_input_norm";
    case InvalidQualityReason::kZeroOutput: return "zero_output_norm";
    case InvalidQualityReason::kNonfiniteMoments: return "nonfinite_moments";
    case InvalidQualityReason::kGeometry: return "invalid_quality_geometry";
    case InvalidQualityReason::kGain: return "invalid_compensation";
  }
  return "unknown";
}

inline InvalidQualityReason invalid_quality_reason(const StageQuality& raw,
                                                    bool needs_gain, bool gain_valid) {
  const auto& m = raw.moments;
  if (!(m.n > 0.0) || !std::isfinite(m.n)) return InvalidQualityReason::kInputNorm;
  if (m.nonfinite || !std::isfinite(m.o) || !std::isfinite(m.e) ||
      !std::isfinite(m.d_re) || !std::isfinite(m.d_im))
    return InvalidQualityReason::kNonfiniteMoments;
  if (m.o == 0.0) return InvalidQualityReason::kZeroOutput;
  if (!raw.valid) return InvalidQualityReason::kGeometry;
  return needs_gain && !gain_valid ? InvalidQualityReason::kGain : InvalidQualityReason::kNone;
}

inline bool can_use_raw_after_invalid_compensation(const StageQuality& raw,
                                                    const CompensatedResponse& compensated,
                                                    bool requested_compensated) {
  return requested_compensated && !compensated.valid && raw.valid;
}

struct InvalidRecoveryProposal {
  double absolute_bound = 0.0;
  double anchor_absolute_bound = 0.0;
  double invalid_ceiling = 0.0;
  // 1: previous accepted stage, 2: configured initial ABS,
  // 3: current-stage valid measurement, 4: no valid anchor.
  unsigned origin = 0;
};

// Scalar bookkeeping only. A historical parameter is never a valid candidate
// for the new stage: every returned parameter must undergo a fresh round trip.
class InvalidCandidateRecovery {
 public:
  void begin_stage() { current_valid_ = invalid_ceiling_ = 0.0; }
  void observe_valid(double epsilon) {
    if (epsilon > 0.0 && std::isfinite(epsilon)) current_valid_ = epsilon;
  }
  void accepted(double epsilon, bool exact) {
    if (!exact && epsilon > 0.0 && std::isfinite(epsilon)) historical_ = epsilon;
  }
  double historical_absolute_bound() const { return historical_; }
  InvalidRecoveryProposal recover(double failed, double initial) {
    InvalidRecoveryProposal out;
    if (!(failed > 0.0) || !std::isfinite(failed)) return out;
    invalid_ceiling_ = invalid_ceiling_ > 0.0 ? std::min(invalid_ceiling_, failed) : failed;
    out.invalid_ceiling = invalid_ceiling_;
    if (current_valid_ > 0.0) {
      // A prior valid point was rejected (the first feasible point commits).
      // Do not retry that same rejected point or infer global monotonicity.
      out.anchor_absolute_bound = current_valid_;
      out.absolute_bound = .5 * std::min(current_valid_, invalid_ceiling_);
      out.origin = 3;
    } else {
      if (historical_ > 0.0 && historical_ < invalid_ceiling_) {
        out.anchor_absolute_bound = out.absolute_bound = historical_;
        out.origin = 1;
      } else if (initial > 0.0 && std::isfinite(initial) && initial < invalid_ceiling_) {
        out.anchor_absolute_bound = out.absolute_bound = initial;
        out.origin = 2;
      } else {
        out.absolute_bound = .5 * invalid_ceiling_;
        out.origin = 4;
      }
    }
    // No repeated unrepresentable epsilon. The caller takes exact fallback
    // when even the smallest supported positive ABS cannot be reduced.
    out.absolute_bound = std::max(out.absolute_bound,
        double(std::numeric_limits<float>::min()));
    if (!(out.absolute_bound < failed)) out.absolute_bound = 0.0;
    return out;
  }
 private:
  double historical_ = 0.0, current_valid_ = 0.0, invalid_ceiling_ = 0.0;
};

// Confidence test only, never a quality-acceptance tolerance. Near the
// multiplication/FP64 residual scale, a single tiny positive response cannot
// identify an ABS slope. Such a response earns one factor-two probe, not an
// inverse-response extrapolation. Reliable responses retain their old model.
inline double directional_response_floor(double multiplication_roundoff = 0.0) {
  return std::max(8.0 * multiplication_roundoff,
                  std::sqrt(64.0 * std::numeric_limits<double>::epsilon()));
}
inline bool unresolved_directional_response(const CompensatedResponse& response) {
  const double floor = directional_response_floor(response.gain.alpha_roundoff);
  return response.valid && response.energy <= floor * floor;
}
inline bool unresolved_raw_response(const StageQuality& raw) {
  return raw.valid && raw.relative_l2 <= directional_response_floor();
}
inline double low_response_probe_factor(double current) {
  return current > 0.0 && std::isfinite(current) &&
      current <= std::numeric_limits<double>::max() / 2.0 ? current * 2.0 : current;
}

}  // namespace compqsim::compression
