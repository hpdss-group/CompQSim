// Host stage accounting shared by the certified compression path.
#pragma once

#include "compression/error_control.hpp"
#include "compression/norm_gain.hpp"
#include "compression/numeric_bound.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace compqsim::stage_fidelity {

struct AffineOffer {
  long double direction=0.L, slope=0.L;
};

// nullopt selects exact encoding before any rank submits a window.
std::optional<AffineOffer> make_affine_offer(const compression::ErrorController& controller,
                                             const compression::TrialProposal& proposal,
                                             const compression::NumericBound& bound);

struct CertifiedStageLimits {
  long double direction=0.L, slope=0.L, lo=1.L, hi=1.L;
  compression::NumericBound bound;
};

struct StageAssessment {
  compression::StageQuality quality;
  compression::NormGainQuality gain_quality;
  float gain = 1.f;
  bool use_gain = false;
  bool packet = false;
  bool certified_gain = false;
  bool audit = false;

  bool accepted() const noexcept { return packet && certified_gain && audit; }
};

// Evaluate the final packet moments against both the additive certificate and
// the controller's measured stage limits before publishing or advancing it.
StageAssessment assess_stage(const CertifiedStageLimits& limits,
                             const compression::ErrorController& controller,
                             const compression::TrialProposal& proposal,
                             const compression::StageQuality& raw,
                             std::uint64_t slots, bool limits_valid);

}  // namespace compqsim::stage_fidelity
