// Host stage accounting shared by the certified compression path.
#pragma once

#include "compression/error_control.hpp"
#include "compression/norm_gain.hpp"
#include "compression/numeric_bound.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace compqsim::stage_fidelity {

// Every window contributes its encoded moments in a common budget unit.
struct StructureOffer {
  double direction, norm_lo, norm_hi;
};

struct AffineOffer {
  long double direction=0.L, slope=0.L, target=0.L;
};

struct StageOffers {
  StructureOffer window;
  AffineOffer affine;
};

// The single stage-quote entry shared by production and tests. Returns
// nullopt when the certified envelope cannot be constructed at this budget
// (the caller then runs the exact stage; the proposal's cumulative delta is
// unchanged). Coefficient-domain violations are internal errors and throw.
std::optional<StageOffers> make_stage_offers(double fidelity_error_budget,
                                             const compression::ErrorController& controller,
                                             const compression::TrialProposal& proposal,
                                             std::size_t stages,
                                             const compression::NumericBound& bound);

struct CertifiedStageLimits {
  long double direction=0.L, slope=0.L, lo=1.L, hi=1.L;
  compression::NumericBound bound;
};

struct StageAssessment {
  compression::StageQuality quality;
  compression::NormGainQuality gain_quality;
  float gain = 1.f;
  long double gain_target = 0.L;
  long double gain_residual_cap = 0.L;
  bool stage_gain = false;
  bool keep_raw = false;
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
                             std::uint64_t slots, bool limits_valid,
                             bool stage_gain_enabled);

}  // namespace compqsim::stage_fidelity
