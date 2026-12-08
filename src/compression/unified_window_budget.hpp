#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <cstring>

#include "compression/error_control.hpp"

namespace compqsim::compression::unified_window {

enum class Mode { off, energy, slots, legacy_credit };

inline Mode mode() {
  static const auto selected = [] {
    const char* setting = std::getenv("COMPQSIM_UNIFIED_WINDOW_BUDGET");
    if (setting && std::strcmp(setting, "energy") == 0) return Mode::energy;
    if (setting && std::strcmp(setting, "slots") == 0) return Mode::slots;
    if (setting && std::strcmp(setting, "legacy-credit") == 0) return Mode::legacy_credit;
    return Mode::off;
  }();
  return selected;
}

inline bool affine_requested() {
  const char* setting=std::getenv("COMPQSIM_UNIFIED_AFFINE");
  return setting && std::strcmp(setting,"1")==0;
}

inline bool uses_earned_credit() {
  return mode()==Mode::slots || mode()==Mode::legacy_credit;
}

struct Moments {
  long double n=0., q=0., error=0.;
  bool valid=true;

  void add(const QualityMoments& m) {
    n+=m.n;
    q+=m.o;
    error+=m.e;
    valid=valid && !m.nonfinite && m.n>=0. && m.o>=0. && m.e>=0.;
  }
};


inline bool guarded_requested() {
  static const bool enabled=[] {
    const char* value=std::getenv("COMPQSIM_UNIFIED_GUARDED");
    return value && std::strcmp(value,"1")==0;
  }();
  return enabled;
}

inline long double down(long double value) {
  return std::nextafter(value,-std::numeric_limits<long double>::infinity());
}
inline long double up(long double value) {
  return std::nextafter(value,std::numeric_limits<long double>::infinity());
}

// Binary32 inputs converted to binary64, with no loss of subnormals.
// A 16-qubit block has 2^17 real terms. Even a serial positive sum,
// subtraction/squaring and a 4096-block host sum fit below gamma_(2^17+4104).
// 2^-35 exceeds that bound and covers each measured nonnegative moment.
static_assert(std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<long double>::digits>=53);
inline constexpr long double moment_pad=0x1p-35L;
inline constexpr long double coefficient_pad=0x1p-44L;
inline long double moment_lower(long double value) {
  return value==0.L ? 0.L : down(value/(1.L+moment_pad));
}
inline long double moment_upper(long double value) {
  return value==0.L ? 0.L : up(value/(1.L-moment_pad));
}

inline long double guarded_add(long double a,long double b) {
  if (a==0.L) return b;
  if (b==0.L) return a;
  return down(a+b);
}

inline bool guarded_valid(const Moments& m) {
  return m.valid && std::isfinite(m.n) && std::isfinite(m.q) &&
      std::isfinite(m.error) && m.n>=0.L && m.q>=0.L && m.error>=0.L;
}

inline bool guarded_norm(const Moments& m,long double lo,long double hi) {
  if (!guarded_valid(m) || !(lo>0.L && lo<=1.L && hi>=1.L && std::isfinite(hi))) return false;
  // E is a positive reduction with no underflow in the stated domain.
  if (m.error==0.L && m.n==m.q) return true;
  return m.n>0.L && m.q>0.L &&
      moment_lower(m.q)>=up(lo*moment_upper(m.n)) &&
      moment_upper(m.q)<=down(hi*moment_lower(m.n));
}

inline long double guarded_credit(const Moments& m,long double direction,long double slope) {
  if (!guarded_valid(m) || !(direction>=0.L && slope>direction && std::isfinite(slope)))
    return -std::numeric_limits<long double>::infinity();
  if (m.error==0.L && m.n==m.q)
    return m.n==0.L || direction==0.L ? 0.L : down(direction*moment_lower(m.n));
  const auto target=up(slope-direction);
  const auto provided=down(slope*moment_lower(m.q));
  const auto required=up(up(target*moment_upper(m.n))+moment_upper(m.error));
  return down(provided-required);
}

inline bool guarded_accepts(const Moments& m,long double direction,long double slope,
                            long double lo,long double hi,long double incoming) {
  return std::isfinite(incoming) && incoming>=0.L && guarded_norm(m,lo,hi) &&
      guarded_add(incoming,guarded_credit(m,direction,slope))>=0.L;
}


inline bool stage_gain_requested() {
  static const bool enabled=[] {
    const auto* setting=std::getenv("COMPQSIM_PROOF_STAGE_GAIN");
    return setting && std::strcmp(setting,"1")==0;
  }();
  return enabled;
}

inline constexpr long double stage_gain_ratio_pad=0x1p-21L;
inline constexpr long double stage_gain_sine_pad=0x1p-22L;

inline long double stage_gain_target(long double hi) {
  // Use only part of the original norm room. Leave multiplication headroom
  // even if the window offer has very little positive room left.
  return down(std::min(1.L+(hi-1.L)*.5L,hi/(1.L+stage_gain_ratio_pad)));
}

inline long double stage_gain_residual_cap(long double direction,long double slope,long double hi) {
  const auto target=up(slope-direction);
  const auto lower=down(stage_gain_target(hi)*(1.L-stage_gain_ratio_pad));
  return std::max(0.L,down(down(slope-up(target/lower))-stage_gain_sine_pad));
}

inline long double guarded_stage_gain_cap(long double direction,long double slope,long double hi) {
  if (!(direction>=0.L && slope>direction && std::isfinite(slope) &&
        hi>=1.L && std::isfinite(hi)))
    return -std::numeric_limits<long double>::infinity();
  return stage_gain_residual_cap(direction,slope,hi);
}

inline long double guarded_proposal_credit(const Moments& m,long double direction,
                                           long double slope,long double stage_gain_cap) {
  if (!stage_gain_requested()) return guarded_credit(m,direction,slope);
  if (!guarded_valid(m) || !(stage_gain_cap>=0.L))
    return -std::numeric_limits<long double>::infinity();
  if (m.error==0.L && !m.n) return 0.L;
  const auto allowance=down(stage_gain_cap*moment_lower(m.n));
  return (m.error==0.L && allowance<=0.L) ? 0.L : down(allowance-moment_upper(m.error));
}

struct GuardedCreditUpdate {
  long double earned=0.L;
  long double balance=0.L;
};

inline bool guarded_proposal_accepts(const Moments& m,long double direction,long double slope,
                                     long double lo,long double hi,long double incoming,
                                     long double stage_gain_cap,GuardedCreditUpdate* update=nullptr) {
  if (!std::isfinite(incoming) || incoming<0.L ||
      (!stage_gain_requested() && !guarded_norm(m,lo,hi))) return false;
  const auto earned=guarded_proposal_credit(m,direction,slope,stage_gain_cap);
  const auto balance=guarded_add(incoming,earned);
  if (!(balance>=0.L)) return false;
  if (update) *update={earned,balance};
  return true;
}

inline bool guarded_proposal_accepts(const Moments& m,long double direction,long double slope,
                                     long double lo,long double hi,long double incoming) {
  const auto cap=stage_gain_requested() ? guarded_stage_gain_cap(direction,slope,hi) : 0.L;
  return guarded_proposal_accepts(m,direction,slope,lo,hi,incoming,cap);
}

// Taylor remainders for |x|<=1/2. exp tail after degree four is at
// most exp(1/2)*|x|^5/120 < |x|^5/60.
inline long double exp_polynomial(long double x) {
  return 1.L+x*(1.L+x*(.5L+x*(1.L/6.L+x/24.L)));
}
inline long double exp_tail(long double x) {
  const auto a=std::abs(x);
  return a*a*a*a*a/60.L;
}

inline long double credit(long double direction, const Moments& m,
                          long double norm_slope=0.L) {
  if (norm_slope>0.L) return direction*m.n+norm_slope*(m.q-m.n)-m.error;
  return direction*m.q-m.error;
}

inline long double allowance(long double direction, long double n, long double slot_energy,
                             long double available_credit) {
  const long double energy = direction*n;
  if (mode()==Mode::legacy_credit) return energy+std::max(0.L, available_credit);
  if (mode()!=Mode::slots || !(slot_energy>0.)) return energy;
  static const bool floor_to_energy = [] {
    const char* setting=std::getenv("COMPQSIM_UNIFIED_SLOT_FLOOR");
    return setting && std::strcmp(setting,"1")==0;
  }();
  const auto funded=std::min(direction*slot_energy, energy+std::max(0.L, available_credit));
  return floor_to_energy ? std::max(energy,funded) : funded;
}

inline bool accepts(const Moments& m, long double direction, long double lo, long double hi,
                    long double budget, long double norm_slope=0.L) {
  if (!m.valid || !std::isfinite(m.n) || !std::isfinite(m.q) || !std::isfinite(m.error) ||
      !std::isfinite(budget) || m.n<0. || m.q<0. || m.error<0.) return false;
  if (m.error==0. && m.n==m.q) return true;
  if (!(m.n>0. && m.q>0. && lo*m.n<=m.q && m.q<=hi*m.n)) return false;
  const auto slope=norm_slope>0.L ? norm_slope : direction;
  return m.error-slope*(m.q-m.n)<=budget;
}

}  // namespace compqsim::compression::unified_window
