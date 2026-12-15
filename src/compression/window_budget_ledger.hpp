#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

#include "compression/stage_fidelity.hpp"
#include "compression/unified_window_budget.hpp"

namespace compqsim::compression {

// Stage-local accounting shared by all admitted window representations.
class WindowBudgetLedger {
 public:
  void begin_stage(stage_fidelity::CertifiedStageLimits limits, bool use_common_gain,
                   const compression::NumericBound& bound) {
    *this = {};
    limits_ = limits;
    limits_.bound = bound;
    bound_ = bound;
    if (use_common_gain)
      gain_cap_ = unified_window::guarded_stage_gain_cap(limits_.direction, limits_.slope, limits_.hi);
  }

  std::optional<stage_fidelity::CertifiedStageLimits> certify_balance() const {
    if (!std::isfinite(balance_) || balance_ < 0.L ||
        !(limits_.slope > limits_.direction && limits_.direction >= 0.L))
      return std::nullopt;
    return limits_;
  }

  const stage_fidelity::CertifiedStageLimits& limits() const noexcept { return limits_; }
  const compression::NumericBound& bound() const noexcept { return bound_; }
  long double gain_cap() const noexcept { return gain_cap_; }
  long double& balance() noexcept { return balance_; }
  long double incoming_group_balance() const noexcept { return incoming_group_balance_; }
  std::uint64_t windows() const noexcept { return windows_; }
  std::uint64_t orbit_owners() const noexcept { return orbit_owners_; }
  std::uint64_t orbit_debit_owners() const noexcept { return orbit_debit_owners_; }

  void begin_group(bool reserve_for_orbit_mate) {
    reserve_for_orbit_mate_ = reserve_for_orbit_mate;
    owner_credit_ = 0.L;
    incoming_group_balance_ = balance_;
  }

  void finish_group() {
    if (reserve_for_orbit_mate_) {
      ++orbit_owners_;
      if (owner_credit_ < 0.L) ++orbit_debit_owners_;
    }
    reserve_for_orbit_mate_ = false;
    owner_credit_ = 0.L;
  }

  long double available_credit() const {
    if (!reserve_for_orbit_mate_) return balance_;
    // The representative must also fund the mate's potential debit.
    const auto pair = unified_window::guarded_add(balance_, owner_credit_);
    return std::min(balance_, pair == 0.L ? 0.L : unified_window::down(pair * .5L));
  }

  bool accepts(unified_window::Moments moments,
               unified_window::GuardedCreditUpdate* update = nullptr) const {
    return unified_window::guarded_proposal_accepts(moments, limits_.direction, limits_.slope,
        limits_.lo, limits_.hi, available_credit(), gain_cap_, update, bound_);
  }

  bool settle(unified_window::Moments moments) {
    unified_window::GuardedCreditUpdate update;
    if (!accepts(moments, &update)) return false;
    if (reserve_for_orbit_mate_) {
      balance_ = unified_window::guarded_add(balance_, update.earned);
      owner_credit_ = unified_window::guarded_add(owner_credit_, update.earned);
    } else {
      balance_ = update.balance;
    }
    ++windows_;
    return true;
  }

 private:
  stage_fidelity::CertifiedStageLimits limits_;
  compression::NumericBound bound_;
  long double balance_ = 0.L, gain_cap_ = -1.L;
  long double owner_credit_ = 0.L, incoming_group_balance_ = 0.L;
  bool reserve_for_orbit_mate_ = false;
  std::uint64_t windows_ = 0, orbit_owners_ = 0, orbit_debit_owners_ = 0;
};

}  // namespace compqsim::compression
