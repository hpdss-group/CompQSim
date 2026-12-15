#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

#include "compression/stage_fidelity.hpp"
#include "compression/unified_window_budget.hpp"

namespace compqsim::compression {

// Stage-local accounting shared by all admitted window representations.
// 组预算以值快照(GroupCredit)结算:普通编码逐批在快照内 settle,
// Alias 以组初始余额重认证,整组结束时由 end_group 一次 commit。
// 账本本体只在 commit 时更新,组内中途状态不可从外部改写。
class WindowBudgetLedger {
 public:
  struct GroupCredit {
    long double balance = 0.L;
    long double owner_credit = 0.L;
    long double incoming = 0.L;
    bool reserve_for_orbit_mate = false;
    std::uint64_t windows_delta = 0;

    long double available() const {
      if (!reserve_for_orbit_mate) return balance;
      // The representative must also fund the mate's potential debit.
      const auto pair = unified_window::guarded_add(balance, owner_credit);
      return std::min(balance, pair == 0.L ? 0.L : unified_window::down(pair * .5L));
    }
  };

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
  long double balance() const noexcept { return balance_; }
  std::uint64_t windows() const noexcept { return windows_; }
  std::uint64_t orbit_owners() const noexcept { return orbit_owners_; }
  std::uint64_t orbit_debit_owners() const noexcept { return orbit_debit_owners_; }

  GroupCredit begin_group(bool reserve_for_orbit_mate) const {
    return GroupCredit{balance_, 0.L, balance_, reserve_for_orbit_mate, 0};
  }

  bool accepts(const GroupCredit& credit, unified_window::Moments moments,
               unified_window::GuardedCreditUpdate* update = nullptr) const {
    return unified_window::guarded_proposal_accepts(moments, limits_.direction, limits_.slope,
        limits_.lo, limits_.hi, credit.available(), gain_cap_, update, bound_);
  }

  bool settle(GroupCredit& credit, unified_window::Moments moments) {
    unified_window::GuardedCreditUpdate update;
    if (!accepts(credit, moments, &update)) return false;
    if (credit.reserve_for_orbit_mate) {
      credit.balance = unified_window::guarded_add(credit.balance, update.earned);
      credit.owner_credit = unified_window::guarded_add(credit.owner_credit, update.earned);
    } else {
      credit.balance = update.balance;
    }
    ++credit.windows_delta;
    return true;
  }

  void commit(const GroupCredit& credit) {
    balance_ = credit.balance;
    windows_ += credit.windows_delta;
    if (credit.reserve_for_orbit_mate) {
      ++orbit_owners_;
      if (credit.owner_credit < 0.L) ++orbit_debit_owners_;
    }
  }

 private:
  stage_fidelity::CertifiedStageLimits limits_;
  compression::NumericBound bound_;
  long double balance_ = 0.L, gain_cap_ = -1.L;
  std::uint64_t windows_ = 0, orbit_owners_ = 0, orbit_debit_owners_ = 0;
};

}  // namespace compqsim::compression
