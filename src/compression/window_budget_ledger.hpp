#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "compression/stage_fidelity.hpp"
#include "compression/unified_window_budget.hpp"

namespace compqsim::compression {

// Stage-local accounting shared by all admitted window representations.
// 组预算的唯一活动组由账本持有(active_credit_ 成员对象):外部不持有可写
// 信用句柄,只经账本方法结算(settle)、报价(available/accepts)、安装
// (install_alias_update,仅供 Alias 单次操作调用)与提交(commit)。
// 普通编码逐批在活动组内 settle,Alias 以组初始余额整组重认证并一次
// 安装,整组结束时 commit 恰一次并推进阶段余额。无活动组(未 begin/已
// commit/跨阶段)的一切写操作抛 std::logic_error——不存在可复制的中间
// 凭证,也没有地址可冒充的旧组引用(引用只存在于账本内部)。
class WindowBudgetLedger {
 public:
  void begin_stage(stage_fidelity::CertifiedStageLimits limits, bool use_common_gain,
                   const compression::NumericBound& bound) {
    *this = {};
    limits_ = limits;
    limits_.bound = bound;  // 阶段 bound 的唯一存储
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
  long double gain_cap() const noexcept { return gain_cap_; }
  std::uint64_t windows() const noexcept { return windows_; }

  // 开启唯一活动组(上一组未提交时拒绝);组内一切结算都作用于该组。
  void begin_group(bool reserve_for_orbit_mate) {
    if (has_active()) {
      throw std::logic_error("compqsim: group credit already active (commit it first)");
    }
    active_credit_ = GroupCredit{};
    active_credit_.balance_ = balance_;
    active_credit_.incoming_ = balance_;
    active_credit_.reserve_for_orbit_mate_ = reserve_for_orbit_mate;
    active_credit_.group_id_ = ++next_group_seq_;
    active_valid_ = true;
    active_committed_ = false;
  }

  bool has_active() const noexcept { return active_valid_ && !active_committed_; }

  // 活动组余额/组初余额;无活动组时为已提交的阶段余额。
  long double balance() const noexcept {
    return has_active() ? active_credit_.balance_ : balance_;
  }
  long double incoming() const noexcept {
    return has_active() ? active_credit_.incoming_ : balance_;
  }

  // 活动组可用额度(报价,只读)。
  long double available() const {
    verify_active("available");
    return active_credit_.available();
  }

  // 活动性核对(供 Alias 单次操作在任何修改前调用)。
  void verify_active(const char* what) const {
    if (!has_active()) {
      throw std::logic_error(std::string("compqsim: ") + what +
                             " without an active group credit");
    }
  }

  bool accepts(unified_window::Moments moments,
               unified_window::GuardedCreditUpdate* update = nullptr) const {
    verify_active("accepts");
    return unified_window::guarded_proposal_accepts(moments, active_credit_.available(),
        gain_cap_, update, limits_.bound);
  }

  bool settle(unified_window::Moments moments) {
    verify_active("settle");
    unified_window::GuardedCreditUpdate update;
    if (!accepts(moments, &update)) return false;
    if (active_credit_.reserve_for_orbit_mate_) {
      active_credit_.balance_ =
          unified_window::guarded_add(active_credit_.balance_, update.earned);
      active_credit_.owner_credit_ =
          unified_window::guarded_add(active_credit_.owner_credit_, update.earned);
    } else {
      active_credit_.balance_ = update.balance;
    }
    ++active_credit_.windows_delta_;
    ++active_credit_.version_;
    return true;
  }

  // Alias 安装的唯一余额写入口(apply_alias_proposals 调用):先核对活动组,
  // 再写余额并推进版本(同一组内后续安装须重新认证)。
  void install_alias_update(const unified_window::GuardedCreditUpdate& update) {
    verify_active("alias install");
    active_credit_.install_alias_balance(update);
  }

  // 提交活动组恰一次:阶段余额与窗口计数自此刻生效,组不可再结算。
  void commit() {
    verify_active("commit");
    balance_ = active_credit_.balance_;
    windows_ += active_credit_.windows_delta_;
    active_committed_ = true;
  }

 private:
  struct GroupCredit {
    friend class WindowBudgetLedger;
    long double balance_ = 0.L;
    long double owner_credit_ = 0.L;
    long double incoming_ = 0.L;
    bool reserve_for_orbit_mate_ = false;
    std::uint64_t windows_delta_ = 0;
    std::uint64_t group_id_ = 0;
    std::uint64_t version_ = 0;

    long double available() const {
      if (!reserve_for_orbit_mate_) return balance_;
      // The representative must also fund the mate's potential debit.
      const auto pair = unified_window::guarded_add(balance_, owner_credit_);
      return std::min(balance_, pair == 0.L ? 0.L : unified_window::down(pair * .5L));
    }

    void install_alias_balance(const unified_window::GuardedCreditUpdate& update) {
      balance_ = update.balance;
      ++version_;
    }
  };

  stage_fidelity::CertifiedStageLimits limits_;
  long double balance_ = 0.L, gain_cap_ = -1.L;
  std::uint64_t windows_ = 0;
  std::uint64_t next_group_seq_ = 0;
  GroupCredit active_credit_;
  bool active_valid_ = false;
  bool active_committed_ = false;
};

}  // namespace compqsim::compression
