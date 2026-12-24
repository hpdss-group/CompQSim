#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "compression/stage_fidelity.hpp"
#include "compression/quality/moments.hpp"

namespace compqsim::compression {

struct AliasProposal;
struct AliasApplyResult;
struct CompressedBlock;
// apply_alias_proposals 的声明见 alias_selection.hpp(整组替换唯一入口),
// 它经类内友元声明访问账本的私有认证/安装面。

// Stage-local accounting shared by all admitted window representations.
// 组预算的唯一活动组由账本持有:外部不持有可写信用句柄,只经账本方法
// 结算(settle)、报价(available/accepts)、提交(commit);Alias 的整组
// 替换是唯一余额写入口(apply_alias_proposals,友元),内部先以实际质量
// 切片聚合认证、预检通过后无分配安装。精确阶段(enabled=false)不启用
// 账本:不校验系数、不结算、不终检(调用方以 exact 标志旁路)。
// 无活动组(未 begin/已 commit/跨阶段)的一切写操作抛 std::logic_error。
class WindowBudgetLedger {
 public:
  // enabled=true 仅用于有损阶段并在此校验系数(slope>direction 等);
  // enabled=false 为精确阶段:系数可为零、账本禁用。活动组存在时拒绝
  // 静默重置(先检查后重置)。
  void begin_stage(stage_fidelity::CertifiedStageLimits limits, bool enabled) {
    if (has_active())
      throw std::logic_error("compqsim: begin_stage with an active group credit");
    *this = {};
    limits_ = limits;
    enabled_ = enabled;
    if (!enabled_) return;
    if (!std::isfinite(limits_.direction) || !std::isfinite(limits_.slope) ||
        !(limits_.direction >= 0.L && limits_.slope > limits_.direction))
      throw std::logic_error("compqsim: lossy stage coefficients are invalid");
    gain_cap_ = unified_window::guarded_stage_gain_cap(limits_.direction, limits_.slope,
                                                        limits_.hi);
    if (!std::isfinite(gain_cap_) || gain_cap_ < 0.L)
      throw std::logic_error("compqsim: lossy stage gain cap is invalid");
  }

  // 测试观测面(生产路径经 certify_balance 等判据)。
  bool enabled() const noexcept { return enabled_; }

  // 阶段终检(仅有损):活动组未提交、余额非法或系数非法均返回 nullopt;
  // 空分片(从未开组)与已提交的全零组返回有效 limits。
  std::optional<stage_fidelity::CertifiedStageLimits> certify_balance() const {
    if (!enabled_ || has_active() || !std::isfinite(balance_) || balance_ < 0.L ||
        !(limits_.slope > limits_.direction && limits_.direction >= 0.L))
      return std::nullopt;
    return limits_;
  }

  const stage_fidelity::CertifiedStageLimits& limits() const noexcept { return limits_; }
  long double gain_cap() const noexcept { return gain_cap_; }
  std::uint64_t windows() const noexcept { return windows_; }

  // 开启唯一活动组(上一组未提交时拒绝);组内一切结算都作用于该组。
  void begin_group(bool reserve_for_orbit_mate) {
    if (!enabled_)
      throw std::logic_error("compqsim: group credit on a disabled (exact) ledger");
    if (has_active()) {
      throw std::logic_error("compqsim: group credit already active (commit it first)");
    }
    active_credit_ = GroupCredit{};
    active_credit_.balance_ = balance_;
    active_credit_.incoming_ = balance_;
    active_credit_.reserve_for_orbit_mate_ = reserve_for_orbit_mate;
    state_ = GroupState::kActive;
  }

  bool has_active() const noexcept { return state_ == GroupState::kActive; }

  // 活动组余额/组初余额;无活动组时为已提交的阶段余额。测试观测面。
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
    if (!enabled_)
      throw std::logic_error(std::string("compqsim: ") + what +
                             " on a disabled (exact) ledger");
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
    if (active_credit_.alias_installed_)
      throw std::logic_error("compqsim: settle after alias group replacement");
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
    return true;
  }

  // 提交活动组恰一次:阶段余额与窗口计数自此刻生效,组不可再结算。
  void commit() {
    verify_active("commit");
    balance_ = active_credit_.balance_;
    windows_ += active_credit_.windows_delta_;
    state_ = GroupState::kNone;
  }

  // Abort an active group without committing balance or window count.
  void cancel_group() noexcept {
    if (state_ == GroupState::kActive) {
      active_credit_ = GroupCredit{};
      state_ = GroupState::kNone;
    }
  }

 private:
  friend AliasApplyResult apply_alias_proposals(std::vector<CompressedBlock>&,
                                                BlockQuality*,
                                                const std::vector<AliasProposal>&,
                                                WindowBudgetLedger&);

  enum class GroupState { kNone, kActive };

  // 整组替换预检(只读):以组初余额和账本自有系数聚合认证。已安装过的组
  // 拒绝(同组恰一次)。返回候选更新供随后的无分配安装使用。
  bool certify_alias_group(const unified_window::Moments& aggregate,
                           unified_window::GuardedCreditUpdate& update) const {
    verify_active("alias apply");
    if (active_credit_.alias_installed_)
      throw std::logic_error("compqsim: alias group already replaced");
    return unified_window::guarded_proposal_accepts(aggregate, active_credit_.incoming_,
                                                    gain_cap_, &update, limits_.bound);
  }

  // 整组替换安装段:仅写余额并标记已安装。前置检查(活动组、未安装)
  // 已在 certify_alias_group 预检段完成,本段不再抛错,故 noexcept。
  void install_alias_balance(const unified_window::GuardedCreditUpdate& update) noexcept {
    active_credit_.balance_ = update.balance;
    active_credit_.alias_installed_ = true;
  }

  struct GroupCredit {
    friend class WindowBudgetLedger;
    long double balance_ = 0.L;
    long double owner_credit_ = 0.L;
    long double incoming_ = 0.L;
    bool reserve_for_orbit_mate_ = false;
    bool alias_installed_ = false;
    std::uint64_t windows_delta_ = 0;

    long double available() const {
      if (!reserve_for_orbit_mate_) return balance_;
      // The representative must also fund the mate's potential debit.
      const auto pair = unified_window::guarded_add(balance_, owner_credit_);
      return std::min(balance_, pair == 0.L ? 0.L : unified_window::down(pair * .5L));
    }
  };

  stage_fidelity::CertifiedStageLimits limits_;
  long double balance_ = 0.L, gain_cap_ = -1.L;
  std::uint64_t windows_ = 0;
  GroupCredit active_credit_;
  GroupState state_ = GroupState::kNone;
  bool enabled_ = false;
};

}  // namespace compqsim::compression
