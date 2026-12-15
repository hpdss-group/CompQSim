#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include "compression/block_format.hpp"
#include "compression/stage_fidelity.hpp"
#include "compression/window_budget_ledger.hpp"

namespace compqsim::compression {

// 一个已生成(收益已由生成端判断并计入 saved_bytes)的别名替换候选。
struct AliasProposal {
  std::uint32_t slot = 0;
  BlockQuality quality;
  std::variant<ZeroParams, OrbitAliasParams> replacement = ZeroParams{};
  std::uint64_t saved_bytes = 0;
};

struct AliasApplyResult {
  bool accepted = false;  // 整组认证通过并已安装
  bool missed = false;    // 预算拒绝(与非法提案抛错区分)
  std::size_t applied = 0;
  std::uint64_t saved_bytes = 0;
};

// 整组认证并原子安装别名提案:
// 1) 描述符预检(槽位/重复/非有限质量,不访问输出内容);
// 2) 构造并校验全部最终 BlockMeta(不修改任何输出);
// 3) 以组初始余额(credit.incoming)整组重认证,拒绝则保留普通编码;
// 4) 无异常安装(释放租约 + 移入已校验 meta),最后更新余额。
// 非法提案在任何修改前抛 std::logic_error。收益判断不在此处:
// 生成端已以 previous > replacement_size 过滤并算好 saved_bytes。
AliasApplyResult apply_alias_proposals(
    std::vector<CompressedBlock>& outputs, BlockQuality* quality_slice,
    const std::vector<AliasProposal>& proposals,
    const stage_fidelity::CertifiedStageLimits& limits, long double gain_cap,
    WindowBudgetLedger::GroupCredit& credit);

}  // namespace compqsim::compression
