#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include "compression/block_format.hpp"
#include "compression/stage_fidelity.hpp"
#include "compression/quality/budget_ledger.hpp"

namespace compqsim::compression {

// 一个已生成(收益已由生成端判断并计入 saved_bytes)的别名替换候选。
struct AliasProposal {
  std::uint32_t slot = 0;
  BlockQuality quality;
  std::variant<ZeroParams, OrbitAliasParams> replacement = ZeroParams{};
  std::uint64_t saved_bytes = 0;
};

// 生产调用方不据此分支(安装失败已在函数内回退);missed/applied 供测试观测。
// aliases 与 zeroes 是 applied 的两个互斥分项:只有 OrbitAlias 替换计入
// aliases,Zero 替换单独计数,供运行统计报告实际别名提交数。
struct AliasApplyResult {
  bool accepted = false;  // 整组认证通过并已安装
  bool missed = false;    // 预算拒绝(与非法提案抛错区分)
  std::size_t applied = 0;
  std::size_t aliases = 0;
  std::size_t zeroes = 0;
  std::uint64_t saved_bytes = 0;
};

// 整组认证并原子安装别名提案(单一对外操作,内部先认证、成功后一次安装,
// 无可复制的中间凭证):
// 1) 核对 ledger 存在活动组信用(无活动组/已提交即抛错);
// 2) 描述符预检(槽位/重复/非有限质量,不访问输出内容);
// 3) 构造并校验全部最终 BlockMeta(不修改任何输出);
// 4) 以组初始余额(credit.incoming())整组重认证,拒绝则保留普通编码;
// 5) 无异常安装(释放租约 + 移入已校验 meta),最后经信用唯一写入口更新余额。
// 非法提案在任何修改前抛 std::logic_error。收益判断不在此处:
// 生成端已以 previous > replacement_size 过滤并算好 saved_bytes。
AliasApplyResult apply_alias_proposals(
    std::vector<CompressedBlock>& outputs, BlockQuality* quality_slice,
    const std::vector<AliasProposal>& proposals, WindowBudgetLedger& ledger);

// 冻结组提案:候选增删在冻结后禁止;aggregate 为基线切片质量矩按提案
// 逐槽替换后的整组聚合(组重认证唯一输入)。冻结本身不修改任何输出。
struct FrozenGroupProposal {
  std::vector<AliasProposal> proposals;
  unified_window::Moments aggregate;
  bool empty() const noexcept { return proposals.empty(); }
};

// 由已测量的候选提案与已认证基线切片冻结整组提案(纯计算;非法描述符
// (槽位越界/乱序/非有限质量)抛 std::logic_error,与安装入口同口径)。
FrozenGroupProposal freeze_alias_proposal(const std::vector<AliasProposal>& proposals,
                                          const BlockQuality* baseline_slice,
                                          std::size_t block_count);

// 冻结提案的整组认证与原子安装(与 apply_alias_proposals 同语义;入参
// 只能来自 freeze_alias_proposal,防止冻结后增删候选)。
AliasApplyResult apply_frozen_alias_proposal(
    std::vector<CompressedBlock>& outputs, BlockQuality* quality_slice,
    const FrozenGroupProposal& frozen, WindowBudgetLedger& ledger);

}  // namespace compqsim::compression
