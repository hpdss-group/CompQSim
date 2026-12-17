#include "compression/quality/alias_selection.hpp"

#include <stdexcept>

namespace compqsim::compression {
namespace {

[[noreturn]] void throw_logic_error(const char* what) {
  throw std::logic_error(std::string{"compqsim: "} + what);
}

}  // namespace

AliasApplyResult apply_alias_proposals(
    std::vector<CompressedBlock>& outputs, BlockQuality* quality_slice,
    const std::vector<AliasProposal>& proposals, WindowBudgetLedger& ledger) {
  AliasApplyResult result;
  if (proposals.empty()) return result;
  ledger.verify_active("alias apply");
  if (!quality_slice) throw_logic_error("alias apply without a quality slice");

  // 1) 描述符预检:先验槽位界限与严格升序(两条生成路径均按槽位升序产出,
  // 重复/乱序在单遍扫描拒绝),再访问输出。
  std::uint32_t last_slot = 0;
  bool have_last = false;
  for (const auto& proposal : proposals) {
    if (proposal.slot >= outputs.size()) throw_logic_error("alias proposal slot out of range");
    if (have_last && proposal.slot <= last_slot)
      throw_logic_error("alias proposals not strictly ascending by slot");
    if (proposal.quality.moments.nonfinite != 0)
      throw_logic_error("alias proposal quality is nonfinite");
    last_slot = proposal.slot;
    have_last = true;
  }

  // 2) 构造并校验全部最终 meta(尚不修改任何输出)。
  std::vector<BlockMeta> finals;
  finals.reserve(proposals.size());
  for (const auto& proposal : proposals) {
    const auto& block = outputs[proposal.slot];
    if (block.meta.representation == Representation::kAlias)
      throw_logic_error("alias proposal targets an alias block");
    BlockMeta final_meta = block.meta;
    final_meta.payload_len = 0;
    if (const auto* alias = std::get_if<OrbitAliasParams>(&proposal.replacement)) {
      if (alias->owner == block.id) throw_logic_error("alias proposal owner is the block itself");
      final_meta.representation = Representation::kAlias;
      final_meta.params = *alias;
    } else {
      final_meta.representation = Representation::kZero;
      final_meta.params = ZeroParams{};
    }
    validate_block_meta(final_meta);
    finals.push_back(std::move(final_meta));
  }

  // 3) 整组认证(从组初始余额出发重算)。
  std::vector<BlockQuality> proposed(quality_slice, quality_slice + outputs.size());
  for (const auto& proposal : proposals) proposed[proposal.slot] = proposal.quality;
  unified_window::Moments aggregate;
  for (const auto& block : proposed) aggregate.add(block.moments);
  unified_window::GuardedCreditUpdate update;
  if (!ledger.certify_alias_group(aggregate, update)) {
    result.missed = true;
    return result;
  }

  // 4) 无分配安装:以上预检完成,以下仅做已预建结果的就位与余额写入。
  for (std::size_t i = 0; i < proposals.size(); ++i) {
    // Categorize before the move: the moved-from meta is not inspected.
    const bool installed_alias = finals[i].representation == Representation::kAlias;
    auto& block = outputs[proposals[i].slot];
    block.reset();
    block.meta = std::move(finals[i]);
    quality_slice[proposals[i].slot] = proposals[i].quality;
    result.saved_bytes += proposals[i].saved_bytes;
    if (installed_alias) ++result.aliases;
    else ++result.zeroes;
    ++result.applied;
  }
  ledger.install_alias_balance(update);
  result.accepted = true;
  return result;
}

FrozenGroupProposal freeze_alias_proposal(const std::vector<AliasProposal>& proposals,
                                          const BlockQuality* baseline_slice,
                                          std::size_t block_count) {
  if (!baseline_slice && block_count != 0)
    throw_logic_error("alias freeze without a baseline quality slice");
  FrozenGroupProposal frozen;
  frozen.proposals = proposals;
  std::uint32_t last_slot = 0;
  bool have_last = false;
  for (const auto& proposal : proposals) {
    if (proposal.slot >= block_count)
      throw_logic_error("alias proposal slot out of range");
    if (have_last && proposal.slot <= last_slot)
      throw_logic_error("alias proposals not strictly ascending by slot");
    if (proposal.quality.moments.nonfinite != 0)
      throw_logic_error("alias proposal quality is nonfinite");
    last_slot = proposal.slot;
    have_last = true;
  }
  std::vector<BlockQuality> proposed;
  if (block_count != 0) proposed.assign(baseline_slice, baseline_slice + block_count);
  for (const auto& proposal : proposals) proposed[proposal.slot] = proposal.quality;
  for (const auto& block : proposed) frozen.aggregate.add(block.moments);
  return frozen;
}

AliasApplyResult apply_frozen_alias_proposal(
    std::vector<CompressedBlock>& outputs, BlockQuality* quality_slice,
    const FrozenGroupProposal& frozen, WindowBudgetLedger& ledger) {
  // 冻结聚合与重新计算一致性由 apply 的整组重认证保证;此处只转发
  // 冻结提案(入参类型上已禁止冻结后增删),不接受裸提案列表。
  return apply_alias_proposals(outputs, quality_slice, frozen.proposals, ledger);
}

}  // namespace compqsim::compression
