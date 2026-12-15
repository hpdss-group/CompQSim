#include "compression/alias_selection.hpp"

#include <stdexcept>

namespace compqsim::compression {
namespace {

[[noreturn]] void throw_invalid(const char* what) {
  throw std::logic_error(std::string{"compqsim: "} + what);
}

}  // namespace

AliasApplyResult apply_alias_proposals(
    std::vector<CompressedBlock>& outputs, BlockQuality* quality_slice,
    const std::vector<AliasProposal>& proposals,
    const stage_fidelity::CertifiedStageLimits& limits, long double gain_cap,
    WindowBudgetLedger::GroupCredit& credit) {
  AliasApplyResult result;
  if (proposals.empty()) return result;
  if (!quality_slice) throw_invalid("alias apply without a quality slice");

  // 1) 描述符预检:先验槽位界限与严格升序(两条生成路径均按槽位升序产出,
  // 重复/乱序在单遍扫描拒绝),再访问输出。
  std::uint32_t last_slot = 0;
  bool have_last = false;
  for (const auto& proposal : proposals) {
    if (proposal.slot >= outputs.size()) throw_invalid("alias proposal slot out of range");
    if (have_last && proposal.slot <= last_slot)
      throw_invalid("alias proposals not strictly ascending by slot");
    if (proposal.quality.moments.nonfinite != 0)
      throw_invalid("alias proposal quality is nonfinite");
    last_slot = proposal.slot;
    have_last = true;
  }

  // 2) 构造并校验全部最终 meta(尚不修改任何输出)。
  std::vector<BlockMeta> finals;
  finals.reserve(proposals.size());
  for (const auto& proposal : proposals) {
    const auto& block = outputs[proposal.slot];
    if (block.meta.codec == kCodecOrbitAlias)
      throw_invalid("alias proposal targets an alias block");
    BlockMeta final_meta = block.meta;
    final_meta.payload_len = 0;
    if (const auto* alias = std::get_if<OrbitAliasParams>(&proposal.replacement)) {
      if (alias->owner == block.id) throw_invalid("alias proposal owner is the block itself");
      final_meta.codec = kCodecOrbitAlias;
      final_meta.params = *alias;
    } else {
      final_meta.codec = kCodecZero;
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
  if (!unified_window::guarded_proposal_accepts(
          aggregate, limits.direction, limits.slope, limits.lo, limits.hi, credit.incoming,
          gain_cap, &update, limits.bound)) {
    result.missed = true;
    return result;
  }

  // 4) 无异常安装,最后更新余额。
  for (std::size_t i = 0; i < proposals.size(); ++i) {
    auto& block = outputs[proposals[i].slot];
    block.reset();
    block.meta = std::move(finals[i]);
    quality_slice[proposals[i].slot] = proposals[i].quality;
    result.saved_bytes += proposals[i].saved_bytes;
    ++result.applied;
  }
  credit.balance = update.balance;
  result.accepted = true;
  return result;
}

}  // namespace compqsim::compression
