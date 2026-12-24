// 窗口选择器(HIP-free,方案 B):来源/表示分离 —— 本模块只决定每个槽位
// 下一步从哪个后端取结果,以及整窗预览能否通过只读账本认证;最终持久化
// 什么由取回结果的 BlockMeta 决定(Planar 可产生 Zero/Raw/Quantized,
// 模板可产生 Zero/Structural)。后端只提供候选事实(精确报价 + 预览质量矩)
// 并执行选中的来源;会话按计划只为实际需要的槽位准备编码包。
//
// 结构候选在精确重建时以恒等矩成立;有损 Product 以实测矩经单块预
// 准入后发布,仍须参与整窗聚合(预算分配以整窗计)。窗口失败处理是
// 固定阶梯:首选 → 有损特殊候选(Real/有损 Product)替换 Generic → Raw;
// 胜出的精确结构与全零槽位在回退中保持不变。不做剪枝、修复或组合搜索。
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "compression/error_control.hpp"
#include "compression/quality/budget_ledger.hpp"
#include "compression/quality/moments.hpp"

namespace compqsim::compression {

// 逐槽来源:下一步从哪里取得结果(与最终 BlockMeta.representation 分离)。
enum class SlotSource : std::uint8_t {
  kZero,      // 结构后端确认的全零块(模板零矩;取结构包的 Zero 结果)
  kTemplate,  // 模板后端(Constant/Sparse/Product;表示区分精确与有损)
  kReal,      // 结构后端的实数投影编码(有损)
  kPlanar,    // Planar Generic 已备包(最终表示可为 Zero/Quantized/Raw)
  kRaw,       // 显式精确 Raw 独立编码(阶梯末级)
};

// 一个槽位的一个候选事实:source 指提供结果的后端;representation 为已备包
// 的最终表示(未备包时无意义,仅占位)。exact 只对已准备/已打包的候选成立,
// 必须等于 envelope_header_size(meta)+payload_len;preview 只用于选择与
// 认证,最终以实际写回的测量聚合为准。
struct CandidateFact {
  SlotSource source = SlotSource::kRaw;
  Representation representation = Representation::kRaw;
  std::optional<ExactQuote> exact;
  std::optional<unified_window::Moments> preview;
};

inline unified_window::Moments moments_of(const QualityMoments& moments) {
  unified_window::Moments out;
  out.add(moments);
  return out;
}

// 每槽候选(后端事实):generic 为普通独立编码候选(可能已备包),structure 为
// 结构候选(模板/Real,可能已打包;全零模板候选的 source 为 kZero)。
struct SlotCandidates {
  std::optional<CandidateFact> generic;
  std::optional<CandidateFact> structure;
  bool generic_prepared() const noexcept {
    return generic.has_value() && generic->exact.has_value();
  }
};

// 逐槽计划(按原始槽位顺序):sources 为每槽来源;need_generic 标记尚需
// 准备 Generic 包才能比较/认证的槽位(会话据此按掩码提交);expected_bytes
// 为已备首选的精确信封字节(未知为 0,写回时核对)。preview 只在整窗
// 认证通过时写入,故 preview.has_value() 即认证成功。
struct WindowPlan {
  std::vector<SlotSource> sources;
  std::vector<char> need_generic;
  std::vector<std::uint64_t> expected_bytes;
  std::optional<unified_window::Moments> preview;
};

namespace detail {

// 严格小于可证明的 Generic 下界才算直接胜出(相等时沿用既有规则优先 Generic)。
inline bool provably_beats_generic(std::uint64_t exact_bytes,
                                   std::uint32_t amplitudes) noexcept {
  const auto bound = quantized_generic_lower_bound_bytes(amplitudes);
  return bound.has_value() && exact_bytes < *bound;
}

// 按 sources 逐槽聚合预览矩(每槽恰好一次,原槽位顺序)。任一首选无预览
// (如未备包或 Raw)返回 nullopt。kZero 首选取结构事实的零矩预览。
inline std::optional<unified_window::Moments> aggregate_sources(
    const std::vector<SlotCandidates>& slots,
    const std::vector<SlotSource>& sources) {
  if (slots.size() != sources.size()) return std::nullopt;
  unified_window::Moments combined;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const CandidateFact* fact = nullptr;
    switch (sources[i]) {
      case SlotSource::kZero:
      case SlotSource::kTemplate:
      case SlotSource::kReal:
        fact = slots[i].structure ? &*slots[i].structure : nullptr;
        break;
      case SlotSource::kPlanar:
        fact = slots[i].generic ? &*slots[i].generic : nullptr;
        break;
      case SlotSource::kRaw:
        break;
    }
    if (!fact || !fact->preview) return std::nullopt;
    combined.n += fact->preview->n;
    combined.q += fact->preview->q;
    combined.error += fact->preview->error;
    combined.valid = combined.valid && fact->preview->valid;
  }
  return combined;
}

}  // namespace detail

// 首选计划(不做整窗认证):全零直接 kZero;特殊事实精确字节严格小于 Generic
// 可证明下界直接采用(无需备 Generic);Generic 已备包时按精确字节比较
// (相等优先 Generic);其余标记 need_generic(会话按掩码准备后重算)。
// 无结构候选且 Generic 未备包同样标记 need_generic;绝不以预测报价冒充下界。
inline WindowPlan preferred_plan(const std::vector<SlotCandidates>& slots,
                                 std::uint32_t amplitudes) {
  WindowPlan plan;
  plan.sources.assign(slots.size(), SlotSource::kPlanar);
  plan.need_generic.assign(slots.size(), 0);
  plan.expected_bytes.assign(slots.size(), 0);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const auto& slot = slots[i];
    const auto structure_direct = [&]() {
      plan.sources[i] = slot.structure->source;
      if (slot.structure->exact) plan.expected_bytes[i] = slot.structure->exact->bytes;
    };
    if (slot.structure && slot.structure->source == SlotSource::kZero) {
      structure_direct();
      continue;
    }
    if (slot.structure && slot.structure->exact &&
        detail::provably_beats_generic(slot.structure->exact->bytes, amplitudes)) {
      structure_direct();
      continue;
    }
    if (slot.structure && slot.generic_prepared() && slot.structure->exact) {
      if (slot.structure->exact->bytes < slot.generic->exact->bytes) {
        structure_direct();
      } else {
        plan.sources[i] = SlotSource::kPlanar;
        plan.expected_bytes[i] = slot.generic->exact->bytes;
      }
      continue;
    }
    if (!slot.structure && slot.generic_prepared()) {
      plan.sources[i] = SlotSource::kPlanar;
      plan.expected_bytes[i] = slot.generic->exact->bytes;
      continue;
    }
    // 尚需真实 Generic 包长才能比较(或根本无结构候选):标记待准备。
    // 暂定来源供会话在备包前预览(有结构则结构,否则 Planar),不做认证。
    plan.need_generic[i] = 1;
    if (slot.structure && slot.structure->exact) {
      structure_direct();
    } else {
      plan.sources[i] = SlotSource::kPlanar;
      if (slot.generic_prepared()) plan.expected_bytes[i] = slot.generic->exact->bytes;
    }
  }
  return plan;
}

// 整窗认证(只读账本,不改变余额):按 sources 聚合预览并经账本 accepts。
// 任一首选无预览返回 nullopt(调用方不得猜测预览,须补备或落 Raw)。
inline std::optional<unified_window::Moments> certify_sources(
    const std::vector<SlotCandidates>& slots,
    const std::vector<SlotSource>& sources,
    const WindowBudgetLedger& ledger) {
  const auto aggregate = detail::aggregate_sources(slots, sources);
  if (!aggregate || !ledger.accepts(*aggregate)) return std::nullopt;
  return aggregate;
}

// Raw 末级(固定变换,不做认证):胜出的精确 Template/Zero 槽保持原来源,
// 其余槽位(含败给 Generic 的结构候选槽与有损特殊候选)转 Raw;全零事实
// 槽保持 kZero。来源本身不证明精确:模板槽须按事实表示的精确性判定。
// Raw 无预览矩,最终以写回实测矩整窗结算一次。
inline WindowPlan raw_fallback_plan(const std::vector<SlotCandidates>& slots,
                                    const std::vector<SlotSource>& chosen) {
  WindowPlan plan;
  plan.sources.assign(slots.size(), SlotSource::kRaw);
  plan.need_generic.assign(slots.size(), 0);
  plan.expected_bytes.assign(slots.size(), 0);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const SlotSource held =
        i < chosen.size() ? chosen[i] : SlotSource::kRaw;
    const bool zero_fact = slots[i].structure &&
                           slots[i].structure->source == SlotSource::kZero;
    const bool exact_template =
        held == SlotSource::kTemplate && slots[i].structure &&
        exactness(slots[i].structure->representation) == Exactness::kExact;
    if (held == SlotSource::kZero || exact_template || zero_fact) {
      plan.sources[i] = zero_fact && held != SlotSource::kTemplate
                            ? SlotSource::kZero
                            : held;
      if (slots[i].structure && slots[i].structure->exact)
        plan.expected_bytes[i] = slots[i].structure->exact->bytes;
    }
  }
  return plan;
}

// 首轮是否需要准备 Generic:只有 Real 享受未比价先认证的例外。任一
// 标记 need_generic 且首选来源不是 kReal 的槽位(无特殊事实、模板或
// 其他来源)就触发按完整 need_generic 掩码备包;全部待比价槽位均为
// Real(或无待备槽位)时跳过首轮 Generic 直接认证。本判据只用于首轮
// 备包决策,不用于认证失败后的补备;调用方须保证此时尚无已备 Generic
// 且已发布的特殊事实均带有效报价与预览(缺失是契约错误)。
inline bool first_round_needs_generic(const WindowPlan& plan) noexcept {
  for (std::size_t i = 0; i < plan.need_generic.size(); ++i)
    if (plan.need_generic[i] && plan.sources[i] != SlotSource::kReal)
      return true;
  return false;
}

inline bool plan_uses_source(const WindowPlan& plan, SlotSource source) noexcept {
  for (const auto chosen : plan.sources)
    if (chosen == source) return true;
  return false;
}

// 被选中的有损特殊候选:来源为结构后端(Real/Template)且事实表示按
// exactness 为有损。精确性以事实表示为准,不从来源推断——Real 产出的
// 精确 Zero 事实不按有损替换,模板来源的有损 Product 必须替换。
inline bool selected_lossy_special(const SlotCandidates& slot, SlotSource source) noexcept {
  if (source != SlotSource::kReal && source != SlotSource::kTemplate) return false;
  return slot.structure &&
         exactness(slot.structure->representation) == Exactness::kLossy;
}

inline bool plan_uses_lossy_special(const std::vector<SlotCandidates>& slots,
                                    const std::vector<SlotSource>& sources) noexcept {
  if (slots.size() != sources.size()) return false;
  for (std::size_t i = 0; i < slots.size(); ++i)
    if (selected_lossy_special(slots[i], sources[i])) return true;
  return false;
}

// 首选有损特殊槽位是否都已备好 Generic 包(阶梯 b 复用判定)。
inline bool lossy_special_slots_generic_prepared(
    const std::vector<SlotCandidates>& slots,
    const std::vector<SlotSource>& sources) noexcept {
  if (slots.size() != sources.size()) return false;
  for (std::size_t i = 0; i < slots.size(); ++i)
    if (selected_lossy_special(slots[i], sources[i]) && !slots[i].generic_prepared())
      return false;
  return true;
}

// 阶梯 b 的尝试计划:有损特殊槽转 Planar;重备换了全部 Generic 事实
// (新随机抽取),故所有 Planar 槽的期望字节须从当前事实刷新(stale 报价
// 会与写回核对冲突),缺事实记 0 并在认证时因无预览落空。预览不沿用。
inline WindowPlan lossy_special_to_generic_attempt(
    const WindowPlan& plan, const std::vector<SlotCandidates>& slots) {
  WindowPlan attempt = plan;
  for (std::size_t i = 0; i < attempt.sources.size(); ++i)
    if (i < slots.size() && selected_lossy_special(slots[i], attempt.sources[i]))
      attempt.sources[i] = SlotSource::kPlanar;
  for (std::size_t i = 0; i < attempt.sources.size() && i < slots.size(); ++i) {
    if (attempt.sources[i] != SlotSource::kPlanar) continue;
    attempt.expected_bytes[i] = slots[i].generic_prepared()
                                    ? slots[i].generic->exact->bytes
                                    : 0;
    attempt.need_generic[i] = 0;
  }
  attempt.preview.reset();
  return attempt;
}

}  // namespace compqsim::compression
