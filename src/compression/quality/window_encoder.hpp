// 窗口选择器(HIP-free,方案 B):来源/表示分离 —— 本模块只决定每个槽位
// 下一步从哪个后端取结果,以及整窗预览能否通过只读账本认证;最终持久化
// 什么由取回结果的 BlockMeta 决定(Planar 可产生 Zero/Raw/Quantized,
// 模板可产生 Zero/Structural)。后端只提供候选事实(精确报价 + 预览质量矩)
// 并执行选中的来源;会话按计划只为实际需要的槽位准备编码包。
//
// 结构候选只在精确重建时成立(Commit 1 准入),其预览恒等矩必然通过
// 逐槽规范,但仍须参与整窗聚合(预算分配以整窗计)。窗口失败处理是
// 固定阶梯:首选 → Real 替换 Generic → Raw;胜出的精确结构槽位在
// 回退中保持不变。不做剪枝、修复或组合搜索。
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
  kTemplate,  // 模板后端(Constant/Sparse/Phase,精确准入)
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

// 首选计划(不做整窗认证):全零直接 kZero;结构精确字节严格小于 Generic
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

// Raw 末级(固定变换,不做认证):胜出的 Zero/Template 槽保持原来源,
// 其余槽位(含败给 Generic 的结构候选槽)转 Raw;全零事实槽保持 kZero。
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
    if (held == SlotSource::kZero || held == SlotSource::kTemplate || zero_fact) {
      plan.sources[i] = zero_fact && held != SlotSource::kTemplate
                            ? SlotSource::kZero
                            : held;
      if (slots[i].structure && slots[i].structure->exact)
        plan.expected_bytes[i] = slots[i].structure->exact->bytes;
    }
  }
  return plan;
}

// 纯 Real 窗口:每槽都有结构事实且来源仅 kReal/kZero,至少一个 kReal。
// 会话据此跳过首轮 Generic 备包直接认证(认证失败仍走 Real→Generic 阶梯)。
inline bool pure_real_window(const std::vector<SlotCandidates>& slots) noexcept {
  bool has_real = false;
  for (const auto& slot : slots) {
    if (!slot.structure) return false;
    if (slot.structure->source == SlotSource::kReal) {
      has_real = true;
    } else if (slot.structure->source != SlotSource::kZero) {
      return false;
    }
  }
  return has_real;
}

inline bool plan_needs_generic(const WindowPlan& plan) noexcept {
  for (char need : plan.need_generic)
    if (need) return true;
  return false;
}

inline bool plan_uses_source(const WindowPlan& plan, SlotSource source) noexcept {
  for (const auto chosen : plan.sources)
    if (chosen == source) return true;
  return false;
}

// 首选为 Real 的槽位是否都已备好 Generic 包(阶梯 b 复用判定)。
inline bool real_slots_generic_prepared(const std::vector<SlotCandidates>& slots,
                                        const std::vector<SlotSource>& sources) noexcept {
  if (slots.size() != sources.size()) return false;
  for (std::size_t i = 0; i < slots.size(); ++i)
    if (sources[i] == SlotSource::kReal && !slots[i].generic_prepared()) return false;
  return true;
}

// 阶梯 b 的尝试计划:Real 槽转 Planar;重备换了全部 Generic 事实
// (新随机抽取),故所有 Planar 槽的期望字节须从当前事实刷新(stale 报价
// 会与写回核对冲突),缺事实记 0 并在认证时因无预览落空。预览不沿用。
inline WindowPlan real_to_generic_attempt(const WindowPlan& plan,
                                          const std::vector<SlotCandidates>& slots) {
  WindowPlan attempt = plan;
  for (std::size_t i = 0; i < attempt.sources.size(); ++i)
    if (attempt.sources[i] == SlotSource::kReal)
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
