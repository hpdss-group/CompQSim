// 窗口选择器(HIP-free):逐槽来源(source)与最终表示(representation)分离 ——
// 本模块只决定每个槽位下一步从哪个后端取结果、整窗预览能否通过只读账本
// 认证、以及被证明不可能的结构候选如何剪枝;最终持久化什么由取回结果的
// BlockMeta 决定(Planar 可产生 Zero/Raw/Quantized,模板可产生 Zero/Structural)。
// 后端只提供候选事实(精确报价 + 预览质量矩)并执行选中的来源;会话按计划
// 只为实际需要的槽位准备编码包。无策略类/注册表/用户开关:固定阶梯为
// 首选计划(直接胜出或精确比价)→ 剪枝后重试 → 全 Generic → Raw。
#pragma once

#include <algorithm>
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
  kTemplate,  // 模板后端(Constant/Sparse/Phase)
  kReal,      // 结构后端的实数投影编码
  kPlanar,    // Planar Generic 已备包(最终表示可为 Zero/Quantized/Raw)
  kRaw,       // 显式精确 Raw 独立编码(阶梯末级)
};

inline bool is_structure_source(SlotSource source) noexcept {
  return source == SlotSource::kTemplate || source == SlotSource::kReal;
}

// 一个槽位的一个候选事实:source 指提供结果的后端;representation 为已备包
// 的最终表示(未备包时无意义,仅占位)。exact 只对已准备/已打包的候选成立,
// 必须等于 envelope_header_size(meta)+payload_len;preview 只用于选择/剪枝,
// 最终认证以实际写回的测量聚合为准。
struct CandidateFact {
  SlotSource source = SlotSource::kRaw;
  Representation representation = Representation::kRaw;
  PredictedQuote predicted;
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
  bool structure_prepared() const noexcept {
    return structure.has_value() && structure->exact.has_value();
  }
};

// 逐槽计划(按原始槽位顺序):sources 为每槽首选来源;need_generic 标记尚需
// 准备 Generic 包才能比较/认证的槽位(会话据此按掩码提交,一个槽至多准备
// 一次完整编码,重试时增补缺失结果);expected_bytes 为已备首选的精确信封
// 字节(未知为 0,写回时核对)。rung:0=首选(或剪枝后)组合,1=全 Generic,
// 2=Raw 回退。certified 表示 preview_aggregate 已通过只读账本 accepts。
struct WindowPlan {
  std::vector<SlotSource> sources;
  std::vector<char> need_generic;
  std::vector<std::uint64_t> expected_bytes;
  unsigned rung = 2;
  bool certified = false;
  std::optional<unified_window::Moments> preview_aggregate;
  std::size_t pruned_candidates = 0;       // 被整窗乐观证明剪枝的结构候选数
  std::vector<std::size_t> pruned_slots;   // 被剪枝槽位(结构事实由调用方清除)
  std::vector<std::size_t> repaired_slots; // 有界修复选中的单个结构替换槽位
};

namespace detail {

// 严格小于可证明的 Generic 下界才算直接胜出(相等时沿用既有规则优先 Generic)。
inline bool provably_beats_generic(std::uint64_t exact_bytes,
                                   std::uint32_t amplitudes) noexcept {
  const auto bound = quantized_generic_lower_bound_bytes(amplitudes);
  return bound.has_value() && exact_bytes < *bound;
}

// 乐观聚合:slot i 固定为 fixed(若有),其余槽位逐槽取预览中对账本最有利的
// 组合(n 取最大、e 取最小、q 取最大,各维独立上界)。任一槽位无预览 ⇒
// 无法证明,返回 nullopt(调用方保留候选)。
inline std::optional<unified_window::Moments> optimistic_aggregate(
    const std::vector<SlotCandidates>& slots, std::size_t fixed_slot,
    const CandidateFact* fixed) {
  unified_window::Moments aggregate;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    long double best_n = 0.L, best_q = 0.L, best_e = 0.L;
    bool have = false;
    const auto consider = [&](const CandidateFact* fact) {
      if (!fact || !fact->preview) return;
      const auto& m = fact->preview;
      if (!have) {
        best_n = m->n; best_q = m->q; best_e = m->error; have = true;
      } else {
        best_n = best_n > m->n ? best_n : m->n;
        best_q = best_q > m->q ? best_q : m->q;
        best_e = best_e < m->error ? best_e : m->error;
      }
    };
    if (i == fixed_slot && fixed != nullptr) {
      consider(fixed);
    } else {
      consider(slots[i].generic ? &*slots[i].generic : nullptr);
      consider(slots[i].structure ? &*slots[i].structure : nullptr);
    }
    if (!have) return std::nullopt;
    aggregate.n += best_n;
    aggregate.q += best_q;
    aggregate.error += best_e;
  }
  return aggregate;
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

// 剪枝证明:候选 c 可被排除,当且仅当固定本槽为 c、其他槽位取各自最有利
// 组合时整窗仍不被账本接受。证明成立的前提:每个其他槽位的 Generic 预览
// 已知(且结构候选若存在其预览亦已知)—— 缺失的替代质量界只能保持未知,
// 不得剪枝(未备包的 Generic 仍可能给出更优预览,乐观聚合不再是上界)。
inline bool candidate_is_prunable(const std::vector<SlotCandidates>& slots, std::size_t slot,
                                  const CandidateFact& candidate,
                                  const WindowBudgetLedger& ledger) {
  if (!candidate.preview) return false;
  for (std::size_t j = 0; j < slots.size(); ++j) {
    if (j == slot) continue;
    if (!slots[j].generic || !slots[j].generic->preview) return false;
    if (slots[j].structure && !slots[j].structure->preview) return false;
  }
  const auto optimistic = detail::optimistic_aggregate(slots, slot, &candidate);
  if (!optimistic) return false;
  return !ledger.accepts(*optimistic);
}

// 首选计划(不做整窗认证、不剪枝):全零直接 kZero;结构精确字节严格小于
// Generic 可证明下界直接采用(无需备 Generic);Generic 已备包时按精确字节
// 比较(相等优先 Generic);其余标记 need_generic(会话按掩码准备后重算)。
// 无结构候选且 Generic 未备包同样标记 need_generic;绝不以预测报价冒充下界。
inline WindowPlan preferred_plan(const std::vector<SlotCandidates>& slots,
                                 std::uint32_t amplitudes) {
  WindowPlan plan;
  plan.rung = 0;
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

// 整窗认证与剪枝(只读账本,不改变余额):先验首选组合;首次拒绝后才用整窗
// 乐观界剪枝被证明不可能通过的结构候选 —— 有已备 Generic 替代的槽位直接
// 改选 Generic;无替代的槽位记入 pruned_slots 并置 need_generic,由调用方
// 清除其结构事实、补备 Generic 后重算。仍失败返回 uncertified(rung=2
// 占位),由调用方尝试全 Generic / Raw(见会话阶梯)。
inline WindowPlan certify_plan(std::vector<SlotCandidates> slots,
                               std::uint32_t amplitudes,
                               const WindowBudgetLedger& ledger) {
  WindowPlan plan = preferred_plan(slots, amplitudes);
  if (slots.empty()) {
    plan.certified = true;
    return plan;
  }
  for (char need : plan.need_generic)
    if (need) return plan;  // 先备包再认证,不得猜测预览

  const auto try_sources = [&](const std::vector<SlotSource>& sources) {
    const auto aggregate = detail::aggregate_sources(slots, sources);
    if (!aggregate || !ledger.accepts(*aggregate)) return false;
    plan.preview_aggregate = aggregate;
    plan.certified = true;
    plan.rung = 0;
    return true;
  };
  if (try_sources(plan.sources)) return plan;
  // 首次拒绝后剪枝:逐个结构首选槽位做整窗乐观证明。
  bool switched = false;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (!is_structure_source(plan.sources[i]) || !slots[i].structure) continue;
    if (!candidate_is_prunable(slots, i, *slots[i].structure, ledger)) continue;
    ++plan.pruned_candidates;
    plan.pruned_slots.push_back(i);
    if (slots[i].generic_prepared()) {
      plan.sources[i] = SlotSource::kPlanar;
      plan.expected_bytes[i] = slots[i].generic->exact->bytes;
      switched = true;
    } else {
      plan.need_generic[i] = 1;
    }
  }
  if (switched && try_sources(plan.sources)) return plan;
  // 有界修复(至多一次结构替换):整窗乐观剪枝只能排除单个不可能的候选;
  // 两个模板各自可保留、合在一起超预算时两者都不被剪枝,首选组合却不可
  // 行。此时从全 Generic 基线出发,按节省字节降序(并列取较低槽位)逐个
  // 尝试单个结构替换并做整窗认证,首个通过即采用。基线缺 Generic 预览
  // 时无法认证:把缺预览的槽位记为 need_generic,由调用方补备后复认证;
  // 不做组合搜索。
  {
    std::vector<std::size_t> candidates;
    bool baseline_ready = true;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i].generic || !slots[i].generic->preview) baseline_ready = false;
      const auto& structure = slots[i].structure;
      if (structure && is_structure_source(structure->source) && structure->exact &&
          structure->preview && slots[i].generic_prepared() &&
          slots[i].generic->exact->bytes > structure->exact->bytes)
        candidates.push_back(i);
    }
    std::sort(candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
      const std::uint64_t saving_a =
          slots[a].generic->exact->bytes - slots[a].structure->exact->bytes;
      const std::uint64_t saving_b =
          slots[b].generic->exact->bytes - slots[b].structure->exact->bytes;
      return saving_a != saving_b ? saving_a > saving_b : a < b;
    });
    for (const std::size_t candidate : candidates) {
      std::vector<SlotSource> sources(slots.size(), SlotSource::kPlanar);
      sources[candidate] = slots[candidate].structure->source;
      const auto aggregate = detail::aggregate_sources(slots, sources);
      // 替换槽位取结构预览,基线其余槽位取 Generic 预览;缺任一预览
      // aggregate_sources 返回 nullopt,保持未知。
      if (!aggregate) continue;
      if (!ledger.accepts(*aggregate)) continue;
      plan.sources = sources;
      for (std::size_t i = 0; i < slots.size(); ++i) {
        plan.expected_bytes[i] = i == candidate
            ? slots[i].structure->exact->bytes
            : slots[i].generic->exact->bytes;
        plan.need_generic[i] = 0;
      }
      plan.repaired_slots = {candidate};
      plan.preview_aggregate = aggregate;
      plan.certified = true;
      plan.rung = 0;
      return plan;
    }
    if (!baseline_ready) {
      for (std::size_t i = 0; i < slots.size(); ++i)
        if (!slots[i].generic || !slots[i].generic->preview) plan.need_generic[i] = 1;
    }
  }
  return plan;
}

// 全 Generic 阶梯(rung 1):所有槽位取 Generic 预览聚合认证。全零槽位在
// Generic 路径产生 Zero 结果,来源保持 kPlanar(由备包结果决定表示)。
// 无完整预览或账本拒绝时返回 uncertified 计划,调用方落 Raw。
inline WindowPlan generic_plan(const std::vector<SlotCandidates>& slots,
                               const WindowBudgetLedger& ledger) {
  WindowPlan plan;
  plan.rung = 1;
  plan.sources.assign(slots.size(), SlotSource::kPlanar);
  plan.need_generic.assign(slots.size(), 0);
  plan.expected_bytes.assign(slots.size(), 0);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    plan.need_generic[i] = slots[i].generic_prepared() ? 0 : 1;
    if (slots[i].generic_prepared())
      plan.expected_bytes[i] = slots[i].generic->exact->bytes;
  }
  if (slots.empty()) {
    plan.certified = true;
    return plan;
  }
  for (char need : plan.need_generic)
    if (need) return plan;
  const auto aggregate = detail::aggregate_sources(slots, plan.sources);
  if (aggregate && ledger.accepts(*aggregate)) {
    plan.preview_aggregate = aggregate;
    plan.certified = true;
  }
  return plan;
}

// Raw 阶梯(rung 2):精确独立编码;已确认全零的槽位保持 kZero(不产生载荷)。
// Raw 无预览矩,不做认证(最终以写回实测矩整窗结算一次)。
inline WindowPlan raw_plan(const std::vector<SlotCandidates>& slots) {
  WindowPlan plan;
  plan.rung = 2;
  plan.sources.assign(slots.size(), SlotSource::kRaw);
  plan.need_generic.assign(slots.size(), 0);
  plan.expected_bytes.assign(slots.size(), 0);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].structure && slots[i].structure->source == SlotSource::kZero) {
      plan.sources[i] = SlotSource::kZero;
      if (slots[i].structure->exact)
        plan.expected_bytes[i] = slots[i].structure->exact->bytes;
    }
  }
  return plan;
}

}  // namespace compqsim::compression
