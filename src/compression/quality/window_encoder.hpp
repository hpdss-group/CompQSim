// 窗口选择器(HIP-free):候选合法性、剪枝证明、选择、重试阶梯(rung)与
// 整窗认证谓词由本模块决定;后端只提供候选事实(预测/精确报价与预览
// 质量矩)并执行选中编码。窗口准备/编码/测量/报价读取的编排在此汇合:
// 真实设备调用留在 ExecutionContext,选择与阶梯不依赖设备类型。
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

enum class CandidateKind : std::uint8_t { kRaw, kStructural, kQuantized, kReal, kAlias };

inline CandidateKind candidate_kind(Representation representation) noexcept {
  switch (representation) {
    case Representation::kRaw: return CandidateKind::kRaw;
    case Representation::kZero:
    case Representation::kStructural: return CandidateKind::kStructural;
    case Representation::kQuantized: return CandidateKind::kQuantized;
    case Representation::kReal: return CandidateKind::kReal;
    case Representation::kAlias: return CandidateKind::kAlias;
  }
  return CandidateKind::kRaw;
}

inline bool is_structure_kind(CandidateKind kind) noexcept {
  return kind == CandidateKind::kStructural || kind == CandidateKind::kReal;
}

// 一个槽位的一个候选:预测报价(排序/保守界限,不要求等于最终字节)与
// 已准备包的精确报价(必须等于 envelope_header_size+payload_len)分型;
// 预览质量矩只用于选择/剪枝,最终认证以实际测量聚合为准。
struct CandidateFact {
  CandidateKind kind = CandidateKind::kRaw;
  PredictedQuote predicted;
  std::optional<ExactQuote> exact;  // 已准备包才有
  std::optional<unified_window::Moments> preview;
};

inline unified_window::Moments moments_of(const QualityMoments& moments) {
  unified_window::Moments out;
  out.add(moments);
  return out;
}

// 每槽候选(后端事实):generic 为普通独立编码候选(可能已准备包),
// structure 为结构候选(模板/Real,可能已打包)。
struct SlotCandidates {
  std::optional<CandidateFact> generic;
  std::optional<CandidateFact> structure;
};

// 选择结果:逐槽选中候选、阶梯位置(0=混合选择,1=普通独立编码,
// 2=Raw 回退)与所选组合的预览聚合(认证通过时)。
struct SelectionResult {
  std::vector<CandidateKind> chosen;
  unsigned ladder_rung = 0;
  bool certified = false;
  std::optional<unified_window::Moments> preview_aggregate;
  std::size_t pruned_candidates = 0;  // 被整窗乐观证明剪枝的结构候选数
};

namespace detail {

// 乐观聚合:slot i 固定为 fixed(若有),其余槽位逐槽取预览中对账本最
// 有利的组合(n 取最大、e 取最小、q 取最大,各维独立上界)。任一槽位
// 无预览 ⇒ 无法证明,返回 nullopt(调用方保留候选)。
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

}  // namespace detail

// 剪枝证明:候选 c 可被排除,当且仅当固定本槽为 c、其他槽位取各自最
// 有利组合时,整窗仍不被账本接受(guarded 信用对聚合 n 单调不减、对
// e 单调不增,乐观聚合是可达信用之上界)。无法廉价证明时保留候选。
inline bool candidate_is_prunable(const std::vector<SlotCandidates>& slots, std::size_t slot,
                                  const CandidateFact& candidate,
                                  const WindowBudgetLedger& ledger) {
  if (!candidate.preview) return false;
  const auto optimistic = detail::optimistic_aggregate(slots, slot, &candidate);
  if (!optimistic) return false;
  return !ledger.accepts(*optimistic);
}

// 统一选择:先剪枝(逐槽结构候选),再按固定阶梯尝试混合选择 → 普通
// 独立编码 → Raw 回退;每级以整窗预览聚合对账本认证(禁止逐块用同一
// 余额判断)。账本只读(accepts),选择过程不改变账本。
inline SelectionResult select_window_candidates(std::vector<SlotCandidates> slots,
                                                const WindowBudgetLedger& ledger) {
  SelectionResult result;
  result.chosen.assign(slots.size(), CandidateKind::kRaw);
  if (slots.empty()) {
    result.certified = true;
    return result;
  }
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].structure && candidate_is_prunable(slots, i, *slots[i].structure, ledger)) {
      slots[i].structure.reset();
      ++result.pruned_candidates;
    }
  }
  const auto try_rung = [&](unsigned rung, const std::vector<const CandidateFact*>& picks) {
    unified_window::Moments combined;
    for (const CandidateFact* fact : picks) {
      if (!fact || !fact->preview) return false;
      combined.n += fact->preview->n;
      combined.q += fact->preview->q;
      combined.error += fact->preview->error;
      combined.valid = combined.valid && fact->preview->valid;
    }
    if (!ledger.accepts(combined)) return false;
    result.ladder_rung = rung;
    result.certified = true;
    result.preview_aggregate = combined;
    for (std::size_t i = 0; i < picks.size(); ++i) result.chosen[i] = picks[i]->kind;
    return true;
  };
  {  // rung 0:混合选择(逐槽取精确报价更小者;无 generic 时取结构候选)
    std::vector<const CandidateFact*> picks;
    picks.reserve(slots.size());
    for (const auto& slot : slots) {
      const CandidateFact* pick = nullptr;
      if (slot.structure && slot.generic) {
        const bool structure_wins =
            slot.structure->exact && slot.generic->exact
                ? slot.structure->exact->bytes < slot.generic->exact->bytes
                : slot.structure->predicted.upper_bound_bytes <
                      slot.generic->predicted.upper_bound_bytes;
        pick = structure_wins ? &*slot.structure : &*slot.generic;
      } else if (slot.structure) {
        pick = &*slot.structure;
      } else if (slot.generic) {
        pick = &*slot.generic;
      }
      picks.push_back(pick);
    }
    if (try_rung(0, picks)) return result;
  }
  {  // rung 1:普通(Generic)独立编码
    std::vector<const CandidateFact*> picks;
    picks.reserve(slots.size());
    for (const auto& slot : slots) picks.push_back(slot.generic ? &*slot.generic : nullptr);
    if (try_rung(1, picks)) return result;
  }
  // rung 2:Raw 回退(精确独立编码;实际编码时仍以实测矩结算)。
  result.ladder_rung = 2;
  result.certified = true;
  for (auto& kind : result.chosen) kind = CandidateKind::kRaw;
  return result;
}

}  // namespace compqsim::compression
