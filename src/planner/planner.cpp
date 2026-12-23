#include "planner/planner.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "frontend/gate_catalog.hpp"
#include "planner/gate_semantics.hpp"
#include "planner/pauli_orbit_plan.hpp"
#include "core/errors.hpp"

namespace compqsim {
namespace {

std::uint64_t bit_mask(const std::vector<std::uint32_t>& bits) {
  std::uint64_t mask = 0;
  for (auto q : bits) mask |= std::uint64_t{1} << q;
  return mask;
}

// Diagonal controls can stay outside the working set. All cut strategies
// use the same mask, and only materialized stages need sorted bit indices.
std::uint64_t inner_mask(const GateOp& op, unsigned b) {
  return bit_mask(mixing_qubits(op)) & (~std::uint64_t{0} << b);
}

unsigned bit_count(std::uint64_t bits) {
  return static_cast<unsigned>(std::bitset<64>(bits).count());
}

GateOp localize_gate(const GateOp& op, const std::vector<std::uint32_t>& inner,
                     std::uint32_t block_qubits) {
  GateOp local = op;
  local.qubits.clear();
  for (const std::uint32_t q : op.qubits) {  // 顺序保持 CX {control,target} 角色
    local.qubits.push_back(ws_local_bit(inner, block_qubits, q));
  }
  return local;
}

OpEffect skip_effect() {
  OpEffect effect;
  effect.kind = OpEffect::Kind::Skip;
  return effect;
}

OpEffect scale_effect(std::complex<double> factor) {
  OpEffect effect;
  effect.kind = OpEffect::Kind::Scale;
  effect.scale = factor;
  return effect;
}

// 操作模板(按最终 Inner 局部化;select = condition 位中未被
// [0,b) ∪ Inner 覆盖的高位,可留作 Outer 条件位):
//   - select 为空:普通局部门(effects[0] = Gate);
//   - CX 控制位 Outer:{Skip, 局部 X(target)};
//   - CZ 一外一内:{Skip, 局部 Z(另一位)};双外:仅 (1,1) 乘 -1;
//   - 单比特对角位 Outer:{Scale(bit0), Scale(bit1)}(RZ 两分支不同,
//     其余 bit0 = 1)。整组一致标量相位是组间相对相位,编码前应用于
//     振幅,绝不并入 global_phase 丢弃。
StageOp make_template(const GateOp& op, std::size_t orig_index,
                      const std::vector<std::uint32_t>& inner,
                      std::uint32_t block_qubits) {
  StageOp tmpl;
  tmpl.orig_index = orig_index;

  const auto covered = [&inner, block_qubits](std::uint32_t q) {
    return q < block_qubits ||
           std::find(inner.begin(), inner.end(), q) != inner.end();
  };

  std::vector<std::uint32_t> select;  // condition 中未被覆盖的高位(升序)
  for (const std::uint32_t q : condition_qubits(op)) {
    if (!covered(q)) {
      select.push_back(q);
    }
  }

  if (select.empty()) {
    tmpl.effects[0].kind = OpEffect::Kind::Gate;
    tmpl.effects[0].gate = localize_gate(op, inner, block_qubits);
    return tmpl;
  }

  for (std::size_t i = 0; i < select.size(); ++i) {
    tmpl.select_bits[i] = select[i];
  }

  if (op.type == GateType::CX) {
    // select 必为 {control}(target 是 mixing 位,恒被覆盖)。
    if (select.size() != 1 || select[0] != op.qubits[0]) {
      throw_invalid("internal: CX select must be the outer control bit");
    }
    GateOp x_op = op;
    x_op.type = GateType::X;
    x_op.qubits = {op.qubits[1]};
    tmpl.effects[0] = skip_effect();
    tmpl.effects[1].kind = OpEffect::Kind::Gate;
    tmpl.effects[1].gate = localize_gate(x_op, inner, block_qubits);
    return tmpl;
  }
  if (op.type == GateType::CZ) {
    if (select.size() == 1) {
      const std::uint32_t other =
          select[0] == op.qubits[0] ? op.qubits[1] : op.qubits[0];
      GateOp z_op = op;
      z_op.type = GateType::Z;
      z_op.qubits = {other};
      tmpl.effects[0] = skip_effect();
      tmpl.effects[1].kind = OpEffect::Kind::Gate;
      tmpl.effects[1].gate = localize_gate(z_op, inner, block_qubits);
    } else {
      // 双外:仅 (1,1) 乘 -1。
      tmpl.effects[0] = skip_effect();
      tmpl.effects[1] = skip_effect();
      tmpl.effects[2] = skip_effect();
      tmpl.effects[3] = scale_effect({-1.0, 0.0});
    }
    return tmpl;
  }
  // 单比特对角门在 Outer 位。
  if (op.qubits.size() != 1 || select.size() != 1 || select[0] != op.qubits[0]) {
    throw_invalid("internal: diagonal select must be the single outer qubit");
  }
  tmpl.effects[0] = scale_effect(diagonal_factor_lo(op));
  tmpl.effects[1] = scale_effect(diagonal_factor_hi(op));
  return tmpl;
}

}  // namespace

PlanConfig resolve_plan_config(const Options& options, std::size_t num_qubits) {
  options.validate();
  if (num_qubits == 0 || num_qubits > kMaxQubits) {
    // 规划期确定性配置失败(一致):UniformConfigError 普通返回。
    throw UniformConfigError("resolve_plan_config num_qubits must be in [1, 63], got " +
                             std::to_string(num_qubits));
  }
  PlanConfig cfg;
  cfg.block_qubits = options.block_qubits != 0
                         ? static_cast<std::uint32_t>(options.block_qubits)
                         : static_cast<std::uint32_t>(std::min<std::size_t>(num_qubits, 16));
  if (cfg.block_qubits > num_qubits) {
    throw UniformConfigError("Options::block_qubits (" + std::to_string(cfg.block_qubits) +
                             ") exceeds circuit num_qubits (" + std::to_string(num_qubits) +
                             ")");
  }
  const std::uint32_t default_group =
      static_cast<std::uint32_t>(std::min<std::size_t>(num_qubits, kDefaultGroupQubits));
  if (options.group_qubits != 0) {
    cfg.group_qubits = static_cast<std::uint32_t>(
        std::min<std::size_t>(options.group_qubits, num_qubits));
  } else {
    cfg.group_qubits = std::max(default_group, cfg.block_qubits);
  }
  if (cfg.group_qubits < cfg.block_qubits) {
    cfg.group_qubits = cfg.block_qubits;  // 显式 group 可小于默认 block(validate 只约束双显式)
  }
  cfg.alias_mode = (options.codec == "native" && options.fidelity_error_budget > 0.0)
                       ? AliasMode::kFull
                       : AliasMode::kOff;
  return cfg;
}

namespace {

struct StageSpan {
  std::size_t first_op;
  std::size_t last_op;
  std::uint64_t inner;
};

Stage materialize(const Circuit& circuit, unsigned b, const StageSpan& span) {
  Stage st;
  st.first_op = span.first_op;
  st.last_op = span.last_op;
  for (unsigned q = b; q < circuit.num_qubits; ++q)
    if ((span.inner >> q) & 1u) st.inner.push_back(q);
  st.ops.reserve(st.last_op - st.first_op);
  for (auto i = st.first_op; i < st.last_op; ++i)
    if (circuit.ops[i].type != GateType::I)
      st.ops.push_back(make_template(circuit.ops[i], i, st.inner, b));
  return st;
}

// One planning pass can quote several alternative cuts. Only the two
// changing stages need fresh local gate templates. Preserve the terminal
// layout so a cheaper prefix cannot widen the final reload.
void refine_cuts(const Circuit& circuit, ExecutionPlan& plan, const PlanCost& objective,
                 double current) {
  const auto b = plan.layout.block_qubits;
  auto& stages = plan.stages;
  const auto writes = [&](std::size_t i) { return inner_mask(circuit.ops[i], b); };
  std::vector<std::uint64_t> suffix;
  for (std::size_t j = 1; j < stages.size(); ++j) {
    auto& left = stages[j - 1];
    auto& right = stages[j];
    const auto l = bit_mask(left.inner), r = bit_mask(right.inner);
    const auto peak = std::max(left.inner.size(), right.inner.size());
    const auto begin = left.first_op, cut = right.first_op, end = right.last_op;
    suffix.resize(end - begin + 1);
    suffix.back() = 0;
    for (auto i = end; i-- > begin;)
      suffix[i - begin] = suffix[i - begin + 1] | writes(i);

    Stage a = std::move(left), z = std::move(right);
    std::uint64_t lm = 0;
    for (auto i = begin + 1; i < end; ++i) {
      const auto prev = lm;
      lm |= writes(i - 1);
      const auto rm = suffix[i - begin];
      // Probe short shifts and ends of constant-mask runs, including long
      // diagonal runs. Bound mask changes and preserve the final layout.
      if (i == cut || (!lm || !rm) || bit_count(lm) > peak || bit_count(rm) > peak ||
          bit_count(lm ^ l) > 2 || bit_count(rm ^ r) > 2 ||
          (j + 1 == stages.size() && rm != r)) continue;
      if (i + 4 < cut || i > cut + 4) {
        if (lm == prev && rm == suffix[i - begin + 1]) continue;
      }
      left = materialize(circuit, b, {begin, i, lm});
      right = materialize(circuit, b, {i, end, rm});
      const auto score = objective(plan);
      if (score < current) {
        current = score;
        a = std::move(left);
        z = std::move(right);
      }
    }
    left = std::move(a);
    right = std::move(z);
  }
}

std::vector<StageSpan> greedy_spans(const Circuit& circuit, unsigned b, unsigned g) {
  std::vector<StageSpan> spans;
  std::uint64_t cur_inner = 0;
  std::size_t span_begin = 0;
  bool span_open = false;
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const GateOp& op = circuit.ops[i];
    if (op.type == GateType::I) continue;
    const auto high = inner_mask(op, b);
    if (b + bit_count(cur_inner | high) > g) {
      spans.push_back({span_begin, i, cur_inner});
      span_begin = i;
      cur_inner = 0;  // 单门预检已保证可容纳
    }
    cur_inner |= high;
    span_open = true;
  }
  if (span_open) spans.push_back({span_begin, circuit.ops.size(), cur_inner});
  return spans;
}

// Keep the minimum number of full-state passes. Among equal-pass plans,
// minimize group submissions, then the largest workspace. At a fixed end
// all possible inner masks are nested. Equal masks have identical future
// costs, so only one prefix per distinct mask survives (at most g-b).
std::vector<StageSpan> balanced_spans(const Circuit& circuit, unsigned b, unsigned g) {
  using Cost = std::array<std::uint64_t, 3>;
  struct Prefix {
    Cost cost{};
    std::size_t parent = 0;
    std::size_t cut = 0;
    std::uint64_t inner = 0;
  };
  struct Suffix {
    std::size_t begin;
    std::uint64_t mask;
  };
  std::vector<Prefix> paths(1);
  std::vector<Suffix> active, next;
  bool has_gate = false;
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const auto& op = circuit.ops[i];
    if (op.type == GateType::I) continue;
    has_gate = true;
    const auto hit = inner_mask(op, b);
    if (!hit) continue;
    paths.back().cut = i;
    next.clear();
    next.push_back({paths.size() - 1, hit});
    for (auto part : active) {
      part.mask |= hit;
      if (part.mask == next.back().mask) {
        if (paths[part.begin].cost < paths[next.back().begin].cost)
          next.back().begin = part.begin;
      } else {
        next.push_back(part);
      }
    }
    active.clear();
    Prefix best;
    for (const auto& part : next) {
      const auto width = b + bit_count(part.mask);
      if (width > g) break;
      auto cost = paths[part.begin].cost;
      ++cost[0];
      // All cuts share the factor 2^(n-g). Drop it to keep the cost local
      // to the workspace even when the number of global groups is large.
      const unsigned shift = g - width;
      const std::uint64_t add =
          shift >= 63 ? (std::numeric_limits<std::uint64_t>::max)() : (std::uint64_t{1} << shift);
      cost[1] = add > (std::numeric_limits<std::uint64_t>::max)() - cost[1]
                    ? (std::numeric_limits<std::uint64_t>::max)()
                    : cost[1] + add;
      cost[2] = std::max<std::uint64_t>(cost[2], width);
      if (active.empty() || cost < best.cost) best = {cost, part.begin, 0, part.mask};
      active.push_back(part);
    }
    paths.push_back(best);
  }
  if (!has_gate) return {};
  if (paths.size() == 1) return {{0, circuit.ops.size(), 0}};
  paths.front().cut = 0;
  paths.back().cut = circuit.ops.size();
  std::vector<StageSpan> stages;
  for (auto i = paths.size() - 1; i; i = paths[i].parent) {
    const auto& path = paths[i];
    stages.push_back({paths[path.parent].cut, path.cut, path.inner});
  }
  std::reverse(stages.begin(), stages.end());
  return stages;
}

}  // namespace

namespace {

void finalize_plan(const Circuit& circuit, ExecutionPlan& out, int ranks,
                   const std::shared_ptr<const ClusterTopology>& topology) {
  auto& stages = out.stages;
  // barrier 分配:位置 p(= before_op_index)分给唯一满足 first < p <= last
  // 的 Stage;p == 0 归第一个 Stage。每条 barrier 恰被引用一次。
  // 空 stages(电路无非 I 门)时 barrier 无执行语义,不分配(validate
  // 对空计划同样放行)。
  if (!stages.empty()) {
    for (std::size_t bi = 0; bi < circuit.barriers.size(); ++bi) {
      const std::size_t p = circuit.barriers[bi].before_op_index;
      auto it = std::lower_bound(
          stages.begin(), stages.end(), p,
          [](const Stage& s, std::size_t pos) { return s.last_op < pos; });
      if (it != stages.end() &&
          ((p == 0 && it == stages.begin()) ||
           (p > it->first_op && p <= it->last_op))) {
        it->barrier_ids.push_back(bi);
      } else {
        throw_invalid("internal: barrier " + std::to_string(bi) +
                      " could not be assigned to any stage");
      }
    }
  }

  out.stage_decisions = pauli_orbit::build_stage_decisions(
      out,
      out.config.alias_mode != AliasMode::kOff ? pauli_orbit::stage_masks(circuit, out)
                                                : std::vector<pauli_orbit::Mask>{},
      ranks, ExecutorPolicy::kRoundRobin, out.config.alias_mode, topology);
  validate_plan_against_circuit(circuit, out);
}

}  // namespace

std::vector<ExecutionPlan> plan_candidates(
    const Circuit& circuit, const Options& options, int ranks,
    const PlanCost& objective, unsigned automatic_cap,
    const std::shared_ptr<const ClusterTopology>& topology,
    std::size_t max_candidates,
    const std::vector<std::size_t>& explicit_ends) {
  if (ranks < 1) throw_invalid("plan ranks must be >= 1, got " + std::to_string(ranks));
  auto cfg = resolve_plan_config(options, circuit.num_qubits);
  const auto b = cfg.block_qubits;
  if (!options.group_qubits && automatic_cap)
    cfg.group_qubits = std::max(b, std::min<unsigned>(automatic_cap, circuit.num_qubits));

  // 全部触位先过唯一规则来源(位号 vs 电路位数在此检查)。
  for (const GateOp& op : circuit.ops) {
    frontend::check_gate_op(op, circuit.num_qubits);
  }

  // 单门容量预检(mixing 位驱动;对角门的 condition 位可留 Outer)。
  unsigned minimum = b;
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const GateOp& op = circuit.ops[i];
    if (op.type == GateType::I) {
      continue;
    }
    const auto high = bit_count(inner_mask(op, b));
    minimum = std::max(minimum, b + high);
    if (b + high > cfg.group_qubits) {
      const frontend::GateSpec& spec = frontend::gate_spec(op.type);
      throw_invalid("gate " + std::string(spec.name) + " at op " + std::to_string(i) +
                    " needs working set width " + std::to_string(b + high) +
                    " > group_qubits=" + std::to_string(cfg.group_qubits) +
                    "; increase Options::group_qubits or Options::block_qubits");
    }
  }

  // Leave groups for the other ranks without cutting below a single gate.
  if (!options.group_qubits && ranks > 1) {
    unsigned rank_bits = 0;
    for (auto n = ranks - 1; n; n >>= 1) ++rank_bits;
    const unsigned parallel = circuit.num_qubits > rank_bits ? circuit.num_qubits - rank_bits : 0;
    cfg.group_qubits = std::min(cfg.group_qubits, std::max(parallel, minimum));
  }
  const auto g = cfg.group_qubits;
  const StateLayout layout(circuit.num_qubits, b);

  // 两遍构建:先扫描确定每个 Stage 的最终 Inner(容量判定的唯一依据),
  // 封段后按最终 Inner 统一局部化——不得在扫描中途局部化,因为后续加入
  // 更小的 Inner 位会移动已有局部位号。
  if (!explicit_ends.empty()) {
    if (objective || explicit_ends.back() != circuit.ops.size())
      throw_invalid("incomplete or ambiguous stage partition");
    ExecutionPlan out{cfg, layout, {}, {}};
    std::size_t begin = 0;
    for (auto end : explicit_ends) {
      if (end <= begin || end > circuit.ops.size()) throw_invalid("invalid stage boundary");
      std::uint64_t mask = 0;
      for (auto i = begin; i < end; ++i) mask |= inner_mask(circuit.ops[i], b);
      if (b + bit_count(mask) > g) throw_invalid("stage exceeds working set width");
      out.stages.push_back(materialize(circuit, b, {begin, end, mask}));
      begin = end;
    }
    finalize_plan(circuit, out, ranks, topology);
    return {std::move(out)};
  }
  if (!objective) {
    ExecutionPlan out{cfg, layout, {}, {}};

    for (const auto& span : greedy_spans(circuit, b, g))
      out.stages.push_back(materialize(circuit, b, span));
    finalize_plan(circuit, out, ranks, topology);
    return {std::move(out)};
  }

  struct CoarseCandidate {
    double score = std::numeric_limits<double>::infinity();
    std::vector<Stage> stages;
  };
  std::vector<CoarseCandidate> coarse;
  double best = std::numeric_limits<double>::infinity();
  std::size_t min_passes = 0;
  // Automatic width selection sweeps the full [kDefaultGroupQubits, g] range
  // in a single pass so narrower multi-window / 2x-workspace cuts are never
  // pruned by pass count; explicit Options::group_qubits keeps min_passes + 1.
  const bool relax_pass_pruning = !options.group_qubits && automatic_cap != 0;
  for (unsigned cap = g;;) {
    // A single pass can still process mostly zero amplitudes. Price
    // narrower greedy cuts against it: these can skip entire groups
    // without forcing symmetric, fully populated stages.
    const bool split = min_passes == 1;
    const auto spans = split ? greedy_spans(circuit, b, cap) : balanced_spans(circuit, b, cap);
    if (!relax_pass_pruning && min_passes && !split && spans.size() > min_passes + 1) break;
    ExecutionPlan probe{cfg, layout, {}, {}};
    unsigned peak = b;
    for (const auto& span : spans) {
      probe.stages.push_back(materialize(circuit, b, span));
      peak = std::max(peak, b + bit_count(span.inner));
    }
    const double score = objective(probe);
    // An infeasible cut must not set the pruning bound for narrower plans.
    if (!min_passes && std::isfinite(score)) min_passes = spans.size();
    if (cap == g || score < best) best = score;
    coarse.push_back({score, std::move(probe.stages)});
    if (peak <= minimum || (std::isfinite(best) && peak <= kDefaultGroupQubits) ||
        (min_passes == 1 && (!automatic_cap || options.group_qubits))) break;
    cap = peak - 1;
  }

  if (coarse.empty()) {
    ExecutionPlan out{cfg, layout, {}, {}};
    finalize_plan(circuit, out, ranks, topology);
    return {std::move(out)};
  }

  // Defer refine_cuts() to at most max_candidates (within 1.20x of the coarse
  // winner) so narrower cuts that benefit strongly from boundary refinement
  // compete fairly without paying nested plan() / repeated refine_cuts() cost.
  std::stable_sort(coarse.begin(), coarse.end(),
                   [](const CoarseCandidate& a, const CoarseCandidate& b) {
                     return a.score < b.score;
                   });
  constexpr double kRefineRatioCutoff = 1.20;
  const std::size_t limit = std::max<std::size_t>(1, relax_pass_pruning ? max_candidates : 1);
  const double cutoff = std::isfinite(coarse.front().score)
                            ? coarse.front().score * kRefineRatioCutoff
                            : std::numeric_limits<double>::infinity();
  std::vector<ExecutionPlan> finalists;
  finalists.reserve(std::min(limit, coarse.size()));
  for (auto& cand : coarse) {
    if (finalists.size() >= limit) break;
    if (!finalists.empty() && cand.score > cutoff) break;
    ExecutionPlan trial{cfg, layout, std::move(cand.stages), {}};
    if (trial.stages.size() > 1 && std::isfinite(cand.score)) {
      refine_cuts(circuit, trial, objective, cand.score);
    }
    finalize_plan(circuit, trial, ranks, topology);
    finalists.push_back(std::move(trial));
  }
  return finalists;
}

ExecutionPlan plan(const Circuit& circuit, const Options& options, int ranks,
                   const PlanCost& objective, unsigned automatic_cap,
                   const std::shared_ptr<const ClusterTopology>& topology,
                   const std::vector<std::size_t>& explicit_ends) {
  auto finalists = plan_candidates(circuit, options, ranks, objective, automatic_cap, topology,
                                   /*max_candidates=*/2, explicit_ends);
  if (finalists.size() == 1 || !objective) return std::move(finalists.front());
  std::size_t best_idx = 0;
  double best_score = objective(finalists[0]);
  for (std::size_t i = 1; i < finalists.size(); ++i) {
    const double s = objective(finalists[i]);
    if (s < best_score) {
      best_score = s;
      best_idx = i;
    }
  }
  return std::move(finalists[best_idx]);
}

}  // namespace compqsim
