#include "planner/planner.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "frontend/gate_catalog.hpp"
#include "planner/gate_semantics.hpp"
#include "core/errors.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

// 触位(mixing ∪ condition),升序去重。
std::vector<std::uint32_t> touched_qubits(const GateOp& op) {
  std::vector<std::uint32_t> out = mixing_qubits(op);
  for (const std::uint32_t q : condition_qubits(op)) {
    out.push_back(q);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<std::uint32_t> high_bits(const std::vector<std::uint32_t>& touched,
                                     std::uint32_t block_qubits) {
  std::vector<std::uint32_t> out;
  for (const std::uint32_t q : touched) {
    if (q >= block_qubits) {
      out.push_back(q);
    }
  }
  return out;  // touched 已升序,high 子序列保持升序
}

std::vector<std::uint32_t> union_sorted(const std::vector<std::uint32_t>& a,
                                        const std::vector<std::uint32_t>& b) {
  std::vector<std::uint32_t> out;
  out.reserve(a.size() + b.size());
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
  return out;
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

// 单比特对角门在 bit=1 分支的乘性因子(bit=0 为 1;RZ 两分支都非 1)。
std::complex<double> diagonal_factor_hi(const GateOp& op) {
  constexpr double kPi = 3.14159265358979323846;
  switch (op.type) {
    case GateType::Z:
      return {-1.0, 0.0};
    case GateType::S:
      return {0.0, 1.0};
    case GateType::SDG:
      return {0.0, -1.0};
    case GateType::T:
      return std::polar(1.0, kPi / 4.0);
    case GateType::TDG:
      return std::polar(1.0, -kPi / 4.0);
    case GateType::P:
      return std::polar(1.0, op.params[0]);
    case GateType::RZ:
      return std::polar(1.0, op.params[0] / 2.0);
    default:
      throw_invalid("diagonal_factor_hi: not a single-qubit diagonal gate");
  }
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

  if (select.size() > 2) {
    throw_invalid("internal: more than two outer select bits");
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
  if (op.type == GateType::RZ) {
    tmpl.effects[0] = scale_effect(std::polar(1.0, -op.params[0] / 2.0));
    tmpl.effects[1] = scale_effect(diagonal_factor_hi(op));
  } else {
    tmpl.effects[0] = scale_effect({1.0, 0.0});
    tmpl.effects[1] = scale_effect(diagonal_factor_hi(op));
  }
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
      static_cast<std::uint32_t>(std::min<std::size_t>(num_qubits, 22));
  if (options.group_qubits != 0) {
    cfg.group_qubits = static_cast<std::uint32_t>(
        std::min<std::size_t>(options.group_qubits, num_qubits));
  } else {
    cfg.group_qubits = std::max(default_group, cfg.block_qubits);
  }
  if (cfg.group_qubits < cfg.block_qubits) {
    cfg.group_qubits = cfg.block_qubits;  // 显式 group >= block 已由 validate 保证
  }
  return cfg;
}

namespace {

// Highest working-set width any single gate needs, and the effective default
// group width for this rank count.
PlanConfig resolve_plan_for_ranks(const Circuit& circuit, const Options& options,
                                  int ranks) {
  PlanConfig cfg = resolve_plan_config(options, circuit.num_qubits);
  if (options.group_qubits != 0 || ranks <= 1) return cfg;
  const std::uint32_t b = cfg.block_qubits;
  std::size_t gate_high = 0;
  for (const GateOp& op : circuit.ops) {
    if (op.type == GateType::I) continue;
    gate_high = std::max(gate_high, high_bits(mixing_qubits(op), b).size());
  }
  const std::size_t gate_width = static_cast<std::size_t>(b) + gate_high;
  std::size_t ceillog = 0;
  while ((std::size_t{1} << ceillog) < static_cast<std::size_t>(ranks)) ++ceillog;
  const std::size_t base = cfg.group_qubits;
  const std::size_t parallel =
      circuit.num_qubits >= ceillog ? circuit.num_qubits - ceillog : 0;
  const std::size_t chosen =
      gate_width > base ? base : std::min(base, std::max(parallel, gate_width));
  cfg.group_qubits = static_cast<std::uint32_t>(std::max<std::size_t>(chosen, b));
  return cfg;
}

}  // namespace

ExecutionPlan plan(const Circuit& circuit, const Options& options, int ranks) {
  if (ranks < 1) throw_invalid("plan ranks must be >= 1, got " + std::to_string(ranks));
  const PlanConfig cfg = resolve_plan_for_ranks(circuit, options, ranks);
  const std::uint32_t b = cfg.block_qubits;
  const std::uint32_t g = cfg.group_qubits;

  // 全部触位先过唯一规则来源(位号 vs 电路位数在此检查)。
  for (const GateOp& op : circuit.ops) {
    if (op.type == GateType::I) {
      continue;
    }
    frontend::check_gate_op(op, circuit.num_qubits);
  }

  // 单门容量预检(mixing 位驱动;对角门的 condition 位可留 Outer,
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const GateOp& op = circuit.ops[i];
    if (op.type == GateType::I) {
      continue;
    }
    const std::size_t high = high_bits(mixing_qubits(op), b).size();
    if (static_cast<std::uint64_t>(b) + high > g) {
      const frontend::GateSpec& spec = frontend::gate_spec(op.type);
      throw_invalid("gate " + std::string(spec.name) + " at op " + std::to_string(i) +
                    " needs working set width " + std::to_string(b + high) +
                    " > group_qubits=" + std::to_string(g) +
                    "; increase Options::group_qubits or Options::block_qubits");
    }
  }

  ExecutionPlan out;
  out.config = cfg;
  out.layout = StateLayout(circuit.num_qubits, b);

  // 两遍构建:先扫描确定每个 Stage 的最终 Inner(容量判定的唯一依据),
  // 封段后按最终 Inner 统一局部化——不得在扫描中途局部化,因为后续加入
  // 更小的 Inner 位会移动已有局部位号。
  struct StageSpan {
    std::size_t first_op;
    std::size_t last_op;
    std::vector<std::uint32_t> inner;
  };
  std::vector<StageSpan> spans;
  {
    std::vector<std::uint32_t> cur_inner;
    std::size_t span_begin = 0;
    bool span_open = false;
    for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
      const GateOp& op = circuit.ops[i];
      if (op.type == GateType::I) {
        continue;
      }
      std::vector<std::uint32_t> merged =
          union_sorted(cur_inner, high_bits(mixing_qubits(op), b));
      if (static_cast<std::uint64_t>(b) + merged.size() > g) {
        spans.push_back({span_begin, i, std::move(cur_inner)});
        cur_inner.clear();
        span_begin = i;
        merged = high_bits(mixing_qubits(op), b);  // 单门预检已保证可容纳
      }
      cur_inner = std::move(merged);
      span_open = true;
    }
    if (span_open) {
      spans.push_back({span_begin, circuit.ops.size(), std::move(cur_inner)});
    }
  }

  std::vector<Stage>& stages = out.stages;
  for (const StageSpan& span : spans) {
    Stage st;
    st.first_op = span.first_op;
    st.last_op = span.last_op;
    st.inner = span.inner;
    for (std::size_t i = span.first_op; i < span.last_op; ++i) {
      if (circuit.ops[i].type == GateType::I) {
        continue;
      }
      st.ops.push_back(make_template(circuit.ops[i], i, st.inner, b));
    }
    stages.push_back(std::move(st));
  }

  // barrier 分配:位置 p(= before_op_index)分给唯一满足 first < p <= last
  // 的 Stage;p == 0 归第一个 Stage。每条 barrier 恰被引用一次。
  // 空 stages(电路无非 I 门)时 barrier 无执行语义,不分配(validate
  // 对空计划同样放行)。
  if (!stages.empty()) {
    for (std::size_t bi = 0; bi < circuit.barriers.size(); ++bi) {
      const std::size_t p = circuit.barriers[bi].before_op_index;
      bool assigned = false;
      for (std::size_t si = 0; si < stages.size(); ++si) {
        if ((p > stages[si].first_op && p <= stages[si].last_op) ||
            (p == 0 && si == 0)) {
          stages[si].barrier_ids.push_back(bi);
          assigned = true;
          break;
        }
      }
      if (!assigned) {
        throw_invalid("internal: barrier " + std::to_string(bi) +
                      " could not be assigned to any stage");
      }
    }
  }

  validate_plan_against_circuit(circuit, out);
  return out;
}

void validate_plan_against_circuit(const Circuit& circuit, const ExecutionPlan& plan) {
  const StateLayout& layout = plan.layout;
  const std::uint32_t b = layout.block_qubits;

  // 1) 区间覆盖 [0, ops.size()) 且首尾相接、单调不减。
  if (!plan.stages.empty()) {
    if (plan.stages.front().first_op != 0) {
      throw_invalid("plan stages must start at op 0");
    }
    for (std::size_t si = 0; si < plan.stages.size(); ++si) {
      const Stage& st = plan.stages[si];
      if (st.first_op >= st.last_op || st.last_op > circuit.ops.size()) {
        throw_invalid("stage " + std::to_string(si) + " span [" +
                      std::to_string(st.first_op) + "," + std::to_string(st.last_op) +
                      ") is empty or out of range");
      }
      if (st.ops.empty()) {
        throw_invalid("stage " + std::to_string(si) + " has no operations");
      }
      if (si > 0 && plan.stages[si - 1].last_op > st.first_op) {
        throw_invalid("stage spans must be ordered and non-overlapping");
      }
      for (std::size_t oi = 0; oi < st.ops.size(); ++oi) {
        const StageOp& op = st.ops[oi];
        if (op.orig_index < st.first_op || op.orig_index >= st.last_op) {
          throw_invalid("stage op " + std::to_string(oi) + " (orig " +
                        std::to_string(op.orig_index) + ") outside stage span");
        }
        if (oi > 0 && st.ops[oi - 1].orig_index >= op.orig_index) {
          throw_invalid("stage ops must have strictly increasing orig_index");
        }
      }
    }
    if (plan.stages.back().last_op != circuit.ops.size()) {
      throw_invalid("plan stages must cover [0, ops.size())");
    }
  }

  // 2) 覆盖恰一次:非 I 门集合 == 全部 StageOp 的 orig_index 集合。
  std::set<std::size_t> covered;
  for (const Stage& st : plan.stages) {
    for (const StageOp& op : st.ops) {
      if (!covered.insert(op.orig_index).second) {
        throw_invalid("op " + std::to_string(op.orig_index) + " covered more than once");
      }
    }
  }
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const bool non_i = circuit.ops[i].type != GateType::I;
    const bool in_plan = covered.count(i) != 0;
    if (non_i != in_plan) {
      throw_invalid(non_i ? "op " + std::to_string(i) + " missing from plan"
                          : "identity op " + std::to_string(i) + " must not be planned");
    }
  }

  // 3) 逐模板:语义、映射、select 位、效果覆盖。
  for (const Stage& st : plan.stages) {
    // inner 合法性与 mixing 覆盖。
    for (std::size_t i = 0; i < st.inner.size(); ++i) {
      const std::uint32_t q = st.inner[i];
      if (q < b || static_cast<std::size_t>(q) >= circuit.num_qubits) {
        throw_invalid("stage inner qubit " + std::to_string(q) + " out of [b, n)");
      }
      if (i > 0 && st.inner[i - 1] >= q) {
        throw_invalid("stage inner must be strictly ascending");
      }
    }
    std::vector<std::uint32_t> inner_and_block;
    for (std::uint32_t q = 0; q < b; ++q) {
      inner_and_block.push_back(q);
    }
    inner_and_block = union_sorted(inner_and_block, st.inner);

    for (const StageOp& tmpl : st.ops) {
      if (tmpl.orig_index >= circuit.ops.size()) {
        throw_invalid("orig_index out of range");
      }
      const GateOp& src = circuit.ops[tmpl.orig_index];
      if (src.type == GateType::I) {
        throw_invalid("identity op planned as stage op");
      }
      frontend::check_gate_op(src, circuit.num_qubits);

      const std::vector<std::uint32_t> mixing = mixing_qubits(src);
      for (const std::uint32_t q : mixing) {
        if (q >= b &&
            std::find(st.inner.begin(), st.inner.end(), q) == st.inner.end()) {
          throw_invalid("mixing qubit " + std::to_string(q) + " of op " +
                        std::to_string(tmpl.orig_index) + " not covered by working set");
        }
      }

      // select 位:⊆ condition 位、升序、互异。
      std::vector<std::uint32_t> select;
      for (int s = 0; s < 2; ++s) {
        if (tmpl.select_bits[s] != kNoSelectBit) {
          select.push_back(tmpl.select_bits[s]);
        }
      }
      const std::vector<std::uint32_t> condition = condition_qubits(src);
      for (std::size_t i = 0; i < select.size(); ++i) {
        const std::uint32_t q = select[i];
        if (std::find(condition.begin(), condition.end(), q) == condition.end()) {
          throw_invalid("select bit " + std::to_string(q) + " of op " +
                        std::to_string(tmpl.orig_index) +
                        " is not a condition qubit of the gate");
        }
        if (i > 0 && select[i - 1] >= q) {
          throw_invalid("select bits must be strictly ascending");
        }
      }

      // Gate 效果的位号逆映射 == 触位去掉 select;类型/参数一致;CX 角色保持。
      const std::vector<std::uint32_t> touched = touched_qubits(src);
      std::vector<std::uint32_t> expected;
      for (const std::uint32_t q : touched) {
        if (std::find(select.begin(), select.end(), q) == select.end()) {
          expected.push_back(q);
        }
      }
      const std::uint32_t ws_width = b + static_cast<std::uint32_t>(st.inner.size());
      for (int slot = 0; slot < 4; ++slot) {
        const OpEffect& effect = tmpl.effects[slot];
        if (effect.kind == OpEffect::Kind::Gate) {
          if (select.empty()) {
            // 无条件模板:类型与参数必须与原始门一致。
            if (effect.gate.type != src.type) {
              throw_invalid("gate effect type mismatch at op " +
                            std::to_string(tmpl.orig_index));
            }
            for (int p = 0; p < 3; ++p) {
              if (effect.gate.params[p] != src.params[p]) {
                throw_invalid("gate effect parameter mismatch at op " +
                              std::to_string(tmpl.orig_index));
              }
            }
          } else {
            // 条件模板的 Gate 效果是降级门:CX 控制外位 → X;
            // CZ 一外一内 → Z。降级门不携带参数。
            const bool lowered_ok =
                (src.type == GateType::CX && effect.gate.type == GateType::X) ||
                (src.type == GateType::CZ && effect.gate.type == GateType::Z);
            if (!lowered_ok) {
              throw_invalid("conditional gate effect must be the lowered X/Z form at op " +
                            std::to_string(tmpl.orig_index));
            }
            for (int p = 0; p < 3; ++p) {
              if (effect.gate.params[p] != 0.0) {
                throw_invalid("lowered gate effect must keep parameters at 0 at op " +
                              std::to_string(tmpl.orig_index));
              }
            }
          }
          std::vector<std::uint32_t> mapped;
          for (const std::uint32_t lq : effect.gate.qubits) {
            if (lq >= ws_width) {
              throw_invalid("local qubit " + std::to_string(lq) +
                            " out of working set width " + std::to_string(ws_width));
            }
            // 逆映射:局部位 → 全局位。
            mapped.push_back(inner_and_block[lq]);
          }
          std::sort(mapped.begin(), mapped.end());
          if (mapped != expected) {
            throw_invalid("gate effect qubit mapping mismatch at op " +
                          std::to_string(tmpl.orig_index));
          }
          if (src.type == GateType::CX && effect.gate.qubits.size() == 2) {
            if (inner_and_block[effect.gate.qubits[0]] != src.qubits[0] ||
                inner_and_block[effect.gate.qubits[1]] != src.qubits[1]) {
              throw_invalid("CX control/target roles not preserved at op " +
                            std::to_string(tmpl.orig_index));
            }
          }
        } else if (effect.kind == OpEffect::Kind::Scale) {
          // 整组一致标量相位要求触位全部进入 select(仅对角门可能满足)。
          if (!expected.empty()) {
            throw_invalid("scale effect requires all touched qubits to be select bits "
                          "(op " +
                          std::to_string(tmpl.orig_index) + ")");
          }
          if (!std::isfinite(effect.scale.real()) ||
              !std::isfinite(effect.scale.imag())) {
            throw_invalid("scale effect must be finite");
          }
        }
      }
    }
  }

  // 4) barrier 引用完整且不重复(空计划:电路无非 I 门,barrier 全部
  //    无执行语义,不作引用完整性要求)。
  std::set<std::size_t> barriers_seen;
  for (const Stage& st : plan.stages) {
    for (std::size_t i = 0; i < st.barrier_ids.size(); ++i) {
      const std::size_t id = st.barrier_ids[i];
      if (id >= circuit.barriers.size()) {
        throw_invalid("barrier reference out of range");
      }
      if (i > 0 && st.barrier_ids[i - 1] >= id) {
        throw_invalid("stage barrier_ids must be strictly ascending");
      }
      if (!barriers_seen.insert(id).second) {
        throw_invalid("barrier " + std::to_string(id) + " referenced more than once");
      }
    }
  }
  if (!plan.stages.empty() &&
      barriers_seen.size() != circuit.barriers.size()) {
    throw_invalid("plan does not reference every circuit barrier");
  }
}

}  // namespace compqsim
