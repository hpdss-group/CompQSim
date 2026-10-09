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

// 保守模板:无条件,效果表仅 effects[0] = 局部 Gate。
StageOp make_conservative_template(const GateOp& op, std::size_t orig_index,
                                   const std::vector<std::uint32_t>& inner,
                                   std::uint32_t block_qubits) {
  StageOp tmpl;
  tmpl.orig_index = orig_index;
  OpEffect effect;
  effect.kind = OpEffect::Kind::Gate;
  effect.gate.type = op.type;
  effect.gate.params[0] = op.params[0];
  effect.gate.params[1] = op.params[1];
  effect.gate.params[2] = op.params[2];
  for (const std::uint32_t q : op.qubits) {  // 顺序保持 CX {control,target} 角色
    effect.gate.qubits.push_back(ws_local_bit(inner, block_qubits, q));
  }
  tmpl.effects[0] = effect;
  return tmpl;
}

}  // namespace

PlanConfig resolve_plan_config(const Options& options, std::size_t num_qubits) {
  options.validate();
  if (num_qubits == 0 || num_qubits > kMaxQubits) {
    throw_invalid("resolve_plan_config num_qubits must be in [1, 63], got " +
                  std::to_string(num_qubits));
  }
  PlanConfig cfg;
  cfg.block_qubits = options.block_qubits != 0
                         ? static_cast<std::uint32_t>(options.block_qubits)
                         : static_cast<std::uint32_t>(std::min<std::size_t>(num_qubits, 16));
  if (cfg.block_qubits > num_qubits) {
    throw_invalid("Options::block_qubits (" + std::to_string(cfg.block_qubits) +
                  ") exceeds circuit num_qubits (" + std::to_string(num_qubits) + ")");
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

ExecutionPlan plan(const Circuit& circuit, const Options& options) {
  const PlanConfig cfg = resolve_plan_config(options, circuit.num_qubits);
  const std::uint32_t b = cfg.block_qubits;
  const std::uint32_t g = cfg.group_qubits;

  // 全部触位先过唯一规则来源(位号 vs 电路位数在此检查)。
  for (const GateOp& op : circuit.ops) {
    if (op.type == GateType::I) {
      continue;
    }
    frontend::check_gate_op(op, circuit.num_qubits);
  }

  // 单门容量预检:配置不可容纳即报错(先于任何 Stage 构建与资源分配)。
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const GateOp& op = circuit.ops[i];
    if (op.type == GateType::I) {
      continue;
    }
    const std::size_t high = high_bits(touched_qubits(op), b).size();
    if (static_cast<std::uint64_t>(b) + high > g) {
      const frontend::GateSpec& spec = frontend::gate_spec(op.type);
      throw_invalid("gate " + std::string(spec.name) + " at op " + std::to_string(i) +
                    " needs working set width " + std::to_string(b + high) +
                    " > group_qubits=" + std::to_string(g) +
                    "; increase Options::group_qubits or Options::block_qubits");
    }
  }

  ExecutionPlan out;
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
  std::vector<std::uint32_t> cur_inner;
  std::size_t span_begin = 0;
  bool span_open = false;
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const GateOp& op = circuit.ops[i];
    if (op.type == GateType::I) {
      continue;
    }
    std::vector<std::uint32_t> merged =
        union_sorted(cur_inner, high_bits(touched_qubits(op), b));
    if (static_cast<std::uint64_t>(b) + merged.size() > g) {
      spans.push_back({span_begin, i, std::move(cur_inner)});
      cur_inner.clear();
      span_begin = i;
      merged = high_bits(touched_qubits(op), b);  // 单门预检已保证可容纳
    }
    cur_inner = std::move(merged);
    span_open = true;
  }
  if (span_open) {
    spans.push_back({span_begin, circuit.ops.size(), std::move(cur_inner)});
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
      st.ops.push_back(
          make_conservative_template(circuit.ops[i], i, st.inner, b));
    }
    stages.push_back(std::move(st));
  }

  // barrier 分配:位置 p(= before_op_index)分给唯一满足 first < p <= last
  // 的 Stage;p == 0 归第一个 Stage。每条 barrier 恰被引用一次。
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

  // 4) barrier 引用完整且不重复。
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
  if (barriers_seen.size() != circuit.barriers.size()) {
    throw_invalid("plan does not reference every circuit barrier");
  }
}

}  // namespace compqsim
