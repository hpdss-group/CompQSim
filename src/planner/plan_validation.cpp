#include "planner/plan_validation.hpp"
#include "core/errors.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <cstdint>
#include <string>

#include "frontend/gate_catalog.hpp"
#include "planner/gate_semantics.hpp"
#include "planner/planner.hpp"

namespace compqsim {
namespace {

// 两校验入口共享的结构不变量,单一实现:阶段区间非空有序、ops 非空、
// inner 升序合法、ops orig_index 严格递增、select 位升序、barrier_ids
// 阶段内升序。电路覆盖(生成期)与执行容量(执行前)等独有检查仍在各入口。
void validate_plan_structure(const ExecutionPlan& plan, std::size_t num_qubits) {
  const std::uint32_t b = plan.layout.block_qubits;
  std::size_t prev_last = 0;
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const Stage& st = plan.stages[si];
    if (st.first_op >= st.last_op) {
      throw_invalid("stage " + std::to_string(si) + " span is empty");
    }
    if (si > 0 && prev_last > st.first_op) {
      throw_invalid("stage spans must be ordered and non-overlapping");
    }
    prev_last = st.last_op;
    if (st.ops.empty()) {
      throw_invalid("stage " + std::to_string(si) + " has no operations");
    }
    for (std::size_t i = 0; i < st.inner.size(); ++i) {
      const std::uint32_t q = st.inner[i];
      if (q < b || static_cast<std::size_t>(q) >= num_qubits) {
        throw_invalid("stage " + std::to_string(si) + " inner qubit " +
                      std::to_string(q) + " out of [b, n)");
      }
      if (i > 0 && st.inner[i - 1] >= q) {
        throw_invalid("stage " + std::to_string(si) +
                      " inner must be strictly ascending");
      }
    }
    for (std::size_t oi = 0; oi < st.ops.size(); ++oi) {
      const StageOp& op = st.ops[oi];
      if (oi > 0 && st.ops[oi - 1].orig_index >= op.orig_index) {
        throw_invalid("stage " + std::to_string(si) +
                      " ops must have strictly increasing orig_index");
      }
      std::uint32_t prev_select = 0;
      bool have_prev = false;
      bool seen_sentinel = false;
      for (int s = 0; s < 2; ++s) {
        if (op.select_bits[s] == kNoSelectBit) {
          seen_sentinel = true;
          continue;
        }
        if (seen_sentinel) {
          throw_invalid("stage " + std::to_string(si) + " op " +
                        std::to_string(op.orig_index) +
                        " select_bits sentinel must trail");
        }
        if (have_prev && prev_select >= op.select_bits[s]) {
          throw_invalid("select bits must be strictly ascending and distinct");
        }
        prev_select = op.select_bits[s];
        have_prev = true;
      }
    }
    for (std::size_t i = 0; i < st.barrier_ids.size(); ++i) {
      if (i > 0 && st.barrier_ids[i - 1] >= st.barrier_ids[i]) {
        throw_invalid("stage " + std::to_string(si) +
                      " barrier_ids must be strictly ascending");
      }
    }
  }
}

void require_finite_scale(const OpEffect& effect) {
  if (!std::isfinite(effect.scale.real()) || !std::isfinite(effect.scale.imag())) {
    throw_invalid("scale effect must be finite");
  }
}

}  // namespace

void validate_plan_for_execute(const ExecutionPlan& plan, const StateLayout& state_layout,
                               const Options& options) {
  if (plan.layout != state_layout) {
    throw_invalid("plan layout (n=" + std::to_string(plan.layout.num_qubits) + ", b=" +
                  std::to_string(plan.layout.block_qubits) +
                  ") does not match state layout (n=" +
                  std::to_string(state_layout.num_qubits) + ", b=" +
                  std::to_string(state_layout.block_qubits) + ")");
  }
  if (plan.config.workspace > WorkspaceMode::kPipeline ||
      plan.config.block_qubits != plan.layout.block_qubits ||
      plan.config.block_qubits == 0 ||
      plan.config.group_qubits < plan.config.block_qubits ||
      plan.config.group_qubits > plan.layout.num_qubits ||
      plan.config.alias_mode > AliasMode::kFull) {
    throw_invalid("plan carries an invalid resolved PlanConfig");
  }
  if (!plan.source_indices.empty()) {
    if (plan.stages.empty() || plan.source_indices.size() != plan.stages.back().last_op)
      throw_invalid("source index mapping does not cover the execution circuit");
    std::vector<bool> seen(plan.source_indices.size());
    for (auto index : plan.source_indices) {
      if (index >= seen.size() || seen[index]) throw_invalid("invalid source index permutation");
      seen[index] = true;
    }
  }
  if (plan.stage_decisions.size() != plan.stages.size())
    throw_invalid("stage_decisions size must match stages");
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const auto& decision = plan.stage_decisions[si];
    const BlockGroupIterator groups(plan.layout, plan.stages[si].inner);
    if (decision.schedule.ranks < 1 ||
        decision.schedule.group_count != groups.group_count())
      throw_invalid("stage decision schedule geometry mismatch");
    std::size_t unit_bits = 0;
    for (std::uint64_t units = decision.schedule.unit_count(); units > 1; units >>= 1)
      ++unit_bits;
    if (decision.schedule.placement_bit_count != 0) {
      if (decision.schedule.placement_bit_count != unit_bits)
        throw_invalid("stage decision placement_bits size mismatch");
      std::uint64_t seen = 0;
      for (std::size_t p = 0; p < decision.schedule.placement_bit_count; ++p) {
        const auto source = decision.schedule.placement_bits[p];
        if (source >= unit_bits || (seen & (std::uint64_t{1} << source)))
          throw_invalid("stage decision placement_bits is not a permutation");
        seen |= std::uint64_t{1} << source;
      }
    }
    if (plan.config.alias_mode == AliasMode::kOff &&
        (decision.schedule.pair || decision.trial_active))
      throw_invalid("alias mode off carries an active alias decision");
  }
  // 显式 group 经生成端解析(收敛到 n、抬升到 block)后才写入 plan.config:
  // 与解析结果比较,而非原始 Options 值——否则 group>n 或 group<默认 block
  // 的合法配置会在执行前误报。
  if (options.group_qubits != 0) {
    const auto expected_group =
        resolve_plan_config(options, plan.layout.num_qubits).group_qubits;
    if (expected_group != plan.config.group_qubits) {
      throw_invalid("Options::group_qubits (" + std::to_string(options.group_qubits) +
                    ") resolves to " + std::to_string(expected_group) +
                    ", differing from the plan's resolved group_qubits (" +
                    std::to_string(plan.config.group_qubits) + ")");
    }
  }
  const PlanConfig cfg = plan.config;
  const std::uint32_t b = plan.layout.block_qubits;
  const std::size_t n = plan.layout.num_qubits;

  validate_plan_structure(plan, n);

  std::size_t prev_last_barrier = 0;
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const Stage& st = plan.stages[si];
    if (static_cast<std::uint64_t>(b) + st.inner.size() > cfg.group_qubits) {
      throw_invalid("stage " + std::to_string(si) + " working set width " +
                    std::to_string(b + st.inner.size()) + " exceeds group_qubits=" +
                    std::to_string(cfg.group_qubits));
    }
    const std::uint32_t ws_width =
        b + static_cast<std::uint32_t>(st.inner.size());

    for (const StageOp& op : st.ops) {
      std::uint32_t select[2] = {op.select_bits[0], op.select_bits[1]};
      int n_select = 0;
      for (int s = 0; s < 2; ++s) {
        if (select[s] == kNoSelectBit) {
          continue;
        }
        const std::uint32_t q = select[s];
        if (q < b || static_cast<std::size_t>(q) >= n) {
          throw_invalid("select bit " + std::to_string(q) + " out of [b, n)");
        }
        if (std::find(st.inner.begin(), st.inner.end(), q) != st.inner.end()) {
          throw_invalid("select bit " + std::to_string(q) +
                        " must not be an inner qubit");
        }
        select[n_select++] = q;
      }
      const int reachable_slots = 1 << n_select;

      for (int slot = 0; slot < 4; ++slot) {
        const OpEffect& effect = op.effects[slot];
        if (slot >= reachable_slots && effect.kind != OpEffect::Kind::Skip) {
          throw_invalid("effect slot " + std::to_string(slot) +
                        " beyond select range must stay Skip");
        }
        if (effect.kind == OpEffect::Kind::Gate) {
          if (effect.gate.type == GateType::I) {
            throw_invalid("identity gate in plan effect");
          }
          frontend::check_gate_op(effect.gate, ws_width);
        } else if (effect.kind == OpEffect::Kind::Scale) {
          require_finite_scale(effect);
        }
      }
    }

    if (!st.barrier_ids.empty()) {
      if (st.barrier_ids.front() < prev_last_barrier) {
        throw_invalid("barrier_ids must be non-decreasing across stages");
      }
      prev_last_barrier = st.barrier_ids.back();
    }
  }
}


void validate_plan_against_circuit(const Circuit& circuit, const ExecutionPlan& plan) {
  const StateLayout& layout = plan.layout;
  const std::uint32_t b = layout.block_qubits;

  // 1) 电路覆盖区间:首尾与覆盖范围(结构不变量由 validate_plan_structure 单一实现)。
  if (!plan.stages.empty()) {
    if (plan.stages.front().first_op != 0) {
      throw_invalid("plan stages must start at op 0");
    }
    for (std::size_t si = 0; si < plan.stages.size(); ++si) {
      const Stage& st = plan.stages[si];
      if (st.last_op > circuit.ops.size()) {
        throw_invalid("stage " + std::to_string(si) + " span [" +
                      std::to_string(st.first_op) + "," + std::to_string(st.last_op) +
                      ") out of range");
      }
      for (std::size_t oi = 0; oi < st.ops.size(); ++oi) {
        const StageOp& op = st.ops[oi];
        if (op.orig_index < st.first_op || op.orig_index >= st.last_op) {
          throw_invalid("stage op " + std::to_string(oi) + " (orig " +
                        std::to_string(op.orig_index) + ") outside stage span");
        }
      }
    }
    if (plan.stages.back().last_op != circuit.ops.size()) {
      throw_invalid("plan stages must cover [0, ops.size())");
    }
  }

  validate_plan_structure(plan, circuit.num_qubits);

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

  // 3) 逐模板:语义、映射、select 位(⊆ condition)、效果覆盖。
  for (const Stage& st : plan.stages) {
    std::vector<std::uint32_t> inner_and_block;
    for (std::uint32_t q = 0; q < b; ++q) {
      inner_and_block.push_back(q);
    }
    inner_and_block = union_sorted(inner_and_block, st.inner);

    for (const StageOp& tmpl : st.ops) {
      const GateOp& src = circuit.ops[tmpl.orig_index];  // §1 已保证 orig 在界内
      frontend::check_gate_op(src, circuit.num_qubits);

      const std::vector<std::uint32_t> mixing = mixing_qubits(src);
      for (const std::uint32_t q : mixing) {
        if (q >= b &&
            std::find(st.inner.begin(), st.inner.end(), q) == st.inner.end()) {
          throw_invalid("mixing qubit " + std::to_string(q) + " of op " +
                        std::to_string(tmpl.orig_index) + " not covered by working set");
        }
      }

      // select 位:⊆ condition 位(升序由结构校验保证)。
      std::vector<std::uint32_t> select;
      for (int s = 0; s < 2; ++s) {
        if (tmpl.select_bits[s] != kNoSelectBit) {
          select.push_back(tmpl.select_bits[s]);
        }
      }
      const std::vector<std::uint32_t> condition = condition_qubits(src);
      for (const std::uint32_t q : select) {
        if (std::find(condition.begin(), condition.end(), q) == condition.end()) {
          throw_invalid("select bit " + std::to_string(q) + " of op " +
                        std::to_string(tmpl.orig_index) +
                        " is not a condition qubit of the gate");
        }
      }

      // 逐槽期望语义(生成端 make_template 的规则在校验端独立重算:slot =
      // select 位取值的分支索引,每槽的 kind/门型/参数/相位必须与原门在该
      // 分支的真实作用一致;Gate 效果另做位号逆映射与 CX 角色核对)。
      const std::vector<std::uint32_t> touched = touched_qubits(src);
      std::vector<std::uint32_t> expected;
      for (const std::uint32_t q : touched) {
        if (std::find(select.begin(), select.end(), q) == select.end()) {
          expected.push_back(q);
        }
      }
      struct ExpectedEffect {
        OpEffect::Kind kind = OpEffect::Kind::Skip;
        GateType gate_type = GateType::I;
        std::complex<double> scale{1.0, 0.0};
      };
      ExpectedEffect want[4];
      if (select.empty()) {
        want[0] = {OpEffect::Kind::Gate, src.type, {1.0, 0.0}};
      } else if (src.type == GateType::CX) {
        if (select.size() != 1 || select[0] != src.qubits[0]) {
          throw_invalid("conditional CX template select must be the outer control "
                        "bit at op " +
                        std::to_string(tmpl.orig_index));
        }
        want[1] = {OpEffect::Kind::Gate, GateType::X, {1.0, 0.0}};
      } else if (src.type == GateType::CZ) {
        if (select.size() == 1) {
          want[1] = {OpEffect::Kind::Gate, GateType::Z, {1.0, 0.0}};
        } else {
          want[3] = {OpEffect::Kind::Scale, GateType::I, {-1.0, 0.0}};
        }
      } else if (src.qubits.size() == 1 &&
                 frontend::gate_spec(src.type).condition == frontend::GateCondition::kAll) {
        if (select.size() != 1 || select[0] != src.qubits[0]) {
          throw_invalid("conditional diagonal template select must be the outer "
                        "qubit at op " +
                        std::to_string(tmpl.orig_index));
        }
        want[0] = {OpEffect::Kind::Scale, GateType::I, diagonal_factor_lo(src)};
        want[1] = {OpEffect::Kind::Scale, GateType::I, diagonal_factor_hi(src)};
      } else {
        throw_invalid("gate at op " + std::to_string(tmpl.orig_index) +
                      " has select bits but no conditional lowering");
      }
      const std::uint32_t ws_width = b + static_cast<std::uint32_t>(st.inner.size());
      for (int slot = 0; slot < 4; ++slot) {
        const OpEffect& effect = tmpl.effects[slot];
        if (effect.kind != want[slot].kind) {
          throw_invalid("effect kind mismatch at slot " + std::to_string(slot) +
                        " of op " + std::to_string(tmpl.orig_index));
        }
        if (effect.kind == OpEffect::Kind::Gate) {
          if (effect.gate.type != want[slot].gate_type) {
            throw_invalid("gate effect type mismatch at op " +
                          std::to_string(tmpl.orig_index));
          }
          if (select.empty()) {
            // 无条件模板:参数必须与原始门一致。
            for (int p = 0; p < 3; ++p) {
              if (effect.gate.params[p] != src.params[p]) {
                throw_invalid("gate effect parameter mismatch at op " +
                              std::to_string(tmpl.orig_index));
              }
            }
          } else {
            // 条件模板的降级门不携带参数。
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
          // Scale 只在触位全部进入 select 的分支出现(期望模式已保证);
          // 相位值必须与原门该分支的因子一致(FP64 同公式重算,容差仅吸收
          // 字面构造(如 {0,1} vs polar(π/2))的舍入差)。
          require_finite_scale(effect);
          const std::complex<double> diff = effect.scale - want[slot].scale;
          if (std::abs(diff.real()) > 1e-12 || std::abs(diff.imag()) > 1e-12) {
            throw_invalid("scale effect phase mismatch at slot " +
                          std::to_string(slot) + " of op " +
                          std::to_string(tmpl.orig_index));
          }
        }
      }
    }
  }

  // 4) barrier 引用完整且不重复(空计划:电路无非 I 门,barrier 全部
  //    无执行语义,不作引用完整性要求;阶段内升序由结构校验保证)。
  std::set<std::size_t> barriers_seen;
  for (const Stage& st : plan.stages) {
    for (const std::size_t id : st.barrier_ids) {
      if (id >= circuit.barriers.size()) {
        throw_invalid("barrier reference out of range");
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
