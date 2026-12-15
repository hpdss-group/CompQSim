// 保守 Planner / 门语义 / 两层验证契约测试(HIP-free)。
// 覆盖:语义表逐门断言、planner 属性(区间覆盖/保序/I 跳过/容量/CX 角色/
// 映射)、不可变与可追踪、多配置反复规划、单门超容量报错、
// 执行前验证与生成期验证对损坏计划的拒绝。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"
#include "planner/gate_semantics.hpp"
#include "planner/plan_validation.hpp"
#include "planner/planner.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::ExecutionPlan;
using compqsim::GateOp;
using compqsim::GateType;
using compqsim::Options;
using compqsim::PlanConfig;
using compqsim::Stage;
using compqsim::StageOp;
using compqsim::mixing_qubits;
using compqsim::condition_qubits;
using compqsim::plan;
using compqsim::resolve_plan_config;
using compqsim::validate_plan_against_circuit;
using compqsim::validate_plan_for_execute;

namespace {

void check_semantics(GateType type, std::vector<std::uint32_t> qubits,
                     std::vector<double> params, std::vector<std::uint32_t> want_mix,
                     std::vector<std::uint32_t> want_cond) {
  GateOp op;
  op.type = type;
  op.qubits = std::move(qubits);
  for (std::size_t i = 0; i < params.size() && i < 3; ++i) {
    op.params[i] = params[i];
  }
  CHECK(mixing_qubits(op) == want_mix);
  CHECK(condition_qubits(op) == want_cond);
}

}  // namespace

TEST_CASE("gate semantics mixing/condition table", "[planner][semantics]") {
  check_semantics(GateType::X, {3}, {}, {3}, {});
  check_semantics(GateType::Y, {0}, {}, {0}, {});
  check_semantics(GateType::H, {2}, {}, {2}, {});
  check_semantics(GateType::RX, {1}, {}, {1}, {});
  check_semantics(GateType::RY, {1}, {}, {1}, {});
  check_semantics(GateType::U3, {4}, {}, {4}, {});
  check_semantics(GateType::Z, {3}, {}, {}, {3});
  check_semantics(GateType::S, {3}, {}, {}, {3});
  check_semantics(GateType::SDG, {3}, {}, {}, {3});
  check_semantics(GateType::T, {3}, {}, {}, {3});
  check_semantics(GateType::TDG, {3}, {}, {}, {3});
  check_semantics(GateType::RZ, {3}, {1.5}, {}, {3});
  check_semantics(GateType::P, {3}, {0.25}, {}, {3});
  check_semantics(GateType::CX, {5, 1}, {}, {1}, {5});
  check_semantics(GateType::CZ, {5, 1}, {}, {}, {1, 5});
  check_semantics(GateType::SWAP, {0, 4}, {}, {0, 4}, {});
}

TEST_CASE("resolve_plan_config defaults and clamps", "[planner]") {
  PlanConfig cfg = resolve_plan_config(Options{}, 30);
  CHECK(cfg.block_qubits == 16);
  CHECK(cfg.group_qubits == 22);

  cfg = resolve_plan_config(Options{}, 10);
  CHECK(cfg.block_qubits == 10);
  CHECK(cfg.group_qubits == 10);

  Options opts;
  opts.block_qubits = 20;
  cfg = resolve_plan_config(opts, 24);
  CHECK(cfg.block_qubits == 20);
  CHECK(cfg.group_qubits == 22);

  opts.block_qubits = 23;  // 默认 group(22)低于显式 block → 抬升到 block
  cfg = resolve_plan_config(opts, 24);
  CHECK(cfg.group_qubits == 23);

  opts.block_qubits = 30;  // 超过电路位数
  CHECK_THROWS_AS(resolve_plan_config(opts, 4), std::invalid_argument);

  opts.block_qubits = 2;
  opts.group_qubits = 40;  // 超过 n → 收敛为 n
  cfg = resolve_plan_config(opts, 6);
  CHECK(cfg.group_qubits == 6);
}

TEST_CASE("mixing-driven planner stages fit capacity and cover ops", "[planner]") {
  // 分裂策略的黄金形状钉板由 "mixing growth forces stage splits" 独占;
  // 本用例断言计划契约(任何合法实现都须满足):容量、区间连续、恰一次
  // 覆盖、barrier 唯一归属,以及按 orig_index 定位的模板编码契约
  //(局部重映射/条件模板)—— 不钉具体分裂位置。
  CircuitBuilder builder(6);
  const Circuit circuit =
      builder.h(0).cnot(0, 3).rz(1.0, 5).swap(0, 1).id(2).h(2).cnot(5, 0).barrier({0, 1}).build();
  REQUIRE(circuit.ops.size() == 7);
  REQUIRE(circuit.barriers.size() == 1);
  REQUIRE(circuit.barriers[0].before_op_index == 7);

  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;
  const ExecutionPlan p = plan(circuit, opts, 1);

  // mixing 位 3 与 2 不可能同段(b + |{2,3}| > g)→ 必然分裂。
  REQUIRE(p.stages.size() >= 2);

  // 区间连续(首尾相接、无重叠/缝隙),整体覆盖 [0, ops.size())。
  CHECK(p.stages.front().first_op == 0);
  CHECK(p.stages.back().last_op == circuit.ops.size());
  for (std::size_t s = 0; s + 1 < p.stages.size(); ++s) {
    CHECK(p.stages[s].last_op == p.stages[s + 1].first_op);
  }

  // 容量:b + |inner| ≤ g;inner 为升序 mixing 高位(≥ b)。
  for (const Stage& st : p.stages) {
    CHECK(static_cast<std::uint64_t>(opts.block_qubits) + st.inner.size() <=
          opts.group_qubits);
    for (std::size_t i = 0; i < st.inner.size(); ++i) {
      CHECK(st.inner[i] >= opts.block_qubits);
      if (i > 0) {
        CHECK(st.inner[i - 1] < st.inner[i]);
      }
    }
  }

  // 覆盖恰一次、orig_index 严格递增、I 门消融(无 4)。
  std::map<std::size_t, std::pair<const Stage*, const StageOp*>> by_orig;
  bool first_op = true;
  std::size_t prev = 0;
  for (const Stage& st : p.stages) {
    for (const StageOp& op : st.ops) {
      if (!first_op) {
        CHECK(prev < op.orig_index);
      }
      prev = op.orig_index;
      first_op = false;
      CHECK(by_orig.emplace(op.orig_index, std::make_pair(&st, &op)).second);
    }
  }
  for (const std::size_t want : {std::size_t{0}, std::size_t{1}, std::size_t{2},
                                 std::size_t{3}, std::size_t{5}, std::size_t{6}}) {
    CHECK(by_orig.count(want) == 1);
  }

  // 模板编码契约(按 orig_index 定位;Inner 位重映射 = b + inner 序)。
  // h(0):普通局部门。
  const StageOp* h_tmpl = by_orig.at(0).second;
  CHECK(h_tmpl->select_bits[0] == compqsim::kNoSelectBit);
  REQUIRE(h_tmpl->effects[0].kind == compqsim::OpEffect::Kind::Gate);
  CHECK(h_tmpl->effects[0].gate.qubits == std::vector<std::uint32_t>({0}));

  // cx(0,3):目标位 3 在所在段 Inner → 局部 CX,角色保持(control 0 保持
  // local 0,target 3 → b + 在该段 inner 中的序)。
  const Stage* cx_stage = by_orig.at(1).first;
  const StageOp* cx_tmpl = by_orig.at(1).second;
  const auto inner_pos = [&cx_stage](std::uint32_t q) {
    return static_cast<std::size_t>(
        std::find(cx_stage->inner.begin(), cx_stage->inner.end(), q) -
        cx_stage->inner.begin());
  };
  REQUIRE(cx_tmpl->select_bits[0] == compqsim::kNoSelectBit);
  REQUIRE(cx_tmpl->effects[0].kind == compqsim::OpEffect::Kind::Gate);
  CHECK(cx_tmpl->effects[0].gate.type == GateType::CX);
  CHECK(cx_tmpl->effects[0].gate.qubits ==
        std::vector<std::uint32_t>(
            {0, static_cast<std::uint32_t>(opts.block_qubits + inner_pos(3))}));

  // rz(1.0, 5):Outer 对角位 → {Scale(e^{-iθ/2}), Scale(e^{+iθ/2})}。
  const StageOp* rz_tmpl = by_orig.at(2).second;
  REQUIRE(rz_tmpl->select_bits[0] == 5);
  REQUIRE(rz_tmpl->effects[0].kind == compqsim::OpEffect::Kind::Scale);
  REQUIRE(rz_tmpl->effects[1].kind == compqsim::OpEffect::Kind::Scale);
  CHECK(std::abs(rz_tmpl->effects[0].scale - std::polar(1.0, -0.5)) < 1e-15);
  CHECK(std::abs(rz_tmpl->effects[1].scale - std::polar(1.0, +0.5)) < 1e-15);

  // h(2):目标位在所在段 Inner → 局部门,重映射同上。
  const Stage* h2_stage = by_orig.at(5).first;
  const StageOp* h2_tmpl = by_orig.at(5).second;
  CHECK(h2_tmpl->select_bits[0] == compqsim::kNoSelectBit);
  REQUIRE(h2_tmpl->effects[0].kind == compqsim::OpEffect::Kind::Gate);
  CHECK(h2_tmpl->effects[0].gate.qubits ==
        std::vector<std::uint32_t>({static_cast<std::uint32_t>(
            opts.block_qubits +
            static_cast<std::size_t>(std::find(h2_stage->inner.begin(),
                                               h2_stage->inner.end(), 2) -
                                     h2_stage->inner.begin()))}));

  // cx(5,0):控制位 5 为 Outer 条件,{Skip, X(local 0)}。
  const StageOp* cx2_tmpl = by_orig.at(6).second;
  REQUIRE(cx2_tmpl->select_bits[0] == 5);
  CHECK(cx2_tmpl->effects[0].kind == compqsim::OpEffect::Kind::Skip);
  CHECK(cx2_tmpl->effects[1].gate.type == GateType::X);
  CHECK(cx2_tmpl->effects[1].gate.qubits == std::vector<std::uint32_t>({0}));

  // barrier(before=7)唯一归属满足 first < 7 <= last 的段。
  std::size_t assigned = 0;
  for (const Stage& st : p.stages) {
    for (const std::size_t id : st.barrier_ids) {
      static_cast<void>(id);
      ++assigned;
      CHECK((st.first_op < 7 && 7 <= st.last_op));
    }
  }
  CHECK(assigned == 1);

  // 执行前验证通过。
  CHECK_NOTHROW(validate_plan_for_execute(p, p.layout, opts));
}

TEST_CASE("rank-aware default group width uses spare parallelism", "[planner][multicard]") {
  // n=20, b=16: with four ranks the default must leave at least four groups.
  const Circuit circuit =
      CircuitBuilder(20).h(0).cnot(0, 1).h(2).cnot(2, 17).t(3).build();
  Options opts;
  opts.block_qubits = 16;
  const ExecutionPlan four = plan(circuit, opts, 4);
  CHECK(four.config.group_qubits == 18);
  CHECK(four.layout.block_qubits == 16);
  const ExecutionPlan two = plan(circuit, opts, 2);
  CHECK(two.config.group_qubits == 19);
  const ExecutionPlan one = plan(circuit, opts, 1);
  CHECK(one.config.group_qubits == 20);

  for (const ExecutionPlan* p : {&four, &two, &one}) {
    const compqsim::BlockGroupIterator it(p->layout, p->stages.front().inner);
    CHECK(it.group_count() >=
          std::min<std::uint64_t>(static_cast<std::uint64_t>(p == &four ? 4 : p == &two ? 2 : 1),
                                  p->layout.num_blocks()));
  }
  // Validation consumes the stored resolved width, not the raw Options default.
  CHECK_NOTHROW(validate_plan_for_execute(four, four.layout, opts));
}

TEST_CASE("rank-aware default never drops below gate width or underflows", "[planner][multicard]") {
  {
    // n=18, b=16, R=4: four groups need inner=0, but a high-bit gate needs
    // width 17, so the smallest gate-feasible width wins (two groups).
    const Circuit circuit = CircuitBuilder(18).h(0).cnot(0, 16).h(1).build();
    Options opts;
    opts.block_qubits = 16;
    const ExecutionPlan p = plan(circuit, opts, 4);
    CHECK(p.config.group_qubits == 17);
    const compqsim::BlockGroupIterator it(p.layout, p.stages.front().inner);
    CHECK(it.group_count() == 2);
  }
  {
    // n - ceil(log2 R) < b: no unsigned underflow; width stays at b.
    const Circuit circuit = CircuitBuilder(10).h(0).h(1).build();
    Options opts;
    opts.block_qubits = 8;
    const ExecutionPlan p = plan(circuit, opts, 8);
    CHECK(p.config.group_qubits == 8);
  }
  {
    // Explicit group_qubits is never lowered.
    const Circuit circuit = CircuitBuilder(20).h(0).build();
    Options opts;
    opts.group_qubits = 19;
    const ExecutionPlan p = plan(circuit, opts, 4);
    CHECK(p.config.group_qubits == 19);
  }
  {
    // Default capacity shortfall keeps the existing error (no silent widening).
    const Circuit circuit = CircuitBuilder(2).cnot(0, 1).build();
    Options opts;
    opts.block_qubits = 1;
    opts.group_qubits = 1;
    CHECK_THROWS_AS(plan(circuit, opts, 4), std::invalid_argument);
  }
}

TEST_CASE("mixing growth forces stage splits", "[planner]") {
  CircuitBuilder builder(6);
  const Circuit circuit = builder.h(4).cnot(0, 4).h(5).cnot(0, 5).build();
  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;
  const ExecutionPlan p = plan(circuit, opts, 1);
  // h(4) 与 h(5) 都是 mixing 高位;{4,5} 超容量 → 两段。
  REQUIRE(p.stages.size() == 2);
  CHECK(p.stages[0].inner == std::vector<std::uint32_t>({4}));
  CHECK(p.stages[1].inner == std::vector<std::uint32_t>({5}));
  CHECK(p.stages[0].last_op == p.stages[1].first_op);
  CHECK(p.stages[1].last_op == 4);
}

TEST_CASE("later mixing demotes an earlier conditional to a local gate", "[planner]") {
  // 同一 Stage 内 rz(3) 在前、h(3) 在后:3 因 mixing 进入 Inner,
  // rz 不得再视作固定条件(Stage 级规则)。
  const Circuit circuit = CircuitBuilder(4).rz(1.0, 3).h(3).build();
  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;
  const ExecutionPlan p = plan(circuit, opts, 1);
  REQUIRE(p.stages.size() == 1);
  CHECK(p.stages[0].inner == std::vector<std::uint32_t>({3}));
  const StageOp& rz_tmpl = p.stages[0].ops[0];
  CHECK(rz_tmpl.select_bits[0] == compqsim::kNoSelectBit);
  REQUIRE(rz_tmpl.effects[0].kind == compqsim::OpEffect::Kind::Gate);
  CHECK(rz_tmpl.effects[0].gate.type == GateType::RZ);
  CHECK(rz_tmpl.effects[0].gate.qubits == std::vector<std::uint32_t>({2}));
}

TEST_CASE("diagonal gates never split stages", "[planner]") {
  // 全对角电路:无 mixing 高位 → 单 Stage、inner 空,全部成为条件模板。
  const Circuit circuit = CircuitBuilder(6).z(5).s(4).rz(0.2, 3).cz(3, 5).build();
  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 2;  // 容量仅 [0,b):对角门不占 Inner
  const ExecutionPlan p = plan(circuit, opts, 1);
  REQUIRE(p.stages.size() == 1);
  CHECK(p.stages[0].inner.empty());
  const StageOp& cz_tmpl = p.stages[0].ops[3];  // cz(3,5) 双外
  REQUIRE(cz_tmpl.select_bits[0] == 3);
  REQUIRE(cz_tmpl.select_bits[1] == 5);
  CHECK(cz_tmpl.effects[3].kind == compqsim::OpEffect::Kind::Scale);
  CHECK(cz_tmpl.effects[3].scale == std::complex<double>(-1.0, 0.0));
  CHECK(cz_tmpl.effects[0].kind == compqsim::OpEffect::Kind::Skip);
  CHECK_NOTHROW(validate_plan_for_execute(p, p.layout, opts));
}

TEST_CASE("planner rejects a gate the working set cannot hold", "[planner]") {
  const Circuit circuit = CircuitBuilder(2).cnot(0, 1).build();
  Options opts;
  opts.block_qubits = 1;
  opts.group_qubits = 1;
  CHECK_THROWS_AS(plan(circuit, opts, 1), std::invalid_argument);
}

TEST_CASE("planner handles identity-only and empty circuits", "[planner]") {
  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 4;
  const Circuit only_i = CircuitBuilder(3).id(0).id(1).build();
  const ExecutionPlan p1 = plan(only_i, opts, 1);
  CHECK(p1.stages.empty());

  const Circuit empty = CircuitBuilder(2).build();
  const ExecutionPlan p2 = plan(empty, opts, 1);
  CHECK(p2.stages.empty());

  // 空 stages 上的 barrier 无执行语义:接受而非拒绝(计划不引用;曾把
  // 这种合法输入误报为 internal 错误)。
  const Circuit only_i_with_barriers =
      CircuitBuilder(3).id(0).barrier({0, 1}).id(1).barrier({0, 2}).build();
  CHECK(plan(only_i_with_barriers, opts, 1).stages.empty());

  const Circuit empty_with_barrier = CircuitBuilder(2).barrier({0, 1}).build();
  CHECK(plan(empty_with_barrier, opts, 1).stages.empty());
}

namespace {

bool same_op(const GateOp& a, const GateOp& b) {
  if (a.type != b.type || a.qubits != b.qubits) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (a.params[i] != b.params[i]) {
      return false;
    }
  }
  return true;
}

bool same_circuit_shape(const Circuit& a, const Circuit& b) {
  if (a.num_qubits != b.num_qubits || a.ops.size() != b.ops.size() ||
      a.barriers.size() != b.barriers.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.ops.size(); ++i) {
    if (!same_op(a.ops[i], b.ops[i])) {
      return false;
    }
  }
  for (std::size_t i = 0; i < a.barriers.size(); ++i) {
    if (a.barriers[i].before_op_index != b.barriers[i].before_op_index ||
        a.barriers[i].qubits != b.barriers[i].qubits) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST_CASE("planning is deterministic and does not mutate the circuit", "[planner]") {
  CircuitBuilder builder(5);
  const Circuit circuit =
      builder.h(0).cnot(0, 4).t(2).cnot(4, 1).rx(0.3, 3).swap(1, 2).build();
  const Circuit snapshot = circuit;

  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 4;
  const ExecutionPlan a = plan(circuit, opts, 1);
  const ExecutionPlan b = plan(circuit, opts, 1);
  CHECK(a.stages.size() == b.stages.size());
  for (std::size_t i = 0; i < a.stages.size(); ++i) {
    CHECK(a.stages[i].first_op == b.stages[i].first_op);
    CHECK(a.stages[i].inner == b.stages[i].inner);
    CHECK(a.stages[i].ops.size() == b.stages[i].ops.size());
  }

  // 同一电路换配置反复规划:原始门与位号始终不变。
  Options wide;
  wide.block_qubits = 3;
  wide.group_qubits = 5;
  static_cast<void>(plan(circuit, wide, 1));
  static_cast<void>(plan(circuit, opts, 1));
  CHECK(same_circuit_shape(circuit, snapshot));

  // 可追踪:orig_index 指回原始门;无条件模板类型一致,条件模板携带
  // select 位(原始门的 condition 位)。
  for (const Stage& st : a.stages) {
    for (const StageOp& op : st.ops) {
      CHECK(op.orig_index < circuit.ops.size());
      const bool unconditional =
          op.select_bits[0] == compqsim::kNoSelectBit &&
          op.select_bits[1] == compqsim::kNoSelectBit;
      if (unconditional) {
        CHECK(op.effects[0].gate.type == circuit.ops[op.orig_index].type);
      } else {
        CHECK(op.select_bits[0] < circuit.num_qubits);
      }
    }
  }
}

TEST_CASE("validate_plan_for_execute rejects broken plans", "[planner][validate]") {
  CircuitBuilder builder(4);
  const Circuit circuit = builder.h(0).cnot(0, 2).h(1).build();
  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;
  const ExecutionPlan good = plan(circuit, opts, 1);
  CHECK_NOTHROW(validate_plan_for_execute(good, good.layout, opts));

  // 布局不一致。
  const compqsim::StateLayout other(4, 1);
  CHECK_THROWS_AS(validate_plan_for_execute(good, other, opts), std::invalid_argument);

  // 容量不足。
  Options tight;
  tight.block_qubits = 2;
  tight.group_qubits = 2;
  CHECK_THROWS_AS(validate_plan_for_execute(good, good.layout, tight),
                  std::invalid_argument);

  // orig_index 重复。
  {
    ExecutionPlan bad = good;
    bad.stages[0].ops[1].orig_index = bad.stages[0].ops[0].orig_index;
    CHECK_THROWS_AS(validate_plan_for_execute(bad, bad.layout, opts),
                    std::invalid_argument);
  }
  // select 位落在 inner。
  {
    ExecutionPlan bad = good;
    bad.stages[0].ops[0].select_bits[0] = bad.stages[0].inner[0];
    CHECK_THROWS_AS(validate_plan_for_execute(bad, bad.layout, opts),
                    std::invalid_argument);
  }
  // select 位为低位(< b)。
  {
    ExecutionPlan bad = good;
    bad.stages[0].ops[0].select_bits[0] = 0;
    CHECK_THROWS_AS(validate_plan_for_execute(bad, bad.layout, opts),
                    std::invalid_argument);
  }
  // 无条件模板的未用效果槽必须为 Skip。
  {
    ExecutionPlan bad = good;
    bad.stages[0].ops[0].effects[1] = bad.stages[0].ops[0].effects[0];
    CHECK_THROWS_AS(validate_plan_for_execute(bad, bad.layout, opts),
                    std::invalid_argument);
  }
  // 效果位号越界(伪造局部位)。
  {
    ExecutionPlan bad = good;
    auto effect = bad.stages[0].ops[1].effects[0];
    effect.gate.qubits = {0, 6};
    bad.stages[0].ops[1].effects[0] = effect;
    CHECK_THROWS_AS(validate_plan_for_execute(bad, bad.layout, opts),
                    std::invalid_argument);
  }
  // 非有限 scale(select 用合法 Outer 位 3,使该槽可达)。
  {
    ExecutionPlan bad = good;
    compqsim::OpEffect effect;
    effect.kind = compqsim::OpEffect::Kind::Scale;
    effect.scale = std::complex<double>(std::nan(""), 0.0);
    bad.stages[0].ops[0].effects[0] = effect;
    bad.stages[0].ops[0].select_bits[0] = 3;
    CHECK_THROWS_AS(validate_plan_for_execute(bad, bad.layout, opts),
                    std::invalid_argument);
  }
}

TEST_CASE("validate_plan_against_circuit rejects broken plans", "[planner][validate]") {
  CircuitBuilder builder(4);
  const Circuit circuit = builder.h(0).id(3).cnot(0, 2).h(1).barrier({0}).build();
  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;
  const ExecutionPlan good = plan(circuit, opts, 1);
  CHECK_NOTHROW(validate_plan_against_circuit(circuit, good));

  // 漏门。
  {
    ExecutionPlan bad = good;
    bad.stages.back().ops.pop_back();
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad), std::invalid_argument);
  }
  // I 门进入计划。
  {
    ExecutionPlan bad = good;
    StageOp tmpl;
    tmpl.orig_index = bad.stages.back().last_op - 1;
    compqsim::OpEffect effect;
    effect.kind = compqsim::OpEffect::Kind::Gate;
    effect.gate.type = GateType::I;
    effect.gate.qubits = {0};
    tmpl.effects[0] = effect;
    bad.stages.back().ops.push_back(tmpl);
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad), std::invalid_argument);
  }
  // 映射错误(局部位改错)。
  {
    ExecutionPlan bad = good;
    auto effect = bad.stages[0].ops[1].effects[0];
    effect.gate.qubits = {1, 2};
    bad.stages[0].ops[1].effects[0] = effect;
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad), std::invalid_argument);
  }
  // CX 控制目标角色互换(集合相同但顺序错)。
  {
    ExecutionPlan bad = good;
    auto effect = bad.stages[0].ops[1].effects[0];
    effect.gate.qubits = {2, 0};  // 正确为 {0, 2}
    bad.stages[0].ops[1].effects[0] = effect;
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad), std::invalid_argument);
  }
  // barrier 引用缺失。
  {
    ExecutionPlan bad = good;
    for (Stage& st : bad.stages) {
      st.barrier_ids.clear();
    }
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad), std::invalid_argument);
  }
}

TEST_CASE("validate_plan_against_circuit checks per-branch effect semantics",
          "[planner][validate]") {
  using Kind = compqsim::OpEffect::Kind;
  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;

  // CZ 双外位:仅 slot3 的 Scale(-1) 有语义;相位翻转或槽位错位都须拒绝。
  {
    const Circuit circuit = CircuitBuilder(4).cz(2, 3).build();
    const ExecutionPlan good = plan(circuit, opts, 1);
    REQUIRE(good.stages.size() == 1);
    REQUIRE(good.stages[0].ops[0].effects[3].kind == Kind::Scale);
    CHECK_NOTHROW(validate_plan_against_circuit(circuit, good));
    {
      ExecutionPlan bad = good;
      bad.stages[0].ops[0].effects[3].scale = {1.0, 0.0};  // |11> 相位 -1 被改成 +1
      CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad),
                      std::invalid_argument);
    }
    {
      ExecutionPlan bad = good;
      bad.stages[0].ops[0].effects[0] = bad.stages[0].ops[0].effects[3];
      bad.stages[0].ops[0].effects[3].kind = Kind::Skip;
      CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad),
                      std::invalid_argument);
    }
  }
  // CX 控制位在 Outer:Gate(X) 只在 slot1 出现;与 slot0 交换须拒绝。
  {
    const Circuit circuit = CircuitBuilder(4).cnot(3, 0).build();
    const ExecutionPlan good = plan(circuit, opts, 1);
    REQUIRE(good.stages[0].ops[0].effects[1].kind == Kind::Gate);
    CHECK_NOTHROW(validate_plan_against_circuit(circuit, good));
    ExecutionPlan bad = good;
    std::swap(bad.stages[0].ops[0].effects[0], bad.stages[0].ops[0].effects[1]);
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad),
                    std::invalid_argument);
  }
  // 单比特对角门在 Outer:S 的 hi 相位为 i;改成 1 须拒绝;RZ 的 lo 相位同理。
  {
    const Circuit circuit = CircuitBuilder(4).s(3).build();
    const ExecutionPlan good = plan(circuit, opts, 1);
    REQUIRE(good.stages[0].ops[0].effects[1].kind == Kind::Scale);
    CHECK_NOTHROW(validate_plan_against_circuit(circuit, good));
    ExecutionPlan bad = good;
    bad.stages[0].ops[0].effects[1].scale = {1.0, 0.0};
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad),
                    std::invalid_argument);
  }
  {
    const Circuit circuit = CircuitBuilder(4).rz(0.7, 3).build();
    const ExecutionPlan good = plan(circuit, opts, 1);
    CHECK_NOTHROW(validate_plan_against_circuit(circuit, good));
    ExecutionPlan bad = good;
    bad.stages[0].ops[0].effects[0].scale = {1.0, 0.0};  // lo 应为 e^{-i*0.35}
    CHECK_THROWS_AS(validate_plan_against_circuit(circuit, bad),
                    std::invalid_argument);
  }
}
