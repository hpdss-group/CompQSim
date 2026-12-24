// 保守 Planner / 门语义 / 两层验证契约测试(HIP-free)。
// 覆盖:语义表逐门断言、planner 属性(区间覆盖/保序/I 跳过/容量/CX 角色/
// 映射)、不可变与可追踪、多配置反复规划、单门超容量报错、
// 执行前验证与生成期验证对损坏计划的拒绝。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>

#include <utility>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"
#include "planner/gate_semantics.hpp"
#include "planner/plan_validation.hpp"
#include "planner/planner.hpp"
#include "support/circuit_compare.hpp"
#include "runtime/schedule_cost.hpp"
#include "runtime/parity_selection.hpp"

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
  CHECK(compqsim::test::circuits_exactly_equal(circuit, snapshot));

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

  // 生成端解析过的显式 group(超 n 收敛、低于默认 block 时抬升)须通过执行前
  // 校验——校验端与解析结果比较,而非原始 Options 值。
  {
    Options wide;
    wide.group_qubits = 40;  // n=4 → 收敛为 4
    const ExecutionPlan p = plan(circuit, wide, 1);
    CHECK(p.config.group_qubits == 4);
    CHECK_NOTHROW(validate_plan_for_execute(p, p.layout, wide));
  }
  {
    Options low;
    low.group_qubits = 2;  // 默认 block=min(4,16)=4 → 抬升为 4
    const ExecutionPlan p = plan(circuit, low, 1);
    CHECK(p.config.group_qubits == 4);
    CHECK_NOTHROW(validate_plan_for_execute(p, p.layout, low));
  }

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

TEST_CASE("Width alternatives must save scratch without introducing transfers or stages",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  ExecutionPlan base;
  base.layout = compqsim::StateLayout(32, 16);
  base.config.workspace = compqsim::WorkspaceMode::kSingle;
  base.stages.resize(2);
  base.stages[0].inner.resize(8);
  base.stages[1].inner.resize(11);
  auto trial = base;
  trial.stages[1].inner.resize(8);
  Cost before, after;
  before.work = 4096.;
  after.work = 4130.;
  before.gate_passes = after.gate_passes = 500.;
  CHECK(probe_narrower(base));
  CHECK_FALSE(probe_narrower(trial));
  CHECK(prefer_narrower(trial, after, base, before));
  after.exchange[1] = 1.;
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
  after.exchange[1] = 0.;
  after.movement[0] = 1.;
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
  after.movement[0] = 0.;
  after.gate_passes = 900.;
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
  after.gate_passes = 500.;
  trial.stages.pop_back();
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
}

TEST_CASE("A split must repay its extra passes and cannot buy scratch savings with spill",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  ExecutionPlan full;
  full.layout = compqsim::StateLayout(32, 16);
  full.config.workspace = compqsim::WorkspaceMode::kSingle;
  full.stages.resize(1);
  full.stages[0].inner.resize(16);
  auto split = full;
  split.config.workspace = compqsim::WorkspaceMode::kPipeline;
  split.stages[0].inner.resize(8);
  split.stages.resize(4, split.stages.front());
  Cost wide, small;
  wide.work = 55000.;
  wide.gate_passes = 41000.;
  small.work = 83000.;
  small.gate_passes = 27000.;
  CHECK(scratch_units(full) == 2048.);
  CHECK(scratch_units(split) == 16.);
  CHECK(prefer_split(split, small, full, wide));
  small.movement[1] = 1.;
  CHECK_FALSE(prefer_split(split, small, full, wide));
  small.movement[1] = 0.;
  small.work = 104000.;
  CHECK_FALSE(prefer_split(split, small, full, wide));
  small.work = 83000.;
  small.gate_passes = wide.gate_passes;
  CHECK_FALSE(prefer_split(split, small, full, wide));
}

TEST_CASE("Remote alias tie-break needs material savings with no extra pressure",
          "[planner][alias]") {
  using compqsim::schedule_cost::Cost;
  using compqsim::schedule_cost::prefer_remote_savings;
  Cost base, trial;
  base.work = 1000.;
  trial.work = 1100.;
  base.remote = {4., 5.};
  trial.remote = {2., 5.};
  base.exchange = {16., 20.};
  trial.exchange = {8., 20.};
  CHECK(prefer_remote_savings(trial, base));
  auto worse = trial;
  worse.work += 100.;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  worse = trial;
  worse.remote[1] += 1.;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  worse = trial;
  worse.movement[0] += .1;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  worse = trial;
  worse.remote[0] = 3.;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  trial.remote[0] = .25;
  base.remote[0] = .5;
  CHECK_FALSE(prefer_remote_savings(trial, base));
}

TEST_CASE("Pipeline choice counts useful successors per rank, not global state size",
          "[planner][workspace-choice]") {
  using compqsim::schedule_cost::PipelineReuse;
  using compqsim::schedule_cost::Cost;
  PipelineReuse reuse;
  // Many tiny groups and many isolated runs both fail to hide a handoff.
  reuse.observe(1024., 1024., 2.);
  reuse.observe(512., 1., 64.);
  CHECK(reuse.transitions == 0.);
  reuse.observe(32., 2., 8.);
  CHECK(reuse.transitions == 16.);
  Cost single, dual;
  single.work = 2000.;
  dual.work = 100.;
  CHECK_FALSE(reuse.worthwhile(single, dual, 8.));
  reuse.observe(2., 2., 8.);
  CHECK(reuse.worthwhile(single, dual, 8.));
  // A wide peak can erase the exact same useful overlap.
  CHECK_FALSE(reuse.worthwhile(single, dual, 128.));
  for (unsigned k : {0u, 1u}) {
    dual.movement[k] = 1.;
    CHECK_FALSE(reuse.worthwhile(single, dual, 8.));
    dual.movement[k] = 0.;
  }
}

TEST_CASE("First-run pipeline exposes the producer handoff and the last drain") {
  using compqsim::schedule_cost::pipeline_cost;
  CHECK(pipeline_cost(1, 2, 10, 8, true) == 20);
  CHECK(pipeline_cost(4, 2, 10, 8, true) == 68);
  CHECK(pipeline_cost(4, 2, 1, 8, true) == 39.5);
  CHECK(pipeline_cost(4, 2, 1, 8, false) == 42.5);
  using compqsim::schedule_cost::active_run;
  CHECK(active_run(0b1101, 0b1100, 0) == 1);
  CHECK(active_run(0b1101, 0b1001, 0) == 2);
  CHECK(active_run(0b1101, 0b1001, 0b1001) == 4);
  CHECK(active_run(0b1101, 0b1101, 0) == 8);
}

TEST_CASE("Unaffordable cuts do not prune admissible multi-stage plans", "[planner]") {
  CircuitBuilder cb(31);
  for (unsigned layer = 0; layer < 3; ++layer)
    for (unsigned i = 0; i < 31; ++i) cb.ry(.12, i);
  const auto circuit = cb.build();
  const auto p = plan(circuit, Options{}, 1, [](const ExecutionPlan& candidate) {
    return compqsim::workspace_shape(candidate).qubits > 24
               ? std::numeric_limits<double>::infinity() : double(candidate.stages.size());
  }, 31);
  CHECK(compqsim::workspace_shape(p).qubits <= 24);
  CHECK(p.stages.size() > 2);
}

#if COMPQSIM_TESTS_HAS_HIP
TEST_CASE("Repacking at the rank limit restores orbit pairs after a layer rewrite",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr int ranks = 8;
  CircuitBuilder cb(27);
  for (unsigned layer = 0; layer < 3; ++layer) {
    for (unsigned q = 0; q < 27; ++q) {
      if (layer == 0) {
        cb.h(q);
      } else {
        cb.rx(.31, q);
      }
      if (q >= 4) cb.cnot(q - 4, q).rz(.2, q).cnot(q - 4, q);
    }
  }
  for (unsigned q = 0; q < 27; ++q) cb.rx(.44, q);
  const auto c = cb.build();
  Options o;
  o.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
  using compqsim::ClusterTopology;
  limits.topology = std::make_shared<ClusterTopology>(
      ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));
  auto before_sel = select_native_layout(c, o, ranks, limits);
  consider_layers(c, o, ranks, limits, before_sel);
  auto& before = before_sel.plan;
  auto& rewritten = before_sel.reordered;
  REQUIRE(rewritten.has_value());
  REQUIRE(compqsim::workspace_shape(before).qubits == 24);
  REQUIRE(before.config.alias_mode == compqsim::AliasMode::kOff);

  SECTION("Automatic search can pair groups without starving any rank") {
    auto after_sel = select_native(c, o, ranks, limits);
    const auto& after = after_sel.plan;
    const auto& replacement = after_sel.reordered;
    REQUIRE(replacement.has_value());
    validate_plan_against_circuit(after_sel.effective_circuit(c), after);
    CHECK(compqsim::workspace_shape(after).qubits == 23);
    CHECK(after.stages.size() <= before.stages.size() + 1);
    CHECK(after.config.alias_mode == compqsim::AliasMode::kFull);
    unsigned paired = 0;
    for (const auto& d : after.stage_decisions) {
      if (!d.schedule.pair) continue;
      ++paired;
      CHECK(d.trial_active);
      CHECK(d.schedule.pairs() >= ranks);
    }
    CHECK(paired > 0);
    TrafficCache base(*rewritten), trial(*replacement);
    const auto prev = estimate(*rewritten, before, limits, o, ranks, base, true);
    const auto next = estimate(*replacement, after, limits, o, ranks, trial, true);
    CHECK(next.remote[0] + 1. <= prev.remote[0]);
    CHECK(next.remote[1] <= prev.remote[1]);
  }
  SECTION("Explicit width disables the same repack opportunity") {
    auto keep_sel = before_sel;
    o.group_qubits = 24;
    consider_pairable_width(c, o, ranks, limits, keep_sel);
    const auto& keep = keep_sel.plan;
    CHECK(compqsim::workspace_shape(keep).qubits == 24);
    CHECK(keep.config.alias_mode == before.config.alias_mode);
    CHECK(keep.source_indices == before.source_indices);
    REQUIRE(rewritten.has_value());
    validate_plan_against_circuit(*rewritten, keep);
  }
}

TEST_CASE("Final native cut only uses a second bank for sustained overlap",
          "[planner][workspace-choice]") {
  using compqsim::WorkspaceMode;
  const auto choose = [](unsigned n, unsigned width, unsigned ranks, unsigned actual) {
    CircuitBuilder cb(n);
    for (unsigned layer = 0; layer < 3; ++layer)
      for (unsigned q = 0; q < n; ++q) cb.ry(.27, q);
    const auto circuit = cb.build();
    Options options;
    options.group_qubits = width;
    auto p = compqsim::schedule_cost::select(circuit, options, ranks, {60ull << 30, 32, 16});
    compqsim::validate_plan_against_circuit(circuit, p);
    REQUIRE(p.config.group_qubits == width);
    REQUIRE(compqsim::workspace_shape(p).qubits == actual);
    return p.config.workspace;
  };
  // Same qubits, different per-rank opportunities and scratch costs.
  CHECK(choose(32, 22, 2, 22) == WorkspaceMode::kSingle);
  CHECK(choose(32, 24, 2, 24) == WorkspaceMode::kPipeline);
  // A 30-bit cap gives a 28-bit bank here. More ranks split the
  // same groups into shorter local runs, so the decision can change.
  CHECK(choose(32, 30, 2, 28) == WorkspaceMode::kPipeline);
  CHECK(choose(32, 30, 4, 28) == WorkspaceMode::kSingle);
}

TEST_CASE("Only the final bank choice is revised for a costly handoff",
          "[planner][workspace-choice]") {
  CircuitBuilder cb(32);
  for (unsigned layer = 0; layer < 3; ++layer)
    for (unsigned q = 0; q < 32; ++q) cb.ry(.27, q);
  const auto circuit = cb.build();
  Options options;
  options.group_qubits = 24;
  const auto check = [&](int ranks, double exchange, compqsim::WorkspaceMode expected) {
    compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
    limits.exchange_multiplier = exchange;
    const auto before = compqsim::schedule_cost::select(circuit, options, ranks, limits);
    REQUIRE(before.config.workspace == compqsim::WorkspaceMode::kPipeline);
    auto chosen_sel = compqsim::schedule_cost::select_native(circuit, options, ranks, limits);
    const auto& chosen = chosen_sel.plan;
    CHECK_FALSE(chosen_sel.reordered.has_value());
    CHECK(&chosen_sel.effective_circuit(circuit) == &circuit);
    CHECK(chosen.config.workspace == expected);
    CHECK(chosen.config.alias_mode == before.config.alias_mode);
    CHECK(chosen.config.codec_batch_cap == before.config.codec_batch_cap);
    REQUIRE(chosen.stages.size() == before.stages.size());
    for (std::size_t i = 0; i < chosen.stages.size(); ++i) {
      CHECK(chosen.stages[i].first_op == before.stages[i].first_op);
      CHECK(chosen.stages[i].last_op == before.stages[i].last_op);
      CHECK(chosen.stages[i].inner == before.stages[i].inner);
    }
    validate_plan_against_circuit(circuit, chosen);
  };
  check(1, 100., compqsim::WorkspaceMode::kPipeline);
  check(2, 1., compqsim::WorkspaceMode::kPipeline);
  check(4, 1., compqsim::WorkspaceMode::kPipeline);
  check(4, 100., compqsim::WorkspaceMode::kSingle);
  check(8, 1., compqsim::WorkspaceMode::kSingle);
}

TEST_CASE("Compact codec scratch requires small support at every stage", "[planner][compact]") {
  using compqsim::schedule_cost::select;
  Options o;
  o.group_qubits = 22;
  const auto choose = [&](const compqsim::Circuit& c) {
    return select(c, o, 1, {8ull << 30, 32});
  };
  const auto small = CircuitBuilder(28).h(0).h(1).h(2).build();
  const auto p = choose(small);
  REQUIRE(p.config.workspace == compqsim::WorkspaceMode::kSingle);
  CHECK(p.config.codec_batch_cap == 8);
  CHECK(choose(CircuitBuilder(28).h(0).h(1).h(2).h(3).build()).config.codec_batch_cap == 0);

  // Expand and uncompute. Even though the final state is |0>, an earlier
  // stage must persist a wide superposition.
  CircuitBuilder cb(28);
  for (unsigned q = 0; q < 28; ++q) cb.h(q);
  for (unsigned q = 0; q < 28; ++q) cb.h(q);
  const auto expanded = choose(cb.build());
  REQUIRE(expanded.stages.size() > 1);
  CHECK(expanded.config.codec_batch_cap == 0);
  o.fidelity_error_budget = 0.;
  CHECK(choose(small).config.codec_batch_cap == 0);
}

TEST_CASE("Tight scratch and exact persistence use one shared scheduling decision", "[planner]") {
  CircuitBuilder cb(24);
  cb.h(0);
  const auto circuit = cb.build();
  Options o;
  o.group_qubits = 22;
  const auto forced = compqsim::schedule_cost::select(circuit, o, 3, {0, 0});
  CHECK(forced.config.workspace == compqsim::WorkspaceMode::kSingle);
  o.fidelity_error_budget = 1e-14;
  const auto p = plan(circuit, o, 1);
  compqsim::schedule_cost::TrafficCache quotes(circuit);
  const auto bank = std::uint64_t{8} << compqsim::workspace_shape(p).qubits;
  const auto cost = compqsim::schedule_cost::estimate(circuit, p, {bank, 0}, o, 1, quotes);
  CHECK(cost.workspace == compqsim::WorkspaceMode::kSingle);
  // The only two nonzero amplitudes do not exempt any block from Raw persistence.
  CHECK(cost.movement[0] == 8.);
  CHECK(cost.movement[1] == 8.);
}

TEST_CASE("Resident plans use one bank and agree on the execution mode", "[planner]") {
  CircuitBuilder cb(27);
  for (unsigned i = 0; i < 27; ++i) cb.ry(.38, i);
  const auto circuit = cb.build();
  const Options o;
  auto p = compqsim::schedule_cost::select(circuit, o, 1, {8ull << 30, 32});
  REQUIRE(p.stages.size() == 1);
  CHECK(p.config.workspace == compqsim::WorkspaceMode::kSingle);
  p.config.workspace = static_cast<compqsim::WorkspaceMode>(255);
  CHECK_THROWS_AS(compqsim::validate_plan_for_execute(p, p.layout, o), std::invalid_argument);
}

TEST_CASE("Native search compares resident and streamed plans within per-rank memory", "[planner]") {
  for (unsigned n : {26u, 31u, 32u, 35u}) {
    CircuitBuilder cb(n);
    for (unsigned layer = 0; layer < 4; ++layer)
      for (unsigned i = 0; i < n; ++i) cb.ry(.12, i);
    const auto circuit = cb.build();
    const auto bank = std::uint64_t{8} << n;
    const auto choose = [&](std::uint64_t bytes, int ranks) {
      auto p = compqsim::schedule_cost::select(circuit, Options{}, ranks, {bytes, 32});
      compqsim::validate_plan_against_circuit(circuit, p);
      return compqsim::workspace_shape(p).qubits;
    };
    CHECK(choose(bank * 3 / 2, 1) == n);
    CHECK(choose(bank - 1, 1) < n);
    CHECK(choose(bank * 2, 2) <= n - 1);
    CHECK(choose(bank * 2, 3) <= n - 2);
  }
}

TEST_CASE("Single-bank plans cannot claim overlap even with consecutive active groups", "[planner]") {
  CircuitBuilder cb(32);
  for (unsigned i = 0; i < 32; ++i) cb.ry(0.313, i);
  // Fill both stages to peak width so the second bank cannot be folded
  // before dense output is produced.
  for (unsigned i = 16; i < 28; ++i) cb.ry(0.23, i);
  const auto circuit = cb.build();
  Options options;
  options.group_qubits = 30;
  for (unsigned ranks : {1u, 2u, 3u}) {
    const auto p = plan(circuit, options, ranks);
    const auto bank = std::uint64_t{8} << compqsim::workspace_shape(p).qubits;
    compqsim::schedule_cost::TrafficCache quotes(circuit);
    const auto estimate = [&](std::uint64_t room) {
      return compqsim::schedule_cost::estimate(circuit, p, {room, 0}, options, ranks, quotes);
    };
    CHECK_FALSE(std::isfinite(estimate(bank - 1).work));
    CHECK(std::isfinite(estimate(bank).work));
    CHECK(estimate(2 * bank - 1).workspace == compqsim::WorkspaceMode::kSingle);
    const auto dual = estimate(2 * bank + (std::uint64_t{8} << 32));
    CHECK(dual.workspace == compqsim::WorkspaceMode::kPipeline);
    CHECK(estimate(2 * bank - 1).work > dual.work);
    // Two workspaces physically fit but leave no room for dense packets.
    CAPTURE(ranks);
    CHECK(estimate(2 * bank).workspace == compqsim::WorkspaceMode::kSingle);
  }
}
#endif

TEST_CASE("Local aliases span multiple grid rows without reserving an entire wide owner", "[planner]") {
  using namespace compqsim::pauli_orbit;
  for (unsigned inner : {15u, 16u, 17u, 20u}) {
    ExecutionPlan p;
    p.layout = compqsim::StateLayout(17 + inner, 16);
    p.stages.resize(2);
    p.stages.front().inner = {16};
    auto& wide = p.stages.back().inner;
    for (unsigned q = 16; q < 16 + inner; ++q) wide.push_back(q);
    const auto flip = std::uint64_t{1} << (15 + inner);
    const std::vector<Mask> masks{{flip, 0, 0, true}, {flip, 0, 0, true}};
    for (int ranks : {1, 2, 3}) {
      const auto decision = decide_stage_schedule(
          p.layout, wide, masks.back(), ranks, compqsim::ExecutorPolicy::kRoundRobin,
          compqsim::AliasMode::kFull);
      CHECK(decision.trial_active);
      CHECK_FALSE(decision.schedule.pair);
      CHECK(decision.slot_xor == (flip >> 16));
      p.stage_decisions = build_stage_decisions(p, masks, ranks,
                                                compqsim::ExecutorPolicy::kRoundRobin,
                                                compqsim::AliasMode::kFull);
      const auto req = alias_workspace_requirement(p, p.stage_decisions,
                                                   compqsim::workspace_shape(p));
      const auto groups0 = std::uint64_t{1} << inner;
      const auto pairs0 = groups0 / 2;
      const bool stage0_pairs = pairs0 >= static_cast<std::uint64_t>(ranks);
      CHECK(req.slots == (std::size_t{1} << inner));
      CHECK(req.owner_snapshot == stage0_pairs);
      CHECK(req.storage_blocks == (stage0_pairs ? 2u : 1u));
      CHECK(req.reload_blocks == (stage0_pairs ? req.slots : 0u));
    }
  }
}

TEST_CASE("Alias admission reserves owners and only later reloads across ranks", "[planner]") {
  using namespace compqsim::pauli_orbit;
  ExecutionPlan p;
  p.layout = compqsim::StateLayout(22, 16);
  p.stages.resize(3);
  p.stages[0].inner = {16};
  p.stages[1].inner = {16, 17, 18};
  p.stages[2].inner = {16, 17, 18, 19};
  const auto workspace = compqsim::workspace_shape(p);
  std::vector<Mask> masks{{1u << 18, 0, 0, true}, {1u << 16, 0, 0, true}};
  const auto requirement_for = [&](int ranks, const std::vector<Mask>& ms) {
    p.stage_decisions = build_stage_decisions(p, ms, ranks,
                                              compqsim::ExecutorPolicy::kRoundRobin,
                                              compqsim::AliasMode::kFull);
    return alias_workspace_requirement(p, p.stage_decisions, workspace);
  };
  const auto single = requirement_for(1, masks);
  CHECK(single.slots == 8);
  CHECK(single.owner_snapshot);
  CHECK(single.storage_blocks == 2);
  CHECK(single.reload_blocks == 16);
  for (unsigned ranks : {2, 3, 5}) {
    const auto remote = requirement_for(static_cast<int>(ranks), masks);
    // Stage 0 has 32 groups (16 pairs >= ranks): all ranks pair on stage 0
    // (not limited by ceil(groups/R)), while Stage 1 always has in-group
    // local pairs (storage = 1).
    const bool stage0_pairs = 16u >= ranks;
    CHECK(remote.slots == 8);
    CHECK(remote.owner_snapshot == stage0_pairs);
    CHECK(remote.storage_blocks == (stage0_pairs ? 2u : 1u));
    CHECK(remote.reload_blocks == 16);
  }
  const std::vector<Mask> cross_only{{1u << 18, 0, 0, true}, {}};
  for (unsigned ranks : {2, 3, 5}) {
    const auto remote = requirement_for(static_cast<int>(ranks), cross_only);
    const bool stage0_pairs = 16u >= ranks;
    CHECK(remote.slots == (stage0_pairs ? 2u : 0u));
    CHECK(remote.owner_snapshot == stage0_pairs);
    CHECK(remote.storage_blocks == (stage0_pairs ? 2u : 0u));
    CHECK(remote.reload_blocks == (stage0_pairs ? 16u : 0u));
  }
  masks = {{}, {}, {1u << 17, 0, 0, true}};
  const auto last = requirement_for(2, masks);
  CHECK(last.slots == 16);
  CHECK_FALSE(last.owner_snapshot);
  CHECK(last.storage_blocks == 1);
  CHECK(last.reload_blocks == 0);
}

TEST_CASE("First-run scheduling prices movement and work on one scale") {
  using namespace compqsim::schedule_cost;
  CHECK(price({100, {0, 0}}) == 100.);
  CHECK(price({100, {1, 2}}) == 130.);
  CHECK(price({120, {0, 0}}) < price({100, {1, 2}}));
  CHECK(price({100, {0, 0}, 0., compqsim::WorkspaceMode::kAuto, {1, 2}}) == 130.);
  CHECK(wide_price({80., {}, 40., compqsim::WorkspaceMode::kAuto, {1., 1.}}, {100., {}, 30.}) >
        price({100., {}, 30.}));
}

TEST_CASE("Wide cuts must pay for extra gate traffic on newly active groups", "[planner]") {
  using namespace compqsim::schedule_cost;
  const Cost streamed{100., {}, 30.};
  CHECK(wide_price({96., {}, 40.}, streamed) > price(streamed));
  CHECK(wide_price({93., {}, 40.}, streamed) < price(streamed));
  CHECK(wide_price({80., {}, 40.}, streamed) < price(streamed));
  CHECK(wide_price({99., {}, 25.}, streamed) == 99.);
  CHECK(wide_price({80., {1., 1.}, 40.}, streamed) > price(streamed));
}

TEST_CASE("Capacity counts scratch separately and spills are paid on transfer", "[planner]") {
  const compqsim::NativePlanLimits small{0, 32}, full{64ull << 30, 32};
  CHECK(small.group_cap() == 22);
  CHECK(full.group_cap() == 33);
  for (unsigned width : {24u, 29u, 31u, 32u, 35u, 60u}) {
    const auto bytes = std::uint64_t{8} << width;
    const compqsim::NativePlanLimits exact{bytes, 32}, short_one{bytes - 1, 32};
    CHECK(exact.group_cap() == width);
    CHECK(short_one.group_cap() == width - 1);
  }
  compqsim::schedule_cost::Residency pool;
  CHECK(pool.advance(8, 2, 10, 0) == 0);
  CHECK(pool.advance(8, 2, 10, 0) == 0);
  CHECK(pool.advance(8, 2, 8, 0) == 2);
  CHECK(pool.advance(0, 0, 12, 0) == 2);
  CHECK(pool.advance(0, 0, 12, 16) == 4);
  CHECK(pool.on_host == 0);
}

TEST_CASE("First-run support projects affine constraints onto storage blocks") {
  using namespace compqsim::schedule_cost;
  Support state(32);
  const auto feed = [&](const Circuit& c) {
    for (const auto& g : c.ops) state.apply(g);
    return state.shape(16);
  };
  const auto pair = feed(CircuitBuilder(32).h(0).cnot(0, 17).cnot(17, 31).build());
  CHECK(pair.block_bits == 1);
  CHECK(pair.within_bits == 0);
  CHECK(pair.real);
  CHECK(state.projected_bits(1ull | (1ull << 17)) == 1);
  CHECK(state.projected_bits(1ull | (1ull << 17) | (1ull << 31)) == 0);
  const double pi = std::acos(-1.);
  const auto reset = feed(CircuitBuilder(32).cnot(17, 31).cnot(0, 17).u3(pi/2, 0., pi, 0).build());
  CHECK(reset.block_bits + reset.within_bits == 0);
  const auto rotation = feed(CircuitBuilder(32).ry(0.31, 1).swap(1, 21).build());
  CHECK(rotation.block_bits == 1);
  CHECK(rotation.within_bits == 0);
  CHECK(rotation.log_variance > 0.);
  CHECK(rotation.real);
  const auto phased = feed(CircuitBuilder(32).rz(0.7, 21).build());
  CHECK_FALSE(phased.real);
  CHECK(phased.block_bits == 1);
  Support broadcast(32);
  for (const auto& op : CircuitBuilder(32).h(0).h(1).cnot(0, 1).build().ops)
    broadcast.apply(op);
  CHECK(broadcast.shape(2).constant);
  CHECK_FALSE(broadcast.shape(3).constant);
}

TEST_CASE("Packet pages account for rank ownership, workspace and pool reuse", "[planner]") {
  const compqsim::schedule_cost::PacketModel model{.001};
  const auto slot = static_cast<std::uint64_t>(model.estimate({0, 16, true}, 16, false, false, true).group);
  const auto room = 8 * slot;
  CHECK(model.allow_pages({0, room}, 0, 8));
  CHECK(model.allow_pages({room, room}, room, 8));
  CHECK_FALSE(model.allow_pages({room, room}, room - 1, 8));
  CHECK_FALSE(model.allow_pages({0, room}, 0, 16));
  CHECK_FALSE(model.allow_pages({room, room - 1}, 0, 1));
}

TEST_CASE("First-run footprint separates slots and replaceable packets") {
  using namespace compqsim::schedule_cost;
  const PacketModel model{1e-4};
  const auto one = model.estimate({0, 0, true}, 27, false, false, false);
  CHECK(one.resident > 0.);
  CHECK(one.temporary == 0.);
  CHECK(model.estimate({1, 0, true}, 27, true, true, true).temporary > 0.);
  const auto dense = model.estimate({16, 16, false}, 27, false, false, false);
  const auto real = model.estimate({16, 16, true}, 27, false, false, false);
  const auto paired = model.estimate({16, 16, false}, 27, true, true, false);
  CHECK(real.resident < dense.resident);
  CHECK(paired.resident * 2 == dense.resident);
}

TEST_CASE("A plan objective can move a cut within an unchanged width") {
  Options opts;
  opts.block_qubits = 16;
  opts.group_qubits = 24;
  CircuitBuilder cb(32);
  for (unsigned q = 16; q < 32; ++q) cb.h(q).rz(.125, 0);
  const auto input = cb.build();
  const auto pick = [&](std::size_t target) {
    return plan(input, opts, 1, [=](const ExecutionPlan& candidate) {
      return candidate.stages.size() == 2 && candidate.stages.front().last_op == target ? 0. : 1.;
    });
  };
  CHECK(pick(15).stages.front().last_op == 15);
  CHECK(pick(16).stages.front().last_op == 16);
}

TEST_CASE("Large native plans balance the tail at fixed stage count", "[planner]") {
  Options opt;
  opt.block_qubits = 16;
  opt.group_qubits = 30;
  CircuitBuilder builder(34);
  builder.rz(0.1, 33);
  for (unsigned q = 16; q < 34; ++q) builder.h(q);
  const auto circuit = builder.cnot(33, 0).build();
  const auto score = [](const ExecutionPlan& p) { return double(p.stages.size()); };
  const auto balanced = plan(circuit, opt, 1, score);
  REQUIRE(balanced.stages.size() == 2);
  CHECK(balanced.stages[0].inner.size() == 9);
  CHECK(balanced.stages[1].inner.size() == 9);
  CHECK(balanced.stages[0].first_op == 0);
  CHECK(balanced.stages.back().last_op == circuit.ops.size());
  CHECK(plan(CircuitBuilder(34).z(32).build(), opt, 1, score).stages.size() == 1);
  CHECK(plan(CircuitBuilder(34).id(33).build(), opt, 1, score).stages.empty());
  const auto greedy = plan(circuit, opt, 2);
  REQUIRE(greedy.stages.size() == 2);
  CHECK(greedy.stages.front().inner.size() == 14);
  CHECK(greedy.stages.back().inner.size() == 4);
}

TEST_CASE("Native group planning depends on the workspace, not the full-state bit count", "[planner]") {
  Options opt;
  opt.block_qubits = 16;
  opt.group_qubits = 30;
  for (unsigned n : {35u, 36u, 40u, 48u, 60u, 63u}) {
    CircuitBuilder builder(n);
    for (unsigned q = n - 18; q < n; ++q) builder.h(q);
    const auto p = plan(builder.build(), opt, 1, [](const ExecutionPlan&) { return 1.; });
    REQUIRE(p.stages.size() == 2);
    for (const auto& stage : p.stages) {
      REQUIRE(stage.inner.size() == 9);
      const compqsim::BlockGroupIterator it(p.layout, stage.inner);
      const auto last = it.block_id(it.group_count() - 1, it.blocks_per_group() - 1);
      CHECK(last == p.layout.num_blocks() - 1);
    }
    CHECK(p.stages.back().inner.back() == n - 1);
  }
}


TEST_CASE("An in-memory plan can split when sparse groups cost less", "[planner]") {
  CircuitBuilder builder(27);
  for (unsigned q = 16; q < 27; ++q) builder.h(q);
  builder.barrier({16, 26});
  for (unsigned q = 16; q < 27; ++q) builder.h(q);
  const auto c = builder.build();
  Options opt;
  const auto sparse = [](const ExecutionPlan& p) {
    return p.stages.size() == 4 ? 0. : 1.;
  };
  const auto dense = [](const ExecutionPlan& p) { return double(p.stages.size()); };
  const auto one = plan(c, opt, 1, dense, 30);
  REQUIRE(one.stages.size() == 1);
  CHECK(one.stages.front().inner.size() == 11);
  const auto split = plan(c, opt, 1, sparse, 30);
  REQUIRE(split.stages.size() == 4);
  for (const auto& s : split.stages) CHECK(s.inner.size() < 11);
  const auto capped = plan(c, opt, 1, dense, 23);
  for (const auto& s : capped.stages) CHECK(s.inner.size() <= 7);
  opt.group_qubits = 27;
  CHECK(plan(c, opt, 1, sparse, 30).stages.size() == 1);
}

TEST_CASE("Adaptive widths leave enough groups for peers without changing explicit caps",
          "[planner][distributed]") {
  CircuitBuilder cb(32);
  for (unsigned q = 16; q < 32; ++q) cb.h(q);
  const auto c = cb.build();
  Options opt;
  const auto score = [](const ExecutionPlan& p) { return double(p.stages.size()); };
  const auto p = plan(c, opt, 5, score, 30);
  CHECK(p.config.group_qubits == 29);
  for (const auto& stage : p.stages)
    CHECK(compqsim::BlockGroupIterator(p.layout, stage.inner).group_count() >= 5);
  CHECK(plan(c, opt, 5, score, 25).config.group_qubits == 25);
  opt.group_qubits = 23;
  CHECK(plan(c, opt, 5, score, 30).config.group_qubits == 23);
}

TEST_CASE("Traffic forecast follows the round-robin owner across cuts", "[planner][distributed]") {
  using compqsim::schedule_cost::moved_fraction;
  // Compare the bit formula to actual owner changes, including short groups.
  for (unsigned ranks : {1u, 2u, 4u, 8u})
    for (unsigned a = 0; a < 16; ++a)
      for (unsigned b = 0; b < 16; ++b) {
        const auto owner = [&](unsigned mask, unsigned id) {
          unsigned group = 0;
          for (unsigned bit = 1; mask; bit <<= 1, mask &= mask - 1)
            if (id & (mask & -mask)) group |= bit;
          return group % ranks;
        };
        unsigned moved = 0;
        for (unsigned id = 0; id < 16; ++id) moved += owner(a, id) != owner(b, id);
        CHECK(moved_fraction(a, b, ranks) == moved / 16.);
      }
}

TEST_CASE("TrafficCache checkpoints and prior-keyed quotes match uncached evaluation",
          "[planner]") {
  using namespace compqsim::schedule_cost;
  CircuitBuilder builder(8);
  builder.h(2);
  // Six-gate cycle returning the Pauli mask on qubits {0,1} to its start
  // state, so H/CNOT/RY keep the mask known across every checkpoint.
  const auto filler = [&builder](unsigned cycles) {
    for (unsigned i = 0; i < cycles; ++i)
      builder.h(0).cnot(0, 1).ry(0.21, 0).ry(0.37, 1).cnot(0, 1).h(0);
  };
  filler(100);
  builder.h(3).cnot(5, 0);
  filler(5);
  builder.h(4);
  filler(5);
  const Circuit circuit = builder.build();
  REQUIRE(circuit.ops.size() == 664);

  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;
  const ExecutionPlan p = plan(circuit, opts, 1);
  REQUIRE(p.stages.size() == 3);
  CHECK(p.stages[0].inner == std::vector<std::uint32_t>({2}));
  CHECK(p.stages[1].inner == std::vector<std::uint32_t>({3}));
  CHECK(p.stages[1].first_op == 601);
  CHECK(p.stages[1].last_op == 633);
  CHECK(p.stages[2].inner == std::vector<std::uint32_t>({4}));

  TrafficCache quotes(circuit);
  const auto cached_masks = quotes.stage_masks(circuit, p);
  const auto reference_masks = compqsim::pauli_orbit::stage_masks(circuit, p);
  REQUIRE(cached_masks.size() == reference_masks.size());
  for (std::size_t i = 0; i < cached_masks.size(); ++i) {
    CHECK(cached_masks[i].flip == reference_masks[i].flip);
    CHECK(cached_masks[i].parity == reference_masks[i].parity);
    CHECK(cached_masks[i].phase == reference_masks[i].phase);
    CHECK(cached_masks[i].known == reference_masks[i].known);
  }

  for (std::size_t at :
       {std::size_t{0}, std::size_t{63}, std::size_t{64}, std::size_t{255}, std::size_t{256},
        std::size_t{400}, std::size_t{650}}) {
    Support reference(static_cast<unsigned>(circuit.num_qubits));
    for (std::size_t i = 0; i < at; ++i) reference.apply(circuit.ops[i]);
    const Support cached = quotes.support_at(circuit, at);
    const auto cached_shape = cached.shape(p.layout.block_qubits);
    const auto reference_shape = reference.shape(p.layout.block_qubits);
    CHECK(cached_shape.block_bits == reference_shape.block_bits);
    CHECK(cached_shape.within_bits == reference_shape.within_bits);
    CHECK(cached_shape.real == reference_shape.real);
    CHECK(cached_shape.constant == reference_shape.constant);
    CHECK(cached_shape.log_mean == reference_shape.log_mean);
    CHECK(cached_shape.log_variance == reference_shape.log_variance);
    for (const std::uint64_t hidden :
         std::vector<std::uint64_t>{std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
                                    std::uint64_t{3},
                                    (std::uint64_t{1} << 2) | (std::uint64_t{1} << 3) |
                                        (std::uint64_t{1} << 5),
                                    (std::uint64_t{1} << 8) - 1}) {
      unsigned cached_total = 0;
      unsigned reference_total = 0;
      CHECK(cached.projected_bits(hidden, &cached_total) ==
            reference.projected_bits(hidden, &reference_total));
      CHECK(cached_total == reference_total);
    }
  }

#if COMPQSIM_TESTS_HAS_HIP
  // The shared stage [601, 633) selects on qubit 5. In p the preceding
  // inner mask is {2}; inserting an empty inner-{5} stage before it makes
  // plan_b's preceding mask {2, 5}, so the quote for that stage must not
  // be reused across the two plans.
  ExecutionPlan plan_b = p;
  Stage preceding;
  preceding.first_op = p.stages[1].first_op;
  preceding.last_op = p.stages[1].first_op;
  preceding.inner = {5};
  plan_b.stages.insert(plan_b.stages.begin() + 1, preceding);
  REQUIRE(plan_b.stages.size() == 4);
  CHECK(plan_b.stages[2].first_op == p.stages[1].first_op);
  CHECK(plan_b.stages[2].last_op == p.stages[1].last_op);
  CHECK(plan_b.stages[2].inner == p.stages[1].inner);

  Options estimate_options = opts;
  estimate_options.fidelity_error_budget = 1e-12;
  const compqsim::NativePlanLimits limits{std::uint64_t{1} << 20, 32};
  const auto shared_a = estimate(circuit, p, limits, estimate_options, 1, quotes);
  const auto shared_b = estimate(circuit, plan_b, limits, estimate_options, 1, quotes);
  TrafficCache fresh_a_quotes(circuit);
  const auto fresh_a = estimate(circuit, p, limits, estimate_options, 1, fresh_a_quotes);
  TrafficCache fresh_b_quotes(circuit);
  const auto fresh_b = estimate(circuit, plan_b, limits, estimate_options, 1, fresh_b_quotes);

  const auto check_same = [](const Cost& actual, const Cost& expected) {
    CHECK(actual.work == expected.work);
    CHECK(actual.gate_passes == expected.gate_passes);
    CHECK(actual.movement[0] == expected.movement[0]);
    CHECK(actual.movement[1] == expected.movement[1]);
    CHECK(actual.exchange[0] == expected.exchange[0]);
    CHECK(actual.exchange[1] == expected.exchange[1]);
    CHECK(actual.workspace == expected.workspace);
  };
  check_same(shared_a, fresh_a);
  check_same(shared_b, fresh_b);

  const std::uint64_t shared_inner = std::uint64_t{1} << 3;
  CHECK(quotes.quotes.count(TrafficKey{601, 633, shared_inner, std::uint64_t{1} << 2}) == 1);
  CHECK(quotes.quotes.count(TrafficKey{601, 633, shared_inner,
                                       (std::uint64_t{1} << 2) | (std::uint64_t{1} << 5)}) == 1);
#endif
}

TEST_CASE("placement selection requires the top outer bits in prior inner",
          "[planner][hierarchical]") {
  using compqsim::ClusterTopology;
  using compqsim::PlacementMode;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };
  const std::uint64_t all = ~std::uint64_t{0};
  const std::uint64_t outer = bit(5) | bit(3) | bit(1);

  // Rank-contiguous selection is topology-independent: with all top outer
  // bits already touched it wins even without a topology.
  CHECK(compqsim::select_stage_placement(outer, all, 8, nullptr) ==
        PlacementMode::kRankContiguous);
  const auto single = std::make_shared<const ClusterTopology>(
      ClusterTopology::single_node(8));
  CHECK(compqsim::select_stage_placement(outer, all, 8, single.get()) ==
        PlacementMode::kRankContiguous);

  {  // Two nodes, 8 ranks: rank branch needs {5,3,1}, node branch only {5}.
    const auto topo = std::make_shared<const ClusterTopology>(
        ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}));
    REQUIRE(topo->multi_node());
    CHECK(compqsim::select_stage_placement(outer, 0, 8, topo.get()) == PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(3) | bit(1), 8, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(5), 8, topo.get()) ==
          PlacementMode::kNodeContiguous);
    CHECK(compqsim::select_stage_placement(outer, all, 8, topo.get()) ==
          PlacementMode::kRankContiguous);
  }
  {  // Three nodes, 6 ranks: rank branch needs 3 outer bits, node branch {5,3}.
    const auto topo = std::make_shared<const ClusterTopology>(
        ClusterTopology::from_rank_nodes({0, 0, 1, 1, 1, 2}));
    REQUIRE(topo->multi_node());
    CHECK(compqsim::select_stage_placement(outer, 0, 6, topo.get()) == PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(5), 6, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(3) | bit(1), 6, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 6, topo.get()) ==
          PlacementMode::kNodeContiguous);
    // Fewer outer bits than either branch needs can never cover the top bits.
    CHECK(compqsim::select_stage_placement(bit(5), all, 6, topo.get()) ==
          PlacementMode::kFlat);
  }
  {  // Four nodes, 8 ranks: node branch needs top two outer bits {6,4}.
    const auto topo = std::make_shared<const ClusterTopology>(
        ClusterTopology::from_rank_nodes({0, 0, 1, 1, 2, 2, 3, 3}));
    REQUIRE(topo->multi_node());
    const std::uint64_t outer4 = bit(6) | bit(4) | bit(2);
    CHECK(compqsim::select_stage_placement(outer4, bit(6), 8, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer4, bit(4) | bit(2), 8, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer4, bit(6) | bit(4), 8, topo.get()) ==
          PlacementMode::kNodeContiguous);
  }
}

TEST_CASE("moved_fractions splits intra-node and inter-node movement",
          "[planner][hierarchical]") {
  using namespace compqsim::schedule_cost;
  using compqsim::ClusterTopology;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };

  // Without a multi-node topology every fraction is the flat moved_fraction.
  const ClusterTopology single = ClusterTopology::single_node(8);
  for (const unsigned ranks : {1u, 2u, 4u, 8u}) {
    for (const std::uint64_t a :
         {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
          std::uint64_t{5}, std::uint64_t{8}, std::uint64_t{15}, std::uint64_t{16},
          std::uint64_t{31}, std::uint64_t{41}, std::uint64_t{43}}) {
      for (const std::uint64_t b :
           {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
            std::uint64_t{5}, std::uint64_t{8}, std::uint64_t{15}, std::uint64_t{16},
            std::uint64_t{31}, std::uint64_t{42}, std::uint64_t{39}}) {
        for (const bool before_hier : {false, true}) {
          for (const bool after_hier : {false, true}) {
            const auto expected = moved_fraction(a, b, ranks);
            const auto from_null =
                moved_fractions(a, b, before_hier, after_hier, ranks, nullptr);
            CHECK(from_null.intra == expected);
            CHECK(from_null.inter == 0.);
            const auto from_single =
                moved_fractions(a, b, before_hier, after_hier, ranks, &single);
            CHECK(from_single.intra == expected);
            CHECK(from_single.inter == 0.);
          }
        }
      }
    }
  }

  // Homogeneous 2x4 cluster: node bits are the top m=1 outer bit, the low
  // l=2 set bits are intra-node bits.
  const ClusterTopology topo2x4 =
      ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1});
  REQUIRE(topo2x4.multi_node());
  REQUIRE(topo2x4.homogeneous());

  {  // Only a low bit moves and the top outer bit is preserved: no inter-node
    // movement, and intra matches the flat fraction for this change.
    const std::uint64_t before = bit(5) | bit(3) | bit(0);
    const std::uint64_t after = bit(5) | bit(3) | bit(1);
    const auto moved = moved_fractions(before, after, true, true, 8, &topo2x4);
    CHECK(moved.inter == 0.);
    CHECK(moved.intra == moved_fraction(before, after, 8));
    CHECK(moved.intra == 0.5);
  }
  {  // The top node bit itself moves (5 -> 4): inter-node movement appears.
    const std::uint64_t before = bit(5) | bit(3) | bit(0);
    const std::uint64_t after = bit(4) | bit(3) | bit(0);
    const auto moved = moved_fractions(before, after, true, true, 8, &topo2x4);
    CHECK(moved.inter > 0.);
    CHECK(moved.inter == 0.5);
    CHECK(moved.intra == 0.);
  }
  {  // Flat cyclic placement charges inter-node movement for changing the
    // mid bit in [l, l+m) (bit 3 -> 2 here); hierarchical keeps it local.
    const std::uint64_t before = bit(5) | bit(3) | bit(1) | bit(0);
    const std::uint64_t after = bit(5) | bit(2) | bit(1) | bit(0);
    const auto hier = moved_fractions(before, after, true, true, 8, &topo2x4);
    CHECK(hier.inter == 0.);
    CHECK(hier.intra == 0.);
    const auto flat = moved_fractions(before, after, false, false, 8, &topo2x4);
    CHECK(flat.inter > 0.);
    CHECK(flat.inter == 0.5);
    CHECK(flat.intra == 0.);
  }
  {  // Switching hierarchical placement on/off moves 1 - 1/nodes across nodes.
    const auto moved =
        moved_fractions(bit(5) | bit(3), bit(5) | bit(2), true, false, 8, &topo2x4);
    CHECK(moved.inter == 0.5);
    CHECK(moved.intra == 0.375);
  }
}

#if COMPQSIM_TESTS_HAS_HIP
TEST_CASE("hierarchical topology charges less exchange when the top node bit is invariant",
          "[planner][hierarchical]") {
  using compqsim::ClusterTopology;
  const auto topo = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}));
  REQUIRE(topo->multi_node());
  compqsim::NativePlanLimits limits{std::uint64_t{1} << 20, 32};
  limits.topology = topo;
  limits.exchange_multiplier = 1.;
  limits.inter_node_exchange_multiplier = 4.;

  // b=2 over 8 qubits; stage 0 touches bit 7 and stage 1 (inner {2}) is
  // hierarchical with top outer bit 7. Stage 2 keeps that top bit (inner
  // {3}) in one plan and drops it (inner {7}) in the other; both plans
  // share every earlier stage, circuit prefix and stage-1 packet.
  const Circuit circuit = CircuitBuilder(8).h(0).h(0).h(0).build();
  Options options;
  options.fidelity_error_budget = 0.;  // exact/Raw pricing path
  const auto make_plan = [](std::vector<std::uint32_t> last_inner) {
    ExecutionPlan p;
    p.layout = compqsim::StateLayout(8, 2);
    p.stages.resize(3);
    p.stages[0].first_op = 0;
    p.stages[0].last_op = 1;
    p.stages[0].inner = {7};
    p.stages[1].first_op = 1;
    p.stages[1].last_op = 2;
    p.stages[1].inner = {2};
    p.stages[2].first_op = 2;
    p.stages[2].last_op = 3;
    p.stages[2].inner = std::move(last_inner);
    return p;
  };

  compqsim::schedule_cost::TrafficCache quotes_invariant(circuit);
  const auto invariant = compqsim::schedule_cost::estimate(
      circuit, make_plan({3}), limits, options, 8, quotes_invariant);
  compqsim::schedule_cost::TrafficCache quotes_migrating(circuit);
  const auto migrating = compqsim::schedule_cost::estimate(
      circuit, make_plan({7}), limits, options, 8, quotes_migrating);

  const double exchange_invariant = invariant.exchange[0] + invariant.exchange[1];
  const double exchange_migrating = migrating.exchange[0] + migrating.exchange[1];
  REQUIRE(std::isfinite(exchange_invariant));
  REQUIRE(std::isfinite(exchange_migrating));
  CHECK(exchange_migrating > 0.);
  CHECK(exchange_invariant < exchange_migrating);
}
#endif

TEST_CASE("select_stage_placement chooses rank- then node-contiguous by covered top bits",
          "[planner][placement]") {
  using compqsim::ClusterTopology;
  using compqsim::PlacementMode;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };
  const std::uint64_t all = ~std::uint64_t{0};
  const std::uint64_t outer = bit(5) | bit(3) | bit(1);

  // Single rank: always flat.
  CHECK(compqsim::select_stage_placement(outer, all, 1, nullptr) == PlacementMode::kFlat);

  // Single node, four ranks: r_bits = 2, so only the top two outer bits
  // (5 and 3) in the prior inner mask can select rank-contiguous placement.
  CHECK(compqsim::select_stage_placement(outer, 0, 4, nullptr) == PlacementMode::kFlat);
  CHECK(compqsim::select_stage_placement(outer, bit(5), 4, nullptr) == PlacementMode::kFlat);
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 4, nullptr) ==
        PlacementMode::kRankContiguous);
  CHECK(compqsim::select_stage_placement(outer, all, 4, nullptr) ==
        PlacementMode::kRankContiguous);
  const auto single = std::make_shared<const ClusterTopology>(
      ClusterTopology::single_node(4));
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 4, single.get()) ==
        PlacementMode::kRankContiguous);

  // Multi-node 2x4: m_bits = 1 selects node-contiguous, r_bits = 3 selects
  // rank-contiguous.
  const auto topo = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}));
  REQUIRE(topo->multi_node());
  CHECK(compqsim::select_stage_placement(outer, 0, 8, topo.get()) == PlacementMode::kFlat);
  CHECK(compqsim::select_stage_placement(outer, bit(5), 8, topo.get()) ==
        PlacementMode::kNodeContiguous);
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 8, topo.get()) ==
        PlacementMode::kNodeContiguous);
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3) | bit(1), 8, topo.get()) ==
        PlacementMode::kRankContiguous);
  CHECK(compqsim::select_stage_placement(outer, all, 8, topo.get()) ==
        PlacementMode::kRankContiguous);
}

TEST_CASE("moved_fractions placement overload prices rank-contiguous locality",
          "[planner][placement]") {
  using namespace compqsim::schedule_cost;
  using compqsim::ClusterTopology;
  using compqsim::PlacementMode;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };
  const PlacementMode rank_contiguous = PlacementMode::kRankContiguous;

  {  // Single node, R = 4: the top two outer bits alone decide movement.
    const ClusterTopology single = ClusterTopology::single_node(4);
    const std::uint64_t before = bit(5) | bit(4) | bit(2) | bit(0);
    const std::uint64_t same_top = bit(5) | bit(4) | bit(3) | bit(1);
    const std::uint64_t one_top_changed = bit(5) | bit(3) | bit(2) | bit(0);
    for (const ClusterTopology* topology :
         {static_cast<const ClusterTopology*>(nullptr), &single}) {
      const auto kept = moved_fractions(before, same_top, rank_contiguous,
                                        rank_contiguous, 4, topology);
      CHECK(kept.intra == 0.);
      CHECK(kept.inter == 0.);
      const auto changed = moved_fractions(before, one_top_changed, rank_contiguous,
                                           rank_contiguous, 4, topology);
      CHECK(changed.intra == 0.5);
      CHECK(changed.inter == 0.);
    }
  }

  {  // Multi-node 2x4, R = 8: the top bit is the node bit and the next two
    // outer bits are the local rank bits.
    const ClusterTopology topo2x4 =
        ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1});
    REQUIRE(topo2x4.multi_node());
    REQUIRE(topo2x4.homogeneous());
    const std::uint64_t before = bit(5) | bit(4) | bit(3) | bit(0);
    const std::uint64_t same_top3 = bit(5) | bit(4) | bit(3) | bit(1);
    const std::uint64_t same_top1 = bit(5) | bit(2) | bit(1) | bit(0);
    const std::uint64_t top_changed = bit(4) | bit(3) | bit(0);

    const auto kept = moved_fractions(before, same_top3, rank_contiguous,
                                      rank_contiguous, 8, &topo2x4);
    CHECK(kept.intra == 0.);
    CHECK(kept.inter == 0.);

    const auto local_only = moved_fractions(before, same_top1, rank_contiguous,
                                            rank_contiguous, 8, &topo2x4);
    CHECK(local_only.inter == 0.);
    CHECK(local_only.intra > 0.);

    const auto moved_node = moved_fractions(before, top_changed, rank_contiguous,
                                            rank_contiguous, 8, &topo2x4);
    CHECK(moved_node.inter > 0.);

    // kNodeContiguous <-> kRankContiguous on same node (d_node == 0) prices
    // intra-node reshuffle by 1 - 1/per_node (0.75), not 1 - 1/ranks (0.875).
    const auto mode_switch_same_node = moved_fractions(
        before, before, PlacementMode::kNodeContiguous, rank_contiguous, 8, &topo2x4);
    CHECK(mode_switch_same_node.inter == 0.);
    CHECK(std::abs(mode_switch_same_node.intra - 0.75) < 1e-12);
  }

  {  // Non-power-of-two multi-node 2x3 (R = 6): switching kNodeContiguous <->
    // kRankContiguous with identical outer mask moves intra-node (not 0), and
    // low-bit changes under kRankContiguous cross rank boundaries (not 0).
    const ClusterTopology topo2x3 =
        ClusterTopology::from_rank_nodes({0, 0, 0, 1, 1, 1});
    REQUIRE(topo2x3.multi_node());
    REQUIRE(topo2x3.homogeneous());
    const std::uint64_t before = bit(5) | bit(4) | bit(3) | bit(0);
    const std::uint64_t low_flip = bit(5) | bit(4) | bit(3) | bit(1);
    const auto switch_same_mask = moved_fractions(
        before, before, PlacementMode::kNodeContiguous, rank_contiguous, 6, &topo2x3);
    CHECK(switch_same_mask.inter == 0.);
    CHECK(std::abs(switch_same_mask.intra - (2.0 / 3.0)) < 1e-12);

    const auto rc_low_flip = moved_fractions(
        before, low_flip, rank_contiguous, rank_contiguous, 6, &topo2x3);
    CHECK(rc_low_flip.intra + rc_low_flip.inter > 0.);
  }
}

TEST_CASE("plan narrows below kDefaultGroupQubits when wider cuts are infeasible",
          "[planner]") {
  // Regression (C7B, CPU-only): when 22q is infeasible (+inf), plan() must keep
  // shrinking cap below kDefaultGroupQubits (22) down toward minimum.
  compqsim::CircuitBuilder cb(24);
  for (std::uint32_t q = 0; q < 24; ++q) cb.h(q);
  const auto circuit = cb.build();
  compqsim::Options opts;
  opts.block_qubits = 16;
  opts.group_qubits = 0;
  const auto p = compqsim::plan(
      circuit, opts, 1,
      [](const compqsim::ExecutionPlan& candidate) -> double {
        unsigned peak = candidate.config.block_qubits;
        for (const auto& s : candidate.stages) {
          peak = std::max<unsigned>(
              peak, candidate.config.block_qubits + static_cast<unsigned>(s.inner.size()));
        }
        return peak >= compqsim::kDefaultGroupQubits
                   ? std::numeric_limits<double>::infinity()
                   : static_cast<double>(candidate.stages.size());
      },
      22);
  REQUIRE_FALSE(p.stages.empty());
  unsigned peak = p.config.block_qubits;
  for (const auto& s : p.stages) {
    peak = std::max<unsigned>(peak, p.config.block_qubits + static_cast<unsigned>(s.inner.size()));
  }
  CHECK(peak < compqsim::kDefaultGroupQubits);

  // ClusterTopology::valid rejects non-strictly-increasing offsets and bad bijections.
  compqsim::ClusterTopology bad_offsets = compqsim::ClusterTopology::from_rank_nodes({0, 1});
  bad_offsets.node_offsets = {0, 0, 2};
  CHECK_FALSE(bad_offsets.valid());

  compqsim::ClusterTopology bad_map = compqsim::ClusterTopology::single_node(2);
  bad_map.slot_to_rank = {0, 0};
  CHECK_FALSE(bad_map.valid());
}

#if COMPQSIM_TESTS_HAS_HIP
TEST_CASE("Balanced workspace planning can trade one extra stage for smaller banks",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 30;
  CircuitBuilder cb(n);
  for (unsigned q = 0; q < n; ++q) cb.ry(.21 + .01 * q, q);
  for (unsigned q = 1; q < n; ++q) cb.cnot(q - 1, q);
  for (unsigned q = 0; q < n; ++q) cb.ry(.37 - .01 * q, q);
  const auto c = cb.build();
  Options options;
  options.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 3156, 56};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::single_node(1));
  auto sel = select_native_layout(c, options, 1, limits);
  consider_layers(c, options, 1, limits, sel);
  auto& p = sel.plan;
  auto& revised = sel.reordered;
  REQUIRE(p.stages.size() == 2);
  const auto peak = compqsim::workspace_shape(p).qubits;
  const auto storage = scratch_units(p);
  SECTION("An explicit width preserves the requested geometry") {
    options.group_qubits = peak;
    consider_balanced_cut(c, options, 1, limits, sel);
    CHECK(p.stages.size() == 2);
    CHECK(compqsim::workspace_shape(p).qubits == peak);
  }
  SECTION("Automatic search keeps complete coverage in a narrower plan") {
    consider_balanced_cut(c, options, 1, limits, sel);
    REQUIRE(revised.has_value());
    validate_plan_for_execute(p, p.layout, options);
    validate_plan_against_circuit(*revised, p);
    CHECK(p.stages.size() == 3);
    CHECK(scratch_units(p) < storage);
    CHECK(p.layout.block_qubits == 16);
    CHECK(compqsim::workspace_shape(p).qubits < peak);
    REQUIRE(p.source_indices.size() == c.ops.size());
    auto indices = p.source_indices;
    std::sort(indices.begin(), indices.end());
    for (std::size_t i = 0; i < indices.size(); ++i) CHECK(indices[i] == i);
  }
}

TEST_CASE("Distributed beam search can widen one bit to reach a balanced cut",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 34;
  CircuitBuilder cb(n);
  std::vector<std::uint32_t> wires;
  for (unsigned q = 0; q < n; ++q) wires.push_back(q);
  for (unsigned q = 0; q < n - 1; ++q) cb.h(q);
  cb.x(n - 1).h(n - 1).barrier(wires);
  for (unsigned q = 0; q < n; ++q) cb.h(q);
  cb.x(n - 1);
  const auto c = cb.build();

  Options options;
  options.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 3156, 56};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));
  auto sel = select_native_layout(c, options, 8, limits);
  auto& p = sel.plan;
  // The initial peak is one bit below the balanced split of 18 high bits.
  REQUIRE(compqsim::workspace_shape(p).qubits == 24);
  REQUIRE(p.stages.size() == 5);
  consider_layers(c, options, 8, limits, sel);
  CHECK(compqsim::workspace_shape(p).qubits == 25);
  CHECK(p.stages.size() == 3);
  validate_plan_for_execute(p, p.layout, options);
  validate_plan_against_circuit(sel.effective_circuit(c), p);
}

TEST_CASE("Distributed layer planning can extend a promising frontier within the rank cap",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 32;
  constexpr int ranks = 8;
  CircuitBuilder cb(n);
  for (unsigned layer = 0; layer <= 6; ++layer) {
    for (unsigned q = 0; q < n; ++q) cb.ry(.2, q).rz(.31, q);
    if (layer < 6)
      for (unsigned q = n - 1; q; --q) cb.cnot(q - 1, q);
  }
  const auto circuit = cb.build();
  Options opts;
  opts.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));

  auto sel = select_native_layout(circuit, opts, ranks, limits);
  auto& p = sel.plan;
  const auto peak = compqsim::workspace_shape(p).qubits;
  REQUIRE(p.stages.size() >= 4);
  consider_layers(circuit, opts, ranks, limits, sel);
  REQUIRE(sel.reordered.has_value());
  validate_plan_against_circuit(sel.effective_circuit(circuit), p);
  CHECK(p.stages.size() <= 3);
  CHECK(compqsim::workspace_shape(p).qubits <= peak + 2);
  CHECK(compqsim::workspace_shape(p).qubits <= n - 3);
  CHECK(compqsim::workspace_shape(p).qubits <= limits.group_cap());

  // An explicit width must bypass the entire automatic search.
  opts.group_qubits = peak;
  auto fixed_sel = select_native_layout(circuit, opts, ranks, limits);
  const auto count = fixed_sel.plan.stages.size();
  consider_layers(circuit, opts, ranks, limits, fixed_sel);
  CHECK_FALSE(fixed_sel.reordered.has_value());
  CHECK(fixed_sel.plan.stages.size() == count);
}

TEST_CASE("first-touch planning narrows the last stage of a paired ring",
          "[planner][schedule-cost][hierarchical]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 27;
  constexpr int ranks = 8;
  CircuitBuilder cb(n);
  for (unsigned q = 0; q < n; ++q) cb.h(q);
  for (unsigned layer = 0; layer < 2; ++layer) {
    for (unsigned q = 0; q < n; ++q) {
      const auto target = (q + n - 1) % n;
      cb.cnot(q, target).rz(.2, target).cnot(q, target);
    }
    for (unsigned q = 0; q < n; ++q) cb.rx(.3, q);
  }
  const auto circuit = cb.build();
  Options opts;
  opts.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));

  // Stop immediately before the first-touch search to isolate its effect.
  auto base_sel = select_native_layout(circuit, opts, ranks, limits);
  consider_layers(circuit, opts, ranks, limits, base_sel);
  consider_pairable_width(circuit, opts, ranks, limits, base_sel);
  const auto best_sel = select_native(circuit, opts, ranks, limits);
  const auto& base = base_sel.plan;
  const auto& best = best_sel.plan;
  REQUIRE(base_sel.reordered.has_value());
  REQUIRE(best_sel.reordered.has_value());
  validate_plan_against_circuit(best_sel.effective_circuit(circuit), best);
  validate_plan_for_execute(best, best.layout, opts);
  // Charging the payload evenly over both visits misses this cut.
  // The last boundary moves, but the already reordered gates stay intact.
  REQUIRE_FALSE(base.stages.empty());
  REQUIRE(best.stages.size() == base.stages.size());
  CHECK(best.stages.back().inner.size() < base.stages.back().inner.size());
  CHECK(best.source_indices == base.source_indices);
  CHECK(compqsim::test::circuits_exactly_equal(*base_sel.reordered, *best_sel.reordered));
  TrafficCache prev_cache(*base_sel.reordered), next_cache(*best_sel.reordered);
  const auto prev = estimate(*base_sel.reordered, base, limits, opts, ranks, prev_cache, true);
  const auto now = estimate(*best_sel.reordered, best, limits, opts, ranks, next_cache, true);
  CHECK(now.remote[1] <= prev.remote[1]);
  for (unsigned k : {0u, 1u}) CHECK(now.movement[k] <= prev.movement[k]);

  // The same profitable rewrite must stay disabled under a caller's quota.
  opts.window_host_budget_mb = 65536;
  auto keep_sel = base_sel;
  consider_first_touch(circuit, opts, ranks, limits, keep_sel);
  REQUIRE(keep_sel.plan.stages.size() == base.stages.size());
  CHECK(keep_sel.plan.stages.back().first_op == base.stages.back().first_op);
}

TEST_CASE("schedule_cost::select handles wide native blocks and tight device budgets",
          "[planner][schedule-cost]") {
  using namespace compqsim::schedule_cost;
  {  // Regression (C7A): wide native b=26, n=28, automatic group_qubits=0 with H(27)
    // must not throw before reaching wide cuts up to ceiling=28.
    compqsim::CircuitBuilder cb(28);
    cb.h(27);
    const auto circuit = cb.build();
    compqsim::Options opts;
    opts.codec = "native";
    opts.block_qubits = 26;
    opts.group_qubits = 0;
    compqsim::NativePlanLimits limits{std::uint64_t{32} << 30, 1024};  // ceiling = 28
    const auto p = select(circuit, opts, 1, limits);
    CHECK(p.config.block_qubits == 26);
    CHECK(p.config.group_qubits >= 27);
    CHECK(p.stages.size() == 1);
  }

  {  // Regression (C7B): tight device budget where 22q workspace (32 MiB) cannot fit
    // must narrow below kDefaultGroupQubits (22) to find a feasible plan.
    compqsim::CircuitBuilder cb(24);
    for (std::uint32_t q = 0; q < 24; ++q) cb.h(q);
    const auto circuit = cb.build();
    compqsim::Options opts;
    opts.codec = "native";
    opts.block_qubits = 16;
    opts.group_qubits = 0;
    compqsim::NativePlanLimits limits{std::uint64_t{20} << 20, 1024};  // 20 MiB: fits 20q, rejects 22q
    const auto p = select(circuit, opts, 1, limits);
    REQUIRE_FALSE(p.stages.empty());
    unsigned peak = p.config.block_qubits;
    for (const auto& s : p.stages) {
      peak = std::max<unsigned>(peak, p.config.block_qubits + static_cast<unsigned>(s.inner.size()));
    }
    CHECK(peak < compqsim::kDefaultGroupQubits);
  }
}

TEST_CASE("schedule_cost::select single-layer execution-priced narrow search",
          "[planner][schedule-cost][hierarchical]") {
  using compqsim::ClusterTopology;
  using namespace compqsim::schedule_cost;

  // 32-qubit circuit (b=16) with a heavy sparse prefix on 9 high qubits 16..24
  // before initializing 25..31, followed by 2 sweeps over 16..31 (48 high-qubit
  // touches total). At 2N x 8 (ranks=16), auto-plan at cap=28 packs into 4
  // single-window stages (groups=16 <= ranks=16) and prunes 6-stage plans;
  // probing actual_peak - 1 = 27 admits a 6-stage multi-window plan with
  // strictly lower execution price.
  CircuitBuilder cb(32);
  for (std::uint32_t q = 0; q < 16; ++q) cb.h(q);
  // Block 0 (12 high qubits 16..27): heavy sparse prefix on 16..23 before
  // touching 24..27, then touch 16..27 twice so width=27 cannot pack into 1 stage.
  for (std::uint32_t q = 16; q < 24; ++q) cb.h(q);
  for (int rep = 0; rep < 30; ++rep) {
    for (std::uint32_t q = 16; q < 23; ++q) {
      cb.cnot(q, q + 1).rz(0.35, q + 1).cnot(q, q + 1);
    }
    for (std::uint32_t q = 16; q < 24; ++q) cb.rx(0.41, q);
  }
  for (std::uint32_t q = 24; q < 28; ++q) cb.h(q);
  for (std::uint32_t q = 16; q < 28; ++q) cb.rx(0.21, q);

  // Block 1 (12 high qubits 20..31): touched twice -> 1 stage at 28, 2 at 27.
  for (std::uint32_t q = 28; q < 32; ++q) cb.h(q);
  for (std::uint32_t q = 20; q < 32; ++q) cb.rx(0.23, q);
  for (std::uint32_t q = 20; q < 32; ++q) cb.rx(0.25, q);

  // Block 2 (12 high qubits 16..27): touched twice -> 1 stage at 28, 2 at 27.
  for (std::uint32_t q = 16; q < 28; ++q) cb.rx(0.27, q);
  for (std::uint32_t q = 16; q < 28; ++q) cb.rx(0.29, q);

  // Block 3 (12 high qubits 20..31): 1 stage at 28.
  for (std::uint32_t q = 20; q < 32; ++q) cb.rx(0.31, q);
  const Circuit circuit = cb.build();

  Options opts;
  opts.codec = "native";
  opts.block_qubits = 16;
  opts.group_qubits = 0;
  opts.fidelity_error_budget = 1e-3;

  const auto topo_2n = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes(
          {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}));
  const auto topo_1n = std::make_shared<const ClusterTopology>(
      ClusterTopology::single_node(16));

  compqsim::NativePlanLimits limits_2n{std::uint64_t{60} << 30, 32};
  limits_2n.topology = topo_2n;
  compqsim::NativePlanLimits limits_1n{std::uint64_t{60} << 30, 32};
  limits_1n.topology = topo_1n;

  const auto peak_width = [](const ExecutionPlan& p) {
    unsigned peak = p.config.block_qubits;
    for (const auto& s : p.stages) {
      peak = std::max<unsigned>(
          peak, p.config.block_qubits + static_cast<unsigned>(s.inner.size()));
    }
    return peak;
  };

  // (1) Explicit group_qubits=28 must NOT trigger the narrow branch.
  Options forced_opts = opts;
  forced_opts.group_qubits = 28;
  const auto forced_2n = select(circuit, forced_opts, 16, limits_2n);
  REQUIRE_FALSE(forced_2n.stages.empty());
  CHECK(peak_width(forced_2n) == 28);

  // (2) 2N multi-node auto-plan triggers the narrow branch and selects a
  // narrower multi-stage plan with strictly lower execution price.
  const auto auto_2n = select(circuit, opts, 16, limits_2n);
  REQUIRE_FALSE(auto_2n.stages.empty());
  CHECK(peak_width(auto_2n) < peak_width(forced_2n));
  CHECK(auto_2n.stages.size() > forced_2n.stages.size());
  {
    TrafficCache q_cur(circuit), q_alt(circuit);
    const auto cur_cost = estimate(circuit, forced_2n, limits_2n, opts, 16, q_cur);
    const auto alt_cost = estimate(circuit, auto_2n, limits_2n, opts, 16, q_alt);
    CHECK(price(alt_cost) < price(cur_cost));
  }

  // (3) 1N single-node topology uses the same unified single-layer search and
  // must achieve execution price <= the explicit cap=28 baseline.
  const auto forced_1n = select(circuit, forced_opts, 16, limits_1n);
  const auto auto_1n = select(circuit, opts, 16, limits_1n);
  REQUIRE_FALSE(auto_1n.stages.empty());
  {
    TrafficCache q_f1(circuit), q_a1(circuit);
    const auto f1_cost = estimate(circuit, forced_1n, limits_1n, opts, 16, q_f1);
    const auto a1_cost = estimate(circuit, auto_1n, limits_1n, opts, 16, q_a1);
    CHECK(price(a1_cost) <= price(f1_cost) + 1e-6);
  }

  // (4) Guard: actual_peak == min_gate_width with single-window exchange
  // must safely skip the narrow probe without throwing or underflowing.
  {
    CircuitBuilder cb_min(26);
    cb_min.cnot(22, 23).h(23).cnot(24, 25).h(25);
    const Circuit c_min = cb_min.build();
    Options min_opts;
    min_opts.codec = "native";
    min_opts.block_qubits = 22;
    min_opts.group_qubits = 0;
    // group_cap() == 24 (200 MiB -> cap 24), while each CNOT/H touches only 1
    // high mixing qubit (min_gate_width == 23). This yields 2 stages of width
    // 23 == min_gate_width with groups = 8 <= ranks = 16.
    compqsim::NativePlanLimits tight_2n{std::uint64_t{200} << 20, 32};
    tight_2n.topology = topo_2n;
    REQUIRE(tight_2n.group_cap() == 24);
    const auto p_min = select(c_min, min_opts, 16, tight_2n);
    REQUIRE(p_min.stages.size() == 2);
    CHECK(peak_width(p_min) == 23);
  }
}
#endif

TEST_CASE("Parity orientation preserves P and RZ phases and respects closed runs",
          "[planner][parity-orientation]") {
  using compqsim::orient_parity_phases;
  for (bool rz : {false, true}) {
    CircuitBuilder cb(4, 1);
    cb.cnot(0, 3);
    if (rz) cb.rz(.73, 3);
    else cb.p(-.51, 3);
    cb.cnot(0, 3).barrier({0, 3}).measure(3, 0);
    auto c = cb.build();
    c.global_phase = .32;
    auto alt = orient_parity_phases(c, 2);
    REQUIRE(alt);
    CHECK(alt->global_phase == c.global_phase);
    CHECK(alt->readout.at(0).qubit == 3);
    CHECK(alt->barriers.at(0).before_op_index == 3);
    CHECK(alt->ops.at(0).qubits.at(1) == 0);
    CHECK(c.ops.at(0).qubits.at(1) == 3);
    for (unsigned bits = 0; bits < 16; ++bits) {
      unsigned state = bits;
      std::complex<double> phase{1., 0.};
      for (const auto& op : alt->ops) {
        const auto bit = (state >> op.qubits.at(0)) & 1u;
        if (op.type == GateType::CX) state ^= bit << op.qubits.at(1);
        else phase *= bit ? compqsim::diagonal_factor_hi(op) : compqsim::diagonal_factor_lo(op);
      }
      const auto parity = (bits ^ (bits >> 3)) & 1u;
      const double angle = rz ? .73 * (double(parity) - .5) : -.51 * parity;
      CHECK(state == bits);
      CHECK(std::abs(phase - std::polar(1., angle)) < 1.e-14);
    }
  }
  const auto fence = CircuitBuilder(4).cnot(0, 3).barrier({3}).p(.3, 3).cnot(0, 3).build();
  const auto wrong = CircuitBuilder(4).cnot(0, 3).p(.3, 0).cnot(0, 3).build();
  const auto open = CircuitBuilder(4).cnot(0, 3).rz(.3, 3).cnot(1, 3).build();
  const auto mixed = CircuitBuilder(4).cnot(0, 3).rx(.3, 3).cnot(0, 3).build();
  const auto local = CircuitBuilder(4).cnot(3, 0).p(.3, 0).cnot(3, 0).build();
  for (const auto* c : {&fence, &wrong, &open, &mixed, &local})
    CHECK_FALSE(orient_parity_phases(*c, 2));
}

TEST_CASE("Parity orientation requires fewer stages and savings without extra traffic or scratch",
          "[planner][parity-orientation]") {
  using namespace compqsim::schedule_cost;
  ExecutionPlan base;
  base.layout = compqsim::StateLayout(32, 16);
  base.config.workspace = compqsim::WorkspaceMode::kSingle;
  base.stages.resize(2);
  base.stages[0].inner.resize(8);
  auto trial = base;
  Cost before, after;
  before.work = 100.;
  after.work = 80.;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  trial.stages.pop_back();
  CHECK(prefer_orientation(trial, after, base, before));
  after.work = 97.;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  after.work = 80.;
  after.movement[0] = .01;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  after.movement[0] = 0.;
  after.exchange[1] = .01;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  after.exchange[1] = 0.;
  trial.config.workspace = compqsim::WorkspaceMode::kPipeline;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  trial.stages[0].inner.resize(7);
  CHECK(prefer_orientation(trial, after, base, before));
}

TEST_CASE("Wide block search respects fixed geometry, codec and budgets",
          "[planner][block-choice]") {
  using namespace compqsim;
  using namespace compqsim::schedule_cost;
  Options o;
  ExecutionPlan p;
  p.layout = StateLayout(36, 16);
  p.config.alias_mode = AliasMode::kOff;
  p.stages.resize(2);
  for (int ranks : {1, 2, 4, 8, 64}) CHECK(allow_block_search(o, ranks, p));
  for (int ranks : {-2, 0, 3, 6}) CHECK_FALSE(allow_block_search(o, ranks, p));
  SECTION("explicit block") { o.block_qubits = 16; }
  SECTION("explicit workspace") { o.group_qubits = 25; }
  SECTION("bounded host") { o.host_memory_budget_mb = 4096; }
  SECTION("bounded window") { o.window_host_budget_mb = 128; }
  SECTION("planar") { o.fidelity_layout = FidelityLayout::kPlanar; }
  SECTION("exact") { o.fidelity_error_budget = 0.; }
  SECTION("raw") { o.codec = "raw"; }
  SECTION("alias") { p.config.alias_mode = AliasMode::kWithinGroupOnly; }
  SECTION("small directory") { p.layout = StateLayout(35, 16); }
  SECTION("single stage") { p.stages.resize(1); }
  CHECK_FALSE(allow_block_search(o, 8, p));
}

TEST_CASE("A coarser cut must save work without moving it into traffic",
          "[planner][block-choice]") {
  using namespace compqsim::schedule_cost;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  Cost next{}, base{};
  REQUIRE(cheaper_block(next, 90.0, base, 100.0));  // exactly 10% cheaper
  REQUIRE_FALSE(cheaper_block(next, 91.0, base, 100.0));
  for (double v : {0.0, -1.0, nan, inf})
    REQUIRE_FALSE(cheaper_block(next, v, base, 100.0));
  for (double o : {0.0, -100.0, nan, inf})
    REQUIRE_FALSE(cheaper_block(next, 80.0, base, o));
  SECTION("traffic and gate passes do not increase") {
    Cost n{}, b{};
    n.movement[1] = 1.0;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n = Cost{};
    n.exchange[0] = 1.0;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n = Cost{};
    n.remote[1] = 1.0;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n = Cost{};
    n.remote[0] = nan;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    b.gate_passes = 2;
    n = Cost{};
    n.gate_passes = 3;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n.gate_passes = 2;
    b.remote = {2.0, 3.0};
    n.remote = {2.0, 1.0};
    REQUIRE(cheaper_block(n, 80.0, b, 100.0));
  }
}

TEST_CASE("Projected work counts input support at each stage cut",
          "[planner][block-choice]") {
  using compqsim::schedule_cost::active_state_passes;
  ExecutionPlan p;
  p.layout = compqsim::StateLayout(36, 16);
  p.stages.resize(2);
  p.stages[0].inner = {31};
  p.stages[1].first_op = 1;
  p.stages[1].inner = {30};
  const auto c = CircuitBuilder(36).h(31).build();
  // First group from |0>, then two groups when q31 is outside the workspace.
  const double one_group = std::ldexp(1., -19);
  CHECK(active_state_passes(c, p) == 3 * one_group);
  p.stages[1].inner = {31};
  CHECK(active_state_passes(c, p) == 2 * one_group);
}

TEST_CASE("Balanced cuts must earn their extra stage without shifting work to the network",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  Cost base{};
  base.exchange = {2., 2.};
  auto next = base;
  CHECK(prefer_balanced(next, 95., base, 100.));
  CHECK_FALSE(prefer_balanced(next, 95.000001, base, 100.));
  CHECK_FALSE(prefer_balanced(next, 0., base, 100.));
  CHECK_FALSE(prefer_balanced(next, nan, base, 100.));
  CHECK_FALSE(prefer_balanced(next, 90., base, nan));
  CHECK_FALSE(prefer_balanced(next, 90., base, inf));
  CHECK_FALSE(prefer_balanced(next, inf, base, inf));
  next.exchange = {3., 1.};
  CHECK(prefer_balanced(next, 90., base, 100.));
  next.exchange = {1., 3.};
  CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
  next.exchange = {4., 1.};
  CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
  for (unsigned i : {0u, 1u}) {
    next = base;
    next.movement[i] = 1.;
    CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
    next = base;
    next.remote[i] = 1.;
    CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
    next = base;
    next.exchange[i] = nan;
    CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
  }
  next = base;
  next.gate_passes = 1.;
  CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
}

TEST_CASE("TrafficCache lifecycle enforces immutable circuit binding and rebuild",
          "[planner][traffic-cache-lifecycle]") {
  using namespace compqsim::schedule_cost;
  static_assert(!std::is_default_constructible_v<TrafficCache>);
  static_assert(!std::is_constructible_v<TrafficCache, compqsim::Circuit&&>);
  static_assert(!std::is_copy_constructible_v<TrafficCache>);
  static_assert(!std::is_copy_assignable_v<TrafficCache>);
  static_assert(!std::is_move_constructible_v<TrafficCache>);
  static_assert(!std::is_move_assignable_v<TrafficCache>);

  compqsim::CircuitBuilder b1(8);
  for (std::uint32_t q = 0; q < 8; ++q) b1.h(q);
  for (int r = 0; r < 12; ++r) {
    for (std::uint32_t q = 0; q + 1 < 8; ++q) b1.cnot(q, q + 1);
    b1.rx(0.25, static_cast<std::uint32_t>(r % 8));
  }
  const compqsim::Circuit c1 = b1.build();
  const compqsim::Circuit c2 = c1;  // 独立实例(即使门序列等价也不允许跨实例混用)

  compqsim::Options opt;
  opt.block_qubits = 4;
  opt.group_qubits = 6;
  const auto p_a = compqsim::plan(c1, opt, 2);
  opt.group_qubits = 5;
  const auto p_b = compqsim::plan(c1, opt, 2);

  // 同一不可变电路的不同切分复用 mask_checkpoints / support_checkpoints。
  TrafficCache cache(c1);
  CHECK(cache.bound_to(c1));
  CHECK_FALSE(cache.bound_to(c2));
  const auto masks_a = cache.stage_masks(c1, p_a);
  const auto sup_mid = cache.support_at(c1, c1.ops.size() / 2);
  const std::size_t mask_cps = cache.mask_checkpoints.size();
  const std::size_t sup_cps = cache.support_checkpoints.size();
  REQUIRE(mask_cps > 1);
  REQUIRE(sup_cps > 1);
  const auto* mask_data = cache.mask_checkpoints.data();
  const auto* sup_data = cache.support_checkpoints.data();

  const auto masks_b = cache.stage_masks(c1, p_b);
  (void)cache.support_at(c1, c1.ops.size());
  CHECK(cache.mask_checkpoints.size() == mask_cps);
  CHECK(cache.support_checkpoints.size() == sup_cps);
  CHECK(cache.mask_checkpoints.data() == mask_data);
  CHECK(cache.support_checkpoints.data() == sup_data);

  // 跨电路实例混用必须快速失败(禁止静默 reset 掩盖生命周期错误)。
  CHECK_THROWS_AS(cache.stage_masks(c2, p_a), std::logic_error);
  CHECK_THROWS_AS(cache.mask_at(c2, 0), std::logic_error);
  CHECK_THROWS_AS(cache.support_at(c2, 0), std::logic_error);

  // 对新电路实例重建独立缓存后结果完全一致。
  TrafficCache rebuilt(c2);
  const auto rebuilt_masks_a = rebuilt.stage_masks(c2, p_a);
  const auto rebuilt_masks_b = rebuilt.stage_masks(c2, p_b);
  REQUIRE(rebuilt_masks_a.size() == masks_a.size());
  REQUIRE(rebuilt_masks_b.size() == masks_b.size());
  for (std::size_t i = 0; i < masks_a.size(); ++i) {
    CHECK(rebuilt_masks_a[i].known == masks_a[i].known);
    CHECK(rebuilt_masks_a[i].flip == masks_a[i].flip);
    CHECK(rebuilt_masks_a[i].parity == masks_a[i].parity);
    CHECK(rebuilt_masks_a[i].phase == masks_a[i].phase);
  }
  CHECK(rebuilt.support_at(c2, c2.ops.size() / 2).projected_bits(0) == sup_mid.projected_bits(0));

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
  const compqsim::NativePlanLimits limits{std::uint64_t{1} << 20, 32};
  const auto cost_a = estimate(c1, p_a, limits, opt, 2, cache);
  const auto cost_b = estimate(c1, p_b, limits, opt, 2, cache);
  CHECK_THROWS_AS(estimate(c2, p_a, limits, opt, 2, cache), std::logic_error);
  const auto rebuilt_a = estimate(c2, p_a, limits, opt, 2, rebuilt);
  const auto rebuilt_b = estimate(c2, p_b, limits, opt, 2, rebuilt);
  CHECK(price(rebuilt_a) == price(cost_a));
  CHECK(price(rebuilt_b) == price(cost_b));
#endif
}

TEST_CASE("SelectedPlan is move-safe and avoids copying when not reordered",
          "[planner][selected-plan-binding]") {
  using compqsim::schedule_cost::SelectedPlan;
  static_assert(std::is_move_constructible_v<SelectedPlan>);
  static_assert(std::is_move_assignable_v<SelectedPlan>);

  compqsim::CircuitBuilder cb(6);
  for (std::uint32_t q = 0; q < 6; ++q) cb.h(q);
  cb.cnot(0, 1).rz(0.2, 1).cnot(0, 1);
  const compqsim::Circuit orig = cb.build();
  compqsim::Options opt;
  opt.block_qubits = 4;
  opt.group_qubits = 5;

  SelectedPlan plain{compqsim::plan(orig, opt, 1), std::nullopt};
  CHECK_FALSE(plain.reordered.has_value());
  CHECK(&plain.effective_circuit(orig) == &orig);
  SelectedPlan moved_plain = std::move(plain);
  CHECK(&moved_plain.effective_circuit(orig) == &orig);

  SelectedPlan with_reordered{compqsim::plan(orig, opt, 1), orig};
  REQUIRE(with_reordered.reordered.has_value());
  const auto* ops_before_move = with_reordered.reordered->ops.data();
  SelectedPlan moved_reordered = std::move(with_reordered);
  REQUIRE(moved_reordered.reordered.has_value());
  CHECK(&moved_reordered.effective_circuit(orig) == &*moved_reordered.reordered);
  CHECK(moved_reordered.reordered->ops.data() == ops_before_move);
}
