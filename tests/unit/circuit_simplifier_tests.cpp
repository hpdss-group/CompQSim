// 电路语义化简契约测试(CPU-only):确定性规则逐条钉板、P/CX 段的
// 相位严格抵消与反例、元数据/索引保留、Planner 消费与随机电路差分。
// 数值 oracle 为 tests/support 的独立 FP64 参考解释器(逐振幅比较,
// 不做相位对齐,因此全局相位丢失也会失败)。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/options.hpp"
#include "compqsim/qasm.hpp"
#include "planner/circuit_simplifier.hpp"
#include "planner/planner.hpp"
#include "support/circuit_compare.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::GateType;

namespace {

Circuit effective_circuit(const Circuit& circuit) {
  const std::optional<Circuit> simplified = compqsim::simplify_circuit(circuit);
  return simplified ? *simplified : circuit;
}

std::vector<GateType> op_types(const Circuit& circuit) {
  std::vector<GateType> types;
  types.reserve(circuit.ops.size());
  for (const auto& op : circuit.ops) types.push_back(op.type);
  return types;
}

std::size_t count_non_identity(const Circuit& circuit) {
  std::size_t count = 0;
  for (const auto& op : circuit.ops) {
    if (op.type != GateType::I) ++count;
  }
  return count;
}

std::size_t count_type(const Circuit& circuit, GateType type) {
  std::size_t count = 0;
  for (const auto& op : circuit.ops) {
    if (op.type == type) ++count;
  }
  return count;
}

// 化简的结构不变量 + 独立参考逐振幅等价(含全局相位)。
void require_simplification_sound(const Circuit& original) {
  const Circuit snapshot = original;
  const Circuit simplified = effective_circuit(original);
  // 输入不可变、长度/位置与元数据逐项保留、输出合法。
  REQUIRE(compqsim::test::circuits_exactly_equal(original, snapshot));
  REQUIRE(simplified.ops.size() == original.ops.size());
  REQUIRE(simplified.num_qubits == original.num_qubits);
  REQUIRE(simplified.num_clbits == original.num_clbits);
  REQUIRE(simplified.global_phase == original.global_phase);
  REQUIRE(simplified.barriers.size() == original.barriers.size());
  for (std::size_t b = 0; b < original.barriers.size(); ++b) {
    REQUIRE(simplified.barriers[b].before_op_index == original.barriers[b].before_op_index);
    REQUIRE(simplified.barriers[b].qubits == original.barriers[b].qubits);
  }
  REQUIRE(simplified.readout.size() == original.readout.size());
  for (std::size_t r = 0; r < original.readout.size(); ++r) {
    REQUIRE(simplified.readout[r].qubit == original.readout[r].qubit);
    REQUIRE(simplified.readout[r].clbit == original.readout[r].clbit);
  }
  REQUIRE_NOTHROW(compqsim::validate_circuit(simplified));
  if (original.num_qubits <= 20) {
    compqsim::test::require_amplitudes_close(
        compqsim::test::reference_statevector(simplified),
        compqsim::test::reference_statevector(original));
  }
}

}  // namespace

TEST_CASE("simplifier eliminates phase gates on |0> but keeps RZ global phase",
          "[simplifier]") {
  // Z/S/SDG/T/TDG/P 在 |0> 上作用为恒等(无相位);RZ 在 |0> 上仍有
  // e^{-iθ/2} 全局相位,首版明确保留 —— 误删会以全局相位差被参考对照抓住。
  const Circuit circuit = CircuitBuilder(2)
                              .z(0)
                              .s(0)
                              .sdg(0)
                              .t(0)
                              .tdg(0)
                              .p(0.7, 0)
                              .rz(0.7, 0)
                              .x(0)
                              .z(0)
                              .p(-0.3, 0)
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  CHECK(op_types(simplified) ==
        std::vector<GateType>({GateType::I, GateType::I, GateType::I, GateType::I,
                               GateType::I, GateType::I, GateType::RZ, GateType::X,
                               GateType::Z, GateType::P}));
}

TEST_CASE("simplifier propagates known states through X/Y/H and rotations",
          "[simplifier]") {
  // X 翻转已知态:Y|0>=i|1> 同理按 One 记(Z/S 不得消除);
  // H/RX/RY/U3 后 Unknown(Z 不得消除)。
  const Circuit circuit = CircuitBuilder(4)
                              .x(0)
                              .x(0)  // 回到 Zero
                              .z(0)  // 消除
                              .y(1)
                              .s(1)  // One 上保留
                              .h(2)
                              .x(2)
                              .z(2)  // H 后 X 仍 Unknown,保留
                              .rx(0.4, 3)
                              .x(3)
                              .t(3)  // RX 后 Unknown,保留
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  CHECK(simplified.ops[2].type == GateType::I);
  CHECK(simplified.ops[4].type == GateType::S);
  CHECK(simplified.ops[7].type == GateType::Z);
  CHECK(simplified.ops[10].type == GateType::T);
}

TEST_CASE("simplifier converts CX by known control", "[simplifier]") {
  const Circuit circuit = CircuitBuilder(3)
                              .cnot(0, 1)  // 控制 0:消除
                              .x(0)
                              .cnot(0, 1)  // 控制 1:→ X(1)
                              .h(0)
                              .cnot(0, 2)  // 控制 Unknown:保留
                              .z(2)        // 目标被 Unknown 控制后 Unknown:保留
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  CHECK(simplified.ops[0].type == GateType::I);
  REQUIRE(simplified.ops[2].type == GateType::X);
  CHECK(simplified.ops[2].qubits == std::vector<std::uint32_t>({1}));
  CHECK(simplified.ops[4].type == GateType::CX);
  CHECK(simplified.ops[5].type == GateType::Z);
}

TEST_CASE("simplifier converts CZ by known operand", "[simplifier]") {
  {
    const Circuit circuit = CircuitBuilder(3).cz(0, 1).build();  // 均 0:消除
    require_simplification_sound(circuit);
    CHECK(effective_circuit(circuit).ops[0].type == GateType::I);
  }
  {
    // a=1、b=Unknown:→Z(1)(b 为 0 时按“任一为 0”优先消除,见末例)。
    const Circuit circuit = CircuitBuilder(3).h(1).x(0).cz(0, 1).build();
    require_simplification_sound(circuit);
    const Circuit simplified = effective_circuit(circuit);
    REQUIRE(simplified.ops[2].type == GateType::Z);
    CHECK(simplified.ops[2].qubits == std::vector<std::uint32_t>({1}));
  }
  {
    // b=1、a=Unknown:→Z(a)。
    const Circuit circuit = CircuitBuilder(3).h(0).x(1).cz(0, 1).build();
    require_simplification_sound(circuit);
    const Circuit simplified = effective_circuit(circuit);
    REQUIRE(simplified.ops[2].type == GateType::Z);
    CHECK(simplified.ops[2].qubits == std::vector<std::uint32_t>({0}));
  }
  {
    // 任一为 0 优先消除,即使另一位为 1。
    const Circuit circuit = CircuitBuilder(3).x(1).cz(0, 1).build();
    require_simplification_sound(circuit);
    CHECK(effective_circuit(circuit).ops[1].type == GateType::I);
  }
}

TEST_CASE("simplifier eliminates SWAP of equal known states and swaps marks",
          "[simplifier]") {
  const Circuit circuit = CircuitBuilder(3)
                              .swap(0, 1)  // 双方 0:消除
                              .x(0)
                              .x(1)
                              .swap(0, 1)  // 双方 1:消除
                              .swap(0, 2)  // (1,0):保留且标记交换
                              .z(0)        // 交换后 q0=0:消除
                              .z(2)        // 交换后 q2=1:保留
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  CHECK(simplified.ops[0].type == GateType::I);
  CHECK(simplified.ops[3].type == GateType::I);
  CHECK(simplified.ops[4].type == GateType::SWAP);
  CHECK(simplified.ops[5].type == GateType::I);
  CHECK(simplified.ops[6].type == GateType::Z);
}

TEST_CASE("simplifier cancels the canonical P/CX phase segment", "[simplifier]") {
  const double theta = 0.53;
  const Circuit circuit = CircuitBuilder(2)
                              .h(0)
                              .p(theta, 0)
                              .cnot(0, 1)
                              .p(-theta, 1)
                              .cnot(0, 1)
                              .p(theta, 1)
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  // 除制备 H 外整段消除(q1 入口为 Zero,末尾 P 的表达式恒 0 不阻碍抵消)。
  CHECK(count_non_identity(simplified) == 1);
  CHECK(simplified.ops[0].type == GateType::H);
}

TEST_CASE("simplifier cancels interleaved multi-control P/CX segment", "[simplifier]") {
  // QFT 单块的双控制形态:两组 (CX, P∓) 交错,各自在同一表达式下配平。
  const Circuit circuit = CircuitBuilder(3)
                              .h(0)
                              .h(1)
                              .p(0.7853981633974483, 1)
                              .p(0.39269908169872414, 0)
                              .cnot(0, 2)
                              .p(-0.39269908169872414, 2)
                              .cnot(0, 2)
                              .p(0.39269908169872414, 2)
                              .cnot(1, 2)
                              .p(-0.7853981633974483, 2)
                              .cnot(1, 2)
                              .p(0.7853981633974483, 2)
                              .build();
  require_simplification_sound(circuit);
  CHECK(count_non_identity(effective_circuit(circuit)) == 2);
}

TEST_CASE("simplifier does not cancel segment on entangled entry", "[simplifier]") {
  // GHZ 制备后两位同为 Unknown 且符号独立:同一门序的相位落到
  // x、x xor y、y 三个不同表达式上,逐对配平不成立,必须保留。
  const double theta = 0.53;
  const Circuit circuit = CircuitBuilder(3)
                              .h(0)
                              .cnot(0, 1)
                              .cnot(1, 2)
                              .p(theta, 0)
                              .cnot(0, 1)
                              .p(-theta, 1)
                              .cnot(0, 1)
                              .p(theta, 1)
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  // 整段不消除(两条 CX 保留);段内个别 P 的表达式可恢复为常量 0,
  // 允许被确定性规则单独消除 —— 这与整段符号抵消是两回事。
  CHECK(simplified.ops[4].type == GateType::CX);
  CHECK(simplified.ops[6].type == GateType::CX);
}

TEST_CASE("simplifier does not cancel segment whose expressions do not restore",
          "[simplifier]") {
  const double theta = 0.53;
  const Circuit circuit = CircuitBuilder(2)
                              .h(0)
                              .p(theta, 0)
                              .cnot(0, 1)
                              .p(-theta, 1)
                              .build();  // 缺第二次 CX:q1 表达式未恢复
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  CHECK(simplified.ops[2].type == GateType::CX);
  CHECK(count_non_identity(simplified) == count_non_identity(circuit));
}

TEST_CASE("simplifier requires exact opposite angles (one ULP breaks cancellation)",
          "[simplifier]") {
  const double theta = 0.53;
  const double off_by_one_ulp = std::nextafter(theta, 1.0);
  REQUIRE(off_by_one_ulp != theta);
  const Circuit circuit = CircuitBuilder(2)
                              .h(0)
                              .p(theta, 0)
                              .cnot(0, 1)
                              .p(-off_by_one_ulp, 1)
                              .cnot(0, 1)
                              .p(theta, 1)
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  // CX 保留即段未被整体消除;末尾 P 的表达式恒 0,允许确定性单独消除。
  CHECK(simplified.ops[2].type == GateType::CX);
  CHECK(simplified.ops[4].type == GateType::CX);
}

TEST_CASE("simplifier treats constant-expression phase as global and requires pairing",
          "[simplifier]") {
  {
    // 单个作用在恒 1 位上的 P 是全局相位:未配平不得消除。
    const Circuit circuit = CircuitBuilder(2).x(0).p(0.7, 0).h(1).build();
    require_simplification_sound(circuit);
    CHECK(effective_circuit(circuit).ops[1].type == GateType::P);
  }
  {
    // 同一常量表达式下 θ 与 -θ 严格配平:整段消除。
    const Circuit circuit = CircuitBuilder(2).x(0).p(0.7, 0).p(-0.7, 0).build();
    require_simplification_sound(circuit);
    const Circuit simplified = effective_circuit(circuit);
    CHECK(simplified.ops[1].type == GateType::I);
    CHECK(simplified.ops[2].type == GateType::I);
  }
}

TEST_CASE("simplifier does not cross barriers", "[simplifier]") {
  const double theta = 0.53;
  const Circuit circuit = CircuitBuilder(2)
                              .h(0)
                              .p(theta, 0)
                              .cnot(0, 1)
                              .barrier({0, 1})
                              .p(-theta, 1)
                              .cnot(0, 1)
                              .p(theta, 1)
                              .build();
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  CHECK(simplified.ops[2].type == GateType::CX);
  // barrier 覆盖元数据在化简中原样保留(结构不变量见 helper)。
  REQUIRE(simplified.barriers.size() == 1);
}

TEST_CASE("simplifier preserves global phase, readout and empty-plan behaviour",
          "[simplifier]") {
  Circuit circuit = CircuitBuilder(3, 1).x(0).rz(0.9, 0).z(1).measure(0, 0).build();
  circuit.global_phase = 0.37;
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  REQUIRE(simplified.ops.size() == circuit.ops.size());
  CHECK(simplified.readout.size() == 1);

  // 全部门被消除:化简电路合法,Planner 给出空计划,参考态仍为 |0...0>
  // (叠加全局相位原子级对照在 require_simplification_sound 内)。
  const Circuit all_dead = CircuitBuilder(3).z(0).s(1).t(2).cnot(0, 1).cz(0, 2).build();
  require_simplification_sound(all_dead);
  const Circuit dead = effective_circuit(all_dead);
  CHECK(count_non_identity(dead) == 0);
  const compqsim::ExecutionPlan empty_plan = compqsim::plan(dead, compqsim::Options{}, 1);
  CHECK(empty_plan.stages.empty());
}

TEST_CASE("simplifier returns nullopt when nothing applies or width is out of range",
          "[simplifier]") {
  const Circuit entangled = CircuitBuilder(3).h(0).cnot(0, 1).cnot(1, 2).build();
  CHECK(!compqsim::simplify_circuit(entangled).has_value());

  const Circuit empty = CircuitBuilder(2).build();
  CHECK(!compqsim::simplify_circuit(empty).has_value());

  const Circuit only_identity = CircuitBuilder(2).id(0).id(1).build();
  CHECK(!compqsim::simplify_circuit(only_identity).has_value());

  // 位宽前提守卫:64 位(超出 Planner 上限)与 2^32 位声明必须在任何
  // 按位宽分配之前直接返回 nullopt —— 若先分配 O(n) 状态,2^32 位
  // 声明将是 GB 级分配(接口契约见 circuit_simplifier.hpp)。
  Circuit oversized;
  compqsim::GateOp h;
  h.type = GateType::H;
  h.qubits = {0};
  oversized.ops = {h};
  oversized.num_qubits = 64;
  CHECK(!compqsim::simplify_circuit(oversized).has_value());
  oversized.num_qubits = std::size_t{1} << 32;
  CHECK(!compqsim::simplify_circuit(oversized).has_value());
}

TEST_CASE("simplifier is deterministic", "[simplifier]") {
  const Circuit circuit = CircuitBuilder(3).h(0).p(0.4, 0).cnot(0, 1).p(-0.4, 1).cnot(0, 1).z(2).build();
  const Circuit first = effective_circuit(circuit);
  const Circuit second = effective_circuit(circuit);
  CHECK(compqsim::test::circuits_exactly_equal(first, second));
}

TEST_CASE("simplifier reduces textbook-pattern QFT to H+SWAP (small QASM)", "[simplifier][qft]") {
  const Circuit circuit = compqsim::parse_qasm2(
      "OPENQASM 2.0;\n"
      "include \"qelib1.inc\";\n"
      "qreg q[3];\n"
      "h q[2];\n"
      "u1(pi/4) q[2];\n"
      "cx q[2],q[1];\n"
      "u1(-pi/4) q[1];\n"
      "cx q[2],q[1];\n"
      "u1(pi/4) q[1];\n"
      "h q[1];\n"
      "u1(pi/4) q[1];\n"
      "u1(pi/2) q[2];\n"
      "cx q[2],q[0];\n"
      "u1(-pi/2) q[0];\n"
      "cx q[2],q[0];\n"
      "u1(pi/2) q[0];\n"
      "cx q[1],q[0];\n"
      "u1(-pi/4) q[0];\n"
      "cx q[1],q[0];\n"
      "u1(pi/4) q[0];\n"
      "h q[0];\n"
      "swap q[0],q[2];\n");
  require_simplification_sound(circuit);
  const Circuit simplified = effective_circuit(circuit);
  CHECK(count_type(simplified, GateType::H) == 3);
  CHECK(count_type(simplified, GateType::SWAP) == 1);
  CHECK(count_non_identity(simplified) == 4);
}

TEST_CASE("simplifier reduces qft_24q corpus to 36 gates but leaves entangled untouched",
          "[simplifier][qft][corpus]") {
  const std::string base =
      std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/corpus/mqt24/";

  const Circuit qft = compqsim::load_qasm2(base + "qft_24q.qasm");
  require_simplification_sound(qft);  // 24q 参考对照在 helper 内按尺寸跳过振幅段
  const std::optional<Circuit> simplified = compqsim::simplify_circuit(qft);
  REQUIRE(simplified.has_value());
  CHECK(simplified->ops.size() == qft.ops.size());
  CHECK(count_non_identity(*simplified) == 36);
  CHECK(count_type(*simplified, GateType::H) == 24);
  CHECK(count_type(*simplified, GateType::SWAP) == 12);
  CHECK(count_type(*simplified, GateType::P) == 0);
  CHECK(count_type(*simplified, GateType::CX) == 0);

  // Planner 消费化简电路:模板总数恰为有效门数(1416 → 36)。
  const compqsim::ExecutionPlan planned = compqsim::plan(*simplified, compqsim::Options{}, 1);
  std::size_t planned_ops = 0;
  for (const auto& stage : planned.stages) planned_ops += stage.ops.size();
  CHECK(planned_ops == 36);

  // QFTEntangled 的入口为纠缠态:同一门序不得误消,化简整体不触发。
  const Circuit entangled = compqsim::load_qasm2(base + "qftentangled_24q.qasm");
  require_simplification_sound(entangled);
  CHECK(!compqsim::simplify_circuit(entangled).has_value());
}

TEST_CASE("simplifier randomised differential test vs independent reference",
          "[simplifier][random]") {
  std::mt19937 rng(20261017u);
  const double angle_pool[] = {0.0, 0.3, -0.3, 0.7853981633974483, -0.7853981633974483, 1.0, -1.0};
  for (int trial = 0; trial < 200; ++trial) {
    const std::uint32_t n = static_cast<std::uint32_t>(2 + rng() % 4);  // 2..5 q
    CircuitBuilder builder(n);
    const unsigned gates = 1 + rng() % 40;
    for (unsigned g = 0; g < gates; ++g) {
      const auto random_qubit = [&]() {
        return static_cast<std::uint32_t>(rng() % n);
      };
      const auto random_angle = [&]() { return angle_pool[rng() % 7]; };
      const auto random_pair = [&]() {
        std::uint32_t a = random_qubit();
        std::uint32_t b = random_qubit();
        while (b == a) b = random_qubit();
        return std::pair<std::uint32_t, std::uint32_t>{a, b};
      };
      switch (rng() % 18) {
        case 0: builder.id(random_qubit()); break;
        case 1: builder.x(random_qubit()); break;
        case 2: builder.y(random_qubit()); break;
        case 3: builder.z(random_qubit()); break;
        case 4: builder.h(random_qubit()); break;
        case 5: builder.s(random_qubit()); break;
        case 6: builder.sdg(random_qubit()); break;
        case 7: builder.t(random_qubit()); break;
        case 8: builder.tdg(random_qubit()); break;
        case 9: builder.rx(random_angle(), random_qubit()); break;
        case 10: builder.ry(random_angle(), random_qubit()); break;
        case 11: builder.rz(random_angle(), random_qubit()); break;
        case 12: builder.p(random_angle(), random_qubit()); break;
        case 13: {
          const auto [a, b] = random_pair();
          builder.cnot(a, b);
          break;
        }
        case 14: {
          const auto [a, b] = random_pair();
          builder.cz(a, b);
          break;
        }
        case 15: {
          const auto [a, b] = random_pair();
          builder.swap(a, b);
          break;
        }
        case 16: builder.u3(random_angle(), random_angle(), random_angle(), random_qubit()); break;
        default: builder.barrier({0}); break;
      }
    }
    const Circuit circuit = builder.build();
    CAPTURE(trial);
    require_simplification_sound(circuit);
  }
}
