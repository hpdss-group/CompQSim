#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/circuit_validation.hpp>
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Barrier;
using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::GateOp;
using compqsim::GateType;
using compqsim::validate_circuit;
using compqsim::test::kRefPi;
using compqsim::test::reference_statevector;
using compqsim::test::require_amplitudes_close;

namespace {

using C = std::complex<double>;

bool circuits_equal(const Circuit& a, const Circuit& b) {
  if (a.num_qubits != b.num_qubits || a.num_clbits != b.num_clbits ||
      a.global_phase != b.global_phase) {
    return false;
  }
  if (a.ops.size() != b.ops.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.ops.size(); ++i) {
    if (a.ops[i].type != b.ops[i].type || a.ops[i].qubits != b.ops[i].qubits) {
      return false;
    }
    for (unsigned k = 0; k < 3; ++k) {
      if (a.ops[i].params[k] != b.ops[i].params[k]) {
        return false;
      }
    }
  }
  if (a.barriers.size() != b.barriers.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.barriers.size(); ++i) {
    if (a.barriers[i].before_op_index != b.barriers[i].before_op_index ||
        a.barriers[i].qubits != b.barriers[i].qubits) {
      return false;
    }
  }
  if (a.readout.size() != b.readout.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.readout.size(); ++i) {
    if (a.readout[i].qubit != b.readout[i].qubit || a.readout[i].clbit != b.readout[i].clbit) {
      return false;
    }
  }
  return true;
}

// 按类型把门经 Builder 施加上去（U3 用一般角覆盖全部矩阵元素）。
CircuitBuilder& apply_1q_gate(CircuitBuilder& builder, GateType type, double param,
                              std::uint32_t qubit) {
  switch (type) {
    case GateType::I: return builder.id(qubit);
    case GateType::X: return builder.x(qubit);
    case GateType::Y: return builder.y(qubit);
    case GateType::Z: return builder.z(qubit);
    case GateType::H: return builder.h(qubit);
    case GateType::S: return builder.s(qubit);
    case GateType::SDG: return builder.sdg(qubit);
    case GateType::T: return builder.t(qubit);
    case GateType::TDG: return builder.tdg(qubit);
    case GateType::RX: return builder.rx(param, qubit);
    case GateType::RY: return builder.ry(param, qubit);
    case GateType::RZ: return builder.rz(param, qubit);
    case GateType::P: return builder.p(param, qubit);
    case GateType::U3: return builder.u3(param, 2.0 * param + 0.3, 0.5 - param, qubit);
    default: throw std::logic_error("not a single-qubit gate");
  }
}

// 测试侧独立金值：按契约公式直接写出每个门在 (a, b) 上的作用，
// 与参考解释器的实现是不同代码路径。
std::pair<C, C> expected_1q(GateType type, const GateOp& op, C a, C b) {
  const double p0 = op.params[0];
  const double p1 = op.params[1];
  const double p2 = op.params[2];
  switch (type) {
    case GateType::I: return {a, b};
    case GateType::X: return {b, a};
    case GateType::Y: return {C(0, -1) * b, C(0, 1) * a};
    case GateType::Z: return {a, -b};
    case GateType::H: {
      const double s = 1.0 / std::sqrt(2.0);
      return {(a + b) * s, (a - b) * s};
    }
    case GateType::S: return {a, C(0, 1) * b};
    case GateType::SDG: return {a, C(0, -1) * b};
    case GateType::T: return {a, std::polar(1.0, kRefPi / 4) * b};
    case GateType::TDG: return {a, std::polar(1.0, -kRefPi / 4) * b};
    case GateType::RX: {
      const double c = std::cos(p0 / 2.0);
      const double s = std::sin(p0 / 2.0);
      return {c * a + C(0, -s) * b, C(0, -s) * a + c * b};
    }
    case GateType::RY: {
      const double c = std::cos(p0 / 2.0);
      const double s = std::sin(p0 / 2.0);
      return {c * a - s * b, s * a + c * b};
    }
    case GateType::RZ:
      return {std::polar(1.0, -p0 / 2.0) * a, std::polar(1.0, p0 / 2.0) * b};
    case GateType::P: return {a, std::polar(1.0, p0) * b};
    case GateType::U3: {
      const double c = std::cos(p0 / 2.0);
      const double s = std::sin(p0 / 2.0);
      return {c * a - std::polar(1.0, p2) * s * b,
              std::polar(1.0, p1) * s * a + std::polar(1.0, p1 + p2) * c * b};
    }
    default: throw std::logic_error("not a single-qubit gate");
  }
}

}  // namespace

TEST_CASE("builder records the Bell circuit", "[builder]") {
  const Circuit circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();

  REQUIRE(circuit.num_qubits == 2);
  REQUIRE(circuit.ops.size() == 2);

  CHECK(circuit.ops[0].type == GateType::H);
  REQUIRE(circuit.ops[0].qubits.size() == 1);
  CHECK(circuit.ops[0].qubits[0] == 0);

  CHECK(circuit.ops[1].type == GateType::CX);
  REQUIRE(circuit.ops[1].qubits.size() == 2);
  CHECK(circuit.ops[1].qubits[0] == 0);  // control
  CHECK(circuit.ops[1].qubits[1] == 1);  // target
}

TEST_CASE("builder records ops in call order", "[builder]") {
  CircuitBuilder builder(3);
  builder.x(2).h(0).cnot(1, 2);
  const Circuit circuit = builder.build();

  REQUIRE(circuit.ops.size() == 3);
  CHECK(circuit.ops[0].type == GateType::X);
  CHECK(circuit.ops[0].qubits[0] == 2);
  CHECK(circuit.ops[1].type == GateType::H);
  CHECK(circuit.ops[2].type == GateType::CX);
  CHECK(circuit.ops[2].qubits[0] == 1);
  CHECK(circuit.ops[2].qubits[1] == 2);
}

TEST_CASE("builder rejects out-of-range qubits", "[builder]") {
  CircuitBuilder builder(2);
  CHECK_THROWS_AS(builder.h(2), std::invalid_argument);
  CHECK_THROWS_AS(builder.x(99), std::invalid_argument);
  CHECK_THROWS_AS(builder.cnot(0, 2), std::invalid_argument);
  CHECK_THROWS_AS(builder.cnot(2, 0), std::invalid_argument);
}

TEST_CASE("builder rejects cnot with equal control and target", "[builder]") {
  CircuitBuilder builder(3);
  CHECK_THROWS_AS(builder.cnot(1, 1), std::invalid_argument);
}

TEST_CASE("builder build is repeatable and non-consuming", "[builder]") {
  CircuitBuilder builder(2);
  builder.h(0);
  const Circuit first = builder.build();
  const Circuit second = builder.build();
  CHECK(first.ops.size() == 1);
  CHECK(second.ops.size() == 1);
  CHECK(circuits_equal(first, second));
}

TEST_CASE("builder exposes the full 17-gate set", "[builder]") {
  const Circuit circuit = CircuitBuilder(4, 2)
                              .id(0)
                              .x(0)
                              .y(1)
                              .z(2)
                              .h(3)
                              .s(0)
                              .sdg(1)
                              .t(2)
                              .tdg(3)
                              .rx(0.1, 0)
                              .ry(0.2, 1)
                              .rz(0.3, 2)
                              .p(0.4, 3)
                              .u3(0.5, 0.6, 0.7, 0)
                              .cnot(0, 1)
                              .cz(2, 3)
                              .swap(1, 2)
                              .build();

  REQUIRE(circuit.ops.size() == 17);
  const std::vector<GateType> types = {
      GateType::I,  GateType::X,  GateType::Y,  GateType::Z,   GateType::H,
      GateType::S,  GateType::SDG, GateType::T, GateType::TDG, GateType::RX,
      GateType::RY, GateType::RZ, GateType::P,  GateType::U3,  GateType::CX,
      GateType::CZ, GateType::SWAP};
  for (std::size_t i = 0; i < types.size(); ++i) {
    CAPTURE(i);
    CHECK(circuit.ops[i].type == types[i]);
    CHECK(circuit.ops[i].qubits.size() == (i >= 14 ? 2 : 1));
  }
  CHECK(circuit.ops[9].params[0] == 0.1);
  CHECK(circuit.ops[12].params[0] == 0.4);
  CHECK(circuit.ops[13].params[0] == 0.5);
  CHECK(circuit.ops[13].params[1] == 0.6);
  CHECK(circuit.ops[13].params[2] == 0.7);
  CHECK(circuit.ops[0].params[0] == 0.0);  // 无参门未用槽保持 0
  // 双位门操作数顺序与调换（cz 控制位在前、swap 保序）。
  CHECK(circuit.ops[14].qubits[0] == 0);
  CHECK(circuit.ops[14].qubits[1] == 1);
  CHECK(circuit.ops[15].qubits[0] == 2);
  CHECK(circuit.ops[15].qubits[1] == 3);
  CHECK(circuit.ops[16].qubits[0] == 1);
  CHECK(circuit.ops[16].qubits[1] == 2);
}

TEST_CASE("builder preserves caller parameters bit-for-bit", "[builder]") {
  const Circuit circuit = CircuitBuilder(1).rz(-1.25e-3, 0).p(0.3, 0).build();
  REQUIRE(circuit.ops.size() == 2);
  CHECK(circuit.ops[0].params[0] == -1.25e-3);  // 原值逐位保存
  CHECK(circuit.ops[1].params[0] == 0.3);
  CHECK(circuit.ops[0].params[1] == 0.0);
  CHECK(circuit.ops[0].params[2] == 0.0);
}

TEST_CASE("builder rejects non-finite parameters", "[builder]") {
  CircuitBuilder builder(1);
  const double bad = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(builder.rx(bad, 0), std::invalid_argument);
  CHECK_THROWS_AS(builder.p(std::numeric_limits<double>::infinity(), 0),
                  std::invalid_argument);
}

TEST_CASE("builder barrier records position and normalized qubits", "[builder]") {
  CircuitBuilder builder(3);
  builder.h(0).x(1).barrier({2, 0, 2, 1}).z(0).barrier({0});
  const Circuit circuit = builder.build();

  REQUIRE(circuit.barriers.size() == 2);
  CHECK(circuit.barriers[0].before_op_index == 2);  // 插入点是当时 ops 数
  REQUIRE(circuit.barriers[0].qubits.size() == 3);
  CHECK(circuit.barriers[0].qubits[0] == 0);  // 去重 + 升序规范化
  CHECK(circuit.barriers[0].qubits[1] == 1);
  CHECK(circuit.barriers[0].qubits[2] == 2);
  CHECK(circuit.barriers[1].before_op_index == 3);
  REQUIRE(circuit.barriers[1].qubits.size() == 1);
  CHECK(circuit.barriers[1].qubits[0] == 0);
}

TEST_CASE("builder rejects gates after first measure but allows barrier", "[builder]") {
  CircuitBuilder builder(2, 2);
  builder.h(0).measure(0, 0).barrier({0, 1});  // barrier 在测量后仍允许
  CHECK_THROWS_AS(builder.h(1), std::invalid_argument);
  CHECK_THROWS_AS(builder.cnot(0, 1), std::invalid_argument);
  const Circuit circuit = builder.build();
  REQUIRE(circuit.ops.size() == 1);
  REQUIRE(circuit.readout.size() == 1);
  REQUIRE(circuit.barriers.size() == 1);
}

TEST_CASE("builder failed append leaves circuit unchanged and stays usable", "[builder]") {
  CircuitBuilder builder(3, 2);
  builder.h(0).barrier({1}).measure(2, 1);
  const Circuit before = builder.build();

  CHECK_THROWS_AS(builder.cnot(9, 0), std::invalid_argument);   // qubit 越界
  CHECK_THROWS_AS(builder.measure(0, 5), std::invalid_argument);  // clbit 越界
  const Circuit after_failures = builder.build();
  CHECK(circuits_equal(before, after_failures));  // 全字段快照比较，非仅长度

  builder.measure(1, 0);  // 失败后仍能合法追加（测量后只允许 measure/barrier）
  builder.barrier({0, 2});
  const Circuit after_success = builder.build();
  CHECK(after_success.readout.size() == before.readout.size() + 1);
  CHECK(after_success.barriers.size() == before.barriers.size() + 1);
}

TEST_CASE("builder records ordered readouts with reuse", "[builder]") {
  const Circuit circuit = CircuitBuilder(3, 2)
                              .measure(0, 0)
                              .measure(0, 1)  // 同一 qubit 读到多个经典位
                              .measure(2, 1)  // 同一经典位被顺序覆盖
                              .build();
  REQUIRE(circuit.readout.size() == 3);
  CHECK(circuit.readout[0].qubit == 0);
  CHECK(circuit.readout[0].clbit == 0);
  CHECK(circuit.readout[1].qubit == 0);
  CHECK(circuit.readout[1].clbit == 1);
  CHECK(circuit.readout[2].qubit == 2);
  CHECK(circuit.readout[2].clbit == 1);
}

TEST_CASE("builder rejects out-of-range clbit", "[builder]") {
  CircuitBuilder builder(2, 2);
  CHECK_THROWS_AS(builder.measure(0, 2), std::invalid_argument);
}

TEST_CASE("builder build passes validation and is repeatable on rich circuits",
          "[builder]") {
  CircuitBuilder builder(3, 3);
  builder.h(0).cnot(0, 1).barrier({0, 1, 2}).rz(0.25, 2).measure(0, 0).measure(1, 1);
  const Circuit first = builder.build();
  REQUIRE_NOTHROW(validate_circuit(first));
  const Circuit second = builder.build();
  CHECK(circuits_equal(first, second));
}

TEST_CASE("every single-qubit gate on computational basis inputs", "[builder][semantic]") {
  const std::vector<GateType> types = {
      GateType::I,  GateType::X,  GateType::Y,   GateType::Z,   GateType::H,
      GateType::S,  GateType::SDG, GateType::T,  GateType::TDG, GateType::RX,
      GateType::RY, GateType::RZ, GateType::P,   GateType::U3};
  const double param = 0.7;
  for (const GateType type : types) {
    for (const int input : {0, 1}) {
      CircuitBuilder builder(1);
      if (input == 1) {
        builder.x(0);
      }
      apply_1q_gate(builder, type, param, 0);
      const Circuit circuit = builder.build();
      const std::vector<C> amps = reference_statevector(circuit);
      const C a = (input == 0) ? C(1, 0) : C(0, 0);
      const C b = (input == 0) ? C(0, 0) : C(1, 0);
      const std::pair<C, C> want = expected_1q(type, circuit.ops[input], a, b);
      require_amplitudes_close(amps, {want.first, want.second});
    }
  }
}

TEST_CASE("two-qubit gates on all basis inputs and both control directions",
          "[builder][semantic]") {
  const std::vector<C> basis = {C(1, 0), C(0, 0), C(0, 0), C(0, 0)};
  for (std::size_t input = 0; input < 4; ++input) {
    CAPTURE(input);
    // CX(0,1)：q0 为控制位。
    {
      CircuitBuilder builder(2);
      if (input & 1) builder.x(0);
      if (input & 2) builder.x(1);
      builder.cnot(0, 1);
      std::vector<C> want(4, C(0, 0));
      want[input ^ ((input & 1) << 1)] = C(1, 0);
      require_amplitudes_close(reference_statevector(builder.build()), want);
    }
    // CX(1,0)：q1 为控制位，方向必须与上一种不同。
    {
      CircuitBuilder builder(2);
      if (input & 1) builder.x(0);
      if (input & 2) builder.x(1);
      builder.cnot(1, 0);
      std::vector<C> want(4, C(0, 0));
      want[input ^ ((input & 2) >> 1)] = C(1, 0);
      require_amplitudes_close(reference_statevector(builder.build()), want);
    }
    // CZ：仅 |11⟩ 获得 -1 相位。
    {
      CircuitBuilder builder(2);
      if (input & 1) builder.x(0);
      if (input & 2) builder.x(1);
      builder.cz(0, 1);
      std::vector<C> want(4, C(0, 0));
      want[input] = (input == 3) ? C(-1, 0) : C(1, 0);
      require_amplitudes_close(reference_statevector(builder.build()), want);
    }
    // SWAP：交换两个位的取值。
    {
      CircuitBuilder builder(2);
      if (input & 1) builder.x(0);
      if (input & 2) builder.x(1);
      builder.swap(0, 1);
      std::vector<C> want(4, C(0, 0));
      want[((input & 1) << 1) | ((input & 2) >> 1)] = C(1, 0);
      require_amplitudes_close(reference_statevector(builder.build()), want);
    }
  }
}

TEST_CASE("phase-sensitive superposition inputs cover U3 lambda and column phases",
          "[builder][semantic]") {
  const double theta = 1.1;
  const double phi = 0.7;
  const double lambda = -0.4;
  const double s = std::sin(theta / 2.0);
  const double c = std::cos(theta / 2.0);
  // U3 作用于 |1⟩：覆盖矩阵第二列（含 λ）。
  {
    const Circuit circuit = CircuitBuilder(1).x(0).u3(theta, phi, lambda, 0).build();
    require_amplitudes_close(reference_statevector(circuit),
                             {-std::polar(1.0, lambda) * s,
                              std::polar(1.0, phi + lambda) * c});
  }
  // U3 作用于 |+⟩：覆盖两列之间的相对相位。
  {
    const Circuit circuit = CircuitBuilder(1).h(0).u3(theta, phi, lambda, 0).build();
    const double inv = 1.0 / std::sqrt(2.0);
    require_amplitudes_close(
        reference_statevector(circuit),
        {(c - std::polar(1.0, lambda) * s) * inv,
         (std::polar(1.0, phi) * s + std::polar(1.0, phi + lambda) * c) * inv});
  }
  // S 与 T 在 |+⟩ 上：相位敏感的对角门（非实相位作用在 |1⟩ 分支）。
  {
    const double inv = 1.0 / std::sqrt(2.0);
    const Circuit s_circuit = CircuitBuilder(1).h(0).s(0).build();
    require_amplitudes_close(reference_statevector(s_circuit), {C(inv, 0), C(0, 1) * inv});
    const Circuit t_circuit = CircuitBuilder(1).h(0).t(0).build();
    require_amplitudes_close(reference_statevector(t_circuit),
                             {C(inv, 0), std::polar(1.0, kRefPi / 4) * inv});
  }
}

TEST_CASE("P and RZ conventions are distinct", "[builder][semantic]") {
  const double quarter = kRefPi / 2.0;
  const double inv = 1.0 / std::sqrt(2.0);
  {
    const Circuit circuit = CircuitBuilder(1).x(0).p(quarter, 0).build();
    require_amplitudes_close(reference_statevector(circuit), {C(0, 0), C(0, 1)});
  }
  {
    const Circuit circuit = CircuitBuilder(1).x(0).rz(quarter, 0).build();
    require_amplitudes_close(reference_statevector(circuit),
                             {C(0, 0), std::polar(1.0, kRefPi / 4)});
  }
  {
    const Circuit circuit = CircuitBuilder(1).h(0).p(quarter, 0).build();
    require_amplitudes_close(reference_statevector(circuit),
                             {C(inv, 0), C(0, 1) * inv});
  }
  {
    const Circuit circuit = CircuitBuilder(1).h(0).rz(quarter, 0).build();
    require_amplitudes_close(reference_statevector(circuit),
                             {std::polar(1.0, -kRefPi / 4) * inv,
                              std::polar(1.0, kRefPi / 4) * inv});
  }
}

TEST_CASE("CX direction on non-adjacent qubits with q0 as LSB", "[builder][semantic]") {
  {
    const Circuit circuit = CircuitBuilder(3).x(2).cnot(2, 0).build();
    std::vector<C> want(8, C(0, 0));
    want[5] = C(1, 0);  // q2=1 控制，翻转 q0：索引 4 -> 5
    require_amplitudes_close(reference_statevector(circuit), want);
  }
  {
    const Circuit circuit = CircuitBuilder(3).x(2).cnot(0, 2).build();
    std::vector<C> want(8, C(0, 0));
    want[4] = C(1, 0);  // 控制 q0=0，不翻转
    require_amplitudes_close(reference_statevector(circuit), want);
  }
}

TEST_CASE("Y, RX, RY with general angles and complex signs", "[builder][semantic]") {
  {
    const Circuit circuit = CircuitBuilder(1).y(0).build();
    require_amplitudes_close(reference_statevector(circuit), {C(0, 0), C(0, 1)});
  }
  {
    const Circuit circuit = CircuitBuilder(1).rx(kRefPi / 2, 0).build();
    const double inv = 1.0 / std::sqrt(2.0);
    require_amplitudes_close(reference_statevector(circuit), {C(inv, 0), C(0, -inv)});
  }
  {
    const Circuit circuit = CircuitBuilder(1).ry(kRefPi / 2, 0).build();
    const double inv = 1.0 / std::sqrt(2.0);
    require_amplitudes_close(reference_statevector(circuit), {C(inv, 0), C(inv, 0)});
  }
}

TEST_CASE("global phase is applied after gates", "[builder][semantic]") {
  Circuit circuit = CircuitBuilder(1).h(0).build();
  circuit.global_phase = kRefPi / 2;
  const double inv = 1.0 / std::sqrt(2.0);
  require_amplitudes_close(reference_statevector(circuit),
                           {C(0, 1) * inv, C(0, 1) * inv});
}

TEST_CASE("reference interpreter rejects circuits beyond its hard limit",
          "[builder][semantic]") {
  // 只验守卫的拒绝路径(错误常量属于测试支撑自身,不是产品行为);
  // 20q 上限内的实跑由日常用例(≤16q 全态对照)覆盖,不再单独实跑 2^20。
  Circuit circuit;
  circuit.num_qubits = 21;
  CHECK_THROWS_AS(reference_statevector(circuit), std::logic_error);
}
