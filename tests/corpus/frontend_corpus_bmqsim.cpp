// BMQSim 固定回归语料测试：8 个 n24 文件的结构金值——qubit/clbit 数、
// 门分类计数、首尾操作、barrier 位置与作用位、代表性参数、完整读出映射、
// cat_state 与 ghz 产出一致、cc_n24 因动态操作被拒绝并定位。
// 语料缺失或被改动时本测试必须失败：不做条件注册或跳过。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_validation.hpp>
#include <compqsim/qasm.hpp>
#include "support/circuit_compare.hpp"

using compqsim::Circuit;
using compqsim::GateType;
using compqsim::QasmError;
using compqsim::QasmErrorKind;
using compqsim::load_qasm2;
using compqsim::validate_circuit;

namespace {

constexpr double kPi = 3.14159265358979323846;

std::string corpus_path(const char* name) {
  return std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/corpus/bmqsim/" + name;
}

std::size_t count_gates(const Circuit& circuit, GateType type) {
  std::size_t count = 0;
  for (const compqsim::GateOp& op : circuit.ops) {
    if (op.type == type) {
      ++count;
    }
  }
  return count;
}

// 找到第一个“指定类型 + 指定参数 + 指定单 qubit”的 op 索引。
std::size_t find_gate(const Circuit& circuit, GateType type, double param, std::uint32_t qubit) {
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const auto& op = circuit.ops[i];
    if (op.type == type && op.qubits.size() == 1 && op.qubits[0] == qubit &&
        op.params[0] == param) {
      return i;
    }
  }
  return circuit.ops.size();
}

void require_full_width_barrier(const Circuit& circuit, std::size_t index) {
  REQUIRE(index < circuit.barriers.size());
  const auto& barrier = circuit.barriers[index];
  REQUIRE(barrier.qubits.size() == 24);
  for (std::uint32_t q = 0; q < 24; ++q) {
    CHECK(barrier.qubits[q] == q);
  }
}

void require_readouts_sequential(const Circuit& circuit, std::size_t count,
                                 std::uint32_t clbit_base) {
  REQUIRE(circuit.readout.size() == count);
  for (std::size_t i = 0; i < count; ++i) {
    CAPTURE(i);
    CHECK(circuit.readout[i].qubit == i);
    CHECK(circuit.readout[i].clbit == clbit_base + i);
  }
}

}  // namespace

TEST_CASE("frontend_corpus_bmqsim", "[corpus][bmqsim]") {
  SECTION("bv_n24 accepted with partial readout") {
    const Circuit circuit = load_qasm2(corpus_path("bv_n24.qasm"));
    REQUIRE_NOTHROW(validate_circuit(circuit));
    CHECK(circuit.num_qubits == 24);
    CHECK(circuit.num_clbits == 24);  // 不因只有 23 个 readout 而缩小
    REQUIRE(circuit.ops.size() == 62);
    CHECK(count_gates(circuit, GateType::H) == 47);
    CHECK(count_gates(circuit, GateType::X) == 1);
    CHECK(count_gates(circuit, GateType::CX) == 14);
    CHECK(circuit.ops[0].type == GateType::H);
    CHECK(circuit.ops[0].qubits[0] == 0);
    CHECK(circuit.ops[61].type == GateType::H);
    CHECK(circuit.ops[61].qubits[0] == 22);
    REQUIRE(circuit.barriers.size() == 2);
    CHECK(circuit.barriers[0].before_op_index == 25);
    CHECK(circuit.barriers[1].before_op_index == 39);
    require_full_width_barrier(circuit, 0);
    require_full_width_barrier(circuit, 1);
    require_readouts_sequential(circuit, 23, 0);  // q0[23]/c0[23] 从不测量
  }

  SECTION("cat_state_n24 and ghz_n24 are identical circuits") {
    const Circuit cat = load_qasm2(corpus_path("cat_state_n24.qasm"));
    const Circuit ghz = load_qasm2(corpus_path("ghz_n24.qasm"));
    REQUIRE_NOTHROW(validate_circuit(cat));
    CHECK(cat.num_qubits == 24);
    CHECK(cat.num_clbits == 48);  // c[24] 声明后未使用 + meas[24]
    REQUIRE(cat.ops.size() == 24);
    CHECK(count_gates(cat, GateType::H) == 1);
    CHECK(count_gates(cat, GateType::CX) == 23);
    CHECK(cat.ops[0].type == GateType::H);
    CHECK(cat.ops[0].qubits[0] == 0);
    CHECK(cat.ops[23].type == GateType::CX);
    CHECK(cat.ops[23].qubits[0] == 22);
    CHECK(cat.ops[23].qubits[1] == 23);
    REQUIRE(cat.barriers.size() == 1);
    CHECK(cat.barriers[0].before_op_index == 24);
    require_full_width_barrier(cat, 0);
    require_readouts_sequential(cat, 24, 24);  // 读出目标按声明偏移映射到 meas

    REQUIRE(ghz.ops.size() == cat.ops.size());
    REQUIRE(compqsim::test::circuits_identical_structure(cat, ghz));
    for (std::size_t i = 0; i < cat.ops.size(); ++i) {
      for (unsigned k = 0; k < 3; ++k) {
        CHECK(cat.ops[i].params[k] == ghz.ops[i].params[k]);
      }
    }
    CHECK(ghz.global_phase == cat.global_phase);
  }

  SECTION("ising_n24 keeps forty-eight rz(0) gates") {
    const Circuit circuit = load_qasm2(corpus_path("ising_n24.qasm"));
    REQUIRE_NOTHROW(validate_circuit(circuit));
    CHECK(circuit.num_qubits == 24);
    CHECK(circuit.num_clbits == 48);
    REQUIRE(circuit.ops.size() == 258);
    CHECK(count_gates(circuit, GateType::H) == 72);
    CHECK(count_gates(circuit, GateType::RZ) == 140);
    CHECK(count_gates(circuit, GateType::CX) == 46);
    // 不自动删门：48 个 rz(0) 原样保留。
    std::size_t zero_angle = 0;
    for (const auto& op : circuit.ops) {
      if (op.type == GateType::RZ && op.params[0] == 0.0) {
        ++zero_angle;
      }
    }
    CHECK(zero_angle == 48);
    CHECK(find_gate(circuit, GateType::RZ, 1.0237262, 0) < circuit.ops.size());
    CHECK(find_gate(circuit, GateType::RZ, -1.0237262, 1) < circuit.ops.size());
    CHECK(circuit.ops[257].type == GateType::RZ);
    CHECK(circuit.ops[257].params[0] == 0.0);
    CHECK(circuit.ops[257].qubits[0] == 23);
    REQUIRE(circuit.barriers.size() == 1);
    CHECK(circuit.barriers[0].before_op_index == 258);
    require_readouts_sequential(circuit, 24, 24);
  }

  SECTION("qaoa_n24 binds u3 and uniform u1 parameters") {
    const Circuit circuit = load_qasm2(corpus_path("qaoa_n24.qasm"));
    REQUIRE_NOTHROW(validate_circuit(circuit));
    CHECK(circuit.num_qubits == 24);
    CHECK(circuit.num_clbits == 24);  // 只声明 meas[24]，没有多余的 c
    REQUIRE(circuit.ops.size() == 462);
    CHECK(count_gates(circuit, GateType::U3) == 48);
    CHECK(count_gates(circuit, GateType::CX) == 276);
    CHECK(count_gates(circuit, GateType::P) == 138);
    CHECK(circuit.ops[0].type == GateType::U3);  // u3(pi/2,0,pi) q[0]
    CHECK(circuit.ops[0].qubits[0] == 0);
    CHECK(circuit.ops[0].params[0] == kPi / 2.0);
    CHECK(circuit.ops[0].params[1] == 0.0);
    CHECK(circuit.ops[0].params[2] == kPi);
    CHECK(circuit.ops[461].type == GateType::U3);  // u3(1.0091405,-pi/2,pi/2) q[9]
    CHECK(circuit.ops[461].qubits[0] == 9);
    CHECK(circuit.ops[461].params[0] == 1.0091405);
    CHECK(circuit.ops[461].params[1] == -kPi / 2.0);
    CHECK(circuit.ops[461].params[2] == kPi / 2.0);
    for (std::size_t i = 0; i < circuit.ops.size(); ++i) {  // 全部 u1 同值
      if (circuit.ops[i].type == GateType::P) {
        CAPTURE(i);
        CHECK(circuit.ops[i].params[0] == 6.5827273);
      }
    }
    REQUIRE(circuit.barriers.size() == 1);
    CHECK(circuit.barriers[0].before_op_index == 462);
    require_readouts_sequential(circuit, 24, 0);
  }

  SECTION("qft_n24 scales to 1404 gates with pi fractions") {
    const Circuit circuit = load_qasm2(corpus_path("qft_n24.qasm"));
    REQUIRE_NOTHROW(validate_circuit(circuit));
    CHECK(circuit.num_qubits == 24);
    CHECK(circuit.num_clbits == 48);
    REQUIRE(circuit.ops.size() == 1404);
    CHECK(count_gates(circuit, GateType::H) == 24);
    CHECK(count_gates(circuit, GateType::P) == 828);   // u1(pi/2^k) 与负角
    CHECK(count_gates(circuit, GateType::CX) == 552);
    CHECK(circuit.ops[0].type == GateType::H);
    CHECK(circuit.ops[0].qubits[0] == 0);
    CHECK(circuit.ops[1].type == GateType::P);  // 首个 u1(pi/4) q[1]
    CHECK(circuit.ops[1].qubits[0] == 1);
    CHECK(circuit.ops[1].params[0] == kPi / 4.0);
    CHECK(circuit.ops[1403].type == GateType::H);
    CHECK(circuit.ops[1403].qubits[0] == 23);
    REQUIRE(circuit.barriers.size() == 1);
    CHECK(circuit.barriers[0].before_op_index == 1404);
    require_readouts_sequential(circuit, 24, 24);
  }

  SECTION("qsvm_n24 mixes u1 and rz with decimal angles") {
    const Circuit circuit = load_qasm2(corpus_path("qsvm_n24.qasm"));
    REQUIRE_NOTHROW(validate_circuit(circuit));
    CHECK(circuit.num_qubits == 24);
    CHECK(circuit.num_clbits == 48);  // c0[24] 未使用 + meas[24]
    REQUIRE(circuit.ops.size() == 234);
    CHECK(count_gates(circuit, GateType::H) == 48);
    CHECK(count_gates(circuit, GateType::P) == 24);
    CHECK(count_gates(circuit, GateType::CX) == 92);
    CHECK(count_gates(circuit, GateType::RZ) == 70);
    CHECK(find_gate(circuit, GateType::P, 1.6414523, 0) < circuit.ops.size());
    CHECK(find_gate(circuit, GateType::RZ, 0.57960616, 1) < circuit.ops.size());
    CHECK(circuit.ops[0].type == GateType::H);
    CHECK(circuit.ops[0].qubits[0] == 0);
    CHECK(circuit.ops[233].type == GateType::H);
    CHECK(circuit.ops[233].qubits[0] == 23);
    REQUIRE(circuit.barriers.size() == 1);
    CHECK(circuit.barriers[0].before_op_index == 234);
    require_readouts_sequential(circuit, 24, 24);
  }

  SECTION("cc_n24 is rejected and the dynamic operation is located") {
    try {
      load_qasm2(corpus_path("cc_n24.qasm"));
      FAIL("cc_n24.qasm must be rejected (dynamic circuit)");
    } catch (const QasmError& error) {
      CHECK(error.kind() == QasmErrorKind::Unsupported);
      CHECK(error.line() == 52);  // 首个 if(c0==0) x q0[23];
      CHECK(error.column() == 1);
      CHECK(std::string(error.what()).find("if") != std::string::npos);
    }
  }
}
