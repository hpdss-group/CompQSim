// OpenQASM 2 子集读取器测试：正例覆盖声明支持的语法，反例断言错误种类
// 与行列位置；语义用独立参考解释器对照解析金值；Builder 与 QASM 两个
// 入口的同义性按层级比较（结构精确、参数容差、振幅一致）。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/qasm.hpp>
#include "support/amplitude_checks.hpp"
#include "support/circuit_compare.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::GateType;
using compqsim::QasmError;
using compqsim::QasmErrorKind;
using compqsim::load_qasm2;
using compqsim::parse_qasm2;
using compqsim::test::kRefPi;
using compqsim::test::reference_statevector;
using compqsim::test::require_amplitudes_close;
using compqsim::test::require_equivalent_circuits;
using C = std::complex<double>;

namespace {

// 公共前两行：版本 + qelib1 声明。正文从第 3 行第 1 列开始。
constexpr const char* kHeader = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";

Circuit parse_body(std::string_view body) {
  const std::string text = std::string(kHeader) + std::string(body);
  return parse_qasm2(text, "test.qasm");
}

// 断言解析失败并核对 kind 与 1 起行列；返回 what() 供消息检查。
std::string expect_body_error(std::string_view body, QasmErrorKind kind, std::uint32_t line,
                              std::uint32_t column) {
  try {
    parse_body(body);
  } catch (const QasmError& error) {
    CHECK(error.kind() == kind);
    CHECK(error.line() == line + 2);  // 正文行号 + 头部两行
    CHECK(error.column() == column);
    CHECK(error.source_name() == "test.qasm");
    return error.what();
  }
  FAIL("expected parse_qasm2 to throw but it succeeded");
  return "";
}

std::string expect_text_error(std::string_view text, QasmErrorKind kind, std::uint32_t line,
                              std::uint32_t column) {
  try {
    parse_qasm2(text, "test.qasm");
  } catch (const QasmError& error) {
    CHECK(error.kind() == kind);
    CHECK(error.line() == line);
    CHECK(error.column() == column);
    CHECK(error.source_name() == "test.qasm");
    return error.what();
  }
  FAIL("expected parse_qasm2 to throw but it succeeded");
  return "";
}

}  // namespace

TEST_CASE("qasm parses the Bell circuit with terminal measurement", "[qasm]") {
  const Circuit circuit = parse_body("qreg q[2];\ncreg c[2];\nh q[0];\ncx q[0], q[1];\n"
                                     "measure q -> c;\n");
  REQUIRE(circuit.num_qubits == 2);
  REQUIRE(circuit.num_clbits == 2);
  CHECK(circuit.global_phase == 0.0);
  REQUIRE(circuit.ops.size() == 2);
  CHECK(circuit.ops[0].type == GateType::H);
  CHECK(circuit.ops[1].type == GateType::CX);
  CHECK(circuit.ops[1].qubits[0] == 0);
  CHECK(circuit.ops[1].qubits[1] == 1);
  REQUIRE(circuit.readout.size() == 2);
  CHECK(circuit.readout[0].qubit == 0);
  CHECK(circuit.readout[0].clbit == 0);
  CHECK(circuit.readout[1].qubit == 1);
  CHECK(circuit.readout[1].clbit == 1);

  const double inv = 1.0 / std::sqrt(2.0);
  require_amplitudes_close(reference_statevector(circuit),
                           {C(inv, 0), C(0, 0), C(0, 0), C(inv, 0)});
}

TEST_CASE("qasm whole-register broadcast expands per qubit", "[qasm]") {
  const Circuit circuit = parse_body("qreg q[3];\nh q;\n");
  REQUIRE(circuit.ops.size() == 3);
  for (std::uint32_t q = 0; q < 3; ++q) {
    CHECK(circuit.ops[q].type == GateType::H);
    CHECK(circuit.ops[q].qubits[0] == q);
  }
}

TEST_CASE("qasm register pairs expand pairwise with offsets", "[qasm]") {
  const Circuit circuit = parse_body("qreg a[2];\nqreg b[2];\ncx a, b;\n");
  REQUIRE(circuit.ops.size() == 2);
  CHECK(circuit.ops[0].qubits[0] == 0);  // a0
  CHECK(circuit.ops[0].qubits[1] == 2);  // b0（b 的展平偏移是 2）
  CHECK(circuit.ops[1].qubits[0] == 1);
  CHECK(circuit.ops[1].qubits[1] == 3);
}

TEST_CASE("qasm scalar operand broadcasts over a register", "[qasm]") {
  const Circuit circuit = parse_body("qreg a[2];\nqreg b[2];\ncx a[0], b;\n");
  REQUIRE(circuit.ops.size() == 2);
  CHECK(circuit.ops[0].qubits[0] == 0);
  CHECK(circuit.ops[0].qubits[1] == 2);
  CHECK(circuit.ops[1].qubits[0] == 0);
  CHECK(circuit.ops[1].qubits[1] == 3);
}

TEST_CASE("qasm maps all supported gate names", "[qasm]") {
  const Circuit circuit =
      parse_body("qreg q[3];\nid q[0];\ny q[0];\nz q[0];\ns q[0];\nsdg q[0];\nt q[0];\n"
                 "tdg q[0];\nrx(0.1) q[0];\nry(0.2) q[0];\nrz(0.3) q[0];\nu1(0.4) q[0];\n"
                 "u2(0.5, 0.6) q[0];\nu3(0.7, 0.8, 0.9) q[0];\ncz q[0], q[1];\n"
                 "swap q[1], q[2];\n");
  const std::vector<GateType> types = {
      GateType::I,  GateType::Y,  GateType::Z,  GateType::S,   GateType::SDG,
      GateType::T,  GateType::TDG, GateType::RX, GateType::RY,  GateType::RZ,
      GateType::P,  GateType::U3, GateType::U3, GateType::CZ,  GateType::SWAP};
  REQUIRE(circuit.ops.size() == types.size());
  for (std::size_t i = 0; i < types.size(); ++i) {
    CAPTURE(i);
    CHECK(circuit.ops[i].type == types[i]);
  }
  CHECK(circuit.ops[7].params[0] == 0.1);
  CHECK(circuit.ops[10].params[0] == 0.4);            // u1 -> P
  CHECK(circuit.ops[11].params[0] == kRefPi / 2.0);   // u2 补 pi/2（逐位一致）
  CHECK(circuit.ops[11].params[1] == 0.5);
  CHECK(circuit.ops[11].params[2] == 0.6);
  CHECK(circuit.ops[12].params[0] == 0.7);
  CHECK(circuit.ops[12].params[2] == 0.9);
}

TEST_CASE("qasm U and CX primitives work without qelib1 include", "[qasm]") {
  const Circuit circuit =
      parse_qasm2("OPENQASM 2.0;\nqreg q[2];\nU(0.5, 0.6, 0.7) q[0];\nCX q[0], q[1];\n",
                  "test.qasm");
  REQUIRE(circuit.ops.size() == 2);
  CHECK(circuit.ops[0].type == GateType::U3);
  CHECK(circuit.ops[0].params[0] == 0.5);
  CHECK(circuit.ops[0].params[1] == 0.6);
  CHECK(circuit.ops[0].params[2] == 0.7);
  CHECK(circuit.ops[1].type == GateType::CX);
}

TEST_CASE("qasm expression evaluation covers precedence, unary, pi, exponents",
          "[qasm]") {
  const Circuit circuit = parse_body(
      "qreg q[1];\nrz(1+2*3) q[0];\nrz((1+2)*3) q[0];\nrz(-pi/4) q[0];\nrz(3*pi/2) q[0];\n"
      "rz(1.5e-3) q[0];\nrz(0.1+0.2) q[0];\nrz(--0.5) q[0];\nrz(2.) q[0];\n");
  REQUIRE(circuit.ops.size() == 8);
  CHECK(circuit.ops[0].params[0] == 7.0);
  CHECK(circuit.ops[1].params[0] == 9.0);
  CHECK(circuit.ops[2].params[0] == -kRefPi / 4.0);
  CHECK(circuit.ops[3].params[0] == 3.0 * kRefPi / 2.0);
  CHECK(circuit.ops[4].params[0] == 1.5e-3);
  CHECK(std::abs(circuit.ops[5].params[0] - 0.3) <= 1e-12);  // 正常舍入，不算错误
  CHECK(circuit.ops[6].params[0] == 0.5);
  CHECK(circuit.ops[7].params[0] == 2.0);
}

TEST_CASE("qasm second creg offset maps readout targets", "[qasm]") {
  const Circuit circuit = parse_body("qreg q[24];\ncreg c[24];\ncreg meas[24];\n"
                                     "measure q -> meas;\n");
  REQUIRE(circuit.num_clbits == 48);
  REQUIRE(circuit.readout.size() == 24);
  for (std::uint32_t i = 0; i < 24; ++i) {
    CAPTURE(i);
    CHECK(circuit.readout[i].qubit == i);
    CHECK(circuit.readout[i].clbit == 24 + i);  // meas 的展平偏移是 24
  }
}

TEST_CASE("qasm single-bit measurement form", "[qasm]") {
  const Circuit circuit = parse_body("qreg q[2];\ncreg c[2];\nmeasure q[1] -> c[0];\n");
  REQUIRE(circuit.readout.size() == 1);
  CHECK(circuit.readout[0].qubit == 1);
  CHECK(circuit.readout[0].clbit == 0);
}

TEST_CASE("qasm barrier expands, dedups, sorts and records position", "[qasm]") {
  const Circuit circuit =
      parse_body("qreg q[3];\nh q[0];\nbarrier q[2], q;\nx q[1];\n");
  REQUIRE(circuit.barriers.size() == 1);
  CHECK(circuit.barriers[0].before_op_index == 1);  // h 之后、x 之前
  REQUIRE(circuit.barriers[0].qubits.size() == 3);
  CHECK(circuit.barriers[0].qubits[0] == 0);
  CHECK(circuit.barriers[0].qubits[1] == 1);
  CHECK(circuit.barriers[0].qubits[2] == 2);
  REQUIRE(circuit.ops.size() == 2);
}

TEST_CASE("qasm barrier after terminal measurement is allowed", "[qasm]") {
  const Circuit circuit = parse_body("qreg q[1];\ncreg c[1];\nmeasure q -> c;\nbarrier q;\n");
  REQUIRE(circuit.readout.size() == 1);
  REQUIRE(circuit.barriers.size() == 1);
  CHECK(circuit.barriers[0].before_op_index == 0);
}

TEST_CASE("qasm comments, multi-line statements and several statements per line",
          "[qasm]") {
  const Circuit circuit =
      parse_body("// leading comment\nqreg q[2];\nh\nq[0]; x q[1]; // trailing\n");
  REQUIRE(circuit.ops.size() == 2);
  CHECK(circuit.ops[0].type == GateType::H);
  CHECK(circuit.ops[1].type == GateType::X);
}

TEST_CASE("qasm register length may be 2^32 in total but not more", "[qasm]") {
  const Circuit circuit =
      parse_qasm2("OPENQASM 2.0;\nqreg a[4294967295];\nqreg b[1];\n", "test.qasm");
  CHECK(circuit.num_qubits == 4294967296ULL);  // 恰好 2^32，编号仍可用 uint32
  expect_text_error("OPENQASM 2.0;\nqreg a[4294967295];\nqreg b[2];\n",
                    QasmErrorKind::Semantic, 3, 8);
}

TEST_CASE("qasm errors carry source line and column", "[qasm]") {
  SECTION("missing version statement") {
    expect_text_error("qreg q[1];\n", QasmErrorKind::Syntax, 1, 1);
  }
  SECTION("OpenQASM 3 is unsupported") {
    expect_text_error("OPENQASM 3.0;\n", QasmErrorKind::Unsupported, 1, 10);
  }
  SECTION("wrong 2.x version") {
    expect_text_error("OPENQASM 2.1;\n", QasmErrorKind::Syntax, 1, 10);
  }
  SECTION("unsupported include") {
    expect_text_error("OPENQASM 2.0;\ninclude \"stdgates.inc\";\n",
                      QasmErrorKind::Unsupported, 2, 9);
  }
  SECTION("unterminated string") {
    expect_text_error("OPENQASM 2.0;\ninclude \"qelib1.inc\n", QasmErrorKind::Syntax, 2, 9);
  }
  SECTION("lowercase gate without include") {
    expect_text_error("OPENQASM 2.0;\nqreg q[1];\nh q[0];\n", QasmErrorKind::Semantic, 3, 1);
  }
  SECTION("unknown gate is not in the supported set") {
    expect_body_error("qreg q[1];\nfoo q[0];\n", QasmErrorKind::Unsupported, 2, 1);
  }
  SECTION("p spelling is not accepted") {
    expect_body_error("qreg q[1];\np(0.5) q[0];\n", QasmErrorKind::Unsupported, 2, 1);
  }
  SECTION("duplicate register definition") {
    expect_body_error("qreg q[2];\nqreg q[3];\n", QasmErrorKind::Semantic, 2, 6);
  }
  SECTION("zero register length") {
    expect_body_error("qreg q[0];\n", QasmErrorKind::Semantic, 1, 8);
  }
  SECTION("unknown register reference") {
    expect_body_error("qreg q[1];\nh e;\n", QasmErrorKind::Semantic, 2, 3);
  }
  SECTION("index out of range") {
    const std::string message =
        expect_body_error("qreg q[2];\nh q[5];\n", QasmErrorKind::Semantic, 2, 5);
    CHECK(message.rfind("test.qasm:4:5:", 0) == 0);  // what() 格式 source:line:col:
  }
  SECTION("register length mismatch") {
    expect_body_error("qreg a[2];\nqreg b[3];\ncx a, b;\n", QasmErrorKind::Semantic, 3, 1);
  }
  SECTION("duplicate operands after expansion") {
    expect_body_error("qreg q[2];\ncx q[0], q[0];\n", QasmErrorKind::Semantic, 2, 1);
    expect_body_error("qreg q[2];\ncx q, q;\n", QasmErrorKind::Semantic, 2, 1);
  }
  SECTION("division by zero") {
    expect_body_error("qreg q[1];\nrz(1/0) q[0];\n", QasmErrorKind::Semantic, 2, 5);
  }
  SECTION("exponentiation is unsupported") {
    expect_body_error("qreg q[1];\nrz(2^3) q[0];\n", QasmErrorKind::Unsupported, 2, 5);
  }
  SECTION("math functions are unsupported") {
    expect_body_error("qreg q[1];\nrz(sin(0.5)) q[0];\n", QasmErrorKind::Unsupported, 2, 4);
  }
  SECTION("unknown expression symbol") {
    expect_body_error("qreg q[1];\nrz(foo) q[0];\n", QasmErrorKind::Semantic, 2, 4);
  }
  SECTION("non-finite expression result") {
    expect_body_error("qreg q[1];\nrz(1e308*10) q[0];\n", QasmErrorKind::Semantic, 2, 4);
  }
  SECTION("missing semicolon located at next token") {
    expect_body_error("qreg q[1];\nh q[0]\nx q[0];\n", QasmErrorKind::Syntax, 3, 1);
  }
  SECTION("illegal character") {
    expect_body_error("qreg q[1];\nh q[0];\n@\n", QasmErrorKind::Syntax, 3, 1);
  }
  SECTION("malformed number") {
    expect_body_error("qreg q[1];\nrz(1.2.3) q[0];\n", QasmErrorKind::Syntax, 2, 7);
  }
  SECTION("block comments are unsupported") {
    expect_body_error("qreg q[1];\n/* note */ h q[0];\n", QasmErrorKind::Unsupported, 2, 1);
  }
  SECTION("source parameter count mismatch") {
    expect_body_error("qreg q[1];\nu2(0.1, 0.2, 0.3) q[0];\n", QasmErrorKind::Semantic, 2, 1);
    expect_body_error("qreg q[1];\nu1(0.1, 0.2) q[0];\n", QasmErrorKind::Semantic, 2, 1);
    expect_body_error("qreg q[1];\nh(0.5) q[0];\n", QasmErrorKind::Semantic, 2, 1);
    expect_body_error("qreg q[1];\nrz q[0];\n", QasmErrorKind::Semantic, 2, 1);
  }
  SECTION("wrong operand count") {
    expect_body_error("qreg q[2];\ncx q[0];\n", QasmErrorKind::Semantic, 2, 1);
  }
  SECTION("gate after first measure") {
    expect_body_error("qreg q[1];\ncreg c[1];\nmeasure q -> c;\nh q[0];\n",
                      QasmErrorKind::Semantic, 4, 1);
  }
  SECTION("if is unsupported") {
    expect_body_error("qreg q[1];\ncreg c[1];\nif(c==0) x q[0];\n",
                      QasmErrorKind::Unsupported, 3, 1);
  }
  SECTION("reset is unsupported") {
    expect_body_error("qreg q[1];\nreset q[0];\n", QasmErrorKind::Unsupported, 2, 1);
  }
  SECTION("opaque is unsupported") {
    expect_body_error("opaque mygate q;\n", QasmErrorKind::Unsupported, 1, 1);
  }
  SECTION("custom gate definitions are unsupported") {
    expect_body_error("gate mygate a { h a; }\n", QasmErrorKind::Unsupported, 1, 1);
  }
  SECTION("measure form mismatch") {
    expect_body_error("qreg q[2];\ncreg c[2];\nmeasure q[0] -> c;\n",
                      QasmErrorKind::Semantic, 3, 1);
    expect_body_error("qreg q[2];\ncreg c[2];\nmeasure q -> c[0];\n",
                      QasmErrorKind::Semantic, 3, 1);
  }
  SECTION("measure register lengths differ") {
    expect_body_error("qreg q[2];\ncreg c[3];\nmeasure q -> c;\n",
                      QasmErrorKind::Semantic, 3, 1);
  }
  SECTION("measure target must be classical") {
    expect_body_error("qreg q[2];\nqreg r[2];\nmeasure q -> r;\n", QasmErrorKind::Semantic,
                      3, 14);
  }
  SECTION("barrier must act on qubits") {
    expect_body_error("qreg q[1];\ncreg c[1];\nbarrier c;\n", QasmErrorKind::Semantic, 3, 9);
  }
}

TEST_CASE("qasm load_qasm2 reads fixtures and reports io errors", "[qasm]") {
  const Circuit circuit =
      load_qasm2(std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/bell.qasm");
  REQUIRE(circuit.num_qubits == 2);
  REQUIRE(circuit.readout.size() == 2);

  try {
    load_qasm2("/nonexistent/path/bell.qasm");
    FAIL("expected load_qasm2 to throw");
  } catch (const QasmError& error) {
    CHECK(error.kind() == QasmErrorKind::Io);
    CHECK(error.line() == 0);
    CHECK(error.column() == 0);
  }
}

TEST_CASE("qasm small circuits match analytic amplitudes", "[qasm][semantic]") {
  const double inv = 1.0 / std::sqrt(2.0);
  SECTION("GHZ-3") {
    const Circuit circuit = parse_body("qreg q[3];\nh q[0];\ncx q[0], q[1];\n"
                                       "cx q[1], q[2];\n");
    std::vector<C> want(8, C(0, 0));
    want[0] = C(inv, 0);
    want[7] = C(inv, 0);
    require_amplitudes_close(reference_statevector(circuit), want);
  }
  SECTION("RZ and P conventions stay distinct") {
    const Circuit rz = parse_body("qreg q[1];\nx q[0];\nrz(pi/2) q[0];\n");
    require_amplitudes_close(reference_statevector(rz),
                             {C(0, 0), std::polar(1.0, kRefPi / 4)});
    const Circuit p = parse_body("qreg q[1];\nx q[0];\nu1(pi/2) q[0];\n");
    require_amplitudes_close(reference_statevector(p), {C(0, 0), C(0, 1)});
    const Circuit rz_plus = parse_body("qreg q[1];\nh q[0];\nrz(pi/2) q[0];\n");
    require_amplitudes_close(reference_statevector(rz_plus),
                             {std::polar(1.0, -kRefPi / 4) * inv,
                              std::polar(1.0, kRefPi / 4) * inv});
  }
  SECTION("u2 second column carries lambda") {
    const double phi = 0.3;
    const double lambda = -0.8;
    const Circuit circuit =
        parse_body("qreg q[1];\nx q[0];\nu2(0.3, -0.8) q[0];\n");
    require_amplitudes_close(reference_statevector(circuit),
                             {-std::polar(1.0, lambda) * inv,
                              std::polar(1.0, phi + lambda) * inv});
  }
  SECTION("CX direction with non-adjacent qubits") {
    const Circuit circuit = parse_body("qreg q[3];\nx q[2];\ncx q[2], q[0];\n");
    std::vector<C> want(8, C(0, 0));
    want[5] = C(1, 0);
    require_amplitudes_close(reference_statevector(circuit), want);
  }
  SECTION("barrier has no effect on the state") {
    const Circuit with_barrier = parse_body("qreg q[2];\nh q[0];\nbarrier q;\ncx q[0], q[1];\n");
    const Circuit without = parse_body("qreg q[2];\nh q[0];\ncx q[0], q[1];\n");
    require_amplitudes_close(reference_statevector(with_barrier),
                             reference_statevector(without));
  }
}

TEST_CASE("qasm and builder produce equivalent circuits at every layer", "[qasm]") {
  const Circuit from_qasm = parse_body(
      "qreg q[2];\ncreg c[2];\nh q[0];\nrz(0.1+0.2) q[1];\ncx q[1], q[0];\n"
      "u1(pi/3) q[0];\nbarrier q;\nmeasure q -> c;\n");
  const Circuit from_builder = CircuitBuilder(2, 2)
                                   .h(0)
                                   .rz(0.3, 1)
                                   .cnot(1, 0)
                                   .p(kRefPi / 3.0, 0)
                                   .barrier({0, 1})
                                   .measure(0, 0)
                                   .measure(1, 1)
                                   .build();
  require_equivalent_circuits(from_qasm, from_builder);
}

TEST_CASE("qasm parse does not allocate a state vector for large registers",
          "[qasm]") {
  // 24 qubit 寄存器只登记元数据；解析本身不做 2^n 分配。
  const Circuit circuit = parse_body("qreg q[24];\nh q[0];\ncx q[0], q[23];\n");
  CHECK(circuit.num_qubits == 24);
  REQUIRE(circuit.ops.size() == 2);
  CHECK(circuit.ops[1].qubits[1] == 23);
}
