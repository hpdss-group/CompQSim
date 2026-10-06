#include <catch2/catch_test_macros.hpp>

#include <compqsim/circuit_builder.hpp>
#include <stdexcept>

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::GateType;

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
}
