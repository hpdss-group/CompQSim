#include <catch2/catch_test_macros.hpp>

#include "../../benchmark/circuit/reference_large.hpp"
#include "../support/reference_sim.hpp"

#include <limits>

TEST_CASE("large reference checks 32-bit extent and memory before allocation",
          "[benchmark][reference_large]") {
  using namespace compqsim::large_reference;
  CHECK(checked_state_bytes(0) == 16);
  CHECK(checked_state_bytes(28) == (std::uint64_t{4} << 30));
  CHECK(checked_state_bytes(32) == (std::uint64_t{64} << 30));
  CHECK_THROWS_AS(checked_state_bytes(33), std::invalid_argument);
  CHECK_THROWS_AS(checked_state_bytes(std::numeric_limits<std::size_t>::max()),
                  std::invalid_argument);
  CHECK(ref_detail::bit_set(std::size_t{1} << 31, 31));
  CHECK_FALSE(ref_detail::bit_set(std::size_t{1} << 31, 30));
  compqsim::Circuit circuit;
  circuit.num_qubits = 32;
  CHECK_THROWS_AS(reference_statevector(circuit), std::length_error);
  circuit.num_qubits = 6;
  CHECK_THROWS_AS(reference_statevector(circuit, 16 * 64 - 1), std::length_error);
  CHECK(reference_statevector(circuit, 16 * 64).size() == 64);
  // The generic small-state oracle retains its original independent boundary.
  CHECK(compqsim::test::kRefMaxQubits == 20);
}

TEST_CASE("parallel large reference preserves all gate formulas and global phase",
          "[benchmark][reference_large]") {
  using compqsim::GateOp;
  using compqsim::GateType;
  for (std::size_t qubits : {std::size_t{4}, std::size_t{12}}) {
    CAPTURE(qubits);
    compqsim::Circuit circuit;
    circuit.num_qubits = qubits;
    circuit.global_phase = .173;
    const auto highest = static_cast<std::uint32_t>(qubits - 1);
    for (std::uint32_t q = 0; q < qubits; ++q) {
      circuit.ops.push_back({GateType::RY, {q}, {.13 + .07 * q, 0, 0}});
      circuit.ops.push_back({GateType::P, {q}, {.03 + .11 * q, 0, 0}});
    }
    for (GateType gate : {GateType::I, GateType::X, GateType::Y, GateType::Z,
                         GateType::H, GateType::S, GateType::SDG, GateType::T,
                         GateType::TDG, GateType::RX, GateType::RY, GateType::RZ,
                         GateType::P, GateType::U3})
      circuit.ops.push_back({gate, {highest}, {.371, -.219, .537}});
    circuit.ops.push_back({GateType::CX, {highest, 0}, {}});
    circuit.ops.push_back({GateType::CX, {0, highest}, {}});
    circuit.ops.push_back({GateType::CZ, {1, highest}, {}});
    circuit.ops.push_back({GateType::SWAP, {highest, 2}, {}});
    const auto expected = compqsim::test::reference_statevector(circuit);
    const auto actual = compqsim::large_reference::reference_statevector(circuit);
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) CHECK(actual[i] == expected[i]);
  }
}
