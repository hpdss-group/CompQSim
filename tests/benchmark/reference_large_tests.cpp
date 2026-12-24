#include <catch2/catch_test_macros.hpp>

#include "../../benchmark/circuit/reference_large.hpp"
#include "../support/reference_sim.hpp"

#include <cmath>
#include <complex>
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

TEST_CASE("large reference matches analytic Bell amplitudes and global phase",
          "[benchmark][reference_large]") {
  using compqsim::GateType;
  compqsim::Circuit circuit;
  circuit.num_qubits = 2;
  circuit.global_phase = .173;
  circuit.ops.push_back({GateType::H, {0}, {}});
  circuit.ops.push_back({GateType::CX, {0, 1}, {}});
  const auto actual = compqsim::large_reference::reference_statevector(circuit);
  REQUIRE(actual.size() == 4);
  const std::complex<double> amp = std::polar(1.0, .173) * (1.0 / std::sqrt(2.0));
  CHECK(std::abs(actual[0] - amp) < 1e-12);
  CHECK(std::abs(actual[3] - amp) < 1e-12);
  CHECK(std::abs(actual[1]) < 1e-12);
  CHECK(std::abs(actual[2]) < 1e-12);
}
