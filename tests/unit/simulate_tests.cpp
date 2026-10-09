// 公共执行入口 simulate() 的最低限度行为:
//   HIP 构建 —— 端到端跑通 Bell 态并核对振幅(链接了真工厂);
//   CPU 构建 —— 明确报"backend not built",不伪造结果(工厂 stub)。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/simulator.hpp>

using compqsim::CircuitBuilder;
using compqsim::Options;

#if COMPQSIM_TESTS_HAS_HIP

TEST_CASE("simulate produces the bell state end to end", "[simulate]") {
  const auto circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();
  const Options options;
  auto result = compqsim::simulate(circuit, options);

  const double inv_sqrt2 = std::sqrt(0.5);
  CHECK(result.num_qubits() == 2);
  CHECK(std::abs(result.amplitude(0).real() - inv_sqrt2) < 1e-12);
  CHECK(std::abs(result.amplitude(0).imag()) < 1e-12);
  CHECK(std::abs(result.amplitude(3).real() - inv_sqrt2) < 1e-12);
  CHECK(std::abs(result.amplitude(1)) < 1e-12);
  CHECK(std::abs(result.amplitude(2)) < 1e-12);
  CHECK(std::abs(result.norm() - 1.0) < 1e-12);
  CHECK(std::abs(result.probability(0) - 0.5) < 1e-12);
}

TEST_CASE("simulate runs identity-only circuits with barriers", "[simulate]") {
  // 全 I 门 + barrier 是合法输入:空计划 + barrier 无执行语义,
  // 端到端保持 |0..0> 而非报错。
  const auto circuit = CircuitBuilder(2).id(0).barrier({0, 1}).id(1).build();
  const Options options;
  auto result = compqsim::simulate(circuit, options);

  CHECK(result.num_qubits() == 2);
  CHECK(std::abs(result.amplitude(0) - 1.0) < 1e-12);
  CHECK(std::abs(result.amplitude(3)) < 1e-12);
  CHECK(std::abs(result.norm() - 1.0) < 1e-12);
}

#else

TEST_CASE("simulate reports the missing hip backend", "[simulate]") {
  const auto circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();
  const Options options;

  bool threw = false;
  std::string message;
  try {
    static_cast<void>(compqsim::simulate(circuit, options));
  } catch (const std::runtime_error& e) {
    threw = true;
    message = e.what();
  }
  REQUIRE(threw);
  CHECK(message.find("HIP backend not built") != std::string::npos);
}

#endif
