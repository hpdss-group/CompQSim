// 公共执行入口 simulate() 的构建形态契约(CPU-only):
//   无 MPI 构建 —— 明确报"execution engine not built",不伪造结果(stub)。
// 真实执行路径的端到端用例(Bell、identity/barrier)在
// tests/hip/simulate_public_tests.cpp(E2E 档,经 session main 运行);
// HIP=OFF+MPI=ON 的行为由 dist 目标侧测试覆盖。
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/result.hpp>
#include <compqsim/simulator.hpp>

using compqsim::CircuitBuilder;
using compqsim::Options;

#if !COMPQSIM_TESTS_HAS_MPI

TEST_CASE("simulate reports the missing execution engine", "[simulate]") {
  const auto circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();
  Options options;
  options.codec = "raw";

  bool threw = false;
  std::string message;
  try {
    static_cast<void>(compqsim::simulate(circuit, options));
  } catch (const std::runtime_error& e) {
    threw = true;
    message = e.what();
  }
  REQUIRE(threw);
  CHECK(message.find("execution engine not built") != std::string::npos);
}

TEST_CASE("result metadata queries report the missing execution engine", "[simulate]") {
  const compqsim::SimulationResult result;
  CHECK_THROWS_WITH(result.stats(), "compqsim: execution engine not built");
  CHECK_THROWS_WITH(result.storage_summary(), "compqsim: execution engine not built");
}

#endif
