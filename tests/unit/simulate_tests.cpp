// 公开执行入口在第一阶段必须明确报告“尚未实现”，不得伪造结果。
#include <catch2/catch_test_macros.hpp>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/simulator.hpp>
#include <stdexcept>
#include <string>

using compqsim::CircuitBuilder;
using compqsim::Options;

TEST_CASE("simulate reports not implemented", "[simulate]") {
  const auto circuit = CircuitBuilder(2).h(0).cnot(0, 1).build();
  const Options options;

  bool threw = false;
  std::string message;
  try {
    static_cast<void>(compqsim::simulate(circuit, options));
  } catch (const std::logic_error& e) {
    threw = true;
    message = e.what();
  }
  REQUIRE(threw);
  CHECK(message.find("not implemented") != std::string::npos);
}
