// 公共执行入口 simulate() 的最低限度行为:
//   HIP+MPI 构建 —— 端到端跑通 Bell 态并核对振幅(链接了分布式引擎);
//   其余构建 —— 明确报"execution engine not built",不伪造结果(stub)。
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

#if COMPQSIM_TESTS_HAS_HIP && COMPQSIM_TESTS_HAS_MPI

#include <compqsim/execution_session.hpp>

namespace {

// 单例会话 guard:本 TU 内首个用例初始化,进程退出前由 atexit 释放
//(Catch2 无统一收尾钩子;singleton 会话生命周期覆盖全部用例)。
compqsim::ExecutionSessionInfo ensure_session() {
  static const compqsim::ExecutionSessionInfo info = [] {
    int argc = 1;
    char arg0[] = "compqsim_tests";
    char* argv0[] = {arg0, nullptr};
    char** argv = argv0;
    return compqsim::initialize_execution_session(argc, argv);
  }();
  return info;
}

}  // namespace

TEST_CASE("simulate produces the bell state end to end", "[simulate]") {
  ensure_session();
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
  ensure_session();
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

#elif !COMPQSIM_TESTS_HAS_MPI

TEST_CASE("simulate reports the missing execution engine", "[simulate]") {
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
  CHECK(message.find("execution engine not built") != std::string::npos);
}

#else
// HIP=OFF + MPI=ON:dist 引擎已链接但无 HIP 后端 —— simulate 在会话/上下文
// 检查处抛错;行为断言由 dist 目标侧测试覆盖,此处不重复。
#endif
