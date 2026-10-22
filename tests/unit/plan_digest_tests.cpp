// plan_fingerprint 纯函数契约(头注释自述"纯函数,可单测"——补齐)。
// 只断言语义:哪些输入变化必须改变指纹、哪些 rank 本地/性能参数必须
// 不改变;不钉任何哈希常量,不把无碰撞写成保证(仅在同输入下要求稳定)。
#include <catch2/catch_test_macros.hpp>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/simulator.hpp>
#include "planner/planner.hpp"
#include "runtime/plan_digest.hpp"

using compqsim::CircuitBuilder;
using compqsim::Options;

namespace {

std::uint64_t fingerprint_of(const compqsim::Circuit& circuit, const Options& options) {
  return compqsim::plan_fingerprint(circuit, compqsim::plan(circuit, options), options);
}

}  // namespace

TEST_CASE("plan fingerprint is stable for identical inputs", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).rz(0.4, 3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;
  CHECK(fingerprint_of(circuit, options) == fingerprint_of(circuit, options));
  // 不同 Options 对象、相同语义 → 相同指纹(逐字段拷贝)。
  Options copy = options;
  copy.device_id = 12345;
  CHECK(fingerprint_of(circuit, copy) == fingerprint_of(circuit, options));
}

TEST_CASE("plan fingerprint tracks result-affecting semantics", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;
  const std::uint64_t base = fingerprint_of(circuit, options);

  SECTION("circuit content") {
    const auto other = CircuitBuilder(6).h(0).cnot(0, 5).t(1).build();  // 改一个门
    CHECK(fingerprint_of(other, options) != base);
  }
  SECTION("global phase") {
    auto phased = circuit;
    phased.global_phase = 0.5;
    CHECK(fingerprint_of(phased, options) != base);
  }
  SECTION("codec with its error bound") {
    Options hip = options;
    hip.codec = "hipszp";
    hip.abs_error_bound = 1e-6;  // hipszp 要求误差界二选一(Options 校验)
    CHECK(fingerprint_of(circuit, hip) != base);
    // 同 codec、不同 eb → 指纹仍须不同(误差预算影响数值)。
    Options eb2 = hip;
    eb2.abs_error_bound = 1e-9;
    CHECK(fingerprint_of(circuit, eb2) != fingerprint_of(circuit, hip));
    // rel 模式与 abs 模式 → 指纹不同(误差界语义进入计划指纹)。
    Options rel = options;
    rel.codec = "hipszp";
    rel.rel_error_bound = 1e-4;
    CHECK(fingerprint_of(circuit, rel) != fingerprint_of(circuit, hip));
  }
  SECTION("layout via block/group qubits") {
    Options wider = options;
    wider.block_qubits = 3;
    CHECK(fingerprint_of(circuit, wider) != base);
    Options grouped = options;
    grouped.group_qubits = 5;
    CHECK(fingerprint_of(circuit, grouped) != base);
  }
}

TEST_CASE("plan fingerprint excludes rank-local and performance knobs", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;
  const std::uint64_t base = fingerprint_of(circuit, options);

  Options tuned = options;
  tuned.device_id = 7;                 // rank 本地属性
  tuned.aggregate_blocks = 64;         // 纯性能参数
  tuned.aggregate_bytes = 1 << 20;
  tuned.window_host_budget_mb = 8;
  tuned.host_memory_budget_mb = 4;
  CHECK(fingerprint_of(circuit, tuned) == base);
}
