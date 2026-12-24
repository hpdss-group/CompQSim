// startup_digest(input+structure) 纯函数契约(头注释自述"纯函数,可单测"——补齐)。
// 只断言语义:哪些输入变化必须改变指纹、哪些 rank 本地/性能参数必须
// 不改变;不钉任何哈希常量,不把无碰撞写成保证(仅在同输入下要求稳定)。
#include <catch2/catch_test_macros.hpp>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include <compqsim/simulator.hpp>
#include "core/fnv1a.hpp"
#include "planner/planner.hpp"
#include "runtime/plan_digest.hpp"

using compqsim::CircuitBuilder;
using compqsim::Options;

namespace {

std::uint64_t fingerprint_of(const compqsim::Circuit& circuit, const Options& options) {
  return compqsim::startup_digest_of(
      compqsim::input_fingerprint(circuit, options, 0, false),
      compqsim::plan_structure_fingerprint(compqsim::plan(circuit, options, 1)));
}
std::uint64_t structure_of(const compqsim::Circuit& circuit,
                           const compqsim::ExecutionPlan& plan,
                           const Options& options) {
  return compqsim::startup_digest_of(
      compqsim::input_fingerprint(circuit, options, 0, false),
      compqsim::plan_structure_fingerprint(plan));
}

}  // namespace

TEST_CASE("fnv1a hashes integers in little-endian byte order", "[plan][digest]") {
  // 独立参照:逐字节 FNV-1a 手算(不走被测 u32/u64 路径),验证小端规范化与
  // 平台端序无关;f64 -0.0 归一与 +0.0 同摘要。
  const auto fnv_bytes = [](const std::uint8_t* data, std::size_t n) {
    std::uint64_t state = 0xCBF29CE484222325ULL;
    for (std::size_t i = 0; i < n; ++i) {
      state ^= data[i];
      state *= 0x100000001B3ULL;
    }
    return state;
  };
  const std::uint64_t v64 = 0x0102030405060708ULL;
  std::uint8_t le[8];
  for (int i = 0; i < 8; ++i) le[i] = static_cast<std::uint8_t>((v64 >> (8 * i)) & 0xffu);
  compqsim::detail::Fnv1a h;
  h.u64(v64);
  CHECK(h.state == fnv_bytes(le, 8));

  const std::uint32_t v32 = 0xA1B2C3D4u;
  std::uint8_t le32[4];
  for (int i = 0; i < 4; ++i) le32[i] = static_cast<std::uint8_t>((v32 >> (8 * i)) & 0xffu);
  compqsim::detail::Fnv1a h32;
  h32.u32(v32);
  CHECK(h32.state == fnv_bytes(le32, 4));

  compqsim::detail::Fnv1a neg_zero, pos_zero;
  neg_zero.f64(-0.0);
  pos_zero.f64(0.0);
  CHECK(neg_zero.state == pos_zero.state);
}

TEST_CASE("Ranks must agree on ordering fences and the chosen gate permutation",
          "[plan][digest][planner]") {
  auto circuit = CircuitBuilder(24).h(0).h(1).h(2).build();
  const Options options;
  const auto digest = [&] { return compqsim::input_fingerprint(circuit, options, 0, false); };
  const auto original = digest();
  circuit.barriers.push_back({1, {0, 1, 2}});
  const auto first = digest();
  CHECK(first != original);
  circuit.barriers.front().before_op_index = 2;
  CHECK(digest() != first);

  auto p = compqsim::plan(circuit, options, 2);
  p.source_indices = {0, 1, 2};
  const auto identity = compqsim::plan_structure_fingerprint(p);
  p.source_indices = {1, 0, 2};
  CHECK(compqsim::plan_structure_fingerprint(p) != identity);
}

TEST_CASE("Ranks must agree on the selected workspace policy", "[plan][digest][planner]") {
  const auto circuit = CircuitBuilder(24).h(0).build();
  const Options options;
  auto p = compqsim::plan(circuit, options, 2);
  p.config.workspace = compqsim::WorkspaceMode::kSingle;
  const auto single = structure_of(circuit, p, options);
  p.config.codec_batch_cap = 8;
  CHECK(single != structure_of(circuit, p, options));
  p.config.codec_batch_cap = 0;
  p.config.workspace = compqsim::WorkspaceMode::kPipeline;
  CHECK(single != structure_of(circuit, p, options));
}

TEST_CASE("plan fingerprint is stable for identical inputs", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).rz(0.4, 3).build();
  Options options;
  options.codec = "raw";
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
  options.codec = "raw";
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
  SECTION("four-profile compression semantics") {
    Options fidelity = options;
    fidelity.codec = "native";
    const auto h = fingerprint_of(circuit, fidelity);
    CHECK(h != base);
    Options tighter = fidelity;
    tighter.fidelity_error_budget = 0.0001;
    CHECK(fingerprint_of(circuit, tighter) != h);
    Options rss = fidelity;
    rss.fidelity_strategy = compqsim::FidelityStrategy::kRss;
    CHECK(fingerprint_of(circuit, rss) != h);
    Options planar = fidelity;
    planar.fidelity_layout = compqsim::FidelityLayout::kPlanar;
    CHECK(fingerprint_of(circuit, planar) != h);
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

TEST_CASE("plan fingerprint tracks alias mode and stage placement decisions",
          "[plan][digest][alias]") {
  const auto circuit = CircuitBuilder(8).h(0).cnot(0, 7).h(3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;
  auto p = compqsim::plan(circuit, options, 2);
  REQUIRE(p.config.alias_mode != compqsim::AliasMode::kOff);
  REQUIRE_FALSE(p.stage_decisions.empty());
  const auto base = structure_of(circuit, p, options);
  p.config.alias_mode = compqsim::AliasMode::kWithinGroupOnly;
  CHECK(structure_of(circuit, p, options) != base);
  p.config.alias_mode = compqsim::AliasMode::kFull;
  if (p.stage_decisions[0].schedule.placement == compqsim::PlacementMode::kFlat)
    p.stage_decisions[0].schedule.placement = compqsim::PlacementMode::kRankContiguous;
  else
    p.stage_decisions[0].schedule.placement = compqsim::PlacementMode::kFlat;
  CHECK(structure_of(circuit, p, options) != base);
  p.stage_decisions[0].schedule.placement_bits[0] = 0;
  p.stage_decisions[0].schedule.placement_bit_count = 1;
  CHECK(structure_of(circuit, p, options) != base);
}

TEST_CASE("plan fingerprint excludes rank-local and performance knobs", "[plan][digest]") {
  const auto circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  const std::uint64_t base = fingerprint_of(circuit, options);

  Options tuned = options;
  tuned.device_id = 7;                 // rank 本地属性
  tuned.window_host_budget_mb = 8;
  tuned.host_memory_budget_mb = 4;
  CHECK(fingerprint_of(circuit, tuned) == base);
}
