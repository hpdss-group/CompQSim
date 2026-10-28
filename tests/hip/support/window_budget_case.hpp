// 窗口预算启用等价性的共享用例素材:同一电路与逐字节比较循环供
// raw(runtime_raw_tests)与 hipSZ(hipsz_runtime_tests)两腿复用。
// 两腿保留各自注册(诊断定位互不掩盖),此处只收敛逐字重复的部分。
// 注:部分缩窗(0 < admitted < candidate)在当前运行时结构不可达,
// 两腿验证的是预算启用等价性 —— 依据见 tests/COVERAGE.md
// "窗口准入缩窗不可达"条目。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <cstring>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"

namespace compqsim::test {

// n=12, b=8, g=10 → 16 块、4 组:预算启用(足印 ≪ 预算,不缩窗)与
// 不限窗产出的对比基准电路。
inline Circuit window_budget_circuit() {
  return CircuitBuilder(12)
      .h(0)
      .cnot(0, 11)
      .t(5)
      .cnot(3, 11)
      .h(11)
      .cnot(1, 10)
      .rz(0.4, 7)
      .build();
}

// 不限窗(a)与预算启用(b)两次运行的已发布载荷必须逐字节一致
//(Run 为 BlockedRun/DistRun,均暴露 .state)。
template <typename Run>
void require_budget_equivalence(const Run& a, const Run& b) {
  REQUIRE(a.state.layout().num_blocks() == 16);
  for (compqsim::BlockId id = 0; id < a.state.layout().num_blocks(); ++id) {
    const auto& ma = a.state.read_held(id).meta;
    const auto& mb = b.state.read_held(id).meta;
    REQUIRE(ma.codec == mb.codec);
    REQUIRE(ma.layout == mb.layout);
    REQUIRE(ma.scalar_type == mb.scalar_type);
    REQUIRE(ma.amplitude_count == mb.amplitude_count);
    if (const auto* pa = std::get_if<compqsim::compression::PlanarParams>(&ma.params)) {
      const auto* pb = std::get_if<compqsim::compression::PlanarParams>(&mb.params);
      REQUIRE(pb != nullptr);
      for (std::size_t plane = 0; plane < 2; ++plane) {
        REQUIRE(pa->planes[plane].kind == pb->planes[plane].kind);
        REQUIRE(pa->planes[plane].error_bound == pb->planes[plane].error_bound);
        REQUIRE(pa->planes[plane].payload_len == pb->planes[plane].payload_len);
      }
    }
    REQUIRE(a.state.read_held(id).meta.payload_len ==
            b.state.read_held(id).meta.payload_len);
    if (ma.payload_len == 0) {
      REQUIRE(ma.codec == "zero");
      continue;  // Zero markers have no payload pointer to compare.
    }
    CHECK(std::memcmp(a.state.host_materialize(id),
                      b.state.host_materialize(id),
                      a.state.read_held(id).meta.payload_len) == 0);
  }
}

}  // namespace compqsim::test
