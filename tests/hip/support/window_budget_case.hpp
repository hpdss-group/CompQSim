// 窗口预算启用等价性的共享用例素材:同一电路与逐字节比较循环供
// raw(runtime_raw_tests)与 hipSZp(hipszp_runtime_tests)两腿复用。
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
//(Run 为 BlockedRun/DistRun,均暴露 .state)。零证书块无载荷:两侧
// 同持证书即一致(逐位语义下 Zero 块彼此等价)。
template <typename Run>
void require_budget_equivalence(const Run& a, const Run& b) {
  REQUIRE(a.state.layout().num_blocks() == 16);
  for (compqsim::BlockId id = 0; id < a.state.layout().num_blocks(); ++id) {
    const bool a_zero = a.state.read_held(id).meta.is_zero;
    const bool b_zero = b.state.read_held(id).meta.is_zero;
    if (a_zero || b_zero) {
      CHECK(a_zero == b_zero);
      continue;
    }
    REQUIRE(a.state.read_held(id).meta.payload_len ==
            b.state.read_held(id).meta.payload_len);
    CHECK(std::memcmp(a.state.host_materialize(id),
                      b.state.host_materialize(id),
                      a.state.read_held(id).meta.payload_len) == 0);
  }
}

}  // namespace compqsim::test
