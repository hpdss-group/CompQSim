// D4 条件位与对角门优化 × Runtime/HIP 执行(设备正确性)。
//
// 激活模式:Outer 条件分支只有在控制位携带非零 |1⟩ 分量时才真正生效。
// 从 |0…0⟩ 出发,Outer 位只吃对角门则恒为 |0⟩(门可被整体忽略而通过)。
// 因此每个 Outer 场景都用两段构造:先在前一个 Stage 用 h/x 把控制位拉进
// Inner 制备叠加/置一(容量切分处关 Stage),再在后续 Stage 让它留在
// Outer 以 select 身份条件执行——Skip 与 Apply 两个分支都携带非零振幅。
// 断言只钉路径触发(select 位/降级门形态),不钉 stage 数与 inner 列表
// (那是 greedy 策略的实现形状);数值一律对照参考解释器与稠密 HIP。
// 覆盖:Outer 控制位 CX(叠加控制=分组施加、置一控制=全组施加)、
// CZ 一外一内(|11⟩ 分量)与双外(仅 11 扇区 −1)、Outer RZ 双分支相位、
// 对角族、Scale/Gate 保序(活控制下相对相位可检错)、后续 mixing 降级。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include <hip/hip_runtime.h>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "hip/support/device_amplitude_buffer.hpp"
#include "backend/executor.hpp"
#include "backend/hip/executor.hpp"
#include "planner/planner.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using compqsim::SimulationResult;
using C = std::complex<double>;

namespace {

std::vector<C> dense_hip(const Circuit& circuit) {
  const std::size_t dim = std::size_t{1} << circuit.num_qubits;
  std::vector<C> initial(dim, C(0.0, 0.0));
  initial[0] = C(1.0, 0.0);
  const auto prepared = compqsim::prepare_gates(circuit.ops, circuit.num_qubits);
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);
  compqsim::test::DeviceAmplitudeBuffer buffer(dim);
  buffer.upload(initial.data(), stream);
  compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(),
                                      prepared.size(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  std::vector<C> got(dim);
  buffer.download(got.data(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  REQUIRE(hipStreamDestroy(stream) == hipSuccess);
  return got;
}

std::vector<C> all_amplitudes(SimulationResult& result, std::size_t n) {
  const std::uint64_t dim = std::uint64_t{1} << n;
  std::vector<std::uint64_t> indices(dim);
  for (std::uint64_t i = 0; i < dim; ++i) {
    indices[static_cast<std::size_t>(i)] = i;
  }
  return result.amplitudes(indices);
}

void check_blocked(const Circuit& circuit, std::size_t b, std::size_t g) {
  Options options;
  options.block_qubits = b;
  options.group_qubits = g;
  SimulationResult result = compqsim::simulate(circuit, options);
  compqsim::test::require_amplitudes_close(
      all_amplitudes(result, circuit.num_qubits),
      compqsim::test::reference_statevector(circuit));
  compqsim::test::require_amplitudes_close(
      all_amplitudes(result, circuit.num_qubits), dense_hip(circuit));
  REQUIRE(std::abs(result.norm() - 1.0) < 1e-10);
}

// 路径触发断言的辅助:按 orig_index 取回操作模板。
const compqsim::StageOp& op_template(const compqsim::ExecutionPlan& p,
                                     std::size_t orig_index) {
  for (const auto& st : p.stages) {
    for (const auto& op : st.ops) {
      if (op.orig_index == orig_index) {
        return op;
      }
    }
  }
  FAIL("op " << orig_index << " missing from plan");
}

std::size_t op_index(const Circuit& circuit, std::size_t nth_non_identity) {
  std::size_t seen = 0;
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    if (circuit.ops[i].type != compqsim::GateType::I) {
      if (seen++ == nth_non_identity) {
        return i;
      }
    }
  }
  FAIL("no such non-identity op");
}

}  // namespace

TEST_CASE("outer cx applies x on matched groups of a superposed control",
          "[runtime][d4]") {
  // n=6,b=2,g=3:h(4) 入前一 Stage 制备 |+⟩;h(5) 触发容量切分;
  // cnot(4,0) 在后一 Stage 以 select=4 条件执行——bit4=0/1 两组都有
  // 非零振幅,Skip 与 Apply 分支同时带数据。t(0) 制造非对称复数态,
  // 使相位类错误可见。忽略该门/选错分支/施错门都会偏离参考。
  const Circuit circuit =
      CircuitBuilder(6).h(0).t(0).h(4).h(5).cnot(4, 0).t(1).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& cx = op_template(p, op_index(circuit, 4));
  REQUIRE(cx.select_bits[0] == 4);  // 确实走 Outer 条件路径
  REQUIRE(cx.select_bits[1] == compqsim::kNoSelectBit);
  REQUIRE(cx.effects[0].kind == compqsim::OpEffect::Kind::Skip);
  REQUIRE(cx.effects[1].kind == compqsim::OpEffect::Kind::Gate);
  REQUIRE(cx.effects[1].gate.type == compqsim::GateType::X);
  check_blocked(circuit, 2, 3);
}

TEST_CASE("outer cx with control prepared to one applies in every group",
          "[runtime][d4]") {
  // 控制位置一(x(4) 于前一 Stage):所有组都命中 Apply 分支。
  // t(0) 使目标位偏离 X 本征态(否则施加/跳过 X 均得 |+⟩,不可区分);
  // 恒 Skip 或 select 取反的实现都会翻转错误一半/全部而露馅。
  const Circuit circuit =
      CircuitBuilder(6).h(0).t(0).x(4).h(5).cnot(4, 0).t(1).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& cx = op_template(p, op_index(circuit, 4));
  REQUIRE(cx.select_bits[0] == 4);
  REQUIRE(cx.effects[1].kind == compqsim::OpEffect::Kind::Gate);
  REQUIRE(cx.effects[1].gate.type == compqsim::GateType::X);
  check_blocked(circuit, 2, 3);
}

TEST_CASE("outer cz applies z on the 11 sector of a live control",
          "[runtime][d4]") {
  // h(3) 前一 Stage 制备 |+⟩;cz(3,1) select=3:|11⟩ 分量非零,
  // 局部 Z 真实施加;恒 Skip/错位 Z 均可检出。
  const Circuit circuit = CircuitBuilder(6).h(1).h(3).h(5).cz(3, 1).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& cz = op_template(p, op_index(circuit, 3));
  REQUIRE(cz.select_bits[0] == 3);
  REQUIRE(cz.effects[0].kind == compqsim::OpEffect::Kind::Skip);
  REQUIRE(cz.effects[1].kind == compqsim::OpEffect::Kind::Gate);
  REQUIRE(cz.effects[1].gate.type == compqsim::GateType::Z);
  check_blocked(circuit, 2, 3);
}

TEST_CASE("both-outer cz scales only the 11 sector", "[runtime][d4]") {
  // 两个控制位都在更早的 Stage 制备 |+⟩(共三个 Stage);双外 CZ 仅
  // (1,1) 扇区乘 −1(四分之一质量),其余扇区必须原样——扇区表任何
  // 错行/错符号都会偏离参考。
  const Circuit circuit = CircuitBuilder(6).h(2).h(3).h(5).cz(2, 3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& cz = op_template(p, op_index(circuit, 3));
  REQUIRE(cz.select_bits[0] == 2);
  REQUIRE(cz.select_bits[1] == 3);
  REQUIRE(cz.effects[0].kind == compqsim::OpEffect::Kind::Skip);
  REQUIRE(cz.effects[1].kind == compqsim::OpEffect::Kind::Skip);
  REQUIRE(cz.effects[2].kind == compqsim::OpEffect::Kind::Skip);
  REQUIRE(cz.effects[3].kind == compqsim::OpEffect::Kind::Scale);
  REQUIRE(cz.effects[3].scale == C(-1.0, 0.0));
  check_blocked(circuit, 2, 3);
}

TEST_CASE("outer rz applies both branch phases on a superposed control",
          "[runtime][d4]") {
  // 控制位 |+⟩:effects[0]=e^{-iθ/2} 与 effects[1]=e^{+iθ/2} 都作用于
  // 非零振幅,分支相位互换/丢失立即产生可检的相对相位差。
  const Circuit circuit =
      CircuitBuilder(6).h(0).t(0).h(3).h(5).rz(0.9, 3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& rz = op_template(p, op_index(circuit, 4));
  REQUIRE(rz.select_bits[0] == 3);
  REQUIRE(rz.effects[0].kind == compqsim::OpEffect::Kind::Scale);
  REQUIRE(rz.effects[1].kind == compqsim::OpEffect::Kind::Scale);
  REQUIRE(std::abs(rz.effects[1].scale -
                   std::polar(1.0, 0.9 / 2.0)) < 1e-15);
  check_blocked(circuit, 2, 3);
}

TEST_CASE("outer diagonal family applies per-group factors with live controls",
          "[runtime][d4]") {
  // 3、4 两个 Outer 位都在更早 Stage 制备 |+⟩;对角族(Z/S/P/TDG/RZ)
  // 全部以 select 模板作用于非零振幅,族内任一门分支/因子错误可检。
  const Circuit circuit = CircuitBuilder(6)
                              .h(3)
                              .h(4)
                              .h(5)
                              .z(4)
                              .s(4)
                              .p(0.4, 3)
                              .tdg(4)
                              .rz(1.3, 4)
                              .build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& z4 = op_template(p, op_index(circuit, 3));
  REQUIRE(z4.select_bits[0] == 4);
  REQUIRE(z4.effects[1].kind == compqsim::OpEffect::Kind::Scale);
  REQUIRE(z4.effects[1].scale == C(-1.0, 0.0));
  const compqsim::StageOp& p3 = op_template(p, op_index(circuit, 5));
  REQUIRE(p3.select_bits[0] == 3);
  check_blocked(circuit, 2, 3);
}

TEST_CASE("scale and gate interleave preserves order under a live control",
          "[runtime][d4]") {
  // Scale(RZ 外)→ X → Scale(RZ 外)→ T:控制位处于叠加,两段 Scale 对
  // 控制 0/1 扇区施加相反相位;若 Scale 与 Gate 被合并/重排,扇区间
  // 相对相位随之改变而被参考对照捕获。
  const Circuit circuit = CircuitBuilder(6)
                              .h(0)
                              .t(0)
                              .h(3)
                              .h(5)
                              .rz(0.7, 3)
                              .x(0)
                              .rz(0.3, 3)
                              .t(0)
                              .build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& rz1 = op_template(p, op_index(circuit, 4));
  const compqsim::StageOp& rz2 = op_template(p, op_index(circuit, 6));
  REQUIRE(rz1.select_bits[0] == 3);
  REQUIRE(rz2.select_bits[0] == 3);
  check_blocked(circuit, 2, 3);
}

TEST_CASE("later mixing demotes an earlier conditional to a plain local gate",
          "[runtime][d4]") {
  // h(3) 在 rz(1.0,3) 之后:最终 Inner 含 3,rz 被整体局部化为普通局部门
  // (select 为空)——路径层面的降级断言,不钉 Inner 列表本身。
  const Circuit circuit = CircuitBuilder(4).h(0).rz(1.0, 3).h(3).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  const compqsim::StageOp& rz = op_template(p, op_index(circuit, 1));
  REQUIRE(rz.select_bits[0] == compqsim::kNoSelectBit);
  REQUIRE(rz.effects[0].kind == compqsim::OpEffect::Kind::Gate);
  REQUIRE(rz.effects[0].gate.type == compqsim::GateType::RZ);
  check_blocked(circuit, 2, 3);
}

TEST_CASE("conditional stress circuit across multiple stages", "[runtime][d4]") {
  // 复用原压力电路,但在开头把三个原本恒 0 的控制位(5/3/4)制备到
  // 叠加态,使 cnot(5,0)/cz(3,1)/cnot(4,1) 不再是可忽略门。
  CircuitBuilder builder(6);
  builder.h(4)
      .h(3)
      .h(5)
      .h(0)
      .cnot(5, 0)
      .rz(0.4, 4)
      .cz(3, 1)
      .t(4)
      .h(2)
      .cnot(0, 2)
      .s(5)
      .swap(0, 1)
      .p(0.9, 4)
      .cnot(4, 1)
      .rz(1.1, 5)
      .h(3)
      .cnot(3, 0);
  const Circuit circuit = builder.build();
  check_blocked(circuit, 2, 3);
  check_blocked(circuit, 1, 2);
}
