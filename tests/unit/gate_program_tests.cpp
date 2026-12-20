// 门融合规划头纯主机回归(Phase 4:float2 -> ComplexF32 脱 HIP):
// tile_cost 标定式单调性、phase 前缀准备的系数搬运、mix 旋转系数。
// 此前六个规划头经 <hip/hip_runtime.h> 只能在真实 DCU 上测试。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "backend/executor.hpp"
#include "backend/hip/gate/complex_f32.hpp"
#include "backend/hip/gate/mix_program.hpp"
#include "backend/hip/gate/phase_program.hpp"
#include "backend/hip/gate/tile_cost.hpp"

namespace hipg = compqsim::backend::hip;
namespace {

compqsim::PreparedGate gate(compqsim::GateType type, std::uint32_t q0,
                            std::uint32_t q1 = 0) {
  compqsim::PreparedGate g;
  g.type = type;
  g.q0 = q0;
  g.q1 = q1;
  g.mask0 = std::uint64_t{1} << q0;
  g.mask1 = q1 < 64 ? (std::uint64_t{1} << q1) : 0;
  return g;
}

}  // namespace

TEST_CASE("tile_cost prices splits and streams monotonically", "[gate-program]") {
  const unsigned base = hipg::tile_cost(1, 0, 0);
  CHECK(base > 0);
  // 更多低位拆分/远流 → 更高相对代价。
  CHECK(hipg::tile_cost(4, 0, 0) > hipg::tile_cost(1, 0, 0));
  CHECK(hipg::tile_cost(2, 2, 0) > hipg::tile_cost(2, 0, 0));
  // streams<=4 位于平台区(与 splits<=2 同式),越过后才计价。
  CHECK(hipg::tile_cost(2, 0, 1) == hipg::tile_cost(2, 0, 0));
  CHECK(hipg::tile_cost(2, 0, 3) > hipg::tile_cost(2, 0, 0));
  // 显式标定值与同口径比较(公式只依赖 width/low/high)。
  CHECK(hipg::tile_cost(3, 1, 1) == 63);
  CHECK(hipg::tile_cost(3, 1, 1) == hipg::tile_cost(3, 1, 1));
}

TEST_CASE("phase prefix preparation carries RZ coefficients per term", "[gate-program]") {
  using namespace compqsim;
  std::vector<PreparedGate> gates;
  PreparedGate rz = gate(GateType::RZ, 0);
  // coeff_phase_lo/hi 由 prepare_gates 填入;此处直接设原始相位系数并经
  // coeff_phase_* 访问器口径核对搬运:lo 取低半角、hi 取全角相位。
  rz.coeff[0] = 0.6f;  // cos half
  rz.coeff[1] = 0.8f;  // sin half (phase_lo)
  rz.coeff[2] = 0.28f; // cos full
  rz.coeff[3] = 0.96f; // sin full (phase_hi)
  rz.coeff[4] = 0.28f;
  rz.coeff[5] = 0.96f;
  gates.push_back(rz);
  gates.push_back(gate(GateType::RZ, 1));
  gates.push_back(gate(GateType::RZ, 2));

  hipg::PhaseProgram program;
  // 落定规则:纯相位前缀须达 3 门(i>=2)才记录 end(覆盖前两门的不落定)。
  const std::size_t used = hipg::prepare_phase_prefix(gates.data(), gates.size(), program);
  CHECK(used == 3);
  CHECK(program.size == 3);
  CHECK(program.terms[0].mask == (std::uint64_t{1} << 0));
  CHECK(program.terms[1].mask == (std::uint64_t{1} << 1));
  CHECK(program.terms[2].mask == (std::uint64_t{1} << 2));
  const auto lo0 = hipg::phase_low(gates[0]);
  CHECK(std::abs(lo0.x - 0.6f) < 1e-6f);
  CHECK(std::abs(lo0.y - 0.8f) < 1e-6f);
  const auto hi0 = hipg::phase_high(gates[0]);
  CHECK(std::abs(hi0.x - 0.28f) < 1e-6f);
  CHECK(std::abs(hi0.y - 0.96f) < 1e-6f);
  // 非 RZ 门的 phase_low 恒 (1,0) 单位因子。
  const auto unit = hipg::phase_low(gate(GateType::H, 0));
  CHECK(unit.x == 1.0f);
  CHECK(unit.y == 0.0f);
}

TEST_CASE("complex_f32 layout mirrors float2 pairing", "[gate-program]") {
  static_assert(sizeof(hipg::ComplexF32) == 2 * sizeof(float));
  static_assert(alignof(hipg::ComplexF32) == 8);
  static_assert(std::is_trivially_copyable_v<hipg::ComplexF32>);
  static_assert(std::is_standard_layout_v<hipg::ComplexF32>);
  static_assert(offsetof(hipg::ComplexF32, x) == 0);
  static_assert(offsetof(hipg::ComplexF32, y) == sizeof(float));
  const hipg::ComplexF32 value{1.5f, -2.5f};
  CHECK(value.x == 1.5f);
  CHECK(value.y == -2.5f);
  const hipg::ComplexF32 zero{};
  CHECK(zero.x == 0.0f);
  CHECK(zero.y == 0.0f);
}

TEST_CASE("mix program stores per-axis rotation and phase coefficients",
          "[gate-program]") {
  using namespace compqsim;
  PreparedGate ry = gate(GateType::RY, 0);
  ry.coeff[0] = 0.6f;  // half cos
  ry.coeff[1] = 0.8f;  // half sin
  PreparedGate rz = gate(GateType::RZ, 0);
  rz.coeff[0] = 0.7f;
  rz.coeff[1] = 0.2f;
  rz.coeff[2] = 0.3f;
  rz.coeff[3] = 0.4f;
  rz.coeff[4] = 0.5f;
  rz.coeff[5] = 0.6f;
  std::vector<PreparedGate> gates{ry, rz};
  hipg::MixProgram program{};
  CHECK(hipg::prepare_mix_prefix(gates.data(), gates.size(), program) == 2);
  REQUIRE(program.width == 1);
  const auto& axis = program.axis[0];
  CHECK(axis.mask == ry.mask0);
  CHECK(axis.type == GateType::RY);
  CHECK(axis.phase == hipg::MixProgram::Phase::Both);
  CHECK(axis.a.x == 0.6f);
  CHECK(axis.a.y == 0.8f);
  CHECK(axis.lo.x == 0.7f);
  CHECK(axis.lo.y == 0.2f);
  CHECK(axis.hi.x == 0.3f);
  CHECK(axis.hi.y == 0.4f);
  CHECK(program.targets == ry.mask0);
}
