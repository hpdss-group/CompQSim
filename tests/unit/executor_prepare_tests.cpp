// prepare_gates / check_apply_args 契约测试（HIP-free，cpu preset 可跑）。
// 覆盖：I 剔除、check_gate_op 规则透传、系数与公式逐项一致、执行前校验对
// 伪造 PreparedGate 的拒绝（mask/位号一致性、含 I、双位同位、dim 合法性、
// count==0 直通）。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backend/gate_group.hpp"
#include "planner/execution_plan.hpp"
#include "support/reference_sim.hpp"

namespace {

using compqsim::GateOp;
using compqsim::GateType;
using compqsim::PreparedGate;
using compqsim::check_apply_args;
using compqsim::prepare_gates;
using C = std::complex<double>;
using compqsim::test::kRefPi;

GateOp op(GateType type, std::vector<std::uint32_t> qubits,
          std::vector<double> params = {}) {
  GateOp out;
  out.type = type;
  out.qubits = std::move(qubits);
  for (std::size_t i = 0; i < params.size() && i < 3; ++i) {
    out.params[i] = params[i];
  }
  return out;
}

std::vector<PreparedGate> one(GateType type, std::uint32_t num_qubits,
                              std::vector<std::uint32_t> qubits,
                              std::vector<double> params = {}) {
  return prepare_gates({op(type, std::move(qubits), std::move(params))}, num_qubits);
}

}  // namespace

TEST_CASE("prepare_gates elides identity gates", "[executor][prepare]") {
  const std::vector<PreparedGate> prepared =
      prepare_gates({op(GateType::I, {0}), op(GateType::H, {1}), op(GateType::I, {1}),
                     op(GateType::X, {0})},
                    2);
  REQUIRE(prepared.size() == 2);
  CHECK(prepared[0].type == GateType::H);
  CHECK(prepared[1].type == GateType::X);

  CHECK(prepare_gates({op(GateType::I, {0})}, 1).empty());
  CHECK(prepare_gates({}, 4).empty());
}

TEST_CASE("prepare_gates rejects invalid ops via check_gate_op", "[executor][prepare]") {
  REQUIRE_THROWS_AS(one(GateType::X, 2, {0, 1}), std::invalid_argument);       // arity 1, got 2
  REQUIRE_THROWS_AS(one(GateType::CX, 2, {0}), std::invalid_argument);         // arity 2, got 1
  REQUIRE_THROWS_AS(one(GateType::H, 2, {2}), std::invalid_argument);          // 位号越界
  REQUIRE_THROWS_AS(one(GateType::X, 2, {0}, {1.0}), std::invalid_argument);   // 未用参数槽非 0
  REQUIRE_THROWS_AS(one(GateType::RX, 2, {0}, {std::numeric_limits<double>::quiet_NaN()}),
                    std::invalid_argument);                                     // 参数非有限
  REQUIRE_THROWS_AS(one(GateType::CX, 3, {1, 1}), std::invalid_argument);      // 双位同位
  REQUIRE_THROWS_AS(prepare_gates({op(GateType::H, {0})}, 64), std::invalid_argument);
  REQUIRE_THROWS_AS(prepare_gates({op(GateType::H, {0})}, 100), std::invalid_argument);
}

TEST_CASE("prepared gate fields carry qubits and masks", "[executor][prepare]") {
  const std::vector<PreparedGate> h = one(GateType::H, 5, {3});
  REQUIRE(h.size() == 1);
  CHECK(h[0].q0 == 3);
  CHECK(h[0].mask0 == (std::uint64_t{1} << 3));
  CHECK(h[0].q1 == 0);
  CHECK(h[0].mask1 == 0);

  const std::vector<PreparedGate> cx = one(GateType::CX, 5, {4, 1});
  REQUIRE(cx.size() == 1);
  CHECK(cx[0].q0 == 4);  // control（语义保留）
  CHECK(cx[0].q1 == 1);  // target
  CHECK(cx[0].mask0 == (std::uint64_t{1} << 4));
  CHECK(cx[0].mask1 == (std::uint64_t{1} << 1));
}

TEST_CASE("U3 exact real special angles", "[executor][prepare]") {
  const float h = static_cast<float>(1.0 / std::sqrt(2.0));
  for (double theta : {kRefPi / 2.0, kRefPi}) {
    const auto gates = one(GateType::U3, 2, {1}, {theta, 0.0, kRefPi});
    REQUIRE(gates.size() == 1);
    const auto& g = gates.front();
    CHECK(g.type == GateType::U3);
    CHECK(g.mask0 == 2);
    const bool x = theta == kRefPi;
    CHECK(compqsim::coeff_matrix_re(g, 0, 0) == (x ? 0.0f : h));
    CHECK(compqsim::coeff_matrix_re(g, 0, 1) == (x ? 1.0f : h));
    CHECK(compqsim::coeff_matrix_re(g, 1, 0) == (x ? 1.0f : h));
    CHECK(compqsim::coeff_matrix_re(g, 1, 1) == (x ? 0.0f : -h));
    for (unsigned i = 0; i < 2; ++i)
      for (unsigned j = 0; j < 2; ++j)
        CHECK(compqsim::coeff_matrix_im(g, i, j) == 0.0f);

    const auto near_theta = one(GateType::U3, 1, {0}, {std::nextafter(theta, 0.0), 0.0, kRefPi});
    const auto near_lambda = one(GateType::U3, 1, {0}, {theta, 0.0, std::nextafter(kRefPi, 0.0)});
    const auto near_phi = one(GateType::U3, 1, {0}, {theta, 1e-15, kRefPi});
    REQUIRE(near_theta.size() == 1);
    REQUIRE(near_lambda.size() == 1);
    REQUIRE(near_phi.size() == 1);
    CHECK(compqsim::coeff_matrix_im(near_theta[0], 0, 1) != 0.0f);
    CHECK(compqsim::coeff_matrix_im(near_lambda[0], 0, 1) != 0.0f);
    CHECK(compqsim::coeff_matrix_im(near_phi[0], 1, 0) != 0.0f);
  }
}

TEST_CASE("prepared coefficients match gate formulas", "[executor][prepare]") {
  // U3：与 [[c, -e^{iλ}s], [e^{iφ}s, e^{i(φ+λ)}c]] 逐项一致。
  const double theta = 0.7;
  const double phi = 1.3;
  const double lambda = -0.4;
  const std::vector<PreparedGate> u3 = one(GateType::U3, 1, {0}, {theta, phi, lambda});
  REQUIRE(u3.size() == 1);
  const double c = std::cos(theta / 2.0);
  const double s = std::sin(theta / 2.0);
  CHECK(compqsim::coeff_matrix_re(u3[0], 0, 0) == static_cast<float>(c));
  CHECK(compqsim::coeff_matrix_im(u3[0], 0, 0) == 0.0);
  CHECK(compqsim::coeff_matrix_re(u3[0], 0, 1) == static_cast<float>((-std::polar(1.0, lambda) * s).real()));
  CHECK(compqsim::coeff_matrix_im(u3[0], 0, 1) == static_cast<float>((-std::polar(1.0, lambda) * s).imag()));
  CHECK(compqsim::coeff_matrix_re(u3[0], 1, 0) == static_cast<float>((std::polar(1.0, phi) * s).real()));
  CHECK(compqsim::coeff_matrix_im(u3[0], 1, 0) == static_cast<float>((std::polar(1.0, phi) * s).imag()));
  CHECK(compqsim::coeff_matrix_re(u3[0], 1, 1) == static_cast<float>((std::polar(1.0, phi + lambda) * c).real()));
  CHECK(compqsim::coeff_matrix_im(u3[0], 1, 1) == static_cast<float>((std::polar(1.0, phi + lambda) * c).imag()));

  // H：half_c 固定 1/√2，half_s 未用为 0。
  const std::vector<PreparedGate> h = one(GateType::H, 1, {0});
  CHECK(compqsim::coeff_half_c(h[0]) == static_cast<float>(1.0 / std::sqrt(2.0)));
  CHECK(compqsim::coeff_half_s(h[0]) == 0.0);

  // RX/RY：半角三角。
  const std::vector<PreparedGate> rx = one(GateType::RX, 1, {0}, {0.9});
  CHECK(compqsim::coeff_half_c(rx[0]) == static_cast<float>(std::cos(0.9 / 2.0)));
  CHECK(compqsim::coeff_half_s(rx[0]) == static_cast<float>(std::sin(0.9 / 2.0)));
  const std::vector<PreparedGate> ry = one(GateType::RY, 1, {0}, {-2.7});
  CHECK(compqsim::coeff_half_c(ry[0]) == static_cast<float>(std::cos(-2.7 / 2.0)));
  CHECK(compqsim::coeff_half_s(ry[0]) == static_cast<float>(std::sin(-2.7 / 2.0)));

  // RZ：两分支 e^{∓iθ/2}。
  const std::vector<PreparedGate> rz = one(GateType::RZ, 1, {0}, {1.1});
  const C lo = std::polar(1.0, -1.1 / 2.0);
  const C hi = std::polar(1.0, 1.1 / 2.0);
  CHECK(compqsim::coeff_phase_lo_re(rz[0]) == static_cast<float>(lo.real()));
  CHECK(compqsim::coeff_phase_lo_im(rz[0]) == static_cast<float>(lo.imag()));
  CHECK(compqsim::coeff_phase_hi_re(rz[0]) == static_cast<float>(hi.real()));
  CHECK(compqsim::coeff_phase_hi_im(rz[0]) == static_cast<float>(hi.imag()));

  // 相位族。
  const std::vector<PreparedGate> z = one(GateType::Z, 1, {0});
  CHECK(compqsim::coeff_phase_re(z[0]) == -1.0);
  CHECK(compqsim::coeff_phase_im(z[0]) == 0.0);
  const std::vector<PreparedGate> s_gate = one(GateType::S, 1, {0});
  CHECK(compqsim::coeff_phase_re(s_gate[0]) == 0.0);
  CHECK(compqsim::coeff_phase_im(s_gate[0]) == 1.0);
  const std::vector<PreparedGate> sdg = one(GateType::SDG, 1, {0});
  CHECK(compqsim::coeff_phase_re(sdg[0]) == 0.0);
  CHECK(compqsim::coeff_phase_im(sdg[0]) == -1.0);
  const std::vector<PreparedGate> t = one(GateType::T, 1, {0});
  CHECK(compqsim::coeff_phase_re(t[0]) == static_cast<float>(std::polar(1.0, kRefPi / 4).real()));
  CHECK(compqsim::coeff_phase_im(t[0]) == static_cast<float>(std::polar(1.0, kRefPi / 4).imag()));
  const std::vector<PreparedGate> tdg = one(GateType::TDG, 1, {0});
  CHECK(compqsim::coeff_phase_re(tdg[0]) == static_cast<float>(std::polar(1.0, -kRefPi / 4).real()));
  CHECK(compqsim::coeff_phase_im(tdg[0]) == static_cast<float>(std::polar(1.0, -kRefPi / 4).imag()));
  const std::vector<PreparedGate> p = one(GateType::P, 1, {0}, {0.6});
  CHECK(compqsim::coeff_phase_re(p[0]) == static_cast<float>(std::polar(1.0, 0.6).real()));
  CHECK(compqsim::coeff_phase_im(p[0]) == static_cast<float>(std::polar(1.0, 0.6).imag()));

  // 置换类：全部系数为 0。
  for (const GateType type :
       {GateType::X, GateType::Y, GateType::CX, GateType::CZ, GateType::SWAP}) {
    const std::vector<PreparedGate> gate =
        one(type, 3, type == GateType::X || type == GateType::Y ? std::vector<std::uint32_t>{1}
                                                                : std::vector<std::uint32_t>{0, 2});
    REQUIRE(gate.size() == 1);
    for (double v : gate[0].coeff) {
      CHECK(v == 0.0);
    }
  }
}

TEST_CASE("check_apply_args validates dim and pointers", "[executor][apply]") {
  const std::vector<PreparedGate> h = one(GateType::H, 3, {1});
  double amps[8] = {0};

  // count == 0：直接返回，不校验 dim/指针。
  CHECK_NOTHROW(check_apply_args(nullptr, 0, nullptr, 0));
  CHECK_NOTHROW(check_apply_args(nullptr, 3, nullptr, 0));  // dim 非二次幂亦不校验
  CHECK_NOTHROW(check_apply_args(amps, 8, h.data(), h.size()));

  CHECK_THROWS_AS(check_apply_args(nullptr, 8, h.data(), h.size()), std::invalid_argument);
  CHECK_THROWS_AS(check_apply_args(amps, 8, nullptr, h.size()), std::invalid_argument);
  CHECK_THROWS_AS(check_apply_args(amps, 0, h.data(), h.size()), std::invalid_argument);
  CHECK_THROWS_AS(check_apply_args(amps, 6, h.data(), h.size()), std::invalid_argument);
  CHECK_THROWS_AS(check_apply_args(amps, 12, h.data(), h.size()), std::invalid_argument);
  // 字节数溢出（dim * 8 > size_t 上限）。
  CHECK_THROWS_AS(check_apply_args(amps, std::size_t{1} << 63, h.data(), h.size()),
                  std::invalid_argument);
}

TEST_CASE("check_apply_args rejects forged prepared gates", "[executor][apply]") {
  const std::vector<PreparedGate> h = one(GateType::H, 3, {1});
  const std::vector<PreparedGate> cx = one(GateType::CX, 3, {0, 2});
  double amps[8] = {0};

  // mask == 0。
  PreparedGate bad = h[0];
  bad.mask0 = 0;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  // mask 多置位。
  bad = h[0];
  bad.mask0 = 0b111;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  // 位号与 mask 不一致。
  bad = h[0];
  bad.q0 = 2;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  // 位号越界但伪造 mask < dim。
  bad = h[0];
  bad.q0 = 63;
  bad.mask0 = 1;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  // 作用位超出 dim。
  bad = h[0];
  bad.q0 = 3;
  bad.mask0 = std::uint64_t{1} << 3;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  // 含 I（prepare 产物不应出现）。
  bad = h[0];
  bad.type = GateType::I;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  // 双位门操作数相同（mask 一致也拒绝）。
  bad = cx[0];
  bad.q1 = bad.q0;
  bad.mask1 = bad.mask0;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  // 双位门第二操作位越界。
  bad = cx[0];
  bad.q1 = 3;
  bad.mask1 = std::uint64_t{1} << 3;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  bad = h[0];
  bad.type = static_cast<GateType>(255);
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  bad = h[0];
  bad.workspace_scale = true;
  CHECK_THROWS_AS(check_apply_args(amps, 8, &bad, 1), std::invalid_argument);
  CHECK_NOTHROW(check_apply_args(amps, 8, h.data(), h.size()));
  CHECK_NOTHROW(check_apply_args(amps, 8, cx.data(), cx.size()));
}

TEST_CASE("outer selectors keep scales and gates in one ordered batch", "[executor][prepare]") {
  using Kind = compqsim::OpEffect::Kind;
  compqsim::Stage stage;
  stage.ops.resize(3);
  stage.ops[0].effects[0] = {Kind::Gate, op(GateType::I, {0})};
  stage.ops[1].select_bits[0] = 3;
  stage.ops[1].effects[1] = {Kind::Scale, {}, {0., -1.}};
  stage.ops[2].select_bits[0] = 3;
  stage.ops[2].select_bits[1] = 4;
  stage.ops[2].effects[3] = {Kind::Gate, op(GateType::CX, {2, 0})};
  const compqsim::BlockGroupIterator groups({5, 3}, {});
  const compqsim::PreparedGateGroup prepared(stage, 3);
  for (unsigned group = 0; group < 4; ++group) {
    unsigned calls = 0;
    prepared.submit(groups, group, [&](const PreparedGate* gates, std::size_t n, unsigned width) {
      ++calls;
      CHECK(width == 3);
      REQUIRE(n == (group == 3 ? 2u : 1u));
      CHECK(gates[0].workspace_scale);
      CHECK(compqsim::coeff_phase_im(gates[0]) == -1.f);
      if (n == 2) CHECK(gates[1].type == GateType::CX);
    });
    CHECK(calls == (group & 1u));
  }
}
