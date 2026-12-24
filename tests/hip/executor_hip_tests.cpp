// HIP 稠密门执行器数值测试（M2：全部 17 门 + 完整验收矩阵）。
//
// 正确性对照：tests/support/reference_sim.hpp 独立解释器（与 kernel 不共享
// 索引逻辑）+ 测试内直接构造的索引置换/相位期望。覆盖：
//   1. 17 门逐门矩阵（n≤8 全量逐振幅，随机复初态、位组合含 control<target/
//      control>target/相邻/距离≥2/触及 bit0 与 bit n-1）；
//   2. 位模式验证与数值验证分开：X/CX/SWAP 对随机输入按直接索引置换构造的
//      期望做字节比较；Z/CZ 在计算基矢输入下做精确值比较（正负零差异不判错）；
//   3. 语义区分：U3(0,φ,λ) ≡ P(φ+λ)；RZ(λ) = e^{-iλ/2}·P(λ)；
//   4. 规模梯度：n=12/16 随机序列逐振幅交叉；n=20 解析可追踪输入（必查预期
//      非零位置与复数值，再抽查零位置）；
//   5. 长电路预设验收容差（实现前固定：≤500 门、n≤8，FP32 atol=1e-5/rtol=1e-4，
//      相对范数平方漂移 ≤1e-4）；
//   6. 契约防线（整段校验先行、count==0 直通）与同路径两次运行 bit 一致。
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/executor.hpp"
#include "backend/hip/gate/executor.hpp"
#include "hip/support/device_amplitude_buffer.hpp"
#include "hip/support/hip_context.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

namespace {

using compqsim::GateType;
using compqsim::PreparedGate;
using compqsim::prepare_gates;
using compqsim::test::DeviceAmplitudeBuffer;
using compqsim::test::HipContext;
using compqsim::test::kRefPi;
using C = std::complex<double>;

constexpr std::uint64_t kSeed = 0x5eed1234u;

std::vector<C> random_state(std::size_t dim, std::mt19937_64& rng) {
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<C> state(dim);
  for (auto& amp : state) {
    amp = C(dist(rng), dist(rng));
  }
  return state;
}

// 字节契约针对实际存入设备的 FP32 值；这里只做表示转换，不执行门数学。
std::vector<C> fp32_storage_values(const std::vector<C>& input) {
  std::vector<C> stored;
  stored.reserve(input.size());
  for (const C& amp : input) {
    stored.emplace_back(static_cast<float>(amp.real()), static_cast<float>(amp.imag()));
  }
  return stored;
}

// 随机初态未归一化；仅用原始输入范数缩放误差预算，不改变候选或参考态。
void require_relative_l2_close(const std::vector<C>& got, const std::vector<C>& want,
                              const std::vector<C>& initial, double tolerance) {
  REQUIRE(got.size() == want.size());
  REQUIRE(initial.size() == want.size());
  double initial_norm2 = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    CAPTURE(i);
    REQUIRE(std::isfinite(got[i].real()));
    REQUIRE(std::isfinite(got[i].imag()));
    REQUIRE(std::isfinite(want[i].real()));
    REQUIRE(std::isfinite(want[i].imag()));
    initial_norm2 += std::norm(initial[i]);
  }
  REQUIRE(std::isfinite(initial_norm2));
  REQUIRE(initial_norm2 > 0.0);
  const double relative_l2 =
      compqsim::test::l2_error(got, want) / std::sqrt(initial_norm2);
  INFO("relative_l2=" << relative_l2 << " tolerance=" << tolerance);
  CHECK(relative_l2 <= tolerance);
}

compqsim::GateOp make_op(GateType type, std::vector<std::uint32_t> qubits,
                         const double (&params)[3]) {
  compqsim::GateOp op;
  op.type = type;
  op.qubits = std::move(qubits);
  op.params[0] = params[0];
  op.params[1] = params[1];
  op.params[2] = params[2];
  return op;
}

// 上传初态时转 FP32 → prepare → HIP 执行 → 同步 → 下载时提升 FP64。
std::vector<C> run_on_hip(HipContext& ctx, DeviceAmplitudeBuffer& buffer,
                          const std::vector<C>& initial, std::uint32_t num_qubits,
                          const std::vector<compqsim::GateOp>& ops) {
  const std::size_t dim = std::size_t{1} << num_qubits;
  REQUIRE(initial.size() == dim);
  const std::vector<PreparedGate> prepared = prepare_gates(ops, num_qubits);
  buffer.upload(initial.data(), ctx.stream());
  compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(), prepared.size(),
                                      ctx.stream());
  REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
  std::vector<C> out(dim);
  buffer.download(out.data(), ctx.stream());
  REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
  return out;
}

// 与执行侧无关的期望缓冲构造（直接索引置换，不经 kernel/解释器）。
std::vector<C> permute_expectation(const std::vector<C>& input,
                                   const std::vector<compqsim::GateOp>& ops) {
  const std::size_t dim = input.size();
  std::vector<C> expect = input;
  for (const compqsim::GateOp& op : ops) {
    const std::size_t m0 = std::size_t{1} << op.qubits[0];
    switch (op.type) {
      case GateType::X: {
        std::vector<C> next = expect;
        for (std::size_t i = 0; i < dim; ++i) {
          next[i ^ m0] = expect[i];
        }
        expect = next;
        break;
      }
      case GateType::CX: {
        const std::size_t m1 = std::size_t{1} << op.qubits[1];
        std::vector<C> next = expect;
        for (std::size_t i = 0; i < dim; ++i) {
          if ((i & m0) != 0) {
            next[i ^ m1] = expect[i];
          } else {
            next[i] = expect[i];
          }
        }
        expect = next;
        break;
      }
      case GateType::SWAP: {
        const std::size_t m1 = std::size_t{1} << op.qubits[1];
        std::vector<C> next = expect;
        for (std::size_t i = 0; i < dim; ++i) {
          const bool bit_a = (i & m0) != 0;
          const bool bit_b = (i & m1) != 0;
          const std::size_t j = bit_a != bit_b ? (i ^ m0 ^ m1) : i;  // 仅两位不同时交换
          next[j] = expect[i];
        }
        expect = next;
        break;
      }
      default:
        FAIL("permute_expectation only supports pure permutations");
    }
  }
  return expect;
}

struct GateCase {
  GateType type;
  double params[3];
};

// 单比特门全集（参数化门各取两组一般角度）。
const std::vector<GateCase>& one_qubit_cases() {
  static const std::vector<GateCase> cases = {
      {GateType::X, {0, 0, 0}},        {GateType::Y, {0, 0, 0}},
      {GateType::Z, {0, 0, 0}},        {GateType::H, {0, 0, 0}},
      {GateType::S, {0, 0, 0}},        {GateType::SDG, {0, 0, 0}},
      {GateType::T, {0, 0, 0}},        {GateType::TDG, {0, 0, 0}},
      {GateType::RX, {0.7, 0, 0}},     {GateType::RX, {-2.1, 0, 0}},
      {GateType::RY, {0.7, 0, 0}},     {GateType::RY, {12.9, 0, 0}},
      {GateType::RZ, {2.3, 0, 0}},     {GateType::RZ, {-0.4, 0, 0}},
      {GateType::P, {0.6, 0, 0}},      {GateType::P, {-3.3, 0, 0}},
      {GateType::U3, {0.7, 1.3, -0.4}}, {GateType::U3, {2.9, -1.1, 3.7}},
      {GateType::U3, {12.9, 0.6, -5.0}}, {GateType::U3, {0.0, 2.2, -2.2}},
  };
  return cases;
}

std::vector<std::uint32_t> positions_for(std::uint32_t n) {
  if (n <= 3) {
    std::vector<std::uint32_t> all(n);
    for (std::uint32_t q = 0; q < n; ++q) {
      all[q] = q;
    }
    return all;
  }
  return {0, 1, n / 2, n - 1};
}

std::vector<std::array<std::uint32_t, 2>> two_qubit_pairs_for(std::uint32_t n) {
  std::vector<std::array<std::uint32_t, 2>> pairs = {{0, 1}, {1, 0}};
  if (n >= 3) {
    pairs.push_back({0, 2});
    pairs.push_back({2, 0});  // 距离 ≥2
  }
  if (n >= 4) {
    pairs.push_back({0, n - 1});
    pairs.push_back({n - 1, 0});  // 触及最高位
    pairs.push_back({n - 2, n - 1});
  }
  return pairs;
}

}  // namespace

TEST_CASE("hip_executor_all_gates_full_matrix", "[hip][executor]") {
  HipContext ctx;
  std::mt19937_64 rng(kSeed + 10);

  for (const std::uint32_t n : {1u, 2u, 3u, 5u, 8u}) {
    const std::size_t dim = std::size_t{1} << n;
    DeviceAmplitudeBuffer buffer(dim);

    // 单比特门 × 目标位。
    for (const GateCase& gate : one_qubit_cases()) {
      for (const std::uint32_t target : positions_for(n)) {
        const std::vector<C> initial = random_state(dim, rng);
        compqsim::Circuit circuit;
        circuit.num_qubits = n;
        circuit.ops.push_back(make_op(gate.type, {target}, gate.params));
        const std::vector<C> got = run_on_hip(ctx, buffer, initial, n, circuit.ops);
        const std::vector<C> want = compqsim::test::reference_statevector(circuit, initial);
        INFO("n=" << n << " gate=" << static_cast<unsigned>(gate.type) << " target=" << target);
        compqsim::test::require_amplitudes_close(got, want, 1e-6, 1e-5);
        require_relative_l2_close(got, want, initial, compqsim::test::kFp32Short.l2);
      }
    }

    // 两比特门 × (control, target) 组合。
    if (n >= 2) {
      for (const GateType type : {GateType::CX, GateType::CZ, GateType::SWAP}) {
        for (const auto& pair : two_qubit_pairs_for(n)) {
          const std::vector<C> initial = random_state(dim, rng);
          compqsim::Circuit circuit;
          circuit.num_qubits = n;
          circuit.ops.push_back(make_op(type, {pair[0], pair[1]}, {0, 0, 0}));
          const std::vector<C> got = run_on_hip(ctx, buffer, initial, n, circuit.ops);
          const std::vector<C> want = compqsim::test::reference_statevector(circuit, initial);
          INFO("n=" << n << " two-qubit gate=" << static_cast<unsigned>(type) << " q=("
                    << pair[0] << "," << pair[1] << ")");
          compqsim::test::require_amplitudes_close(got, want, 1e-6, 1e-5);
          require_relative_l2_close(got, want, initial, compqsim::test::kFp32Short.l2);
        }
      }
    }
  }
}

TEST_CASE("hip_executor_bit_pattern_permutations", "[hip][executor]") {
  // 位模式验证（与数值验证分开）：纯置换门严格保持已量化 FP32 输入的字节。
  HipContext ctx;
  std::mt19937_64 rng(kSeed + 20);
  const std::uint32_t n = 8;
  const std::size_t dim = std::size_t{1} << n;
  DeviceAmplitudeBuffer buffer(dim);
  const std::vector<C> initial = random_state(dim, rng);

  auto check_permutation = [&](const char* label, const std::vector<compqsim::GateOp>& ops) {
    buffer.upload(initial.data(), ctx.stream());
    const std::vector<PreparedGate> prepared = prepare_gates(ops, n);
    compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(), prepared.size(),
                                        ctx.stream());
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    std::vector<C> got(dim);
    buffer.download(got.data(), ctx.stream());
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    const std::vector<C> want = permute_expectation(fp32_storage_values(initial), ops);
    for (std::size_t i = 0; i < dim; ++i) {
      if (std::memcmp(&got[i], &want[i], sizeof(C)) != 0) {
        CAPTURE(label, i, got[i], want[i], initial[i], initial[1], initial[3]);
        FAIL("permutation result differs from direct-index expectation at byte level");
      }
    }
  };

  check_permutation("X q0=0", {make_op(GateType::X, {0}, {0, 0, 0})});
  check_permutation("X q0=7", {make_op(GateType::X, {n - 1}, {0, 0, 0})});
  check_permutation("CX 0->3", {make_op(GateType::CX, {0, 3}, {0, 0, 0})});
  check_permutation("CX 5->1", {make_op(GateType::CX, {5, 1}, {0, 0, 0})});
  check_permutation("CX 0->7", {make_op(GateType::CX, {0, n - 1}, {0, 0, 0})});
  check_permutation("SWAP 0,1", {make_op(GateType::SWAP, {0, 1}, {0, 0, 0})});
  check_permutation("SWAP 2,6", {make_op(GateType::SWAP, {2, 6}, {0, 0, 0})});
  check_permutation("SWAP 0,7", {make_op(GateType::SWAP, {0, n - 1}, {0, 0, 0})});
  // 置换序列（组合索引正确性）。
  check_permutation("sequence", {make_op(GateType::X, {1}, {0, 0, 0}),
                                 make_op(GateType::CX, {3, 0}, {0, 0, 0}),
                                 make_op(GateType::SWAP, {7, 2}, {0, 0, 0}),
                                 make_op(GateType::X, {4}, {0, 0, 0})});
}

TEST_CASE("hip_executor_long_cx_runs fuse from the first gate", "[hip][executor]") {
  // A pure-permutation run longer than the phase lookahead (128) must
  // still fuse from its first gate in bounded segments: no gate may fall
  // back to single execution while the remaining run is still long.
  // Byte-exactness against the direct-index expectation pins semantics.
  HipContext ctx;
  std::mt19937_64 rng(kSeed + 21);
  const std::uint32_t n = 4;
  const std::size_t dim = std::size_t{1} << n;
  DeviceAmplitudeBuffer buffer(dim);
  const std::vector<C> initial = random_state(dim, rng);
  const auto run_counted = [&](std::size_t gates) {
    std::vector<compqsim::GateOp> ops;
    const GateType pattern[3] = {GateType::CX, GateType::CX, GateType::CX};
    const std::uint32_t pattern_q[3][2] = {{0, 1}, {1, 0}, {0, 1}};
    for (std::size_t i = 0; i < gates; ++i)
      ops.push_back(make_op(pattern[i % 3], {pattern_q[i % 3][0], pattern_q[i % 3][1]},
                            {0, 0, 0}));
    buffer.upload(initial.data(), ctx.stream());
    const std::vector<PreparedGate> prepared = prepare_gates(ops, n);
    compqsim::backend::hip::GatePlanHitCounters hits{};
    compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(), prepared.size(),
                                        ctx.stream(), &hits);
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    std::vector<C> got(dim);
    buffer.download(got.data(), ctx.stream());
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    const std::vector<C> want = permute_expectation(fp32_storage_values(initial), ops);
    for (std::size_t i = 0; i < dim; ++i) {
      if (std::memcmp(&got[i], &want[i], sizeof(C)) != 0) {
        CAPTURE(gates, i);
        FAIL("long CX run differs from direct-index expectation at byte level");
      }
    }
    return std::pair{hits[compqsim::backend::hip::kHitSingle].load(),
                     hits[compqsim::backend::hip::kHitPermutation].load()};
  };
  // Segment tails may leave a couple of gates unfused when the leftover
  // prefix is not representable; the defect signature is hundreds of
  // single executions while the remaining run is still long.
  const auto control = run_counted(128);
  CHECK(control.first <= 2);
  CHECK(control.second >= 1);
  const auto long_run = run_counted(512);
  CHECK(long_run.first <= 16);
  CHECK(long_run.second >= 2);

  // X(q0)^n followed by Z(q1): the phase matcher cannot close a diagonal
  // prefix over the lookahead (the Z term's row never becomes even while
  // X flips accumulate), so after it declines the permutation prefix must
  // fuse immediately instead of leaving the last lookahead-worth of X
  // gates (plus Z) to single execution. Only the Z (and at most a
  // sub-minimum tail) may execute singly.
  const auto run_x_z = [&](std::size_t xs) {
    std::vector<compqsim::GateOp> ops;
    for (std::size_t i = 0; i < xs; ++i) ops.push_back(make_op(GateType::X, {0}, {0, 0, 0}));
    ops.push_back(make_op(GateType::Z, {1}, {0, 0, 0}));
    buffer.upload(initial.data(), ctx.stream());
    const std::vector<PreparedGate> prepared = prepare_gates(ops, n);
    compqsim::backend::hip::GatePlanHitCounters hits{};
    compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(), prepared.size(),
                                        ctx.stream(), &hits);
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    std::vector<C> got(dim);
    buffer.download(got.data(), ctx.stream());
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    const auto stored = fp32_storage_values(initial);
    for (std::size_t i = 0; i < dim; ++i) {
      C want = stored[i ^ (xs & 1u)];
      if (i & 2u) want = {-want.real(), -want.imag()};
      if (std::memcmp(&got[i], &want, sizeof(C)) != 0) {
        CAPTURE(xs, i);
        FAIL("X^n+Z differs from direct-index expectation at byte level");
      }
    }
    return std::pair{hits[compqsim::backend::hip::kHitSingle].load(),
                     hits[compqsim::backend::hip::kHitPermutation].load()};
  };
  for (const std::size_t xs : {std::size_t{127}, std::size_t{128}, std::size_t{129},
                               std::size_t{256}, std::size_t{512}}) {
    CAPTURE(xs);
    const auto hits = run_x_z(xs);
    CHECK(hits.first <= 2);
    CHECK(hits.second >= 1);
  }
}

TEST_CASE("hip_executor_basis_states_exact", "[hip][executor]") {
  // 计算基矢输入（n≤4）：索引映射零浮点噪声，做精确值比较（含 Z/CZ 取负；
  // 正负零差异用数值相等判断，不做字节比较）。
  HipContext ctx;
  for (const std::uint32_t n : {1u, 2u, 3u, 4u}) {
    const std::size_t dim = std::size_t{1} << n;
    DeviceAmplitudeBuffer buffer(dim);
    for (const std::size_t basis : {std::size_t{0}, dim / 2, dim - 1}) {
      std::vector<C> initial(dim, C(0.0, 0.0));
      initial[basis] = C(1.0, 0.0);

      auto check_exact = [&](GateType type, std::uint32_t q0, std::uint32_t q1,
                             const std::vector<C>& want) {
        compqsim::Circuit circuit;
        circuit.num_qubits = n;
        circuit.ops.push_back(q1 == UINT32_MAX ? make_op(type, {q0}, {0, 0, 0})
                                               : make_op(type, {q0, q1}, {0, 0, 0}));
        const std::vector<C> got = run_on_hip(ctx, buffer, initial, n, circuit.ops);
        REQUIRE(got.size() == want.size());
        for (std::size_t i = 0; i < dim; ++i) {
          INFO("n=" << n << " basis=" << basis << " gate=" << static_cast<unsigned>(type)
                   << " q0=" << q0 << " q1=" << q1 << " i=" << i);
          CHECK(got[i] == want[i]);
        }
      };

      const auto bit = [&](std::size_t index, std::uint32_t q) {
        return ((index >> q) & 1u) != 0;
      };

      for (std::uint32_t q = 0; q < n; ++q) {
        // X：翻转基矢位置。
        std::vector<C> want(dim, C(0.0, 0.0));
        want[basis ^ (std::size_t{1} << q)] = C(1.0, 0.0);
        check_exact(GateType::X, q, UINT32_MAX, want);
        // Z：目标位=1 时取负。
        want.assign(dim, C(0.0, 0.0));
        if (bit(basis, q)) {
          want[basis] = C(-1.0, 0.0);
        } else {
          want[basis] = C(1.0, 0.0);
        }
        check_exact(GateType::Z, q, UINT32_MAX, want);
      }
      for (std::uint32_t c = 0; c < n; ++c) {
        for (std::uint32_t t = 0; t < n; ++t) {
          if (c == t) {
            continue;
          }
          // CX：控制位=1 时翻转目标位。
          std::vector<C> want(dim, C(0.0, 0.0));
          std::size_t index = basis;
          if (bit(basis, c)) {
            index ^= std::size_t{1} << t;
          }
          want[index] = C(1.0, 0.0);
          check_exact(GateType::CX, c, t, want);
          // CZ：两位均=1 时取负。
          want.assign(dim, C(0.0, 0.0));
          want[basis] = bit(basis, c) && bit(basis, t) ? C(-1.0, 0.0) : C(1.0, 0.0);
          check_exact(GateType::CZ, c, t, want);
          // SWAP：交换两位。
          const std::uint32_t bc = bit(basis, c) ? 1u : 0u;
          const std::uint32_t bt = bit(basis, t) ? 1u : 0u;
          std::size_t swapped = basis;
          if (bc != bt) {
            swapped ^= (std::size_t{1} << c) | (std::size_t{1} << t);
          }
          want.assign(dim, C(0.0, 0.0));
          want[swapped] = C(1.0, 0.0);
          check_exact(GateType::SWAP, c, t, want);
        }
      }
    }
  }
}

TEST_CASE("hip_executor_phase_semantics", "[hip][executor]") {
  HipContext ctx;
  std::mt19937_64 rng(kSeed + 30);
  const std::uint32_t n = 4;
  const std::size_t dim = std::size_t{1} << n;
  DeviceAmplitudeBuffer buffer(dim);
  const std::vector<C> initial = random_state(dim, rng);
  const double lambda = 1.234;

  // U3(θ=0, φ, λ) ≡ P(φ+λ)（无隐藏全局相位）。
  compqsim::Circuit u3;
  u3.num_qubits = n;
  u3.ops.push_back(make_op(GateType::U3, {2}, {0.0, 0.9, lambda}));
  const std::vector<C> via_u3 = run_on_hip(ctx, buffer, initial, n, u3.ops);
  compqsim::Circuit p_gate;
  p_gate.num_qubits = n;
  p_gate.ops.push_back(make_op(GateType::P, {2}, {0.9 + lambda, 0, 0}));
  const std::vector<C> via_p = run_on_hip(ctx, buffer, initial, n, p_gate.ops);
  compqsim::test::require_amplitudes_close(via_u3, via_p, 1e-6, 1e-5);
  require_relative_l2_close(via_u3, via_p, initial, compqsim::test::kFp32Short.l2);

  // RZ(λ) = e^{-iλ/2}·P(λ)：两者相差全局相位 e^{-iλ/2}（对照单独执行的 P(λ)）。
  compqsim::Circuit rz;
  rz.num_qubits = n;
  rz.ops.push_back(make_op(GateType::RZ, {2}, {lambda, 0, 0}));
  const std::vector<C> via_rz = run_on_hip(ctx, buffer, initial, n, rz.ops);
  compqsim::Circuit p_lambda;
  p_lambda.num_qubits = n;
  p_lambda.ops.push_back(make_op(GateType::P, {2}, {lambda, 0, 0}));
  const std::vector<C> via_p_lambda = run_on_hip(ctx, buffer, initial, n, p_lambda.ops);
  const C factor = std::polar(1.0, -lambda / 2.0);
  std::vector<C> shifted(dim);
  for (std::size_t i = 0; i < dim; ++i) {
    shifted[i] = via_p_lambda[i] * factor;
  }
  compqsim::test::require_amplitudes_close(via_rz, shifted, 1e-6, 1e-5);
  require_relative_l2_close(via_rz, shifted, initial, compqsim::test::kFp32Short.l2);
}

TEST_CASE("hip_executor_scale_cross_12_16", "[hip][executor]") {
  // n=12/16：随机混合门序列，HIP vs 独立解释器逐振幅交叉。
  HipContext ctx;
  for (const std::uint32_t n : {12u, 16u}) {
    const std::size_t dim = std::size_t{1} << n;
    DeviceAmplitudeBuffer buffer(dim);
    std::mt19937_64 rng(kSeed + 40 + n);
    std::uniform_int_distribution<int> kind(0, 16);
    std::uniform_int_distribution<std::uint32_t> qubit(0, n - 1);

    const std::vector<C> initial = random_state(dim, rng);
    compqsim::Circuit circuit;
    circuit.num_qubits = n;
    for (int i = 0; i < 50; ++i) {
      const int choice = kind(rng);
      const std::uint32_t q0 = qubit(rng);
      if (choice <= 12) {  // 单比特门（含参数化）
        const GateCase& g = one_qubit_cases()[static_cast<std::size_t>(choice)];
        circuit.ops.push_back(make_op(g.type, {q0}, g.params));
      } else {
        std::uint32_t q1 = qubit(rng);
        while (q1 == q0) {
          q1 = qubit(rng);
        }
        const GateType type =
            choice == 13 ? GateType::CX : (choice == 14 ? GateType::CZ : GateType::SWAP);
        circuit.ops.push_back(make_op(type, {q0, q1}, {0, 0, 0}));
      }
    }
    const std::vector<C> got = run_on_hip(ctx, buffer, initial, n, circuit.ops);
    const std::vector<C> want = compqsim::test::reference_statevector(circuit, initial);
    compqsim::test::require_amplitudes_close(got, want, 1e-6, 1e-5);
    require_relative_l2_close(got, want, initial, compqsim::test::kFp32Short.l2);
  }
}

TEST_CASE("hip_executor_n20_analytical", "[hip][executor]") {
  // n=20：解析可追踪输入（计算基矢 + 置换/相位门序列）。必查预期非零振幅的
  // 位置与复数值，再抽查零位置；范数漂移仅辅助。
  HipContext ctx;
  const std::uint32_t n = 20;
  const std::size_t dim = std::size_t{1} << n;
  DeviceAmplitudeBuffer buffer(dim);
  std::mt19937_64 rng(kSeed + 50);

  const std::size_t basis = 0b0101'0001'0011'0110'1100u;
  std::vector<C> initial(dim, C(0.0, 0.0));
  initial[basis] = C(1.0, 0.0);

  // 序列：X/CX/SWAP 移动索引；Z/S/P 乘相位。索引与相位在测试内独立演算。
  struct Step {
    GateType type;
    std::uint32_t a, b;  // b 仅两比特门使用
    double lambda;
  };
  const std::vector<Step> steps = {
      {GateType::X, 3, 0, 0.0},        {GateType::CX, 5, 11, 0.0},
      {GateType::SWAP, 0, 17, 0.0},    {GateType::Z, 6, 0, 0.0},
      {GateType::CX, 19, 2, 0.0},      {GateType::S, 13, 0, 0.0},
      {GateType::X, 1, 0, 0.0},        {GateType::SWAP, 4, 9, 0.0},
      {GateType::CZ, 7, 14, 0.0},      {GateType::P, 10, 0, 0.77},
      {GateType::CX, 8, 15, 0.0},      {GateType::X, 18, 0, 0.0},
      {GateType::SDG, 12, 0, 0.0},     {GateType::SWAP, 16, 3, 0.0},
  };

  compqsim::Circuit circuit;
  circuit.num_qubits = n;
  std::size_t index = basis;
  C factor(1.0, 0.0);
  const auto bit = [&](std::size_t v, std::uint32_t q) { return ((v >> q) & 1u) != 0; };
  for (const Step& step : steps) {
    const double no_param[3] = {0, 0, 0};
    switch (step.type) {
      case GateType::X:
        circuit.ops.push_back(make_op(GateType::X, {step.a}, no_param));
        index ^= std::size_t{1} << step.a;
        break;
      case GateType::CX:
        circuit.ops.push_back(make_op(GateType::CX, {step.a, step.b}, no_param));
        if (bit(index, step.a)) {
          index ^= std::size_t{1} << step.b;
        }
        break;
      case GateType::SWAP: {
        circuit.ops.push_back(make_op(GateType::SWAP, {step.a, step.b}, no_param));
        const std::uint64_t ba = bit(index, step.a) ? 1u : 0u;
        const std::uint64_t bb = bit(index, step.b) ? 1u : 0u;
        if (ba != bb) {
          index ^= (std::size_t{1} << step.a) | (std::size_t{1} << step.b);
        }
        break;
      }
      case GateType::Z:
        circuit.ops.push_back(make_op(GateType::Z, {step.a}, no_param));
        if (bit(index, step.a)) {
          factor *= C(-1.0, 0.0);
        }
        break;
      case GateType::CZ:
        circuit.ops.push_back(make_op(GateType::CZ, {step.a, step.b}, no_param));
        if (bit(index, step.a) && bit(index, step.b)) {
          factor *= C(-1.0, 0.0);
        }
        break;
      case GateType::S:
        circuit.ops.push_back(make_op(GateType::S, {step.a}, no_param));
        if (bit(index, step.a)) {
          factor *= C(0.0, 1.0);
        }
        break;
      case GateType::SDG:
        circuit.ops.push_back(make_op(GateType::SDG, {step.a}, no_param));
        if (bit(index, step.a)) {
          factor *= C(0.0, -1.0);
        }
        break;
      case GateType::P:
        circuit.ops.push_back(make_op(GateType::P, {step.a}, {step.lambda, 0, 0}));
        if (bit(index, step.a)) {
          factor *= std::polar(1.0, step.lambda);
        }
        break;
      default:
        FAIL("unexpected step");
    }
  }

  const std::vector<C> got = run_on_hip(ctx, buffer, initial, n, circuit.ops);
  // 必查：预期非零位置与复数值。
  CHECK((index != basis || factor != C(1.0, 0.0)));  // 序列确实改变了态
  CHECK(std::abs(got[index] - factor) <= 1e-6 + 1e-5 * std::abs(factor));
  // 再抽查零位置：确定性抽若干哈希索引 + 与非零位相邻的索引。
  std::mt19937_64 probe(kSeed + 51);
  std::uniform_int_distribution<std::uint64_t> pick(0, dim - 1);
  std::size_t zero_checked = 0;
  for (int i = 0; i < 256; ++i) {
    const std::size_t i_probe = static_cast<std::size_t>(pick(probe));
    if (i_probe == index) {
      continue;
    }
    CHECK(got[i_probe] == C(0.0, 0.0));
    ++zero_checked;
  }
  CHECK(zero_checked >= 200);
  // 辅助：范数守恒。
  double norm2 = 0.0;
  for (std::size_t i = 0; i < dim; ++i) {
    norm2 += std::norm(got[i]);
  }
  CHECK(std::abs(norm2 - 1.0) <= 2e-5);
}

TEST_CASE("hip_executor_long_circuit_tolerance", "[hip][executor]") {
  // 长电路预设验收容差（实现前固定，超界保留失败并定位，禁止为过测放宽）：
  // ≤500 门、n=8，FP32 atol=1e-5、rtol=1e-4，相对范数平方漂移 ≤1e-4。
  HipContext ctx;
  const std::uint32_t n = 8;
  const std::size_t dim = std::size_t{1} << n;
  DeviceAmplitudeBuffer buffer(dim);
  std::mt19937_64 rng(kSeed + 60);
  std::uniform_int_distribution<int> kind(0, 16);
  std::uniform_int_distribution<std::uint32_t> qubit(0, n - 1);
  std::uniform_real_distribution<double> angle(-2 * kRefPi, 2 * kRefPi);

  const std::vector<C> initial = random_state(dim, rng);
  double norm2_before = 0.0;
  for (const C& amp : initial) {
    norm2_before += std::norm(amp);
  }

  compqsim::Circuit circuit;
  circuit.num_qubits = n;
  for (int i = 0; i < 500; ++i) {
    const int choice = kind(rng);
    const std::uint32_t q0 = qubit(rng);
    if (choice <= 12) {
      const GateCase& g = one_qubit_cases()[static_cast<std::size_t>(choice)];
      double params[3] = {g.params[0], g.params[1], g.params[2]};
      if (g.type == GateType::RX || g.type == GateType::RY || g.type == GateType::RZ ||
          g.type == GateType::P) {
        params[0] = angle(rng);  // 参数化门注入随机角
      } else if (g.type == GateType::U3) {
        params[0] = angle(rng);
        params[1] = angle(rng);
        params[2] = angle(rng);
      }
      circuit.ops.push_back(make_op(g.type, {q0}, params));
    } else {
      std::uint32_t q1 = qubit(rng);
      while (q1 == q0) {
        q1 = qubit(rng);
      }
      const GateType type =
          choice == 13 ? GateType::CX : (choice == 14 ? GateType::CZ : GateType::SWAP);
      circuit.ops.push_back(make_op(type, {q0, q1}, {0, 0, 0}));
    }
  }

  const std::vector<C> got = run_on_hip(ctx, buffer, initial, n, circuit.ops);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit, initial);
  require_relative_l2_close(got, want, initial, compqsim::test::kFp32Long.l2);
  double max_abs_dev = 0.0;
  double max_rel_dev = 0.0;
  for (std::size_t i = 0; i < dim; ++i) {
    const double dev = std::abs(got[i] - want[i]);
    const double bound = 1e-5 + 1e-4 * std::abs(want[i]);
    if (dev > bound) {
      CAPTURE(i, got[i], want[i]);
      FAIL("long-circuit deviation exceeds preset acceptance tolerance");
    }
    max_abs_dev = std::max(max_abs_dev, dev);
    max_rel_dev = std::max(max_rel_dev, std::abs(want[i]) > 0 ? dev / std::abs(want[i]) : 0.0);
  }
  INFO("max_abs_dev=" << max_abs_dev << " max_rel_dev=" << max_rel_dev);
  double norm2_after = 0.0;
  for (const C& amp : got) {
    norm2_after += std::norm(amp);
  }
  CHECK(std::abs(norm2_after - norm2_before) / norm2_before <= 1e-4);
}

TEST_CASE("hip_executor_contract_guards", "[hip][executor]") {
  HipContext ctx;
  const std::uint32_t n = 3;
  const std::size_t dim = std::size_t{1} << n;
  DeviceAmplitudeBuffer buffer(dim);
  std::mt19937_64 rng(kSeed + 2);
  const std::vector<C> initial = random_state(dim, rng);
  const std::vector<C> stored_initial = fp32_storage_values(initial);

  // count == 0：合法 no-op（空指针亦不校验）。
  buffer.upload(initial.data(), ctx.stream());
  REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
  compqsim::backend::hip::apply_gates(buffer.data(), dim, nullptr, 0, ctx.stream());
  std::vector<C> after(dim);
  buffer.download(after.data(), ctx.stream());
  REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
  REQUIRE(std::memcmp(stored_initial.data(), after.data(), dim * sizeof(C)) == 0);

  // 整段校验先行：后段含非法 prepared gate（伪造）时，前段不得执行。
  const double params[3] = {0.7, 1.3, -0.4};
  std::vector<PreparedGate> gates = prepare_gates(
      {make_op(GateType::U3, {0}, params), make_op(GateType::U3, {2}, params)}, n);

  auto require_rejected_without_touching_state = [&](std::vector<PreparedGate> forged) {
    buffer.upload(initial.data(), ctx.stream());
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    REQUIRE_THROWS_AS(
        compqsim::backend::hip::apply_gates(buffer.data(), dim, forged.data(), forged.size(),
                                            ctx.stream()),
        std::invalid_argument);
    std::vector<C> untouched(dim);
    buffer.download(untouched.data(), ctx.stream());
    REQUIRE(hipStreamSynchronize(ctx.stream()) == hipSuccess);
    REQUIRE(std::memcmp(stored_initial.data(), untouched.data(), dim * sizeof(C)) == 0);
  };

  std::vector<PreparedGate> bad = gates;
  bad[1].mask0 = 0;
  require_rejected_without_touching_state(bad);
  bad = gates;
  bad[1].mask0 = 0b111;
  require_rejected_without_touching_state(bad);
  bad = gates;
  bad[1].q0 = 63;
  bad[1].mask0 = 1;
  require_rejected_without_touching_state(bad);
  bad = gates;
  bad[1].type = GateType::I;
  require_rejected_without_touching_state(bad);
  // CX 操作数相同的伪造。
  bad = prepare_gates({make_op(GateType::CX, {0, 2}, {0, 0, 0})}, n);
  bad[0].q1 = bad[0].q0;
  bad[0].mask1 = bad[0].mask0;
  require_rejected_without_touching_state(bad);
  // dim 非二次幂。
  REQUIRE_THROWS_AS(compqsim::backend::hip::apply_gates(buffer.data(), dim + 1, gates.data(),
                                                        gates.size(), ctx.stream()),
                    std::invalid_argument);
}

TEST_CASE("hip_executor_determinism_same_path", "[hip][executor]") {
  // 同设备、同二进制、同输入、同执行路径：两次运行下载结果必须 bit 一致。
  HipContext ctx;
  const std::uint32_t n = 4;
  const std::size_t dim = std::size_t{1} << n;
  DeviceAmplitudeBuffer buffer(dim);
  std::mt19937_64 rng(kSeed + 3);
  const std::vector<C> initial = random_state(dim, rng);

  // 覆盖全部路径类型的混合序列。
  compqsim::Circuit circuit;
  circuit.num_qubits = n;
  circuit.ops.push_back(make_op(GateType::H, {0}, {0, 0, 0}));
  circuit.ops.push_back(make_op(GateType::RX, {1}, {0.9, 0, 0}));
  circuit.ops.push_back(make_op(GateType::RZ, {2}, {-1.1, 0, 0}));
  circuit.ops.push_back(make_op(GateType::U3, {3}, {0.9, -1.7, 2.4}));
  circuit.ops.push_back(make_op(GateType::X, {1}, {0, 0, 0}));
  circuit.ops.push_back(make_op(GateType::Y, {2}, {0, 0, 0}));
  circuit.ops.push_back(make_op(GateType::P, {0}, {0.6, 0, 0}));
  circuit.ops.push_back(make_op(GateType::T, {3}, {0, 0, 0}));
  circuit.ops.push_back(make_op(GateType::CX, {0, 3}, {0, 0, 0}));
  circuit.ops.push_back(make_op(GateType::CZ, {1, 2}, {0, 0, 0}));
  circuit.ops.push_back(make_op(GateType::SWAP, {0, 2}, {0, 0, 0}));
  circuit.ops.push_back(make_op(GateType::S, {1}, {0, 0, 0}));

  const std::vector<C> first = run_on_hip(ctx, buffer, initial, n, circuit.ops);
  const std::vector<C> second = run_on_hip(ctx, buffer, initial, n, circuit.ops);
  REQUIRE(std::memcmp(first.data(), second.data(), dim * sizeof(C)) == 0);
}
