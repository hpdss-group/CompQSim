#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
#include <utility>

#include <hip/hip_runtime.h>

#include "backend/executor.hpp"
#include "backend/hip/executor.hpp"
#include "hip/support/hip_context.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

namespace {
using compqsim::GateOp;
using compqsim::GateType;
using compqsim::PreparedGate;
using compqsim::WorkspaceLayout;
using compqsim::backend::hip::ComplexView;
using compqsim::test::HipContext;
using C = std::complex<double>;

std::uint32_t bits(float value) {
  std::uint32_t word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}
bool identical(float2 a, float2 b) {
  return bits(a.x) == bits(b.x) && bits(a.y) == bits(b.y);
}

GateOp gate(GateType type, std::vector<std::uint32_t> qubits,
            double a = .731, double b = -1.217, double c = .419) {
  GateOp op;
  op.type = type;
  op.qubits = std::move(qubits);
  if (type == GateType::U3) {
    op.params[0] = a;
    op.params[1] = b;
    op.params[2] = c;
  } else if (type == GateType::RX || type == GateType::RY ||
             type == GateType::RZ || type == GateType::P) {
    op.params[0] = a;
  }
  return op;
}

// A deliberately non-power-of-two capacity and guard on both sides distinguish
// a logical span from the allocation/imaginary-plane stride.
class GateBuffers {
 public:
  GateBuffers(std::size_t dim, hipStream_t stream)
      : dim_(dim), capacity_(dim + 13), extent_(capacity_ + 2 * kGuard), stream_(stream) {
    try {
      REQUIRE(hipMalloc(reinterpret_cast<void**>(&aos_), extent_ * sizeof(float2)) == hipSuccess);
      REQUIRE(hipMalloc(reinterpret_cast<void**>(&soa_), 2 * extent_ * sizeof(float)) == hipSuccess);
    } catch (...) {
      release();
      throw;
    }
  }
  ~GateBuffers() { release(); }
  GateBuffers(const GateBuffers&) = delete;
  GateBuffers& operator=(const GateBuffers&) = delete;

  float2* aos() { return aos_ + kGuard; }
  ComplexView soa() { return {nullptr, soa_ + kGuard, soa_ + extent_ + kGuard}; }

  void reset(const std::vector<float2>& initial) {
    REQUIRE(initial.size() == dim_);
    std::vector<float2> aos(extent_, sentinel());
    std::vector<float> soa(2 * extent_, kSentinel);
    for (std::size_t i = 0; i < dim_; ++i) {
      aos[kGuard + i] = initial[i];
      soa[kGuard + i] = initial[i].x;
      soa[extent_ + kGuard + i] = initial[i].y;
    }
    REQUIRE(hipMemcpyAsync(aos_, aos.data(), aos.size() * sizeof(float2),
                           hipMemcpyHostToDevice, stream_) == hipSuccess);
    REQUIRE(hipMemcpyAsync(soa_, soa.data(), soa.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream_) == hipSuccess);
    // Host vectors must survive the queued H2D operations.
    REQUIRE(hipStreamSynchronize(stream_) == hipSuccess);
  }

  std::vector<float2> compare() {
    std::vector<float2> aos(extent_);
    std::vector<float> soa(2 * extent_);
    REQUIRE(hipMemcpyAsync(aos.data(), aos_, aos.size() * sizeof(float2),
                           hipMemcpyDeviceToHost, stream_) == hipSuccess);
    REQUIRE(hipMemcpyAsync(soa.data(), soa_, soa.size() * sizeof(float),
                           hipMemcpyDeviceToHost, stream_) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream_) == hipSuccess);
    std::vector<float2> out(dim_);
    for (std::size_t i = 0; i < extent_; ++i) {
      if (i >= kGuard && i < kGuard + dim_) {
        const float2 v = make_float2(soa[i], soa[extent_ + i]);
        if (!identical(aos[i], v)) {
          INFO("i=" << i - kGuard << " AoSbits=" << bits(aos[i].x) << "," << bits(aos[i].y)
               << " SoAbits=" << bits(v.x) << "," << bits(v.y));
          FAIL("SoA gate output differs from AoS FP32 bits");
        }
        out[i - kGuard] = v;
      } else {
        if (!identical(aos[i], sentinel()) || bits(soa[i]) != bits(kSentinel) ||
            bits(soa[extent_ + i]) != bits(kSentinel)) {
          INFO("allocation index=" << i << " valid=" << dim_ << " capacity=" << capacity_);
          FAIL("gate writes outside the selected complex span");
        }
      }
    }
    return out;
  }

 private:
  static constexpr std::size_t kGuard = 7;
  static constexpr float kSentinel = -937.125f;
  static float2 sentinel() { return make_float2(kSentinel, kSentinel); }
  void release() {
    if (soa_) static_cast<void>(hipFree(soa_));
    if (aos_) static_cast<void>(hipFree(aos_));
    soa_ = nullptr;
    aos_ = nullptr;
  }
  std::size_t dim_, capacity_, extent_;
  hipStream_t stream_;
  float2* aos_ = nullptr;
  float* soa_ = nullptr;
};

std::vector<float2> initial_state(std::size_t dim, std::uint64_t seed = 0) {
  std::mt19937_64 rng(0x50a6a7e0u + dim + seed);
  std::uniform_real_distribution<float> dist(-.75f, .75f);
  std::vector<float2> initial(dim);
  for (std::size_t i = 0; i < dim; ++i) {
    initial[i] = make_float2(dist(rng), dist(rng));
    if (i % 17 == 0) initial[i].x = -0.0f;
    if (i % 19 == 0) initial[i].y = -0.0f;
    if (i % 23 == 0) initial[i] = make_float2(0.0f, -0.0f);
  }
  return initial;
}

void compare_gates(HipContext& context, GateBuffers& buffers,
                   const std::vector<float2>& initial, std::uint32_t n,
                   const std::vector<GateOp>& ops) {
  const auto prepared = compqsim::prepare_gates(ops, n);
  buffers.reset(initial);
  std::vector<float2> got;
  if (prepared.empty()) {
    compqsim::backend::hip::apply_gates(buffers.aos(), initial.size(), prepared.data(),
                                       prepared.size(), context.stream());
    compqsim::backend::hip::apply_gates(buffers.soa(), initial.size(), prepared.data(),
                                       prepared.size(), context.stream(), WorkspaceLayout::kSoA);
    got = buffers.compare();
  } else {
    for (std::size_t stage = 0; stage < prepared.size(); ++stage) {
      INFO("gate sequence index=" << stage << " type=" << unsigned(prepared[stage].type));
      compqsim::backend::hip::apply_gates(buffers.aos(), initial.size(), &prepared[stage],
                                         1, context.stream());
      compqsim::backend::hip::apply_gates(buffers.soa(), initial.size(), &prepared[stage],
                                         1, context.stream(), WorkspaceLayout::kSoA);
      got = buffers.compare();
    }
  }
  if (n <= 4) {
    std::vector<C> input(initial.size()), values(initial.size());
    for (std::size_t i = 0; i < initial.size(); ++i) {
      input[i] = C(initial[i].x, initial[i].y);
      values[i] = C(got[i].x, got[i].y);
    }
    compqsim::Circuit circuit;
    circuit.num_qubits = n;
    circuit.ops = ops;
    const auto reference = compqsim::test::reference_statevector(circuit, input);
    compqsim::test::require_amplitudes_close(values, reference, 1e-6, 1e-5);
  }
}
}  // namespace

TEST_CASE("soa_gate_views_match_all_FP32_gates_and_preserve_guards", "[hip][executor][soa-workspace]") {
  HipContext context;
  const std::vector<GateType> one_qubit{
      GateType::H, GateType::X, GateType::Y, GateType::Z, GateType::S,
      GateType::SDG, GateType::T, GateType::TDG, GateType::RX, GateType::RY,
      GateType::RZ, GateType::P, GateType::U3};
  for (const std::uint32_t n : {1u, 2u, 4u, 8u, 9u, 10u}) {
    INFO("qubits=" << n);
    const std::size_t dim = std::size_t{1} << n;
    GateBuffers buffers(dim, context.stream());
    const auto initial = initial_state(dim);
    compare_gates(context, buffers, initial, n, {});
    std::set<std::uint32_t> positions{0, n - 1};
    if (n > 1) positions.insert(1);
    if (n > 2) positions.insert(2);
    for (const auto type : one_qubit) {
      for (const auto q : positions) {
        INFO("type=" << unsigned(type) << " target=" << q);
        compare_gates(context, buffers, initial, n, {gate(type, {q})});
      }
    }
    if (n > 1) {
      std::set<std::array<std::uint32_t, 2>> pairs{{0, 1}, {1, 0}, {0, n - 1}, {n - 1, 0}};
      if (n > 2) {
        pairs.insert({0, 2});
        pairs.insert({2, 0});
        pairs.insert({1, n - 1});
      }
      if (n > 8) pairs.insert({0, 8});
      if (n > 9) {
        pairs.insert({0, 9});
        pairs.insert({8, 9});
      }
      for (const auto type : {GateType::CX, GateType::CZ, GateType::SWAP}) {
        for (const auto& pair : pairs) {
          INFO("type=" << unsigned(type) << " q=" << pair[0] << "," << pair[1]);
          compare_gates(context, buffers, initial, n, {gate(type, {pair[0], pair[1]})});
        }
      }
      compare_gates(context, buffers, initial, n,
                    {gate(GateType::H, {0}), gate(GateType::RX, {n - 1}),
                     gate(GateType::CX, {0, n - 1}), gate(GateType::RY, {1}),
                     gate(GateType::RZ, {0}), gate(GateType::SWAP, {0, 1}),
                     gate(GateType::U3, {n - 1}), gate(GateType::CZ, {n - 1, 0})});
    }
  }
}

TEST_CASE("soa_gate_views_match_mixed_prefixes_for_multiple_inputs", "[hip][executor][soa-workspace]") {
  HipContext context;
  const std::array<GateType, 8> types{
      GateType::RX, GateType::RY, GateType::RZ, GateType::U3,
      GateType::P, GateType::H, GateType::CX, GateType::SWAP};
  for (const std::uint32_t n : {4u, 10u}) {
    const std::size_t dim = std::size_t{1} << n;
    GateBuffers buffers(dim, context.stream());
    for (const std::uint64_t seed : {1u, 7u, 31u, 109u, 509u, 2027u, 8191u, 65521u}) {
      INFO("qubits=" << n << " input_seed=" << seed);
      std::mt19937_64 rng(seed);
      std::uniform_real_distribution<double> angle(-6.0, 6.0);
      std::vector<GateOp> sequence;
      for (std::size_t i = 0; i < 64; ++i) {
        const auto type = types[i % types.size()];
        const auto q = static_cast<std::uint32_t>(rng() % n);
        if (type == GateType::CX || type == GateType::SWAP) {
          const auto partner = (q + 1 + static_cast<std::uint32_t>(rng() % (n - 1))) % n;
          sequence.push_back(gate(type, {q, partner}));
        } else {
          sequence.push_back(gate(type, {q}, angle(rng), angle(rng), angle(rng)));
        }
      }
      compare_gates(context, buffers, initial_state(dim, seed), n, sequence);
    }
  }
}

TEST_CASE("soa_gate_views_validate_before_any_gate_submission", "[hip][executor][soa-workspace]") {
  HipContext context;
  GateBuffers buffers(16, context.stream());
  const auto initial = initial_state(16);
  buffers.reset(initial);
  const auto prepared = compqsim::prepare_gates({gate(GateType::X, {0})}, 4);
  ComplexView view = buffers.soa();
  ComplexView missing = view;
  missing.imaginary = nullptr;
  REQUIRE_THROWS_AS(compqsim::backend::hip::apply_gates(
      missing, 16, prepared.data(), prepared.size(), context.stream(), WorkspaceLayout::kSoA),
      std::invalid_argument);
  ComplexView aliased = view;
  aliased.imaginary = aliased.real;
  REQUIRE_THROWS_AS(compqsim::backend::hip::apply_gates(
      aliased, 16, prepared.data(), prepared.size(), context.stream(), WorkspaceLayout::kSoA),
      std::invalid_argument);
  REQUIRE_THROWS_AS(compqsim::backend::hip::apply_gates(
      view, 16, prepared.data(), prepared.size(), context.stream(), WorkspaceLayout(99)),
      std::invalid_argument);
  REQUIRE_THROWS_AS(compqsim::backend::hip::apply_gates(
      view, 15, prepared.data(), prepared.size(), context.stream(), WorkspaceLayout::kSoA),
      std::invalid_argument);
  std::vector<PreparedGate> invalid = prepared;
  invalid.push_back(prepared.front());
  invalid.back().mask0 = 0;
  REQUIRE_THROWS_AS(compqsim::backend::hip::apply_gates(
      view, 16, invalid.data(), invalid.size(), context.stream(), WorkspaceLayout::kSoA),
      std::invalid_argument);
  // Even an earlier valid gate must not have been submitted.
  const auto unchanged = buffers.compare();
  REQUIRE(std::memcmp(unchanged.data(), initial.data(), initial.size() * sizeof(float2)) == 0);
}

TEST_CASE("empty gate sequences ignore workspace pointers in either layout", "[executor][empty-gates]") {
  for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
    CAPTURE(layout);
    CHECK_NOTHROW(compqsim::backend::hip::apply_gates(
        ComplexView{}, 0, nullptr, 0, nullptr, layout));
  }
  float unused = 0.0f;
  CHECK_NOTHROW(compqsim::backend::hip::apply_gates(
      {nullptr, &unused, &unused}, 3, nullptr, 0, nullptr, WorkspaceLayout::kSoA));
}
