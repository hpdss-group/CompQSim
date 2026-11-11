#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>
#include "backend/hip/executor.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;
using backend::hip::ComplexView;
using test::DeviceTestBuffer;
using C = std::complex<double>;

GateOp gate(GateType type, std::vector<std::uint32_t> qubits) {
  GateOp op;
  op.type = type;
  op.qubits = std::move(qubits);
  if (type == GateType::U3) {
    op.params[0] = .731; op.params[1] = -1.217; op.params[2] = .419;
  } else if (type == GateType::RX || type == GateType::RY ||
             type == GateType::RZ || type == GateType::P) op.params[0] = .731;
  return op;
}

void compare(unsigned n, const std::vector<GateOp>& ops, hipStream_t stream) {
  const std::size_t dim = std::size_t{1} << n, guard = 7, extent = dim + 13 + 2 * guard;
  const float sentinel = -937.125f;
  std::vector<float2> aos(extent, make_float2(sentinel, sentinel));
  std::vector<float> re(extent, sentinel), im(extent, sentinel);
  std::vector<C> initial(dim);
  for (std::size_t i = 0; i < dim; ++i) {
    const float x = i % 17 ? float(int(i % 31) - 15) / 64 : -0.0f;
    const float y = i % 19 ? float(int(i % 23) - 11) / 32 : -0.0f;
    aos[guard + i] = make_float2(x, y);
    re[guard + i] = x;
    im[guard + i] = y;
    initial[i] = C(x, y);
  }
  DeviceTestBuffer<float2> interleaved(extent);
  DeviceTestBuffer<float> real(extent), imaginary(extent);
  interleaved.upload(aos, stream); real.upload(re, stream); imaginary.upload(im, stream);
  const auto prepared = prepare_gates(ops, n);
  backend::hip::apply_gates(interleaved.pointer + guard, dim,
      prepared.data(), prepared.size(), stream);
  backend::hip::apply_gates({nullptr, real.pointer + guard, imaginary.pointer + guard},
      dim, prepared.data(), prepared.size(), stream, WorkspaceLayout::kSoA);
  const auto actual = interleaved.read(stream);
  const auto out_re = real.read(stream), out_im = imaginary.read(stream);
  std::vector<C> values(dim);
  for (std::size_t i = 0; i < extent; ++i) {
    const float2 planar = make_float2(out_re[i], out_im[i]);
    REQUIRE(std::memcmp(&actual[i], &planar, sizeof(planar)) == 0);
    if (i < guard || i >= guard + dim) {
      REQUIRE(std::memcmp(&actual[i], &aos[i], sizeof(float2)) == 0);
    } else values[i - guard] = C(actual[i].x, actual[i].y);
  }
  if (n == 4) {
    Circuit circuit;
    circuit.num_qubits = n; circuit.ops = ops;
    test::require_amplitudes_close(values, test::reference_statevector(circuit, initial), 1e-6, 1e-5);
  }
}
}  // namespace

TEST_CASE("SoA gates preserve FP32 bits and guarded plane boundaries",
          "[hip][executor][soa-workspace]") {
  test::HipContext context;
  for (const unsigned n : {4u, 10u}) {
    for (const auto type : {GateType::H, GateType::X, GateType::Y, GateType::Z,
         GateType::S, GateType::SDG, GateType::T, GateType::TDG, GateType::RX,
         GateType::RY, GateType::RZ, GateType::P, GateType::U3})
      for (const unsigned q : {0u, 1u, n - 1}) {
        CAPTURE(n, int(type), q);
        compare(n, {gate(type, {q})}, context.stream());
      }
    for (const auto type : {GateType::CX, GateType::CZ, GateType::SWAP}) {
      compare(n, {gate(type, {0, 1})}, context.stream());
      compare(n, {gate(type, {1, 0})}, context.stream());
      compare(n, {gate(type, {0, n - 1})}, context.stream());
      compare(n, {gate(type, {n - 1, 0})}, context.stream());
      compare(n, {gate(type, {n - 2, n - 1})}, context.stream());
    }
    compare(n, {gate(GateType::RX, {0}), gate(GateType::U3, {n - 1}),
                gate(GateType::CX, {0, n - 1}), gate(GateType::RY, {1}),
                gate(GateType::SWAP, {1, n - 1})}, context.stream());
  }
}

TEST_CASE("SoA validates the whole sequence before submitting gates",
          "[hip][executor][soa-workspace]") {
  test::HipContext context;
  DeviceTestBuffer<float> re(16), im(16);
  std::vector<float> sentinel(16);
  for (std::size_t i = 0; i < sentinel.size(); ++i) sentinel[i] = float(i) / 32;
  re.upload(sentinel, context.stream()); im.upload(sentinel, context.stream());
  const auto valid = prepare_gates({gate(GateType::X, {0})}, 4);
  for (const ComplexView view : {ComplexView{nullptr, re.pointer, nullptr},
                                ComplexView{nullptr, re.pointer, re.pointer}})
    CHECK_THROWS_AS(backend::hip::apply_gates(view, 16, valid.data(), valid.size(),
        context.stream(), WorkspaceLayout::kSoA), std::invalid_argument);
  auto invalid = valid;
  invalid.push_back(valid.front()); invalid.back().mask0 = 0;
  CHECK_THROWS_AS(backend::hip::apply_gates({nullptr, re.pointer, im.pointer}, 16,
      invalid.data(), invalid.size(), context.stream(), WorkspaceLayout::kSoA), std::invalid_argument);
  CHECK(re.read(context.stream()) == sentinel);
  CHECK(im.read(context.stream()) == sentinel);
}

TEST_CASE("empty gate sequences ignore workspace pointers in either layout", "[executor][empty-gates]") {
  CHECK_NOTHROW(backend::hip::apply_gates(nullptr, 0, nullptr, 0, nullptr));
  for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA})
    CHECK_NOTHROW(backend::hip::apply_gates({}, 0, nullptr, 0, nullptr, layout));
}
