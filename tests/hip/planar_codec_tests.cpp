#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "backend/hip/planar_codec.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"
#include "hip/support/native_packet_fixture.hpp"

namespace {
using namespace compqsim;
using backend::hip::PlanarCodec;
using C = std::complex<float>;
static_assert(sizeof(C) == sizeof(float2));
using test::DeviceTestBuffer;

// The same guarded storage exercises both layouts without an extra precision
// conversion. Inputs remain owned until the native round trip has completed.
struct CodecBuffer {
  static constexpr std::size_t guard = 7;
  std::size_t n;
  WorkspaceLayout layout;
  DeviceTestBuffer<C> aos;
  DeviceTestBuffer<float> real, imaginary;
  CodecBuffer(std::size_t size, WorkspaceLayout l)
      : n(size), layout(l), aos(size + 2 * guard), real(size + 2 * guard), imaginary(size + 2 * guard) {}
  backend::hip::ComplexView view() {
    return layout == WorkspaceLayout::kAoS
        ? backend::hip::ComplexView{reinterpret_cast<float2*>(aos.pointer + guard), nullptr, nullptr}
        : backend::hip::ComplexView{nullptr, real.pointer + guard, imaginary.pointer + guard};
  }
  backend::hip::ConstComplexView input() {
    const auto v = view();
    return {v.aos, v.real, v.imaginary};
  }
  void upload(const std::vector<C>& values, hipStream_t stream) {
    REQUIRE(values.size() == n);
    std::vector<C> packed(n + 2 * guard, C(-321.25f, -321.25f));
    std::vector<float> re(n + 2 * guard, -321.25f), im(re);
    for (std::size_t i = 0; i < n; ++i) {
      packed[guard + i] = values[i]; re[guard + i] = values[i].real(); im[guard + i] = values[i].imag();
    }
    aos.upload(packed, stream); real.upload(re, stream); imaginary.upload(im, stream);
  }
  std::vector<C> read(hipStream_t stream) {
    auto values = aos.read(stream);
    if (layout == WorkspaceLayout::kSoA) {
      const auto re = real.read(stream), im = imaginary.read(stream);
      for (std::size_t i = 0; i < values.size(); ++i) values[i] = {re[i], im[i]};
    }
    for (std::size_t i = 0; i < guard; ++i) {
      CHECK(values[i] == C(-321.25f, -321.25f));
      CHECK(values[guard + n + i] == C(-321.25f, -321.25f));
    }
    return {values.begin() + guard, values.begin() + guard + n};
  }
};
void check_bits(const std::vector<C>& a, const std::vector<C>& b) {
  REQUIRE(a.size() == b.size());
  CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(C)) == 0);
}
}  // namespace

TEST_CASE("budget preview commits a native packet and independently reloads its certified moments",
          "[hip][codec][native]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 16;
  const auto layout = WorkspaceLayout::kAoS;
  CodecBuffer source(n, layout), zero(n, layout), decoded(n, layout);
  std::vector<C> values(n), zeros(n);
  for (std::size_t i = 0; i < n; ++i)
    values[i] = C(float(int(i % 9) - 4) / 64, float(int(i % 7) - 3) / 128);
  source.upload(values, context.stream());
  zero.upload(zeros, context.stream());
  decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());

  backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;
  PlanarCodec codec(n, context.stream(), layout, compression::kCodecNative, 2);
  REQUIRE(codec.prepare_budget_encode_batch({source.input(), zero.input()}, budget, nullptr, nullptr) == 1);
  CHECK_THROWS_AS(codec.encode_prepared(1), std::logic_error);
  std::optional<compression::unified_window::Moments> settled;
  const auto encoded = codec.encode_prepared(0, &settled);
  REQUIRE_FALSE(settled);
  REQUIRE(encoded.meta.codec == compression::kCodecNative);
  CHECK(encoded.meta.layout == compression::PayloadLayout::kAoS);
  CHECK(encoded.stats.prepared_scan);
  CHECK(encoded.stats.prepared_quality);
  CHECK(encoded.stats.native_compress_calls == 1);
  CHECK_FALSE(encoded.stats.abs_rejected);
  REQUIRE(encoded.meta.payload_len < n * sizeof(C));

  // Reload from an independent copy, after another packet has been committed.
  DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
  REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                         hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
  REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
  const auto encoded_zero = codec.encode_prepared(1, &settled);
  REQUIRE(encoded_zero.meta.codec == compression::kCodecZero);
  REQUIRE(encoded_zero.device_payload == nullptr);
  REQUIRE(settled);
  REQUIRE(settled->valid);
  codec.decode(encoded.meta, packet.pointer, decoded.view());
  const auto actual = decoded.read(context.stream());
  check_bits(source.read(context.stream()), values);

  double input_energy = 0, output_energy = 0, residual = 0;
  std::complex<double> dot;
  for (std::size_t i = 0; i < n; ++i) {
    const std::complex<double> x = values[i], q = actual[i];
    input_energy += std::norm(x);
    output_energy += std::norm(q);
    residual += std::norm(q - x);
    dot += std::conj(x) * q;
  }
  REQUIRE(residual > 0.0);
  CHECK(residual <= budget.direction * output_energy);
  CHECK(output_energy >= budget.norm_lo * input_energy);
  CHECK(output_energy <= budget.norm_hi * input_energy);
  const auto close = [](long double observed, double expected) {
    return std::abs(observed - expected) <= 2e-10 * std::max(1.0, std::abs(expected));
  };
  CHECK(close(encoded.quality.moments.d_re, dot.real()));
  CHECK(close(encoded.quality.moments.d_im, dot.imag()));
  CHECK(close(settled->error, residual));
  CHECK(close(settled->n, input_energy));
  CHECK(close(settled->q, output_energy));
  codec.decode(encoded_zero.meta, nullptr, decoded.view());
  check_bits(decoded.read(context.stream()), zeros);
}

TEST_CASE("budget exact packets and historical native reload preserve guarded layouts",
          "[hip][codec][boundary]") {
  test::HipContext context;
  constexpr std::size_t n = 4096;
  const auto stream = context.stream();
  for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
    CAPTURE(int(layout));
    CodecBuffer source(n, layout), decoded(n, layout);
    PlanarCodec codec(n, stream, layout);
    std::vector<C> values(n, C(4194304.0f, -0.0f));
    const std::vector<C> sentinel(n, C(-17.5f, .23f));
    for (const bool nonfinite : {false, true}) {
      CAPTURE(nonfinite);
      if (nonfinite) values.back() = C(std::numeric_limits<float>::infinity(), -0.0f);
      source.upload(values, stream);
      decoded.upload(sentinel, stream);
      REQUIRE(codec.prepare_budget_encode_batch({source.input()}, {}, nullptr, nullptr) == 0);
      const auto encoded = codec.encode_prepared(0);
      REQUIRE(encoded.meta.codec == compression::kCodecRaw);
      CHECK(encoded.stats.native_compress_calls == 0);
      CHECK((encoded.quality.moments.nonfinite != 0) == nonfinite);
      codec.decode(encoded.meta, encoded.device_payload, decoded.view());
      check_bits(decoded.read(stream), values);
    }
    const std::vector<C> zeros(n);
    source.upload(zeros, stream);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, {}, nullptr, nullptr) == 0);
    const auto zero = codec.encode_prepared(0);
    REQUIRE(zero.meta.codec == compression::kCodecZero);
    REQUIRE(zero.device_payload == nullptr);
    codec.decode(zero.meta, nullptr, decoded.view());
    check_bits(decoded.read(stream), zeros);

    float grid = 1.0f / 1024;
    if (layout == WorkspaceLayout::kSoA) {
      for (std::size_t i = 0; i < n; ++i)
        values[i] = C(float(int(i % 9) - 4) / 64, float(int(i % 7) - 3) / 128);
    } else {
      // Historical QFT values exercise the scalar Native packet reader.
      constexpr std::uint32_t bits[] = {0x37d68d49u,0x380c48b0u,0xb82d4abbu,0xb80c48b0u,
          0xb7d68d49u,0x37250a38u,0x382d4abbu,0x383dcbc1u,0x39589d6au,0x39799f75u,0x39938122u};
      const auto value = [](std::uint32_t word) {
        float number;
        std::memcpy(&number, &word, sizeof(number));
        return number;
      };
      for (std::size_t i = 0; i < n; ++i)
        values[i] = C(value(bits[2 * i % 11]), value(bits[(2 * i + 1) % 11]));
      grid = value(0x3604082du);
    }
    const auto fixture = test::make_native_packet_fixture(values.data(), values.size(), layout, stream, grid);
    CHECK(fixture.meta.layout == (layout == WorkspaceLayout::kAoS
        ? compression::PayloadLayout::kAoS : compression::PayloadLayout::kPlanar));
    DeviceTestBuffer<std::byte> packet(fixture.payload.size());
    packet.upload(fixture.payload, stream);
    codec.decode(fixture.meta, packet.pointer, decoded.view());
    check_bits(decoded.read(stream), values);

    decoded.upload(sentinel, stream);
    REQUIRE(hipMemsetAsync(packet.pointer, 0, sizeof(std::uint32_t), stream) == hipSuccess);
    CHECK_THROWS_AS(codec.decode(fixture.meta, packet.pointer, decoded.view()), std::invalid_argument);
    check_bits(decoded.read(stream), sentinel);
  }
}
