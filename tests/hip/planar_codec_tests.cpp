#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "backend/hip/planar_codec.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"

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

TEST_CASE("three codecs preserve native packet identity and guarded working layouts",
          "[hip][codec][native]") {
  test::HipContext context;
  constexpr std::size_t n = 4096;
  std::vector<C> values(n);
  for (std::size_t i = 0; i < n; ++i)
    values[i] = C(float(int(i % 9) - 4) / 64, float(int(i % 7) - 3) / 128);
  for (const std::string codec_name : {"pfpl_raw", "pfpl_xor", "pcodec"})
    for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
      CAPTURE(codec_name, int(layout));
      CodecBuffer source(n, layout), decoded(n, layout);
      source.upload(values, context.stream()); decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
      PlanarCodec codec(n, context.stream(), layout, codec_name);
      const auto encoded = codec.encode(source.input(), 1.0 / 1024);
      REQUIRE(encoded.meta.codec == codec_name);
      CHECK(encoded.meta.layout == (layout == WorkspaceLayout::kAoS
          ? compression::PayloadLayout::kAoS : compression::PayloadLayout::kPlanar));
      codec.decode(encoded.meta, encoded.device_payload, decoded.view());
      check_bits(decoded.read(context.stream()), values);
      check_bits(source.read(context.stream()), values);
      CHECK(encoded.quality.moments.e == 0);
      CHECK(encoded.quality.residual == 0);
    }
}

TEST_CASE("pinned native candidates are bit-exact or fall back exactly and bad headers are rejected",
          "[hip][codec][boundary]") {
  test::HipContext context;
  constexpr std::size_t n = 4096;
  CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
  PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS, "pfpl_raw");
  auto roundtrip_raw = [&](const std::vector<C>& values, double bound, std::size_t calls) {
    source.upload(values, context.stream()); decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    const auto encoded = codec.encode(source.input(), bound);
    REQUIRE(encoded.meta.codec == "raw");
    CHECK(encoded.stats.native_compress_calls == calls);
    codec.decode(encoded.meta, encoded.device_payload, decoded.view());
    check_bits(decoded.read(context.stream()), values);
  };
  // Historical 24q QFT values used to expose an upstream quantization gap.
  // The pinned hipPFPL quantizer represents these values bit-exactly, so the
  // adapter must keep the verified native packet; forcing a Raw fallback here
  // would hide a future library change instead of checking the actual
  // reconstruction.
  constexpr std::uint32_t bits[] = {0x37d68d49u,0x380c48b0u,0xb82d4abbu,0xb80c48b0u,
      0xb7d68d49u,0x37250a38u,0x382d4abbu,0x383dcbc1u,0x39589d6au,0x39799f75u,0x39938122u};
  const auto value = [](std::uint32_t word) { float f; std::memcpy(&f, &word, sizeof(f)); return f; };
  std::vector<C> qft(n);
  for (std::size_t i = 0; i < n; ++i)
    qft[i] = C(value(bits[2*i%11]), value(bits[(2*i+1)%11]));
  source.upload(qft, context.stream());
  const auto qft_encoded = codec.encode(source.input(), double(value(0x3604082du)));
  REQUIRE(qft_encoded.meta.codec == "pfpl_raw");
  CHECK(qft_encoded.stats.native_compress_calls == 1);
  CHECK_FALSE(qft_encoded.stats.abs_rejected);
  decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
  codec.decode(qft_encoded.meta, qft_encoded.device_payload, decoded.view());
  check_bits(decoded.read(context.stream()), qft);

  std::vector<C> values(n, C(4194304.0f, -0.0f));
  roundtrip_raw(values, 1.0 / 1024, 0);  // First positive integer-conversion overflow.
  values.back() = C(std::numeric_limits<float>::infinity(), -0.0f);
  roundtrip_raw(values, .001, 0);
  values.assign(n, C(.125f, 0));
  source.upload(values, context.stream());
  const auto encoded = codec.encode(source.input(), 1.0 / 1024);
  REQUIRE(encoded.meta.codec == "pfpl_raw");
  DeviceTestBuffer<std::byte> corrupt(encoded.meta.payload_len);
  REQUIRE(hipMemcpyAsync(corrupt.pointer, encoded.device_payload, encoded.meta.payload_len,
                         hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
  REQUIRE(hipMemsetAsync(corrupt.pointer, 0, sizeof(std::uint32_t), context.stream()) == hipSuccess);
  CHECK_THROWS_AS(codec.decode(encoded.meta, corrupt.pointer, decoded.view()), std::invalid_argument);
}
