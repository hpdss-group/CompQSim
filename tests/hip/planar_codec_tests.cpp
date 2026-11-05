// Safe adapter acceptance, independent CPU quality, and representation contracts.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/hip/planar_codec.hpp"
#include "hip/support/hip_context.hpp"
#if COMPQSIM_TESTS_WITH_HIPPFPL
#include <hippfpl/fp32_format.hpp>
#endif

namespace {
using compqsim::backend::hip::PlanarCodec;
using compqsim::compression::PlaneKind;
using C = std::complex<float>;
static_assert(sizeof(C) == sizeof(float2));

struct Buffer {
  float2* pointer = nullptr;
  std::size_t count;
  explicit Buffer(std::size_t n) : count(n) {
    REQUIRE(hipMalloc(&pointer, count * sizeof(float2)) == hipSuccess);
  }
  ~Buffer() { static_cast<void>(hipFree(pointer)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void upload(const std::vector<C>& values, hipStream_t stream) {
    REQUIRE(values.size() == count);
    REQUIRE(hipMemcpyAsync(pointer, values.data(), count * sizeof(float2),
                           hipMemcpyHostToDevice, stream) == hipSuccess);
  }
  compqsim::backend::hip::ConstComplexView input() const { return {pointer, nullptr, nullptr}; }
  compqsim::backend::hip::ComplexView output() { return {pointer, nullptr, nullptr}; }
  std::vector<C> read(hipStream_t stream) const {
    std::vector<C> values(count);
    REQUIRE(hipMemcpyAsync(values.data(), pointer, count * sizeof(float2),
                           hipMemcpyDeviceToHost, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
    return values;
  }
};

std::vector<std::string> lossy_codecs() { return {"pfpl_raw"}; }

std::vector<C> signal(std::size_t n) {
  std::vector<C> values(n);
  for (std::size_t i = 0; i < n; ++i) {
    values[i] = C(float(int(i % 17) - 8) * 0.03125f + 0.0003f,
                  float(std::sin(double(i % 31) * 0.2)) * 0.0013f);
  }
  return values;
}

void check_quality(const compqsim::compression::BlockQuality& got,
                   const std::vector<C>& input, const std::vector<C>& output) {
  const auto want = compqsim::compression::measure_block_quality(input.data(), output.data(),
                                                                input.size());
  REQUIRE(got.moments.nonfinite == want.moments.nonfinite);
  const auto close = [](double a, double b) {
    CAPTURE(a, b);
    CHECK(std::abs(a - b) <= 2e-12 * std::max(1.0, std::abs(b)));
  };
  close(got.moments.n, want.moments.n);
  close(got.moments.o, want.moments.o);
  close(got.moments.d_re, want.moments.d_re);
  close(got.moments.d_im, want.moments.d_im);
  close(got.moments.e, want.moments.e);
  close(got.projection.real(), want.projection.real());
  close(got.projection.imag(), want.projection.imag());
  if (!got.moments.nonfinite && got.moments.n > 0.0) {
    // Identical reduced operands isolate host/device division from summation
    // order. An approximate reciprocal in the deferred path must fail here.
    const auto host_projection = std::complex<double>(got.moments.d_re, got.moments.d_im) / got.moments.n;
    const double actual_components[] = {got.projection.real(), got.projection.imag()};
    const double host_components[] = {host_projection.real(), host_projection.imag()};
    CHECK(std::memcmp(actual_components, host_components, sizeof(host_components)) == 0);
  }
  close(got.residual, want.residual);
  close(got.residual_overlap.real(), want.residual_overlap.real());
  close(got.residual_overlap.imag(), want.residual_overlap.imag());
}
}  // namespace

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("deferred quality projection matches host division across scales", "[hip][scan-sync]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4099;
  Buffer source(n), decoded(n);
  PlanarCodec codec(n, context.stream(), compqsim::WorkspaceLayout::kAoS);
  CHECK(codec.workspace_bytes() == PlanarCodec::estimate_device_bytes(
      n, compqsim::WorkspaceLayout::kAoS));
  bool complex_projection_observed = false;
  for (int exponent : {-40, -8, 0, 17, 40}) {
    CAPTURE(exponent);
    auto input = signal(n);
    const float scale = std::ldexp(1.0f, exponent);
    for (auto& value : input) value *= scale;
    source.upload(input, context.stream());
    const auto encoded = codec.encode(source.input(), double(scale) * double(.001f));
    REQUIRE(encoded.meta.codec == "pfpl_raw");
    REQUIRE(encoded.stats.native_compress_calls == 1);
    codec.decode(encoded.meta, encoded.device_payload, decoded.output());
    const auto actual = decoded.read(context.stream());
    const auto& q = encoded.quality;
    const auto host = std::complex<double>(q.moments.d_re, q.moments.d_im) / q.moments.n;
    const double a[] = {q.projection.real(), q.projection.imag()};
    const double b[] = {host.real(), host.imag()};
    CHECK(std::memcmp(a, b, sizeof(a)) == 0);
    complex_projection_observed |= q.projection.imag() != 0.0;
    // Scaled residuals remain finite and nonnegative over this range. The
    // independent CPU comparison uses the unscaled case for a useful tolerance.
    CHECK(std::isfinite(q.residual));
    CHECK(q.residual >= 0.0);
    if (exponent == 0) check_quality(q, input, actual);
  }
  CHECK(complex_projection_observed);
}

TEST_CASE("deferred quality preserves zero and nonfinite early results", "[hip][scan-sync]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 517;
  Buffer source(n), decoded(n);
  PlanarCodec codec(n, context.stream(), compqsim::WorkspaceLayout::kAoS);
  std::vector<C> input(n);
  source.upload(input, context.stream());
  const auto zero = codec.encode(source.input(), 0.0);
  CHECK(zero.meta.codec == "zero");
  CHECK(zero.quality.moments.n == 0.0);
  CHECK(zero.quality.projection == std::complex<double>{});
  CHECK(zero.quality.residual == 0.0);
  for (float exceptional : {std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()}) {
    input = signal(n);
    input.back() = {exceptional, 0.0f};
    source.upload(input, context.stream());
    const auto bad = codec.encode(source.input(), .001);
    CHECK(bad.meta.codec == "raw");
    CHECK(bad.stats.native_compress_calls == 0);
    CHECK(bad.quality.moments.nonfinite == 1);
    CHECK(bad.quality.projection == std::complex<double>{});
    CHECK(bad.quality.residual == 0.0);
    codec.decode(bad.meta, bad.device_payload, decoded.output());
    const auto actual = decoded.read(context.stream());
    CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
  }
}

TEST_CASE("fused absolute preflight preserves integer conversion boundaries", "[hip][scan-sync]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  constexpr double bound = 1.0 / 1024;
  Buffer source(n);
  PlanarCodec codec(n, context.stream(), compqsim::WorkspaceLayout::kAoS);
  const std::pair<float, bool> cases[] = {
      {std::nextafter(4194304.0f, 0.0f), true}, {4194304.0f, false},
      {-4194304.0f, true}, {std::nextafter(-4194304.0f, -INFINITY), false}};
  for (const auto& [value, safe] : cases) {
    CAPTURE(value, safe);
    std::vector<C> input(n, {value, 0.0f});
    source.upload(input, context.stream());
    const auto encoded = codec.encode(source.input(), bound);
    CHECK(encoded.stats.native_compress_calls == (safe ? 1 : 0));
    CHECK(encoded.quality.moments.nonfinite == 0);
    CHECK(encoded.quality.moments.e == 0.0);
    if (!safe) CHECK(encoded.meta.codec == "raw");
  }
}

TEST_CASE("PFPL AoS quantization boundaries retain ABS without packet expansion",
          "[hip][interleaved][quantizer-boundary]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  // These exact FP32 values repeatedly escaped quantization in the 24q QFT
  // regression. They cover both a wrongly selected bin and a rounding gap.
  constexpr std::uint32_t bits[] = {
      0x37d68d49u, 0x380c48b0u, 0xb82d4abbu, 0xb80c48b0u,
      0xb7d68d49u, 0x37250a38u, 0x382d4abbu, 0x383dcbc1u,
      0x39589d6au, 0x39799f75u, 0x39938122u};
  const auto value = [](std::uint32_t word) {
    float result;
    std::memcpy(&result, &word, sizeof(result));
    return result;
  };
  const double bound = double(value(0x3604082du));
  std::vector<C> input(n);
  for (std::size_t i = 0; i < n; ++i)
    input[i] = C(value(bits[(2 * i) % 11]), value(bits[(2 * i + 1) % 11]));
  Buffer source(n), decoded(n);
  for (const std::string name : {"pfpl_raw"}) {
    CAPTURE(name);
    PlanarCodec codec(n, context.stream(), compqsim::WorkspaceLayout::kAoS);
    source.upload(input, context.stream());
    const auto encoded = codec.encode(source.input(), bound);
    REQUIRE(encoded.meta.codec == name);
    CHECK(std::get<compqsim::compression::InterleavedParams>(encoded.meta.params).error_bound == bound);
    CHECK(encoded.stats.effective_bounds[0] == bound);
    std::uint32_t header[4]{};
    REQUIRE(hipMemcpy(header, encoded.device_payload, sizeof(header), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(header[0] == n * sizeof(C));
    CHECK(header[1] == hippfpl::kFp32SelectiveGridPacketMagic);
    CHECK(double(value(header[2])) == bound);
    CHECK(value(header[3]) > 0.0f);
    CHECK(double(value(header[3])) < bound);
    if (name == "pfpl_raw")
      CHECK(encoded.meta.payload_len < n * sizeof(C) / 2);
    codec.decode(encoded.meta, encoded.device_payload, decoded.output());
    const auto actual = decoded.read(context.stream());
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(std::abs(double(actual[i].real()) - double(input[i].real())) <= bound);
      CHECK(std::abs(double(actual[i].imag()) - double(input[i].imag())) <= bound);
    }
    check_quality(encoded.quality, input, actual);
  }
}

TEST_CASE("interleaved exact fallback preserves input bits and never calls unsafe native quantization",
          "[hip][interleaved][fidelity-aos]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  Buffer source(n), decoded(n);
  for (const auto& name : lossy_codecs()) {
    CAPTURE(name);
    PlanarCodec codec(n, context.stream(), compqsim::WorkspaceLayout::kAoS);
    std::vector<C> input(n, C{});
    source.upload(input, context.stream());
    const auto zero = codec.encode(source.input(), 1e-3);
    REQUIRE(zero.meta.codec == "zero");
    CHECK(zero.meta.payload_len == 0);
    CHECK(zero.stats.native_compress_calls == 0);
    codec.decode(zero.meta, zero.device_payload, decoded.output());
    CHECK(decoded.read(context.stream()) == input);
    input[0] = C(-0.0f, 0.0f);
    input[n - 1] = C(0.0f, -0.0f);
    source.upload(input, context.stream());
    const auto exact = codec.encode_raw(source.input());
    REQUIRE(exact.meta.codec == "raw");
    CHECK(exact.stats.native_compress_calls == 0);
    CHECK_FALSE(exact.stats.raw_fallback);
    codec.decode(exact.meta, exact.device_payload, decoded.output());
    const auto exact_values = decoded.read(context.stream());
    CHECK(std::memcmp(exact_values.data(), input.data(), n * sizeof(C)) == 0);
    input = signal(n);
    source.upload(input, context.stream());
    const auto unsafe = codec.encode(source.input(), 1e-20);
    REQUIRE(unsafe.meta.codec == "raw");
    CHECK(unsafe.stats.native_compress_calls == 0);
    codec.decode(unsafe.meta, unsafe.device_payload, decoded.output());
    const auto raw = decoded.read(context.stream());
    CHECK(std::memcmp(raw.data(), input.data(), n * sizeof(C)) == 0);
    CHECK(unsafe.quality.moments.e == 0);
    CHECK(unsafe.quality.residual == 0);
    check_quality(unsafe.quality, input, raw);
  }
}
TEST_CASE("PFPLRaw device decode rejects a corrupted native header", "[hip][interleaved][packet]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n=4096;
  Buffer source(n), corrupted(n), decoded(n);
  source.upload(std::vector<C>(n,C(.125f,0.f)),context.stream());
  PlanarCodec codec(n,context.stream(),compqsim::WorkspaceLayout::kAoS);
  const auto encoded=codec.encode(source.input(),1.0/1024);
  REQUIRE(encoded.meta.codec=="pfpl_raw");
  REQUIRE(hipMemcpyAsync(corrupted.pointer,encoded.device_payload,encoded.meta.payload_len,
                         hipMemcpyDeviceToDevice,context.stream())==hipSuccess);
  REQUIRE(hipMemsetAsync(corrupted.pointer,0,sizeof(std::uint32_t),context.stream())==hipSuccess);
  CHECK_THROWS_AS(codec.decode(encoded.meta,corrupted.pointer,decoded.output()),std::invalid_argument);
}

#endif
