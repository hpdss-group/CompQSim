// Safe adapter acceptance, independent CPU quality, and representation contracts.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/hip/planar_codec.hpp"
#include "backend/execution_context.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compression/plane_format.hpp"
#include "planner/planner.hpp"
#include "hip/support/hip_context.hpp"
#if COMPQSIM_TESTS_WITH_HIPPFPL
#include <hippfpl/fp32_format.hpp>
#include <hippfpl/dither.hpp>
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
  std::vector<C> read(hipStream_t stream) const {
    std::vector<C> values(count);
    REQUIRE(hipMemcpyAsync(values.data(), pointer, count * sizeof(float2),
                           hipMemcpyDeviceToHost, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
    return values;
  }
};

std::vector<std::string> lossy_codecs() {
  std::vector<std::string> codecs;
#if COMPQSIM_TESTS_WITH_HIPPFPL
  codecs.insert(codecs.end(), {"pfpl", "pfpl_raw", "pfpl_xor", "pcodec"});
#endif
#if COMPQSIM_TESTS_WITH_HIPSZ
  codecs.push_back("hipsz");
#endif
  if (codecs.empty()) SKIP("no lossy backend was enabled in this build");
  return codecs;
}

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
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  CHECK(codec.workspace_bytes() == PlanarCodec::estimate_device_bytes(
      "pfpl_raw", n, compqsim::compression::PayloadLayout::kAoS));
  bool complex_projection_observed = false;
  for (int exponent : {-40, -8, 0, 17, 40}) {
    CAPTURE(exponent);
    auto input = signal(n);
    const float scale = std::ldexp(1.0f, exponent);
    for (auto& value : input) value *= scale;
    source.upload(input, context.stream());
    const compqsim::backend::hip::SubtractiveDither key{7, 13, (std::uint64_t{1} << 40) + 3};
    const auto encoded = codec.encode(source.pointer, double(scale) * double(.001f), false, &key);
    REQUIRE(encoded.meta.codec == "pfpl_raw");
    REQUIRE(encoded.stats.native_compress_calls == 1);
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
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
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  std::vector<C> input(n);
  source.upload(input, context.stream());
  const auto zero = codec.encode(source.pointer, 0.0, false);
  CHECK(zero.meta.codec == "zero");
  CHECK(zero.quality.moments.n == 0.0);
  CHECK(zero.quality.projection == std::complex<double>{});
  CHECK(zero.quality.residual == 0.0);
  for (float exceptional : {std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()}) {
    input = signal(n);
    input.back() = {exceptional, 0.0f};
    source.upload(input, context.stream());
    const auto bad = codec.encode(source.pointer, .001, false);
    CHECK(bad.meta.codec == "raw");
    CHECK(bad.stats.native_compress_calls == 0);
    CHECK(bad.quality.moments.nonfinite == 1);
    CHECK(bad.quality.projection == std::complex<double>{});
    CHECK(bad.quality.residual == 0.0);
    codec.decode(bad.meta, bad.device_payload, decoded.pointer);
    const auto actual = decoded.read(context.stream());
    CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
  }
}

TEST_CASE("fused absolute preflight preserves integer conversion boundaries", "[hip][scan-sync]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  constexpr double bound = 1.0 / 1024;
  Buffer source(n);
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  const std::pair<float, bool> cases[] = {
      {std::nextafter(4194304.0f, 0.0f), true}, {4194304.0f, false},
      {-4194304.0f, true}, {std::nextafter(-4194304.0f, -INFINITY), false}};
  for (const auto& [value, safe] : cases) {
    CAPTURE(value, safe);
    std::vector<C> input(n, {value, 0.0f});
    source.upload(input, context.stream());
    const auto encoded = codec.encode(source.pointer, bound, false);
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
  for (const std::string name : {"pfpl", "pfpl_raw", "pfpl_xor"}) {
    CAPTURE(name);
    PlanarCodec codec(name, n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
    source.upload(input, context.stream());
    const auto encoded = codec.encode(source.pointer, bound, false);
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
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
    const auto actual = decoded.read(context.stream());
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(std::abs(double(actual[i].real()) - double(input[i].real())) <= bound);
      CHECK(std::abs(double(actual[i].imag()) - double(input[i].imag())) <= bound);
    }
    check_quality(encoded.quality, input, actual);
  }
}
#endif

TEST_CASE("interleaved adapter retains one native packet and measures complex quality",
          "[hip][interleaved][fidelity-aos]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  for (const auto& name : lossy_codecs()) {
    CAPTURE(name);
    const auto layout = compqsim::compression::PayloadLayout::kAoS;
    PlanarCodec codec(name, n, context.stream(), layout);
    CHECK(codec.workspace_bytes() == PlanarCodec::estimate_device_bytes(name, n, layout));
    // Pcodec's single larger native model workspace can outweigh removed IO.
    if (name != "pcodec")
      CHECK(codec.workspace_bytes() < PlanarCodec::estimate_device_bytes(name, n));
    source.upload(input, context.stream());
    const double bound = 1.0 / 1024;
    const auto encoded = codec.encode(source.pointer, bound, false);
    REQUIRE(encoded.meta.codec == name);
    CHECK(encoded.meta.layout == layout);
    CHECK(encoded.stats.native_compress_calls == 1);
    CHECK(encoded.stats.native_streams == 1);
    CHECK(encoded.stats.native_planes == 0);
    CHECK(encoded.stats.split_join_ms == 0);
    CHECK(encoded.stats.effective_bounds[0] == bound);
    CHECK(encoded.stats.effective_bounds[1] == bound);
    if (name == "hipsz") {
      REQUIRE(std::holds_alternative<compqsim::compression::HipSZParams>(encoded.meta.params));
      CHECK(encoded.meta.payload_len + compqsim::compression::kHipSZParamsBytes < n * sizeof(C));
    } else {
      REQUIRE(std::holds_alternative<compqsim::compression::InterleavedParams>(encoded.meta.params));
      CHECK(encoded.meta.payload_len + compqsim::compression::kInterleavedParamsBytes < n * sizeof(C));
    }
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
    const auto actual = decoded.read(context.stream());
    const auto unchanged = source.read(context.stream());
    CHECK(std::memcmp(input.data(), unchanged.data(), n * sizeof(C)) == 0);
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(std::abs(double(actual[i].real()) - double(input[i].real())) <= bound);
      CHECK(std::abs(double(actual[i].imag()) - double(input[i].imag())) <= bound);
    }
    check_quality(encoded.quality, input, actual);
    CHECK(encoded.quality.moments.e > 0);
  }
}

TEST_CASE("interleaved relative proposals use one joint scalar RMS with denominator 2N",
          "[hip][interleaved][fidelity-aos]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  // 1²+7²=2*5²: unequal real/imaginary RMS, with exact joint RMS 5/32.
  const std::vector<C> input(n, C(1.0f / 32, 7.0f / 32));
  Buffer source(n), decoded(n);
  for (const auto& name : lossy_codecs()) {
    CAPTURE(name);
    PlanarCodec codec(name, n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
    source.upload(input, context.stream());
    const auto encoded = codec.encode(source.pointer, 1.0 / 8, true);
    REQUIRE(encoded.meta.codec == name);
    CHECK(encoded.stats.native_compress_calls == 1);
    CHECK(encoded.stats.joint_scalar_rms == 5.0 / 32);
    CHECK(encoded.stats.effective_bounds[0] == 5.0 / 256);
    CHECK(encoded.stats.effective_bounds[1] == 5.0 / 256);
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
    const auto actual = decoded.read(context.stream());
    check_quality(encoded.quality, input, actual);
    CHECK(std::sqrt(encoded.quality.moments.e / encoded.quality.moments.n) <= 1.0 / 8);
    CHECK(std::abs(encoded.quality.moments.d_im) > 0);  // Complex phase is measured.
  }
}

TEST_CASE("interleaved exact fallback preserves input bits and never calls unsafe native quantization",
          "[hip][interleaved][fidelity-aos]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  Buffer source(n), decoded(n);
  for (const auto& name : lossy_codecs()) {
    CAPTURE(name);
    PlanarCodec codec(name, n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
    std::vector<C> input(n, C{});
    source.upload(input, context.stream());
    const auto zero = codec.encode(source.pointer, 1e-3, true);
    REQUIRE(zero.meta.codec == "zero");
    CHECK(zero.meta.payload_len == 0);
    CHECK(zero.stats.native_compress_calls == 0);
    codec.decode(zero.meta, zero.device_payload, decoded.pointer);
    CHECK(decoded.read(context.stream()) == input);
    input[0] = C(-0.0f, 0.0f);
    input[n - 1] = C(0.0f, -0.0f);
    source.upload(input, context.stream());
    const auto exact = codec.encode(source.pointer, 0.0, false);
    REQUIRE(exact.meta.codec == "raw");
    CHECK(exact.stats.native_compress_calls == 0);
    codec.decode(exact.meta, exact.device_payload, decoded.pointer);
    const auto exact_values = decoded.read(context.stream());
    CHECK(std::memcmp(exact_values.data(), input.data(), n * sizeof(C)) == 0);
    input = signal(n);
    source.upload(input, context.stream());
    const auto unsafe = codec.encode(source.pointer, 1e-20, false);
    REQUIRE(unsafe.meta.codec == "raw");
    CHECK(unsafe.stats.native_compress_calls == 0);
    codec.decode(unsafe.meta, unsafe.device_payload, decoded.pointer);
    const auto raw = decoded.read(context.stream());
    CHECK(std::memcmp(raw.data(), input.data(), n * sizeof(C)) == 0);
    CHECK(unsafe.quality.moments.e == 0);
    CHECK(unsafe.quality.residual == 0);
    check_quality(unsafe.quality, input, raw);
  }
}

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("Raw execution context decodes PFPL AoS and planar packets by block metadata",
          "[hip][interleaved][fidelity-aos]") {
  using namespace compqsim;
  test::HipContext hip;
  constexpr std::size_t n = 4096;
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  Options options;
  options.codec = "raw";
  options.error_control = ErrorControl::kAbsolute;
  options.device_id = 0;
  options.block_qubits = 12;
  options.group_qubits = 12;
  const auto planned = plan(CircuitBuilder(12).build(), options);
  auto context = create_execution_context(options, planned);
  for (const auto layout : {compression::PayloadLayout::kAoS,
                            compression::PayloadLayout::kPlanar,
                            compression::PayloadLayout::kAoS}) {
    CAPTURE(int(layout));
    PlanarCodec codec("pfpl_raw", n, hip.stream(), layout);
    source.upload(input, hip.stream());
    const auto encoded = codec.encode(source.pointer, 1.0 / 1024, false);
    REQUIRE(encoded.meta.codec == "pfpl_raw");
    REQUIRE(encoded.meta.layout == layout);
    std::vector<std::byte> payload(encoded.meta.payload_len);
    REQUIRE(hipMemcpyAsync(payload.data(), encoded.device_payload, payload.size(),
                           hipMemcpyDeviceToHost, hip.stream()) == hipSuccess);
    REQUIRE(hipStreamSynchronize(hip.stream()) == hipSuccess);
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
    const auto expected = decoded.read(hip.stream());
    context->upload_block(0, encoded.meta, payload.data(), payload.size());
    context->decode_block(0, encoded.meta);
    std::vector<C> actual(n);
    context->read_workspace(reinterpret_cast<std::byte*>(actual.data()), n * sizeof(C));
    context->synchronize();
    CHECK(std::memcmp(expected.data(), actual.data(), n * sizeof(C)) == 0);
  }
}
#endif

TEST_CASE("planar_adapter_strict_abs_and_gpu_quality", "[hip][planar]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  for (const auto& name : lossy_codecs()) {
    INFO("codec=" << name);
    const auto estimate = PlanarCodec::estimate_device_bytes(name, n);
    PlanarCodec codec(name, n, context.stream());
    REQUIRE(codec.workspace_bytes() == estimate);
    source.upload(input, context.stream());
    const double bound = 0.001;
    const auto encoded = codec.encode(source.pointer, bound, false);
    REQUIRE(encoded.stats.native_compress_calls > 0);
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
    const auto actual = decoded.read(context.stream());
    const auto unchanged = source.read(context.stream());
    REQUIRE(std::memcmp(input.data(), unchanged.data(), n * sizeof(C)) == 0);
    for (std::size_t i = 0; i < n; ++i) {
      CAPTURE(i);
      REQUIRE(std::isfinite(actual[i].real()));
      REQUIRE(std::isfinite(actual[i].imag()));
      CHECK(std::abs(double(actual[i].real()) - double(input[i].real())) <= bound);
      CHECK(std::abs(double(actual[i].imag()) - double(input[i].imag())) <= bound);
    }
    if (encoded.stats.abs_rejected) {
      REQUIRE(encoded.meta.codec == "raw");
      CHECK(encoded.quality.moments.e == 0.0);
      CHECK(encoded.quality.residual == 0.0);
      CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
    }
    check_quality(encoded.quality, input, actual);
    if (const auto* params = std::get_if<compqsim::compression::PlanarParams>(&encoded.meta.params)) {
      CHECK(encoded.meta.payload_len + compqsim::compression::kPlanarParamsBytes < n * sizeof(C));
      for (const auto& plane : params->planes) {
        if (plane.kind == PlaneKind::kNative) {
          CHECK(plane.error_bound <= bound);
          CHECK(double(float(plane.error_bound)) == plane.error_bound);
        }
      }
    }
  }
}

TEST_CASE("planar_adapter_relative_components_have_independent_bounds", "[hip][planar]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  double rms[2]{};
  for (const auto value : input) {
    rms[0] += double(value.real()) * double(value.real());
    rms[1] += double(value.imag()) * double(value.imag());
  }
  for (auto& value : rms) value = std::sqrt(value / double(n));
  for (const auto& name : lossy_codecs()) {
    INFO("codec=" << name);
    PlanarCodec codec(name, n, context.stream());
    source.upload(input, context.stream());
    constexpr double relative_bound = 0.01;
    const auto encoded = codec.encode(source.pointer, relative_bound, true);
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
    const auto actual = decoded.read(context.stream());
    for (std::size_t i = 0; i < n; ++i) {
      CAPTURE(i);
      CHECK(std::abs(double(actual[i].real()) - double(input[i].real())) <= relative_bound * rms[0]);
      CHECK(std::abs(double(actual[i].imag()) - double(input[i].imag())) <= relative_bound * rms[1]);
    }
    check_quality(encoded.quality, input, actual);
  }
}

TEST_CASE("planar_adapter_native_packet_path_and_extent_guard", "[hip][planar]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  const std::vector<C> input(n, C(0.125f, 0.0f));
  Buffer source(n), decoded(n), corrupt(n);
  for (const auto& name : lossy_codecs()) {
    INFO("codec=" << name);
    PlanarCodec codec(name, n, context.stream());
    source.upload(input, context.stream());
    // A power-of-two bound reconstructs this constant exactly in every backend.
    const auto encoded = codec.encode(source.pointer, 1.0 / 1024.0, false);
    REQUIRE(encoded.meta.codec == name);
    REQUIRE(encoded.stats.native_planes == 1);
    REQUIRE(encoded.stats.zero_planes == 1);
    REQUIRE(encoded.stats.native_compress_calls == 1);
    REQUIRE(hipMemcpyAsync(corrupt.pointer, encoded.device_payload, encoded.meta.payload_len,
                           hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
    codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
    const auto actual = decoded.read(context.stream());
    CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
    check_quality(encoded.quality, input, actual);

    // This invalid directory/header byte must be rejected before native decode.
    REQUIRE(hipMemsetAsync(corrupt.pointer, 255, 1, context.stream()) == hipSuccess);
    REQUIRE_THROWS_AS(codec.decode(encoded.meta, corrupt.pointer, decoded.pointer),
                      std::invalid_argument);
    const auto untouched = decoded.read(context.stream());
    CHECK(std::memcmp(input.data(), untouched.data(), n * sizeof(C)) == 0);
  }
}

TEST_CASE("planar_adapter_zero_preserves_signed_zero_bits", "[hip][planar]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  Buffer source(n), decoded(n);
  for (const auto& name : lossy_codecs()) {
    INFO("codec=" << name);
    PlanarCodec codec(name, n, context.stream());
    std::vector<C> input(n, C(0.0f, 0.0f));
    source.upload(input, context.stream());
    const auto zero = codec.encode(source.pointer, 1e-3, false);
    REQUIRE(zero.meta.codec == "zero");
    CHECK(zero.meta.payload_len == 0);
    CHECK(zero.device_payload == nullptr);
    codec.decode(zero.meta, zero.device_payload, decoded.pointer);
    auto actual = decoded.read(context.stream());
    CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
    input[0] = C(-0.0f, 0.0f);
    input[n - 1] = C(0.0f, -0.0f);
    source.upload(input, context.stream());
    const auto signed_zero = codec.encode(source.pointer, 0.0, false);
    REQUIRE(signed_zero.meta.codec != "zero");
    CHECK(signed_zero.stats.native_compress_calls == 0);
    codec.decode(signed_zero.meta, signed_zero.device_payload, decoded.pointer);
    actual = decoded.read(context.stream());
    CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
  }
}

TEST_CASE("planar_adapter_raw_exact_quality_and_preflight", "[hip][planar]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 517;
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  PlanarCodec codec("raw", n, context.stream());
  CHECK(codec.workspace_bytes() == PlanarCodec::estimate_device_bytes("raw", n));
  source.upload(input, context.stream());
  const auto encoded = codec.encode(source.pointer, 1.0, true);
  REQUIRE(encoded.meta.codec == "raw");
  CHECK(encoded.device_payload == source.pointer);
  CHECK(encoded.stats.native_compress_calls == 0);
  CHECK(encoded.quality.moments.e == 0.0);
  CHECK(encoded.quality.moments.d_im == 0.0);
  CHECK(encoded.quality.residual == 0.0);
  codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
  const auto actual = decoded.read(context.stream());
  CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
  check_quality(encoded.quality, input, actual);

#if COMPQSIM_TESTS_WITH_HIPPFPL
  PlanarCodec small_pcodec("pcodec", n, context.stream());
  const auto fallback = small_pcodec.encode(source.pointer, 1e-3, false);
  CHECK(fallback.meta.codec == "raw");
  CHECK(fallback.stats.native_compress_calls == 0);
  CHECK(small_pcodec.host_workspace_bytes() == 0);
#endif
}

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("planar_adapter_small_pcodec_zero_uses_marker", "[hip][planar]") {
  compqsim::test::HipContext context;
  // This odd size cannot enter Pcodec's native block path, but zero elision
  // remains valid and must happen before the unsupported-size Raw fallback.
  constexpr std::size_t n = 517;
  const std::vector<C> input(n, C(0.0f, 0.0f));
  const auto sentinel = signal(n);
  Buffer source(n), decoded(n);
  source.upload(input, context.stream());
  decoded.upload(sentinel, context.stream());
  PlanarCodec codec("pcodec", n, context.stream());
  const auto encoded = codec.encode(source.pointer, 1e-3, false);
  REQUIRE(encoded.meta.codec == "zero");
  CHECK(encoded.meta.payload_len == 0);
  CHECK(encoded.device_payload == nullptr);
  CHECK(encoded.stats.native_compress_calls == 0);
  CHECK(encoded.stats.zero_planes == 2);
  CHECK(codec.host_workspace_bytes() == 0);
  codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
  const auto actual = decoded.read(context.stream());
  CHECK(std::memcmp(input.data(), actual.data(), n * sizeof(C)) == 0);
  check_quality(encoded.quality, input, actual);
}
#endif

TEST_CASE("planar_adapter_unsafe_integer_conversion_avoids_native", "[hip][planar]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  Buffer source(n);
  std::vector<C> input(n, C(std::numeric_limits<float>::max(),
                           -std::numeric_limits<float>::max()));
  for (const auto& name : lossy_codecs()) {
    INFO("codec=" << name);
    PlanarCodec codec(name, n, context.stream());
    source.upload(input, context.stream());
    const auto encoded = codec.encode(source.pointer, 1e-6, false);
    CHECK(encoded.meta.codec == "raw");
    CHECK(encoded.stats.native_compress_calls == 0);
    CHECK(encoded.quality.moments.nonfinite == 0);
    CHECK(encoded.quality.moments.e == 0.0);
  }
}

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("zero ratio selects one self describing native packet at threshold boundaries", "[hip][dither-ratio]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096, scalars = 2 * n;
  constexpr double bound = double(.001f);
  Buffer source(n), decoded(n);
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  for (double threshold : {0.0, .01, .1, 1.0}) {
    for (std::size_t zeros : {std::size_t{0}, std::size_t{2}, std::size_t{80},
                              std::size_t{82}, std::size_t{818}, std::size_t{820}}) {
      CAPTURE(threshold, zeros);
      std::vector<C> input(n, C(.2f, -.3f));
      for (std::size_t i = 0; i < zeros / 2; ++i) input[i] = {0.0f, -0.0f};
      // A nonzero quantizer-bin-zero value is not part of the zero count.
      input.back() = {1e-9f, -1e-9f};
      source.upload(input, context.stream());
      compqsim::backend::hip::SubtractiveDither key{7, 13, 8195, false, threshold};
      const auto encoded = codec.encode(source.pointer, bound, false, &key);
      const bool ptd2 = zeros > 0 && double(zeros) / scalars >= threshold;
      REQUIRE(encoded.stats.native_compress_calls == 1);
      CHECK(encoded.stats.dither.ptd1_calls == (ptd2 ? 0 : 1));
      CHECK(encoded.stats.dither.ptd2_calls == (ptd2 ? 1 : 0));
      CHECK(encoded.stats.dither.scalar_count == scalars);
      CHECK(encoded.stats.dither.zero_count == zeros);
      CHECK(encoded.stats.dither.negative_zero_count == zeros / 2);
      CHECK(encoded.quality.response_scalars_known);
      CHECK(encoded.quality.response_scalars == (ptd2 ? scalars - zeros : scalars));
      const unsigned bin = zeros == 0 ? 0 : double(zeros) / scalars < .01 ? 1 :
                           double(zeros) / scalars < .1 ? 2 : 3;
      for (unsigned b = 0; b < 5; ++b)
        CHECK(encoded.stats.dither.zero_ratio_histogram[b] == (b == bin ? 1 : 0));
      REQUIRE(encoded.meta.codec == "pfpl_raw");
      std::uint64_t header = 0;
      REQUIRE(hipMemcpy(&header, encoded.device_payload, sizeof(header), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::uint32_t(header >> 32) == (ptd2 ? hippfpl::kFp32ZeroDitherPacketMagic :
                                                               hippfpl::kFp32DitherPacketMagic));
      codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
      const auto actual = decoded.read(context.stream());
      for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(std::abs(double(actual[i].real()) - input[i].real()) <= bound);
        REQUIRE(std::abs(double(actual[i].imag()) - input[i].imag()) <= bound);
      }
      if (ptd2) for (std::size_t i = 0; i < zeros / 2; ++i) {
        CHECK(actual[i].real() == 0.0f); CHECK_FALSE(std::signbit(actual[i].real()));
        CHECK(actual[i].imag() == 0.0f); CHECK_FALSE(std::signbit(actual[i].imag()));
      }
      CHECK(actual.back().real() != 0.0f);
      CHECK(actual.back().imag() != 0.0f);
    }
  }
  compqsim::backend::hip::SubtractiveDither key{7, 13, 8195, false, 0.0};
  source.upload(std::vector<C>(n), context.stream());
  const auto zero = codec.encode(source.pointer, bound, false, &key);
  CHECK(zero.meta.codec == "zero");
  CHECK(zero.stats.native_compress_calls == 0);
  CHECK(zero.stats.dither.ptd1_calls + zero.stats.dither.ptd2_calls == 0);
  CHECK(zero.stats.dither.scalar_count == 0);
  // The input scan keeps both zero signs, while PTD2 canonicalizes their
  // numerical value without changing the exact or zero-marker paths.
  source.upload(std::vector<C>(n, C(0.0f, -0.0f)), context.stream());
  key.zero_threshold = 1.0;
  const auto signed_zero = codec.encode(source.pointer, bound, false, &key);
  CHECK(signed_zero.meta.codec != "zero");
  CHECK(signed_zero.stats.native_compress_calls == 1);
  CHECK(signed_zero.stats.dither.ptd2_calls == 1);
  CHECK(signed_zero.stats.dither.zero_ratio_histogram[4] == 1);
  CHECK(signed_zero.quality.response_scalars_known);
  CHECK(signed_zero.quality.response_scalars == 0);
  codec.decode(signed_zero.meta, signed_zero.device_payload, decoded.pointer);
  for (const auto& value : decoded.read(context.stream())) {
    REQUIRE(value.real() == 0.0f); REQUIRE_FALSE(std::signbit(value.real()));
    REQUIRE(value.imag() == 0.0f); REQUIRE_FALSE(std::signbit(value.imag()));
  }
  for (const auto& value : source.read(context.stream())) {
    REQUIRE(value.real() == 0.0f); REQUIRE_FALSE(std::signbit(value.real()));
    REQUIRE(value.imag() == 0.0f); REQUIRE(std::signbit(value.imag()));
  }
  source.upload(std::vector<C>(n, C(1.0f, -1.0f)), context.stream());
  const auto guarded = codec.encode(source.pointer, 1e-9, false, &key);
  CHECK(guarded.meta.codec == "raw");
  CHECK(guarded.stats.native_compress_calls == 0);
  CHECK(guarded.stats.dither.ptd1_calls + guarded.stats.dither.ptd2_calls == 0);
  CHECK(guarded.stats.dither.scalar_count == 0);
}

TEST_CASE("dither participation excludes exact scalar escapes", "[hip][dither-ratio]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  const double bound = double(1.3e-7f);
  // At max|x|=1 the FP32 reconstruction guard is 2^-23 < ABS, so
  // delta=2*(ABS-2^-23) is valid while +/-1 still exceeds the 22-bit grid.
  // max|x|=2 would make the guard 2^-22 > ABS and skip native encoding.
  std::vector<C> input(n, C(1.0f, -1.0f));
  std::fill(input.begin(), input.begin() + n / 2, C(1e-4f, -2e-4f));
  input.front() = {0.0f, -0.0f};
  Buffer source(n), decoded(n);
  source.upload(input, context.stream());
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  compqsim::backend::hip::SubtractiveDither key{7, 3, 8195, true};
  const auto encoded = codec.encode(source.pointer, bound, false, &key);
  REQUIRE(encoded.meta.codec == "pfpl_raw");
  REQUIRE(encoded.stats.native_compress_calls == 1);
  // Both chunks must be retained compressed streams: a Raw second chunk
  // would preserve its values without exercising scalar-escape counting.
  std::uint16_t chunk_bytes[2]{};
  REQUIRE(encoded.meta.payload_len >= hippfpl::kFp32DitherHeaderBytes + sizeof(chunk_bytes));
  REQUIRE(hipMemcpy(chunk_bytes, static_cast<const std::byte*>(encoded.device_payload) +
      hippfpl::kFp32DitherHeaderBytes, sizeof(chunk_bytes), hipMemcpyDeviceToHost) == hipSuccess);
  REQUIRE(chunk_bytes[0] < 16384);
  REQUIRE(chunk_bytes[1] < 16384);
  REQUIRE(encoded.quality.response_scalars_known);
  // The first native chunk contains two preserved zeros and 4094 small
  // quantized scalars. The second contains exact +/-1 scalar escapes.
  CHECK(encoded.quality.response_scalars == n - 2);
  codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
  const auto actual = decoded.read(context.stream());
  for (std::size_t i = 0; i < n; ++i) {
    REQUIRE(std::abs(double(actual[i].real()) - input[i].real()) <= bound);
    REQUIRE(std::abs(double(actual[i].imag()) - input[i].imag()) <= bound);
  }
  for (std::size_t i = n / 2; i < n; ++i) CHECK(actual[i] == input[i]);
  const auto unchanged = source.read(context.stream());
  CHECK(std::memcmp(unchanged.data(), input.data(), n * sizeof(C)) == 0);
}

TEST_CASE("fused subtractive dither persists logical keys and exact decoded values", "[hip][dither]") {
  const bool preserve_zero = GENERATE(false, true);
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  constexpr double bound = double(0.001f);
  auto input = signal(n);
  for (std::size_t i = 0; i < n; i += 64) input[i] = {0.0f, -0.0f};
  input[1] = {1e-9f, -1e-9f}; // Nonzero inputs may quantize to bin 0 but must still subtract dither.
  Buffer source(n), decoded(n), persisted(n);
  source.upload(input, context.stream());
  const auto layout = compqsim::compression::PayloadLayout::kAoS;
  PlanarCodec codec("pfpl_raw", n, context.stream(), layout);
  compqsim::backend::hip::SubtractiveDither key{0xfedcba9876543210ULL,
      (std::uint64_t{7} << 32) | 3, (std::uint64_t{1} << 40) + 8195, preserve_zero};
  const auto first = codec.encode(source.pointer, bound, false, &key);
  REQUIRE(first.meta.codec == "pfpl_raw");
  REQUIRE(first.stats.native_streams == 1);
  REQUIRE_FALSE(first.stats.abs_rejected);
  CHECK(first.stats.effective_bounds[0] == bound);
  std::vector<std::byte> packet(first.meta.payload_len);
  REQUIRE(hipMemcpy(packet.data(), first.device_payload, packet.size(), hipMemcpyDeviceToHost) == hipSuccess);
  std::uint64_t header[6]{};
  std::memcpy(header, packet.data(), sizeof(header));
  CHECK(std::uint32_t(header[0] >> 32) == (preserve_zero ? hippfpl::kFp32ZeroDitherPacketMagic :
                                                                      hippfpl::kFp32DitherPacketMagic));
  CHECK(header[3] == key.seed);
  CHECK(header[4] == key.sequence);
  CHECK(header[5] == key.scalar_offset);
  REQUIRE_NOTHROW(compqsim::compression::validate_host_block_payload(first.meta, packet.data(), packet.size()));
  REQUIRE(hipMemcpy(persisted.pointer, packet.data(), packet.size(), hipMemcpyHostToDevice) == hipSuccess);
  // A newly constructed decoder has no seed or RNG history: packet alone must reproduce output.
  PlanarCodec fresh("pfpl_raw", n, context.stream(), layout);
  fresh.decode(first.meta, persisted.pointer, decoded.pointer);
  const auto actual = decoded.read(context.stream());
  check_quality(first.quality, input, actual);
  for (std::size_t i = 0; i < n; ++i) {
    REQUIRE(std::abs(double(actual[i].real()) - input[i].real()) <= bound);
    REQUIRE(std::abs(double(actual[i].imag()) - input[i].imag()) <= bound);
  }
  // Zero-valued scalars in a nonzero packet get minus-dither, not the source-zero shortcut.
  if (preserve_zero) {
    for (std::size_t i = 0; i < n; i += 64) {
      CHECK(actual[i].real() == 0.0f);
      CHECK_FALSE(std::signbit(actual[i].real()));
      CHECK(actual[i].imag() == 0.0f);
      CHECK_FALSE(std::signbit(actual[i].imag()));
    }
  } else CHECK(actual.front() != C(0.0f, 0.0f));
  CHECK(actual[1].real() != 0.0f);
  CHECK(actual[1].imag() != 0.0f);
  const auto unchanged_input = source.read(context.stream());
  REQUIRE(unchanged_input.size() == input.size());
  CHECK(std::memcmp(unchanged_input.data(), input.data(), input.size() * sizeof(C)) == 0);
  const auto repeated = codec.encode(source.pointer, bound, false, &key);
  REQUIRE(repeated.meta.payload_len == packet.size());
  std::vector<std::byte> replay(packet.size());
  REQUIRE(hipMemcpy(replay.data(), repeated.device_payload, replay.size(), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(replay == packet);
  for (unsigned field = 0; field < 3; ++field) {
    auto changed = key;
    if (field == 0) ++changed.seed;
    if (field == 1) ++changed.sequence;
    if (field == 2) changed.scalar_offset += 8192;
    const auto result = codec.encode(source.pointer, bound, false, &changed);
    REQUIRE(result.meta.codec == "pfpl_raw");
    codec.decode(result.meta, result.device_payload, decoded.pointer);
    CHECK(decoded.read(context.stream()) != actual);
  }
  const auto exact = codec.encode(source.pointer, 0.0, false, &key);
  REQUIRE(exact.meta.codec == "raw");
  codec.decode(exact.meta, exact.device_payload, decoded.pointer);
  CHECK(decoded.read(context.stream()) == input);
  std::vector<C> zeros(n);
  source.upload(zeros, context.stream());
  const auto zero = codec.encode(source.pointer, bound, false, &key);
  CHECK(zero.meta.codec == "zero");
  CHECK(zero.stats.native_compress_calls == 0);
  codec.decode(zero.meta, zero.device_payload, decoded.pointer);
  CHECK(decoded.read(context.stream()) == zeros);
  key.scalar_offset = UINT64_MAX - 8191;
  CHECK_THROWS_AS(codec.encode(source.pointer, bound, false, &key), std::invalid_argument);
}
#endif

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("execution context uses logical stage attempt and global block dither keys", "[hip][dither]") {
  using namespace compqsim;
  test::HipContext hip;
  constexpr std::size_t n = 4096;
  Options options;
  options.device_id = 0;
  options.block_qubits = options.group_qubits = 12;
  options.fidelity_layout = FidelityLayout::kInterleaved;
  options.fidelity_proposal = FidelityProposal::kAbsolute;
  options.fidelity_abs_error_bound = double(.001f);
  options.pfpl_dither = true;
  options.pfpl_dither_seed = 13;
  const auto planned = plan(CircuitBuilder(34).build(), options);
  auto context = create_execution_context(options, planned);
  const auto input = signal(n);
  compression::BlockMeta raw;
  raw.amplitude_count = n;
  raw.payload_len = n * sizeof(C);
  context->upload_block(0, raw, reinterpret_cast<const std::byte*>(input.data()), raw.payload_len);
  context->decode_block(0, raw);
  const std::uint64_t block = (std::uint64_t{1} << 20) + 7;
  context->configure_dither_trial(9, 4);
  context->configure_trial(options.fidelity_abs_error_bound, false, 1);
  context->set_encode_block_id(block);
  const auto encoded = context->encode_block(0, 12,
      compression::make_requested_params("pfpl_raw", 0));
  REQUIRE(encoded.meta.codec == "pfpl_raw");
  std::vector<std::byte> payload(encoded.length);
  context->persist(encoded, payload.data(), payload.size());
  std::uint64_t header[6]{};
  REQUIRE(payload.size() >= sizeof(header));
  std::memcpy(header, payload.data(), sizeof(header));
  CHECK(header[3] == 13);
  CHECK(header[4] == ((std::uint64_t{9} << 32) | 4));
  CHECK(header[5] == block * n * 2);
  CHECK(context->take_trial_quality().size() == 1);
  CHECK_THROWS_AS(context->configure_dither_trial(std::uint64_t{1} << 32, 0), std::invalid_argument);
  CHECK_THROWS_AS(context->configure_dither_trial(0, std::uint64_t{1} << 32), std::invalid_argument);
  CHECK_THROWS_AS(context->set_encode_block_id(UINT64_MAX), std::invalid_argument);
}
#endif

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("adapter dither same-input timing includes validation and persisted decode", "[hip][dither][dither-timing]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = std::size_t{1} << 18;
  constexpr double bound = double(.0001f);
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  source.upload(input, context.stream());
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  const compqsim::backend::hip::SubtractiveDither key{7, 11, std::uint64_t{1} << 40};
  const auto ms = [](auto start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  // One warmup then five recorded trials; alternate treatments on the same
  // immutable device input. Timings are evidence, never correctness thresholds.
  for (int repeat = -1; repeat < 5; ++repeat) {
    for (bool dither : {false, true}) {
      const auto encode_start = std::chrono::steady_clock::now();
      const auto encoded = codec.encode(source.pointer, bound, false, dither ? &key : nullptr);
      const double encode_ms = ms(encode_start);
      REQUIRE(encoded.meta.codec == "pfpl_raw");
      const auto decode_start = std::chrono::steady_clock::now();
      codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
      const double decode_ms = ms(decode_start);
      const auto actual = decoded.read(context.stream());
      double maximum = 0;
      for (std::size_t i = 0; i < n; ++i) {
        maximum = std::max(maximum, std::abs(double(actual[i].real()) - input[i].real()));
        maximum = std::max(maximum, std::abs(double(actual[i].imag()) - input[i].imag()));
      }
      CHECK(maximum <= bound);
      CHECK_FALSE(encoded.stats.abs_rejected);
      if (repeat >= 0)
        std::printf("DITHER_ADAPTER {\"dither\":%s,\"repeat\":%d,\"amplitudes\":%zu,"
                    "\"native_payload_bytes\":%u,\"encode_wall_ms\":%.9g,\"native_compress_ms\":%.9g,"
                    "\"validation_ms\":%.9g,\"external_decode_ms\":%.9g,\"max_abs_error\":%.9g}\n",
                    dither ? "true" : "false", repeat, n, encoded.meta.payload_len, encode_ms,
                    encoded.stats.compress_ms, encoded.stats.validation_ms, decode_ms, maximum);
    }
  }
}
#endif

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("dither guard fallback keeps exact source before native encode", "[hip][dither]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  source.upload(input, context.stream());
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  const compqsim::backend::hip::SubtractiveDither key{19, 2, 0};
  const auto encoded = codec.encode(source.pointer, 1e-12, false, &key);
  REQUIRE(encoded.meta.codec == "raw");
  CHECK(encoded.stats.raw_fallback);
  CHECK(encoded.stats.native_compress_calls == 0);
  CHECK_FALSE(encoded.stats.abs_rejected);
  codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
  const auto actual = decoded.read(context.stream());
  CHECK(std::memcmp(actual.data(), input.data(), n * sizeof(C)) == 0);
  CHECK(encoded.quality.moments.e == 0);
}
#endif

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("dither packet growth fallback discards trial without changing source bits", "[hip][dither]") {
  compqsim::test::HipContext context;
  // Eight scalar values are valid native geometry. The 48-byte dither header
  // alone exceeds this 32-byte source, so whole-block size fallback is certain.
  constexpr std::size_t n = 4;
  const auto input = signal(n);
  Buffer source(n), decoded(n);
  source.upload(input, context.stream());
  PlanarCodec codec("pfpl_raw", n, context.stream(), compqsim::compression::PayloadLayout::kAoS);
  const compqsim::backend::hip::SubtractiveDither key{23, 9, 7};
  const auto encoded = codec.encode(source.pointer, double(.001f), false, &key);
  REQUIRE(encoded.meta.codec == "raw");
  CHECK(encoded.stats.raw_fallback);
  CHECK(encoded.stats.native_compress_calls == 1);
  CHECK_FALSE(encoded.stats.abs_rejected);
  codec.decode(encoded.meta, encoded.device_payload, decoded.pointer);
  const auto actual = decoded.read(context.stream());
  CHECK(std::memcmp(actual.data(), input.data(), n * sizeof(C)) == 0);
  CHECK(encoded.quality.moments.e == 0);
}
#endif
