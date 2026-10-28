// Safe adapter acceptance, independent CPU quality, and representation contracts.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/hip/planar_codec.hpp"
#include "compression/plane_format.hpp"
#include "hip/support/hip_context.hpp"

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
  close(got.residual, want.residual);
  close(got.residual_overlap.real(), want.residual_overlap.real());
  close(got.residual_overlap.imag(), want.residual_overlap.imag());
}
}  // namespace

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
