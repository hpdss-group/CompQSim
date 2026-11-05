// The same scalar streams must give the same packets and reduction operands
// whether borrowed from the SoA workspace or split from the original AoS one.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backend/hip/planar_codec.hpp"
#include "hip/support/hip_context.hpp"

namespace {
using compqsim::WorkspaceLayout;
using compqsim::backend::hip::ComplexView;
using compqsim::backend::hip::ConstComplexView;
using compqsim::backend::hip::PlanarCodec;
using compqsim::compression::PayloadLayout;
using C = std::complex<float>;
constexpr std::size_t kGuard = 64;

template <class T> struct DeviceArray {
  T* pointer = nullptr;
  std::size_t count;
  explicit DeviceArray(std::size_t n) : count(n) {
    REQUIRE(hipMalloc(&pointer, n * sizeof(T)) == hipSuccess);
  }
  ~DeviceArray() { static_cast<void>(hipFree(pointer)); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  void upload(const std::vector<T>& values, hipStream_t stream) {
    REQUIRE(values.size() == count);
    REQUIRE(hipMemcpyAsync(pointer, values.data(), count * sizeof(T),
                           hipMemcpyHostToDevice, stream) == hipSuccess);
  }
  std::vector<T> read(hipStream_t stream) const {
    std::vector<T> values(count);
    REQUIRE(hipMemcpyAsync(values.data(), pointer, count * sizeof(T),
                           hipMemcpyDeviceToHost, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
    return values;
  }
};

template <class T> void check_bits(const T* a, const T* b, std::size_t count) {
  CHECK(std::memcmp(a, b, count * sizeof(T)) == 0);
}

std::vector<C> signal(std::size_t n) {
  std::vector<C> values(n);
  for (std::size_t i = 0; i < n; ++i)
    values[i] = C(float(int(i % 17) - 8) * 0.03125f + .0003f,
                  float(std::sin(double(i % 31) * .2)) * .0013f);
  return values;
}

std::vector<unsigned char> packet(const compqsim::backend::hip::PlanarEncodeResult& result,
                                   hipStream_t stream) {
  std::vector<unsigned char> bytes(result.meta.payload_len);
  if (!bytes.empty()) {
    REQUIRE(result.device_payload != nullptr);
    REQUIRE(hipMemcpyAsync(bytes.data(), result.device_payload, bytes.size(),
                           hipMemcpyDeviceToHost, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  }
  return bytes;
}

void check_meta(const compqsim::compression::BlockMeta& a,
                 const compqsim::compression::BlockMeta& b) {
  CHECK(a.codec == b.codec);
  CHECK(a.layout == b.layout);
  CHECK(a.amplitude_count == b.amplitude_count);
  CHECK(a.payload_len == b.payload_len);
  REQUIRE(a.params.index() == b.params.index());
  if (const auto* ap = std::get_if<compqsim::compression::PlanarParams>(&a.params)) {
    const auto& bp = std::get<compqsim::compression::PlanarParams>(b.params);
    CHECK(ap->codec == bp.codec);
    for (unsigned i = 0; i < 2; ++i) {
      CHECK(ap->planes[i].kind == bp.planes[i].kind);
      CHECK(ap->planes[i].payload_len == bp.planes[i].payload_len);
      check_bits(&ap->planes[i].error_bound, &bp.planes[i].error_bound, 1);
    }
  }
}

void check_quality(const compqsim::compression::BlockQuality& a,
                    const compqsim::compression::BlockQuality& b) {
  const auto components = [](const compqsim::compression::BlockQuality& q) {
    return std::array<double, 10>{q.moments.n, q.moments.o, q.moments.d_re,
        q.moments.d_im, q.moments.e, q.projection.real(), q.projection.imag(),
        q.residual, q.residual_overlap.real(), q.residual_overlap.imag()};
  };
  const auto av = components(a), bv = components(b);
  check_bits(av.data(), bv.data(), av.size());
  CHECK(a.moments.nonfinite == b.moments.nonfinite);
}

void check_stats(const compqsim::backend::hip::PlanarEncodeStats& a,
                  const compqsim::backend::hip::PlanarEncodeStats& b) {
  CHECK(a.native_compress_calls == b.native_compress_calls);
  CHECK(a.native_planes == b.native_planes);
  CHECK(a.native_streams == b.native_streams);
  CHECK(a.raw_planes == b.raw_planes);
  CHECK(a.zero_planes == b.zero_planes);
  CHECK(a.raw_fallback == b.raw_fallback);
  CHECK(a.abs_rejected == b.abs_rejected);
  check_bits(a.plane_rms.data(), b.plane_rms.data(), 2);
  check_bits(&a.joint_scalar_rms, &b.joint_scalar_rms, 1);
  check_bits(a.effective_bounds.data(), b.effective_bounds.data(), 2);
  check_bits(a.max_abs_error.data(), b.max_abs_error.data(), 2);
}
}  // namespace

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("SoA codec borrows planes with the original planar packets and quality", "[hip][soa-codec]") {
  compqsim::test::HipContext context;
  for (const std::size_t n : {std::size_t{4096}, std::size_t{4099}}) {
    CAPTURE(n);
    DeviceArray<C> input_aos(n), output_aos(n);
    DeviceArray<float> input_re(n), input_im(n), output_re(n + 2 * kGuard), output_im(n + 2 * kGuard);
    PlanarCodec aos("pfpl_raw", n, context.stream(), PayloadLayout::kPlanar);
    PlanarCodec soa("pfpl_raw", n, context.stream(), PayloadLayout::kPlanar, WorkspaceLayout::kSoA);
    CHECK(soa.workspace_bytes() == PlanarCodec::estimate_device_bytes(
        "pfpl_raw", n, PayloadLayout::kPlanar, WorkspaceLayout::kSoA));
    CHECK(aos.workspace_bytes() == soa.workspace_bytes() + n * sizeof(C));
    CHECK(aos.host_workspace_bytes() == soa.host_workspace_bytes());
    for (unsigned scenario = 0; scenario < 6; ++scenario) {
      CAPTURE(scenario);
      auto input = signal(n);
      double bound = .001;
      if (scenario == 1) for (auto& z : input) z.imag(0.0f);
      if (scenario == 2) for (auto& z : input) z.imag(-0.0f);
      if (scenario == 3) std::fill(input.begin(), input.end(), C{});
      if (scenario == 4) bound = 0.0;
      if (scenario == 5) input.back().real(std::numeric_limits<float>::infinity());
      std::vector<float> re(n), im(n);
      for (std::size_t i = 0; i < n; ++i) { re[i] = input[i].real(); im[i] = input[i].imag(); }
      input_aos.upload(input, context.stream()); input_re.upload(re, context.stream()); input_im.upload(im, context.stream());
      const std::vector<float> sentinel(n + 2 * kGuard, -321.25f);
      output_re.upload(sentinel, context.stream()); output_im.upload(sentinel, context.stream());
      const auto old = aos.encode(reinterpret_cast<float2*>(input_aos.pointer), bound, false);
      const auto old_packet = packet(old, context.stream());
      const auto next = soa.encode(ConstComplexView{nullptr, input_re.pointer, input_im.pointer}, bound, false);
      const auto next_packet = packet(next, context.stream());
      check_meta(old.meta, next.meta);
      CHECK(old_packet == next_packet);
      check_quality(old.quality, next.quality);
      check_stats(old.stats, next.stats);
      if (scenario == 0) CHECK(next.stats.native_planes == 2);
      if (scenario == 1) CHECK(next.stats.zero_planes == 1);
      if (scenario == 2) CHECK(next.stats.zero_planes == 0);  // -0 is not the bitwise zero packet shortcut.
      if (scenario == 3) CHECK(next.meta.codec == "zero");
      if (scenario == 4 || scenario == 5) CHECK(next.meta.codec == "raw");
      aos.decode(old.meta, old.device_payload, reinterpret_cast<float2*>(output_aos.pointer));
      soa.decode(next.meta, next.device_payload,
          ComplexView{nullptr, output_re.pointer + kGuard, output_im.pointer + kGuard});
      const auto old_values = output_aos.read(context.stream());
      const auto next_re = output_re.read(context.stream()), next_im = output_im.read(context.stream());
      for (std::size_t i = 0; i < n; ++i) {
        const float old_components[] = {old_values[i].real(), old_values[i].imag()};
        const float new_components[] = {next_re[kGuard + i], next_im[kGuard + i]};
        check_bits(old_components, new_components, 2);
      }
      check_bits(next_re.data(), sentinel.data(), kGuard);
      check_bits(next_im.data(), sentinel.data(), kGuard);
      check_bits(next_re.data() + kGuard + n, sentinel.data() + kGuard + n, kGuard);
      check_bits(next_im.data() + kGuard + n, sentinel.data() + kGuard + n, kGuard);
      const auto retained = input_aos.read(context.stream());
      const auto retained_re = input_re.read(context.stream()), retained_im = input_im.read(context.stream());
      check_bits(retained.data(), input.data(), n);
      check_bits(retained_re.data(), re.data(), n);
      check_bits(retained_im.data(), im.data(), n);
    }
  }
}

TEST_CASE("SoA Raw packing preserves bounded prefixes and scratch reuse", "[hip][soa-codec][boundary]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  auto input = signal(n); input[0] = {-0.0f, 0.0f}; input.back() = {0.0f, -0.0f};
  std::vector<float> re(n), im(n);
  for (std::size_t i = 0; i < n; ++i) { re[i] = input[i].real(); im[i] = input[i].imag(); }
  DeviceArray<float> real(n), imaginary(n);
  DeviceArray<C> output(n + 2 * kGuard);
  real.upload(re, context.stream()); imaginary.upload(im, context.stream());
  ConstComplexView view{nullptr, real.pointer, imaginary.pointer};
  PlanarCodec codec("pfpl_raw", n, context.stream(), PayloadLayout::kPlanar, WorkspaceLayout::kSoA);
  const std::vector<C> sentinel(n + 2 * kGuard, C(-17.5f, 42.25f));
  for (std::size_t count : {std::size_t{1}, std::size_t{17}, n, std::size_t{3}}) {
    CAPTURE(count);
    const void* packed = codec.pack_raw(view, count);
    std::vector<C> values(count);
    REQUIRE(hipMemcpyAsync(values.data(), packed, count * sizeof(C), hipMemcpyDeviceToHost,
                           context.stream()) == hipSuccess);
    REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
    check_bits(values.data(), input.data(), count);
    output.upload(sentinel, context.stream());
    compqsim::backend::hip::pack_interleaved(view, WorkspaceLayout::kSoA, count,
        reinterpret_cast<float2*>(output.pointer + kGuard), context.stream());
    const auto actual = output.read(context.stream());
    check_bits(actual.data(), sentinel.data(), kGuard);
    check_bits(actual.data() + kGuard, input.data(), count);
    check_bits(actual.data() + kGuard + count, sentinel.data() + kGuard + count,
                n + kGuard - count);
  }
  CHECK_THROWS_AS(codec.pack_raw(view, n + 1), std::invalid_argument);
  CHECK_THROWS_AS(codec.pack_raw({}, 1), std::invalid_argument);
  CHECK(PlanarCodec::estimate_device_bytes("pfpl_raw", n, PayloadLayout::kAoS,
                   WorkspaceLayout::kSoA) ==
        PlanarCodec::estimate_device_bytes("pfpl_raw", n, PayloadLayout::kAoS));
  CHECK_THROWS_AS(PlanarCodec::estimate_device_bytes("pfpl_raw", n, PayloadLayout::kPlanar,
                   static_cast<WorkspaceLayout>(99)), std::invalid_argument);
}
#endif

#if COMPQSIM_TESTS_WITH_HIPPFPL || COMPQSIM_TESTS_WITH_HIPSZ
TEST_CASE("historical interleaved streams decode directly to SoA views", "[hip][soa-codec][interop]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n = 4096;
  std::vector<std::string> codecs;
#if COMPQSIM_TESTS_WITH_HIPPFPL
  codecs.push_back("pfpl_raw");
#endif
#if COMPQSIM_TESTS_WITH_HIPSZ
  codecs.push_back("hipsz");
#endif
  DeviceArray<C> input_aos(n), output_aos(n);
  DeviceArray<float> real(n + 2 * kGuard), imaginary(n + 2 * kGuard);
  const auto input = signal(n);
  input_aos.upload(input, context.stream());
  const std::vector<float> sentinel(n + 2 * kGuard, -987.5f);
  for (const auto& codec_name : codecs) {
    CAPTURE(codec_name);
    PlanarCodec producer(codec_name, n, context.stream(), PayloadLayout::kAoS);
    PlanarCodec decoder(codec_name, n, context.stream(), PayloadLayout::kAoS, WorkspaceLayout::kSoA);
    CHECK(decoder.workspace_bytes() == producer.workspace_bytes());
    CHECK(decoder.host_workspace_bytes() == producer.host_workspace_bytes());
    const auto encoded = producer.encode(reinterpret_cast<const float2*>(input_aos.pointer), .001, false);
    REQUIRE(encoded.meta.codec == codec_name);
    REQUIRE(encoded.meta.layout == PayloadLayout::kAoS);
    REQUIRE(encoded.stats.native_streams == 1);
    const auto before = packet(encoded, context.stream());
    real.upload(sentinel, context.stream()); imaginary.upload(sentinel, context.stream());
    producer.decode(encoded.meta, encoded.device_payload, reinterpret_cast<float2*>(output_aos.pointer));
    decoder.decode(encoded.meta, encoded.device_payload,
        ComplexView{nullptr, real.pointer + kGuard, imaginary.pointer + kGuard});
    const auto expected = output_aos.read(context.stream());
    const auto re = real.read(context.stream()), im = imaginary.read(context.stream());
    for (std::size_t i = 0; i < n; ++i) {
      const float a[] = {expected[i].real(), expected[i].imag()};
      const float b[] = {re[kGuard + i], im[kGuard + i]};
      check_bits(a, b, 2);
    }
    check_bits(re.data(), sentinel.data(), kGuard);
    check_bits(im.data(), sentinel.data(), kGuard);
    check_bits(re.data() + kGuard + n, sentinel.data() + kGuard + n, kGuard);
    check_bits(im.data() + kGuard + n, sentinel.data() + kGuard + n, kGuard);
    CHECK(packet(encoded, context.stream()) == before);
    // This allocation is decode-only: producing new SoA packets uses the
    // ordinary planar context and cannot accidentally emit a new wire shape.
    ConstComplexView decoded{nullptr, real.pointer + kGuard, imaginary.pointer + kGuard};
    CHECK_THROWS_AS(decoder.encode(decoded, .001, false), std::invalid_argument);
    CHECK_THROWS_AS(decoder.pack_raw(decoded, n), std::invalid_argument);
  }
}
#endif
