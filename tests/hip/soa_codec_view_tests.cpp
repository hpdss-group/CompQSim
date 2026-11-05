// Native SoA codec acceptance, exact boundaries and immutable guarded planes.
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

}  // namespace

#if COMPQSIM_TESTS_WITH_HIPPFPL
TEST_CASE("SoA codec directly decodes guarded planes and measures its actual candidate", "[hip][soa-codec]") {
  compqsim::test::HipContext context;
  for (const std::size_t n : {std::size_t{4096}, std::size_t{4099}}) {
    CAPTURE(n);
    DeviceArray<float> input_re(n), input_im(n), output_re(n + 2 * kGuard), output_im(n + 2 * kGuard);
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kSoA);
    CHECK(codec.workspace_bytes() == PlanarCodec::estimate_device_bytes(n, WorkspaceLayout::kSoA));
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
      input_re.upload(re, context.stream()); input_im.upload(im, context.stream());
      const std::vector<float> sentinel(n + 2 * kGuard, -321.25f);
      output_re.upload(sentinel, context.stream()); output_im.upload(sentinel, context.stream());
      const auto next = codec.encode(ConstComplexView{nullptr, input_re.pointer, input_im.pointer}, bound);
      if (scenario == 0) CHECK(next.stats.native_planes == 2);
      if (scenario == 1) CHECK(next.stats.zero_planes == 1);
      if (scenario == 2) CHECK(next.stats.zero_planes == 0);
      if (scenario == 3) CHECK(next.meta.codec == "zero");
      if (scenario == 4 || scenario == 5) CHECK(next.meta.codec == "raw");
      if (next.meta.codec == "pfpl_raw") CHECK(next.meta.layout == PayloadLayout::kPlanar);
      codec.decode(next.meta, next.device_payload,
          ComplexView{nullptr, output_re.pointer + kGuard, output_im.pointer + kGuard});
      const auto next_re = output_re.read(context.stream()), next_im = output_im.read(context.stream());
      std::vector<C> actual(n);
      for (std::size_t i = 0; i < n; ++i) {
        actual[i] = {next_re[kGuard + i], next_im[kGuard + i]};
        if (next.meta.codec != "pfpl_raw") {
          check_bits(&actual[i], &input[i], 1);
        } else {
          CHECK(std::abs(double(actual[i].real()) - double(input[i].real())) <= bound);
          CHECK(std::abs(double(actual[i].imag()) - double(input[i].imag())) <= bound);
        }
      }
      const auto want = compqsim::compression::measure_block_quality(input.data(), actual.data(), n);
      CHECK(next.quality.moments.nonfinite == want.moments.nonfinite);
      if (!want.moments.nonfinite) {
        const double got_values[] = {next.quality.moments.n,next.quality.moments.o,next.quality.moments.d_re,
          next.quality.moments.d_im,next.quality.moments.e,next.quality.residual};
        const double want_values[] = {want.moments.n,want.moments.o,want.moments.d_re,
          want.moments.d_im,want.moments.e,want.residual};
        for (unsigned j=0;j<6;++j) CHECK(std::abs(got_values[j]-want_values[j]) <= 2e-12*std::max(1.0,std::abs(want_values[j])));
      }
      check_bits(next_re.data(), sentinel.data(), kGuard);
      check_bits(next_im.data(), sentinel.data(), kGuard);
      check_bits(next_re.data()+kGuard+n, sentinel.data()+kGuard+n, kGuard);
      check_bits(next_im.data()+kGuard+n, sentinel.data()+kGuard+n, kGuard);
      const auto retained_re=input_re.read(context.stream()),retained_im=input_im.read(context.stream());
      check_bits(retained_re.data(),re.data(),n);check_bits(retained_im.data(),im.data(),n);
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
  PlanarCodec codec(n, context.stream(), WorkspaceLayout::kSoA);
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
  CHECK_THROWS_AS(PlanarCodec::estimate_device_bytes(n, WorkspaceLayout(99)), std::invalid_argument);
}

TEST_CASE("native packets from the other profile layout are rejected", "[hip][soa-codec][layout]") {
  compqsim::test::HipContext context;
  constexpr std::size_t n=4096;
  DeviceArray<C> input(n);
  input.upload(signal(n),context.stream());
  DeviceArray<float> real(n),imaginary(n);
  PlanarCodec producer(n,context.stream(),WorkspaceLayout::kAoS);
  PlanarCodec decoder(n,context.stream(),WorkspaceLayout::kSoA);
  const auto encoded=producer.encode(ConstComplexView{reinterpret_cast<const float2*>(input.pointer),nullptr,nullptr},.001);
  REQUIRE(encoded.meta.codec=="pfpl_raw");
  CHECK_THROWS_AS(decoder.decode(encoded.meta,encoded.device_payload,ComplexView{nullptr,real.pointer,imaginary.pointer}),std::invalid_argument);
}
#endif
