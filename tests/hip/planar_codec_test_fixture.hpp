#pragma once
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>

#include <vector>
#include "backend/hip/codec/engine/batch_codec.hpp"
#include "backend/hip/codec/engine/dither_entropy.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"
#include "hip/support/native_packet_fixture.hpp"
#include "backend/hip/session/batch_width_selection.hpp"
#include "compression/envelope_format.hpp"
#include "compression/native_packet.hpp"


namespace compqsim::test::planar_codec_fixture {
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
inline void check_bits(const std::vector<C>& a, const std::vector<C>& b) {
  REQUIRE(a.size() == b.size());
  CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(C)) == 0);
}
}  // namespace compqsim::test::planar_codec_fixture

using namespace compqsim;
using backend::hip::PlanarCodec;
using C = std::complex<float>;
using test::DeviceTestBuffer;
using compqsim::test::planar_codec_fixture::CodecBuffer;
using compqsim::test::planar_codec_fixture::check_bits;
