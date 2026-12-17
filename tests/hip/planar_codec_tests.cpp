#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

#include <vector>
#include "backend/hip/codec/engine/batch_codec.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"
#include "hip/support/native_packet_fixture.hpp"
#include "support/block_fixture.hpp"
#include "compression/native_packet.hpp"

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

TEST_CASE("Orbit alias metadata covers 65536 slots and rejects narrowing", "[hip][codec][orbit]") {
  test::HipContext context;
  backend::hip::orbit_alias::Trial trial;
  constexpr std::size_t count = 1u << 16;
  trial.reserve(count, 0);
  CHECK(trial.device_bytes() == count * trial.estimate_device_bytes(1, 0));
  constexpr auto too_many = std::size_t{1} + std::numeric_limits<unsigned>::max();
  CHECK_THROWS_AS(trial.estimate_device_bytes(too_many, 0), std::invalid_argument);
  CHECK_THROWS_AS(trial.reserve(too_many, 0), std::invalid_argument);
}

TEST_CASE("Orbit alias compares global XOR partners across grid rows", "[hip][codec][orbit]") {
  test::HipContext context;
  const auto stream = context.stream();
  constexpr unsigned count = 256;  // Two passes through the 128 comparison rows.
  constexpr unsigned slot_xor = count - 1;
  constexpr unsigned n = 1u << 16;
  DeviceTestBuffer<float2> data(count * n);
  for (bool cross : {false, true}) {
    CAPTURE(cross);
    backend::hip::orbit_alias::Trial trial;
    trial.reserve(count, cross ? count : 0);
    CHECK(trial.device_bytes() == trial.estimate_device_bytes(count, cross ? count : 0));
    const BlockId flip = (cross ? count : 0) | slot_xor;
    trial.configure({flip << 16, 0, 0, true}, cross, slot_xor, 0);
    std::vector<BlockId> ids(count);
    std::vector<compression::CompressedBlock> outputs(count);
    std::vector<compression::BlockQuality> quality(count);
    compression::WindowBudgetLedger ledger;
    ledger.begin_stage({.1L, .2L}, true);
    REQUIRE(hipMemsetAsync(data.pointer, 0, count * n * sizeof(float2), stream) == hipSuccess);
    // A matched nonzero pair straddles the row boundary. Only slot 0's final
    // amplitude has no partner, so slot 255 must retain its Raw block.
    for (unsigned slot : {0u, 1u, count - 2}) {
      REQUIRE(hipMemsetAsync(data.pointer + (slot + 1) * n - 1, 0x3f,
                             sizeof(float2), stream) == hipSuccess);
    }
    for (unsigned i = 0; i < count; ++i) {
      ids[i] = outputs[i].id = i;
      outputs[i].meta = test::raw_meta(n, n * sizeof(float2));
    }
    if (cross) {
      trial.observe(0, ids.data(), count, data.pointer, stream);
      ledger.begin_group(true);
      REQUIRE(trial.finish_group(0, outputs, quality.data(), ledger) == 0);
      ledger.commit();
      for (unsigned i = 0; i < count; ++i) ids[i] = outputs[i].id = count + i;
      REQUIRE(hipMemsetAsync(data.pointer + n - 1, 0, sizeof(float2), stream) == hipSuccess);
    }
    trial.observe(cross, ids.data(), count, data.pointer, stream);
    ledger.begin_group(false);
    const unsigned first_mate = cross ? 0 : count / 2;
    REQUIRE(trial.finish_group(cross, outputs, quality.data(), ledger) == count - first_mate - 1);
    for (unsigned i = 0; i < count; ++i) {
      CAPTURE(i);
      const auto& meta = outputs[i].meta;
      if (i < first_mate || i == count - 1) {
        CHECK(meta.codec == compression::kCodecRaw);
      } else {
        REQUIRE(meta.codec == compression::kCodecOrbitAlias);
        CHECK(std::get<compression::OrbitAliasParams>(meta.params).owner == count - 1 - i);
      }
    }
  }
}

TEST_CASE("native BIT/RZE chunks keep their wire representation with or without a tail",
          "[hip][codec][native]") {
  test::HipContext context;
  const auto stream = context.stream();
  constexpr float bound = 1.f / 256;
  constexpr std::size_t chunk = 4096;
  // Keep the first two slabs identical with raw and compressed tails.
  // The odd length also exercises the partial vector of the inverse BIT.
  std::vector<float> input(2 * chunk);
  for (std::size_t i = chunk; i < input.size(); ++i)
    if (i % 17) input[i] = float(int(i % 251) - 125) * (2 * bound);
  std::vector<unsigned char> prefix;
  for (const auto tail : {0u, 2u, 515u}) {
    input.resize(2 * chunk + tail, 0.5f);
    backend::hip::native_codec::BatchCodecF32 codec(input.size(), 1, stream);
    DeviceTestBuffer<float> src(input.size()), dst(input.size());
    DeviceTestBuffer<unsigned char> packet(codec.memory_requirements().packet_stride);
    src.upload(input, stream);
    std::size_t length = 0;
    codec.submit_compression(src.pointer, packet.pointer, 1, bound);
    codec.finish_compression(&length);
    REQUIRE(length < input.size() * sizeof(float));
    codec.submit_decompression(packet.pointer, &length, dst.pointer, 1, bound);
    codec.finish_decompression();
    const auto result = dst.read(stream);
    CHECK(std::memcmp(input.data(), result.data(), input.size() * sizeof(float)) == 0);

    const auto bytes = packet.read(stream);
    const std::size_t start = 16 + (tail ? 3 : 2) * sizeof(std::uint16_t);
    std::uint16_t sizes[2];
    std::memcpy(sizes, bytes.data() + 16, sizeof(sizes));
    REQUIRE(sizes[0] == 2);
    REQUIRE(start + sizes[0] + sizes[1] <= length);
    const auto first = bytes.begin() + start;
    const std::vector<unsigned char> data(first, first + sizes[0] + sizes[1]);
    if (tail == 515) CHECK(length - start - data.size() < tail * sizeof(float));
    if (!tail) prefix = data;
    else CHECK(data == prefix);

    // A malformed frame must fail even when the batch has a tail.
    auto corrupt = bytes;
    corrupt[start] ^= 1;
    packet.upload(corrupt, stream);
    int status = 0;
    codec.submit_decompression(packet.pointer, &length, dst.pointer, 1, bound);
    CHECK_THROWS_AS(codec.finish_decompression(&status), std::runtime_error);

    // Keep the directory sum valid but shorten the first frame to one byte.
    corrupt = bytes;
    corrupt[16] = 1;
    corrupt.erase(corrupt.begin() + start);
    corrupt.push_back(0);
    packet.upload(corrupt, stream);
    const auto shortened = length - 1;
    codec.submit_decompression(packet.pointer, &shortened, dst.pointer, 1, bound);
    CHECK_THROWS_AS(codec.finish_decompression(&status), std::runtime_error);
    packet.upload(bytes, stream);
    codec.submit_decompression(packet.pointer, &length, dst.pointer, 1, bound);
    codec.finish_decompression(&status);
    CHECK(status == 0);
  }
}

TEST_CASE("batch preflight isolates malformed directory and Rice groups before writing",
          "[hip][codec][native]") {
  test::HipContext context;
  constexpr std::size_t n = 4096, count = 3;
  constexpr float bound = 0.125f;
  backend::hip::native_codec::BatchCodecF32 codec(n, count, context.stream());
  const auto stride = codec.memory_requirements().packet_stride;
  // One chunk, eight groups. Each group has k=0 and 512 unary delimiters.
  constexpr std::uint16_t extent = 16 + 8 * 65;
  constexpr std::size_t bytes = 18 + extent;
  std::vector<unsigned char> data(count * stride);
  for (std::size_t i = 0; i < count; ++i) {
    auto* packet = data.data() + i * stride;
    const std::uint64_t raw = n * sizeof(float);
    const std::uint32_t rice = 0x45434952;
    const std::uint16_t entry = 0x8000u | extent;
    std::memcpy(packet, &raw, 8);
    std::memcpy(packet + 8, &bound, 4);
    std::memcpy(packet + 12, &rice, 4);
    std::memcpy(packet + 16, &entry, 2);
    for (std::uint16_t g = 0; g < 8; ++g) {
      const std::uint16_t offset = 16 + 65 * g;
      std::memcpy(packet + 18 + 2 * g, &offset, 2);
      std::memset(packet + 18 + offset + 1, 0xff, 64);
    }
  }
  data[stride + 16] ^= 1;           // Sum of extents disagrees with the supplied length.
  data[2 * stride + bytes - 1] ^= 1; // Last group has only 511 delimiters.
  DeviceTestBuffer<unsigned char> encoded(data.size());
  DeviceTestBuffer<float> output(count * n);
  encoded.upload(data, context.stream());
  std::vector<float> expected(count * n, -7.f);
  output.upload(expected, context.stream());
  const std::size_t lengths[] = {bytes, bytes, bytes};
  int status[count]{};
  codec.submit_decompression(encoded.pointer, lengths, output.pointer, count, bound);
  codec.finish_decompression(status);
  CHECK(status[0] == 0);
  CHECK(status[1] != 0);
  CHECK(status[2] != 0);
  std::fill_n(expected.begin(), n, 0.f);
  CHECK(output.read(context.stream()) == expected);
}

TEST_CASE("native reload rejects a bad second worker packet and reuses both workers",
          "[hip][codec][native]") {
  test::HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 16, count = 4, stride = n * sizeof(C) + 8;
  constexpr auto layout = WorkspaceLayout::kAoS;
  PlanarCodec codec(n, stream, layout, compression::kCodecNative, count);
  DeviceTestBuffer<std::byte> packets(count * stride);
  DeviceTestBuffer<C> output(count * (n + 1) + 1);
  std::vector<std::byte> bytes(packets.count);
  const std::vector<C> sentinel(output.count, C(-7.f, 19.f));
  auto expected = sentinel;
  std::vector<compression::BlockMeta> meta(count);
  std::vector<backend::hip::NativeDecodeItem> items;
  for (std::size_t i = 0; i < count; ++i) {
    // Odd packet addresses and one complex guard between outputs exercise both scatter alignments.
    const auto src = i * stride + 1, dst = i * (n + 1) + 1;
    for (std::size_t j = 0; j < n; ++j)
      expected[dst + j] = C(float(int(j % 9) - 4) / 64, float(i + 1) / 128);
    const auto fixture = test::make_native_packet_fixture(expected.data() + dst, n, stream, 1.f / 1024);
    meta[i] = fixture.meta;
    std::copy(fixture.payload.begin(), fixture.payload.end(), bytes.begin() + src);
    items.push_back({&meta[i], packets.pointer + src, {reinterpret_cast<float2*>(output.pointer + dst)}});
  }
  output.upload(sentinel, stream);
  auto& last_header = bytes[(count - 1) * stride + 1];
  last_header ^= std::byte{1};
  packets.upload(bytes, stream);
  CHECK_THROWS_AS(codec.decode_native_batch(items), std::invalid_argument);
  check_bits(output.read(stream), sentinel);
  last_header ^= std::byte{1};

  // An inner error on worker zero must not strand worker one either.
  std::uint16_t extent;
  std::memcpy(&extent, bytes.data() + 1 + 16, sizeof(extent));
  REQUIRE(extent < 16384);
  auto& footer = bytes[1 + 16 + 2 * (n * sizeof(C) / 16384) + extent - 1];
  footer ^= std::byte{1};
  packets.upload(bytes, stream);
  CHECK_THROWS_AS(codec.decode_native_batch(items), std::runtime_error);
  check_bits(output.read(stream), sentinel);

  footer ^= std::byte{1};
  packets.upload(bytes, stream);
  REQUIRE(codec.decode_native_batch(items) == count);
  check_bits(output.read(stream), expected);
}


TEST_CASE("budget codec supports b<16 and SoA compute layouts", "[hip][codec][native][geometry]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 10;
  for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
    CAPTURE(int(layout));
    CodecBuffer source(n, layout), decoded(n, layout);
    std::vector<C> values(n);
    for (std::size_t i = 0; i < n; ++i)
      values[i] = C(float(int(i % 11) - 5) / 64, float(int(i % 7) - 3) / 128);
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    PlanarCodec codec(n, context.stream(), layout, compression::kCodecNative, 2);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr) == 1);
    std::optional<compression::unified_window::Moments> settled;
    const auto encoded = codec.encode_prepared(0, &settled);
    REQUIRE(encoded.meta.codec == compression::kCodecNative);
    REQUIRE(encoded.meta.amplitude_count == n);
    REQUIRE(encoded.meta.payload_len < n * sizeof(C));
    REQUIRE(encoded.device_payload != nullptr);
    DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
    REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                           hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
    REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
    codec.decode(encoded.meta, packet.pointer, decoded.view());
    const auto actual = decoded.read(context.stream());
    double residual = 0.0, input_energy = 0.0, output_energy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      residual += std::norm(std::complex<double>(actual[i]) - std::complex<double>(values[i]));
      input_energy += std::norm(std::complex<double>(values[i]));
      output_energy += std::norm(std::complex<double>(actual[i]));
    }
    CHECK(residual <= budget.direction * output_energy);
    CHECK(output_energy >= budget.norm_lo * input_energy);
    CHECK(output_energy <= budget.norm_hi * input_energy);
    REQUIRE(settled);
    CHECK(settled->valid);
  }
}

TEST_CASE("multichunk budget codec packs b>16 directories for AoS and SoA",
          "[hip][codec][native][geometry]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 17;
  for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
    CAPTURE(int(layout));
    CodecBuffer source(n, layout), decoded(n, layout);
    std::vector<C> values(n);
    for (std::size_t i = 0; i < n; ++i)
      values[i] = C(float(int(i % 13) - 6) / 64, float(int(i % 9) - 4) / 128);
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    PlanarCodec codec(n, context.stream(), layout, compression::kCodecNative, 0);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr) == 1);
    std::optional<compression::unified_window::Moments> settled;
    const auto encoded = codec.encode_prepared(0, &settled);
    REQUIRE(encoded.meta.codec == compression::kCodecNative);
    REQUIRE(encoded.meta.amplitude_count == n);
    CHECK(encoded.meta.payload_len > compression::native_directory_bytes(n));
    REQUIRE(encoded.meta.payload_len < n * sizeof(C));
    REQUIRE(encoded.device_payload != nullptr);
    DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
    REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                           hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
    REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
    codec.decode(encoded.meta, packet.pointer, decoded.view());
    const auto actual = decoded.read(context.stream());
    double residual = 0.0, output_energy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      residual += std::norm(std::complex<double>(actual[i]) - std::complex<double>(values[i]));
      output_energy += std::norm(std::complex<double>(actual[i]));
    }
    CHECK(residual <= budget.direction * output_energy);
    REQUIRE(settled);
    CHECK(settled->valid);
  }
}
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

TEST_CASE("a full certificate preserves component masks across compacted dither runs",
          "[hip][codec][native]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 16;
  constexpr auto layout = WorkspaceLayout::kAoS;
  const auto stream = context.stream();
  PlanarCodec codec(n, stream, layout, compression::kCodecNative, 64);
  CodecBuffer zero(n, layout), real(n, layout), imag(n, layout), decoded(n, layout);
  zero.upload(std::vector<C>(n), stream);
  decoded.upload(std::vector<C>(n, C(-1.f, -1.f)), stream);
  real.upload(std::vector<C>(n, C(.125f, 0.f)), stream);
  imag.upload(std::vector<C>(n, C(0.f, .125f)), stream);
  std::vector<backend::hip::ConstComplexView> inputs;
  std::vector<backend::hip::NativeInputStats> stats(64);
  // First worker loses an entire run, second worker loses a single packet.
  for (unsigned i = 0; i < 64; ++i) {
    if (i < 16 || i == 33) {
      inputs.push_back(zero.input());
      continue;
    }
    inputs.push_back((i & 1 ? imag : real).input());
    stats[i].norm = n / 64.;
    stats[i].live = n;
    stats[i].support_flags = 1u | (i & 1 ? 2u | 16u : 4u | 8u);
  }
  backend::hip::PlanarWindowBudget budget;
  budget.direction = .001;
  budget.norm_lo = .9;
  budget.norm_hi = 1.1;
  budget.affine_direction = .001L;
  budget.affine_slope = .002L;
  budget.stage_gain_cap = .001L;
  unsigned callbacks = 0;
  const auto submitted = [](void* count) { ++*static_cast<unsigned*>(count); };
  codec.prime_batch_workers();
  REQUIRE(codec.prepare_budget_encode_batch(inputs, budget, submitted, &callbacks, stats.data(),
                                             /*stagger_workers=*/true) == 47);
  CHECK(callbacks == 1);
  std::vector<backend::hip::PlanarEncodeResult> packets;
  for (unsigned i = 0; i < inputs.size(); ++i) {
    packets.push_back(codec.encode_prepared(i));
    const auto expected = stats[i].live ? compression::kCodecNative : compression::kCodecZero;
    REQUIRE(packets.back().meta.codec == expected);
  }
  for (unsigned i : {16u, 31u, 32u, 47u, 48u, 63u}) {
    CAPTURE(i);
    codec.decode(packets[i].meta, packets[i].device_payload, decoded.view());
    const auto values = decoded.read(stream);
    CHECK(std::all_of(values.begin(), values.end(), [i](C z) {
      if (i & 1) z = C(z.imag(), z.real());
      return z.imag() == 0.f && std::abs(z.real() - .125f) < .02f;
    }));
  }
}

// The stage certificate measures the encoder preview; the next stage
// reloads through the decoder. The two must agree bit for bit, or the
// certificate would silently describe a different state than the one
// that gets executed. (The PlanarCodec-level test above only bounds the
// moment differences; this pins exact equality at the engine level,
// where both buffers are directly observable.)
TEST_CASE("native batch preview is bitwise identical to reload decode",
          "[hip][codec][native]") {
  test::HipContext context;
  constexpr std::size_t values = 1u << 17;
  backend::hip::native_codec::BatchCodecF32 codec(
      values, 1, context.stream(), backend::hip::native_codec::EncodeOptions{true, true});
  DeviceTestBuffer<float> input(values), preview(values), decoded(values);
  DeviceTestBuffer<std::byte> packets(
      backend::hip::native_codec::BatchCodecF32::packet_capacity(values));
  std::vector<float> host(values);
  for (std::size_t i = 0; i < values; ++i)
    host[i] = float(int(i % 9) - 4) / 64.f + float(int(i % 7) - 3) / 128.f;
  input.upload(host, context.stream());
  constexpr float bound = 0.01f;
  codec.submit_compression(input.pointer, packets.pointer, 1, bound, preview.pointer);
  std::size_t lengths[1] = {};
  codec.finish_compression(lengths);
  REQUIRE(lengths[0] > 0);
  codec.submit_decompression(packets.pointer, lengths, decoded.pointer, 1, bound);
  codec.finish_decompression();
  const auto preview_host = preview.read(context.stream());
  const auto decoded_host = decoded.read(context.stream());
  REQUIRE(std::memcmp(preview_host.data(), decoded_host.data(),
                      values * sizeof(float)) == 0);
}

TEST_CASE("fused quality counts raw chunks as exact even inside a compressed packet",
          "[hip][codec][native]") {
  namespace nc = backend::hip::native_codec;
  test::HipContext context;
  const auto stream = context.stream();
  constexpr auto values = 1u << 17;
  nc::BatchCodecF32 codec(values, 1, stream, {true, true});
  DeviceTestBuffer<float> input(values), decoded(values);
  DeviceTestBuffer<std::byte> packet(nc::BatchCodecF32::packet_capacity(values));
  DeviceTestBuffer<nc::Reduction> parts(nc::BatchQuality::kChunks);
  DeviceTestBuffer<nc::CheckedPreview> reports(1);
  std::vector<float> host(values);
  // Vary all bit planes in chunk zero. One non-escape would round away
  // from its input, but the final raw entry must preserve that value too.
  std::uint32_t r = 1234567;
  host[0] = 1e-9f;
  for (unsigned i = 1; i < 4096; ++i) {
    r ^= r << 13;
    r ^= r >> 17;
    r ^= r << 5;
    const auto bits = (r & 0x807fffffu) | ((r & 0x01000000u ? 126u : 129u) << 23);
    std::memcpy(&host[i], &bits, sizeof(float));
  }
  input.upload(host, stream);
  for (bool dither : {false, true}) {
    CAPTURE(dither);
    constexpr float bound = 0x1p-25f;
    codec.submit_compression(input.pointer, packet.pointer, 1, bound, nullptr, dither, {},
                             {parts.pointer, reports.pointer});
    std::size_t length = 0;
    codec.finish_compression(&length);
    REQUIRE(length < values * sizeof(float));
    const auto bytes = packet.read(stream);
    const auto* raw = reinterpret_cast<const unsigned char*>(bytes.data());
    REQUIRE(compression::native_packet_le(raw + 16, 2) == 16384);
    const auto report = reports.read(stream).front();
    REQUIRE(report.extent == length);
    REQUIRE(report.sums.flags[0] == 0);
    const auto* m = report.sums.value;
    REQUIRE(m[0] > 0.);
    CHECK(m[1] == m[0]);
    CHECK(m[2] == m[0]);
    for (unsigned k = 3; k < nc::Reduction::kCenteredFields; ++k) CHECK(m[k] == 0.);
    codec.submit_decompression(packet.pointer, &length, decoded.pointer, 1, bound);
    codec.finish_decompression();
    CHECK(decoded.read(stream) == host);
  }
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
    const auto fixture = test::make_native_packet_fixture(values.data(), values.size(), stream, grid);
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

TEST_CASE("A disabled grid reuses only this batch's bitwise zero flags", "[hip][codec][native]") {
  test::HipContext context;
  const auto stream = context.stream();
  const auto layout = WorkspaceLayout::kAoS;
  constexpr std::size_t n = 1u << 16;
  CodecBuffer a(n, layout), b(n, layout), tmp(n, layout);
  std::vector<C> zeros(n), signed_zeros(n);
  signed_zeros.back() = C(-0.f, +0.f);
  a.upload(zeros, stream);
  tmp.upload(zeros, stream);
  b.upload(signed_zeros, stream);
  PlanarCodec codec(n, stream, layout, compression::kCodecNative, 2);
  backend::hip::PlanarWindowBudget budget;
  budget.direction = .001;
  budget.norm_lo = .9;
  budget.norm_hi = 1.1;
  REQUIRE(codec.prepare_budget_encode_batch({a.input(), b.input()}, budget, nullptr, nullptr) == 0);
  const auto first = codec.encode_prepared(0);
  CHECK(first.stats.prepared_scan);
  CHECK(first.meta.codec == compression::kCodecZero);
  const auto second = codec.encode_prepared(1);
  CHECK(second.stats.prepared_scan);
  REQUIRE(second.meta.codec == compression::kCodecRaw);
  codec.decode(second.meta, second.device_payload, tmp.view());
  check_bits(tmp.read(stream), signed_zeros);

  // Same address, different data. A preflight bypass cannot reuse prior flags.
  signed_zeros[7] = C(.125f, -.25f);
  a.upload(signed_zeros, stream);
  REQUIRE(codec.prepare_budget_encode_batch({a.input()}, {}, nullptr, nullptr) == 0);
  const auto raw = codec.encode_prepared(0);
  REQUIRE(raw.meta.codec == compression::kCodecRaw);
  codec.decode(raw.meta, raw.device_payload, tmp.view());
  check_bits(tmp.read(stream), signed_zeros);

  signed_zeros[4] = C(0.f, std::numeric_limits<float>::infinity());
  a.upload(signed_zeros, stream);
  REQUIRE(codec.prepare_budget_encode_batch({a.input()}, budget, nullptr, nullptr) == 0);
  const auto invalid = codec.encode_prepared(0);
  REQUIRE(invalid.meta.codec == compression::kCodecRaw);
  CHECK(invalid.quality.moments.nonfinite != 0);
}

TEST_CASE("compacted previews preserve worker indices and component support", "[hip][codec][native]") {
  test::HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 16;
  constexpr auto layout = WorkspaceLayout::kAoS;
  CodecBuffer zero(n, layout), re(n, layout), im(n, layout), dst(n, layout);
  std::vector<C> zeros(n), real(n, C(.25f, 0.f)), imaginary(n, C(0.f, -.5f));
  zero.upload(zeros, stream);
  re.upload(real, stream);
  im.upload(imaginary, stream);
  dst.upload(std::vector<C>(n, C(1.f, 1.f)), stream);
  PlanarCodec codec(n, stream, layout, compression::kCodecNative, 4);
  PlanarCodec decoder(n, stream, layout, compression::kCodecNative, 0);
  backend::hip::PlanarWindowBudget budget;
  budget.direction = .001;
  budget.norm_lo = .9;
  budget.norm_hi = 1.1;
  budget.affine_direction = budget.stage_gain_cap = .001L;
  budget.affine_slope = .002L;
  const backend::hip::NativeInputStats stats[] = {
      {0., 0, 0, 0, 6, 1}, {n*.0625, 0, n, 1, 13, 0},
      {0., 0, 0, 0, 6, 1}, {n*.25, 1, n, 1, 19, 0}};
  REQUIRE(codec.prepare_budget_encode_batch({zero.input(), re.input(), zero.input(), im.input()},
                                             budget, nullptr, nullptr, stats) == 2);
  for (unsigned i = 0; i < 4; ++i) {
    const auto encoded = codec.encode_prepared(i);
    if (i%2 == 0) {
      CHECK(encoded.meta.codec == compression::kCodecZero);
      continue;
    }
    REQUIRE(encoded.meta.codec == compression::kCodecNative);
    CHECK(encoded.stats.prepared_quality);
    CHECK(encoded.quality.moments.n == stats[i].norm);
    DeviceTestBuffer<unsigned char> packet(encoded.meta.payload_len);
    REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, encoded.meta.payload_len,
                           hipMemcpyDeviceToDevice, stream) == hipSuccess);
    decoder.decode(encoded.meta, packet.pointer, dst.view());
    const auto decoded = dst.read(stream);
    double e = 0.;
    const auto& original = i == 1 ? real : imaginary;
    for (std::size_t j = 0; j < n; ++j)
      e += std::norm(std::complex<double>(decoded[j]) - std::complex<double>(original[j]));
    CHECK(std::abs(e-encoded.quality.moments.e) <= 1e-10 * (1. + e));
    CHECK(std::all_of(decoded.begin(), decoded.end(), [i](C v) {
      return i == 1 ? v.imag() == 0.f : v.real() == 0.f;
    }));
  }
}
