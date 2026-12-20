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
  PlanarCodec codec(n, stream, layout, compqsim::compression::Representation::kQuantized, count);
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

  // Three packets split 2+1 across the worker slots: the first slot is
  // batched, the tail packet is a singleton. Corrupting the singleton
  // (header, then payload) must not leave the batched pair published.
  const std::vector<backend::hip::NativeDecodeItem> tail_items(items.begin(),
                                                               items.begin() + 3);
  output.upload(sentinel, stream);
  bytes[2 * stride + 1] ^= std::byte{1};
  packets.upload(bytes, stream);
  CHECK_THROWS_AS(codec.decode_native_batch(tail_items), std::invalid_argument);
  check_bits(output.read(stream), sentinel);
  bytes[2 * stride + 1] ^= std::byte{1};

  std::uint16_t tail_extent;
  std::memcpy(&tail_extent, bytes.data() + 2 * stride + 1 + 16, sizeof(tail_extent));
  REQUIRE(tail_extent < 16384);
  auto& tail_footer =
      bytes[2 * stride + 1 + 16 + 2 * (n * sizeof(C) / 16384) + tail_extent - 1];
  tail_footer ^= std::byte{1};
  packets.upload(bytes, stream);
  CHECK_THROWS_AS(codec.decode_native_batch(tail_items), std::runtime_error);
  check_bits(output.read(stream), sentinel);
  tail_footer ^= std::byte{1};
  packets.upload(bytes, stream);
  // The return counts batched-worker streams only (the scalar singleton
  // tail is not a batched stream), so the 2+1 split reports 2.
  REQUIRE(codec.decode_native_batch(tail_items) == 2);
  check_bits(output.read(stream), [&] {
    auto want = sentinel;
    for (std::size_t j = 0; j < 3 * (n + 1); ++j) want[j] = expected[j];
    return want;
  }());
}

TEST_CASE("batch width selection stays inside the geometry limit and checks fits",
          "[hip][codec][native]") {
  // Pure selector contract: every candidate (including 2 and 1) must pass
  // the injected fits() predicate and stay within the geometry limit.
  // b=17 with a single-block workspace has limit 1; a budget that only
  // fits width 1 must still select 1, and no fit must select 0.
  using compqsim::context_planning::select_batch_width_for;
  const auto select = [](std::uint64_t block, std::uint64_t ws, std::size_t fit_max) {
    return select_batch_width_for(true, 1e-3, block, ws,
                                  [fit_max](std::size_t w) { return w <= fit_max; });
  };
  CHECK(select(1u << 17, 1u << 17, 1) == 1);
  CHECK(select(1u << 16, 1u << 18, 1) == 1);
  CHECK(select(1u << 16, 1u << 18, 0) == 0);
  CHECK(select(1u << 16, 1u << 18, 4) == 4);
  CHECK(select(1024, 6144, 3) == 3);
  CHECK(select(1024, 6144, 2) == 2);
  CHECK(select(1024, 6144, 1) == 1);
  CHECK(select(1u << 22, 1u << 22, 1) == 1);
  CHECK(select(1u << 22, 1u << 22, 0) == 0);
  CHECK(select_batch_width_for(false, 1e-3, 1u << 16, 1u << 18,
                               [](std::size_t) { return true; }) == 0);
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
    PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, 2);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr) == 1);
    std::optional<compression::unified_window::Moments> settled;
    const auto encoded = codec.encode_prepared(0, &settled);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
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
    PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, 0);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr) == 1);
    std::optional<compression::unified_window::Moments> settled;
    const auto encoded = codec.encode_prepared(0, &settled);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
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
TEST_CASE("batched subpacket codec packs b>=16 blocks and batch-reloads both layouts",
          "[hip][codec][native][geometry][batched]") {
  // Every logical block is submitted as chunk_count 2^16 subpacket streams
  // in one batch window and reloaded through decode_native_batch. A serial
  // per-subpacket fallback returns fewer streams (or zero on reload), a
  // wrong stream order scrambles blocks, and SoA reload without the AoS
  // scratch route fails the bitwise comparison with the scalar decode.
  test::HipContext context;
  for (const std::uint32_t b : {16u, 17u, 18u}) {
    const std::size_t n = std::size_t{1} << b;
    const std::size_t chunks = n >> 16;
    for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
      CAPTURE(b, int(layout));
      constexpr std::size_t blocks = 4;
      std::vector<std::unique_ptr<CodecBuffer>> source, decoded;
      std::vector<backend::hip::ConstComplexView> inputs;
      std::vector<std::vector<C>> expected(blocks);
      for (std::size_t blk = 0; blk < blocks; ++blk) {
        source.push_back(std::make_unique<CodecBuffer>(n, layout));
        decoded.push_back(std::make_unique<CodecBuffer>(n, layout));
        expected[blk].resize(n);
        for (std::size_t i = 0; i < n; ++i) {
          const std::size_t g = blk * n + i;
          expected[blk][i] = C(float(int(g % 13) - 6) / 64, float(int(g % 9) - 4) / 128);
        }
        source[blk]->upload(expected[blk], context.stream());
        decoded[blk]->upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
        inputs.push_back(source[blk]->input());
      }
      backend::hip::PlanarWindowBudget budget;
      budget.direction = 0.001;
      budget.norm_lo = 0.9;
      budget.norm_hi = 1.1;
      budget.affine_direction = 0.001L;
      budget.affine_slope = 0.002L;
      budget.stage_gain_cap = 0.001L;
      PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, 4);
      REQUIRE(codec.prepare_budget_encode_batch(inputs, budget, nullptr, nullptr) ==
              blocks * chunks);
      std::vector<compression::BlockMeta> metas(blocks);
      std::vector<std::unique_ptr<DeviceTestBuffer<std::byte>>> packets;
      for (std::size_t blk = 0; blk < blocks; ++blk) {
        std::optional<compression::unified_window::Moments> settled;
        const auto encoded = codec.encode_prepared(blk, &settled);
        REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
        REQUIRE(encoded.meta.amplitude_count == n);
        REQUIRE(encoded.meta.payload_len < n * sizeof(C));
        if (chunks > 1)
          REQUIRE(encoded.meta.payload_len > compression::native_directory_bytes(n));
        REQUIRE(encoded.device_payload != nullptr);
        packets.push_back(std::make_unique<DeviceTestBuffer<std::byte>>(encoded.meta.payload_len));
        REQUIRE(hipMemcpyAsync(packets.back()->pointer, encoded.device_payload,
                               encoded.meta.payload_len, hipMemcpyDeviceToDevice,
                               context.stream()) == hipSuccess);
        REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
        metas[blk] = encoded.meta;
        if (blk + 1 == blocks) {
          REQUIRE(settled);
          CHECK(settled->valid);
        }
      }
      std::vector<backend::hip::NativeDecodeItem> items;
      for (std::size_t blk = 0; blk < blocks; ++blk)
        items.push_back({&metas[blk], packets[blk]->pointer, decoded[blk]->view()});
      REQUIRE(codec.decode_native_batch(items) == blocks * chunks);
      for (std::size_t blk = 0; blk < blocks; ++blk) {
        const auto actual = decoded[blk]->read(context.stream());
        double residual = 0.0, output_energy = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          residual += std::norm(std::complex<double>(actual[i]) -
                                std::complex<double>(expected[blk][i]));
          output_energy += std::norm(std::complex<double>(actual[i]));
        }
        CHECK(residual <= budget.direction * output_energy);
        // Batch reload is bitwise identical to the scalar directory decode.
        CodecBuffer scalar_decoded(n, layout);
        scalar_decoded.upload(std::vector<C>(n, C(-3.25f, 7.5f)), context.stream());
        codec.decode(metas[blk], packets[blk]->pointer, scalar_decoded.view());
        check_bits(actual, scalar_decoded.read(context.stream()));
      }
    }
  }
}

TEST_CASE("subpacket codec covers width-1 batched windows to b21 and the serial path at b22",
          "[hip][codec][native][geometry][batched]") {
  // chunk_count 8/16/32: a single logical block fills a whole batch window
  // (width 1). At b=22 (64 subpackets) one block exceeds the stream budget
  // and the serial multichunk path must still aggregate quality correctly.
  test::HipContext context;
  for (const std::uint32_t b : {19u, 20u, 21u, 22u}) {
    const std::size_t n = std::size_t{1} << b;
    const std::size_t chunks = n >> 16;
    const std::size_t width = chunks <= 32 ? 1 : 0;
    for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
      CAPTURE(b, int(layout));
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
      PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, width);
      const std::size_t submitted =
          codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr);
      if (width) REQUIRE(submitted == chunks);
      else REQUIRE(submitted == 1);
      std::optional<compression::unified_window::Moments> settled;
      const auto encoded = codec.encode_prepared(0, &settled);
      REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
      REQUIRE(encoded.meta.amplitude_count == n);
      REQUIRE(encoded.meta.payload_len > compression::native_directory_bytes(n));
      REQUIRE(encoded.meta.payload_len < n * sizeof(C));
      REQUIRE(settled);
      CHECK(settled->valid);
      DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
      REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                             hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
      REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
      if (width) {
        const backend::hip::NativeDecodeItem item{&encoded.meta, packet.pointer,
                                                  decoded.view()};
        REQUIRE(codec.decode_native_batch({item}) == chunks);
      } else {
        codec.decode(encoded.meta, packet.pointer, decoded.view());
      }
      const auto actual = decoded.read(context.stream());
      double residual = 0.0, output_energy = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        residual += std::norm(std::complex<double>(actual[i]) - std::complex<double>(values[i]));
        output_energy += std::norm(std::complex<double>(actual[i]));
      }
      CHECK(residual <= budget.direction * output_energy);
    }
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
  PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, 2);
  REQUIRE(codec.prepare_budget_encode_batch({source.input(), zero.input()}, budget, nullptr, nullptr) == 1);
  CHECK_THROWS_AS(codec.encode_prepared(1), std::logic_error);
  std::optional<compression::unified_window::Moments> settled;
  const auto encoded = codec.encode_prepared(0, &settled);
  REQUIRE_FALSE(settled);
  REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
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
  REQUIRE(encoded_zero.meta.representation == compqsim::compression::Representation::kZero);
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

// Masked (on-demand) submission: the externally provided slot participates
// in scans, nomination statistics and whole-window certification through
// its preview moments, but no Generic packet is submitted for it, no
// outcome is fabricated for it, and the cursor skips it explicitly.
TEST_CASE("masked budget preparation submits only generic slots",
          "[hip][codec][native][masked]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 16;
  const auto layout = WorkspaceLayout::kAoS;
  CodecBuffer source(n, layout), other(n, layout), decoded(n, layout);
  std::vector<C> values(n), other_values(n);
  for (std::size_t i = 0; i < n; ++i) {
    values[i] = C(float(int(i % 9) - 4) / 64, float(int(i % 7) - 3) / 128);
    other_values[i] = C(float(int(i % 5) - 2) / 32, float(int(i % 3) - 1) / 64);
  }
  source.upload(values, context.stream());
  other.upload(other_values, context.stream());
  decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());

  backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;
  double other_energy = 0;
  for (const auto& v : other_values) other_energy += std::norm(v);
  compression::unified_window::Moments other_moments;
  other_moments.n = other_energy;
  other_moments.q = other_energy;
  budget.submit_mask = {1, 0};
  budget.external = {{}, other_moments};
  PlanarCodec codec(n, context.stream(), layout,
                    compqsim::compression::Representation::kQuantized, 2);
  // Exactly one stream submitted although both blocks are nonzero.
  REQUIRE(codec.prepare_budget_encode_batch(
              {source.input(), other.input()}, budget, nullptr, nullptr) == 1);
  // No fabricated Generic outcome for the external slot.
  CHECK_FALSE(codec.prepared_outcome(1, true).has_value());
  CHECK_THROWS_AS(codec.encode_prepared(1), std::logic_error);
  const auto encoded = codec.encode_prepared(0, nullptr);
  REQUIRE(encoded.meta.representation ==
          compqsim::compression::Representation::kQuantized);
  codec.skip_prepared(1);
  DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
  REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                         hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
  REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
  codec.decode(encoded.meta, packet.pointer, decoded.view());
  const auto actual = decoded.read(context.stream());
  double energy = 0, residual = 0;
  for (std::size_t i = 0; i < n; ++i) {
    energy += std::norm(std::complex<double>(values[i]));
    residual += std::norm(std::complex<double>(actual[i]) -
                          std::complex<double>(values[i]));
  }
  CHECK(residual > 0.0);
  CHECK(residual <= budget.direction * (energy + other_energy) * 2);
}

TEST_CASE("masked budget preparation validates mask and external moments",
          "[hip][codec][native][masked]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 12;
  const auto layout = WorkspaceLayout::kAoS;
  CodecBuffer source(n, layout), other(n, layout);
  std::vector<C> values(n), other_values(n);
  for (std::size_t i = 0; i < n; ++i) {
    values[i] = C(float(int(i % 9) - 4) / 64, float(int(i % 7) - 3) / 128);
    other_values[i] = C(float(int(i % 5) - 2) / 32, 0.f);
  }
  source.upload(values, context.stream());
  other.upload(other_values, context.stream());
  PlanarCodec codec(n, context.stream(), layout,
                    compqsim::compression::Representation::kQuantized, 2);
  backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;
  const compression::unified_window::Moments moments;
  // Short mask: missing slots must not silently become external.
  budget.submit_mask = {1};
  budget.external = {moments, moments};
  CHECK_THROWS_AS(codec.prepare_budget_encode_batch(
                      {source.input(), other.input()}, budget, nullptr, nullptr),
                  std::invalid_argument);
  // Short external vector: missing previews must not default to zero.
  budget.submit_mask = {1, 0};
  budget.external = {moments};
  CHECK_THROWS_AS(codec.prepare_budget_encode_batch(
                      {source.input(), other.input()}, budget, nullptr, nullptr),
                  std::invalid_argument);
}

TEST_CASE("masked budget certification merges lossy external preview moments",
          "[hip][codec][native][masked]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 16;
  const auto layout = WorkspaceLayout::kAoS;
  for (const bool excessive : {true, false}) {
    CAPTURE(excessive);
    CodecBuffer source(n, layout), other(n, layout);
    std::vector<C> values(n), other_values(n);
    for (std::size_t i = 0; i < n; ++i) {
      values[i] = C(float(int(i % 9) - 4) / 64, float(int(i % 7) - 3) / 128);
      other_values[i] = C(float(int(i % 5) - 2) / 32, float(int(i % 3) - 1) / 64);
    }
    source.upload(values, context.stream());
    other.upload(other_values, context.stream());
    double other_energy = 0;
    for (const auto& v : other_values) other_energy += std::norm(v);
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    compression::unified_window::Moments external;
    external.n = other_energy;
    external.q = other_energy;
    // A lossless-looking external preview would let the coded attempt
    // certify; a lossy one beyond the window allowance must not.
    external.error = excessive ? 0.5L * other_energy : 0.0001L * other_energy;
    budget.submit_mask = {1, 0};
    budget.external = {{}, external};
    PlanarCodec codec(n, context.stream(), layout,
                      compqsim::compression::Representation::kQuantized, 2);
    const std::size_t streams = codec.prepare_budget_encode_batch(
        {source.input(), other.input()}, budget, nullptr, nullptr);
    if (excessive) {
      // All coded attempts fail whole-window certification: exact fallback
      // submits nothing (the external slot is never counted as zero-error).
      CHECK(streams == 0);
      std::vector<std::size_t> sizes;
      (void)codec.inspect_budget_packet_bytes({source.input(), other.input()}, sizes);
      const auto outcome = codec.prepared_outcome(0, true);
      REQUIRE(outcome.has_value());
      CHECK(outcome->meta.representation ==
            compqsim::compression::Representation::kRaw);
      CHECK_FALSE(codec.prepared_outcome(1, true).has_value());
      const auto encoded = codec.encode_prepared(0, nullptr);
      CHECK(encoded.meta.representation ==
            compqsim::compression::Representation::kRaw);
      CHECK(encoded.quality.moments.e == 0.0);
      codec.skip_prepared(1);
    } else {
      REQUIRE(streams == 1);
      const auto encoded = codec.encode_prepared(0, nullptr);
      CHECK(encoded.meta.representation ==
            compqsim::compression::Representation::kQuantized);
      codec.skip_prepared(1);
    }
  }
}

TEST_CASE("masked multichunk SoA preparation submits only masked logical blocks",
          "[hip][codec][native][masked][geometry]") {
  test::HipContext context;
  constexpr std::size_t n = 1u << 17;
  const auto layout = WorkspaceLayout::kSoA;
  CodecBuffer first(n, layout), middle(n, layout), last(n, layout), decoded(n, layout);
  std::vector<C> first_values(n), middle_values(n), last_values(n);
  for (std::size_t i = 0; i < n; ++i) {
    first_values[i] = C(float(int(i % 9) - 4) / 64, float(int(i % 7) - 3) / 128);
    middle_values[i] = C(float(int(i % 5) - 2) / 32, float(int(i % 3) - 1) / 64);
    last_values[i] = C(float(int(i % 11) - 5) / 64, float(int(i % 6) - 2) / 128);
  }
  first.upload(first_values, context.stream());
  middle.upload(middle_values, context.stream());
  last.upload(last_values, context.stream());
  decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
  double middle_energy = 0, last_energy = 0;
  for (const auto& v : middle_values) middle_energy += std::norm(v);
  for (const auto& v : last_values) last_energy += std::norm(v);
  backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;
  compression::unified_window::Moments external;
  external.n = middle_energy;
  external.q = middle_energy;
  budget.submit_mask = {1, 0, 1};
  budget.external = {{}, external, {}};
  PlanarCodec codec(n, context.stream(), layout,
                    compqsim::compression::Representation::kQuantized, 3);
  // Two submitted logical blocks x two 2^16 substreams; the external
  // middle block maps to no substreams at all.
  REQUIRE(codec.prepare_budget_encode_batch(
              {first.input(), middle.input(), last.input()}, budget, nullptr, nullptr) == 4);
  CHECK_FALSE(codec.prepared_outcome(1, true).has_value());
  const auto encoded_first = codec.encode_prepared(0, nullptr);
  REQUIRE(encoded_first.meta.representation ==
          compqsim::compression::Representation::kQuantized);
  codec.skip_prepared(1);
  const auto encoded_last = codec.encode_prepared(2, nullptr);
  REQUIRE(encoded_last.meta.representation ==
          compqsim::compression::Representation::kQuantized);
  DeviceTestBuffer<std::byte> packet(encoded_last.meta.payload_len);
  REQUIRE(hipMemcpyAsync(packet.pointer, encoded_last.device_payload, packet.count,
                         hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
  REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
  codec.decode(encoded_last.meta, packet.pointer, decoded.view());
  const auto actual = decoded.read(context.stream());
  double residual = 0;
  for (std::size_t i = 0; i < n; ++i)
    residual += std::norm(std::complex<double>(actual[i]) -
                          std::complex<double>(last_values[i]));
  CHECK(residual > 0.0);
  CHECK(residual <= budget.direction * (last_energy + middle_energy) * 4);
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

TEST_CASE("native preview generalizes to whole-chunk small packets", "[hip][codec][native]") {
  // The encoder preview (used for certified quality at b=12-15) must exist
  // at every whole-16KiB-chunk packet length, with the dither grid active,
  // and stay bitwise identical to the decoder output. A partial final
  // chunk keeps rejecting previews and round-trips without one.
  test::HipContext context;
  constexpr float bound = 0.01f;
  for (const std::size_t values : {std::size_t{4096}, std::size_t{8192},
                                   std::size_t{65536}}) {
    CAPTURE(values);
    backend::hip::native_codec::BatchCodecF32 codec(
        values, 1, context.stream(), backend::hip::native_codec::EncodeOptions{true, true});
    DeviceTestBuffer<float> input(values), preview(values), decoded(values);
    DeviceTestBuffer<std::byte> packets(
        backend::hip::native_codec::BatchCodecF32::packet_capacity(values));
    std::vector<float> host(values);
    for (std::size_t i = 0; i < values; ++i)
      host[i] = float(int(i % 9) - 4) / 64.f + float(int(i % 7) - 3) / 128.f;
    input.upload(host, context.stream());
    codec.submit_compression(input.pointer, packets.pointer, 1, bound, preview.pointer, true);
    std::size_t lengths[1] = {};
    codec.finish_compression(lengths);
    REQUIRE(lengths[0] > 0);
    const auto packet = packets.read(context.stream());
    REQUIRE(packet.size() >= 4);
    std::uint32_t header0 = 0;
    std::memcpy(&header0, packet.data(), sizeof(header0));
    CHECK(header0 >> 31);  // dither-grid (shifted) header is active
    codec.submit_decompression(packets.pointer, lengths, decoded.pointer, 1, bound);
    codec.finish_decompression();
    const auto preview_host = preview.read(context.stream());
    const auto decoded_host = decoded.read(context.stream());
    REQUIRE(std::memcmp(preview_host.data(), decoded_host.data(),
                        values * sizeof(float)) == 0);
    double max_error = 0.0;
    for (std::size_t i = 0; i < values; ++i)
      max_error = std::max(max_error, std::abs(double(decoded_host[i]) - host[i]));
    CHECK(max_error <= 2 * bound);
  }
  {
    constexpr std::size_t values = 2048;  // one partial 8 KiB chunk
    backend::hip::native_codec::BatchCodecF32 codec(
        values, 1, context.stream(), backend::hip::native_codec::EncodeOptions{true, true});
    DeviceTestBuffer<float> input(values), preview(values), decoded(values);
    DeviceTestBuffer<std::byte> packets(
        backend::hip::native_codec::BatchCodecF32::packet_capacity(values));
    input.upload(std::vector<float>(values, 0.25f), context.stream());
    CHECK_THROWS_AS(codec.submit_compression(input.pointer, packets.pointer, 1, bound,
                                             preview.pointer, true),
                    std::invalid_argument);
    std::size_t lengths[1] = {};
    codec.submit_compression(input.pointer, packets.pointer, 1, bound);
    codec.finish_compression(lengths);
    REQUIRE(lengths[0] > 0);
    codec.submit_decompression(packets.pointer, lengths, decoded.pointer, 1, bound);
    codec.finish_decompression();
    const auto decoded_host = decoded.read(context.stream());
    double max_error = 0.0;
    for (const float v : decoded_host) max_error = std::max(max_error, std::abs(double(v) - 0.25));
    CHECK(max_error <= 2 * bound);
  }
  // Planar route at b=12: the certified packet must carry the shifted
  // dither header (previously only the full 2^16 geometry did).
  {
    constexpr std::size_t n = 1u << 12;
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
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
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 2);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr) == 1);
    const auto encoded = codec.encode_prepared(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
    REQUIRE(encoded.meta.payload_len > 4);
    DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
    REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                           hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
    REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
    const auto bytes = packet.read(context.stream());
    std::uint32_t header0 = 0;
    std::memcpy(&header0, bytes.data(), sizeof(header0));
    CHECK(header0 >> 31);
    codec.decode(encoded.meta, packet.pointer, decoded.view());
    const auto actual = decoded.read(context.stream());
    double residual = 0.0, output_energy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      residual += std::norm(std::complex<double>(actual[i]) -
                            std::complex<double>(values[i]));
      output_energy += std::norm(std::complex<double>(actual[i]));
    }
    CHECK(residual <= budget.direction * output_energy);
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
      REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kRaw);
      CHECK(encoded.stats.native_compress_calls == 0);
      CHECK((encoded.quality.moments.nonfinite != 0) == nonfinite);
      codec.decode(encoded.meta, encoded.device_payload, decoded.view());
      check_bits(decoded.read(stream), values);
    }
    const std::vector<C> zeros(n);
    source.upload(zeros, stream);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, {}, nullptr, nullptr) == 0);
    const auto zero = codec.encode_prepared(0);
    REQUIRE(zero.meta.representation == compqsim::compression::Representation::kZero);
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

TEST_CASE("split-stream batched codec packs and reloads one b>=22 block",
          "[hip][codec][native][geometry][batched]") {
  // One logical block wider than a 32-stream window (b=22: 64 subpackets,
  // b=23: 128) is prepared and reloaded in consecutive windows; the
  // returned stream counts cover every subpacket, the whole-block quality
  // aggregates across windows, and the batched reload is bitwise the
  // scalar directory decode. The serial width-0 path returns 1 on encode
  // and 0 on reload, so these counts pin the batched path really ran.
  test::HipContext context;
  for (const std::uint32_t b : {22u, 23u}) {
    const std::size_t n = std::size_t{1} << b;
    const std::size_t chunks = n >> 16;
    for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
      CAPTURE(b, int(layout));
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
      PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, 1);
      REQUIRE(codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr) ==
              chunks);
      std::optional<compression::unified_window::Moments> settled;
      const auto encoded = codec.encode_prepared(0, &settled);
      REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
      REQUIRE(encoded.meta.amplitude_count == n);
      REQUIRE(encoded.meta.payload_len > compression::native_directory_bytes(n));
      REQUIRE(encoded.meta.payload_len < n * sizeof(C));
      REQUIRE(settled);
      CHECK(settled->valid);
      DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
      REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                             hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
      REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
      const backend::hip::NativeDecodeItem item{&encoded.meta, packet.pointer,
                                                decoded.view()};
      REQUIRE(codec.decode_native_batch({item}) == chunks);
      const auto actual = decoded.read(context.stream());
      double residual = 0.0, output_energy = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        residual += std::norm(std::complex<double>(actual[i]) -
                              std::complex<double>(values[i]));
        output_energy += std::norm(std::complex<double>(actual[i]));
      }
      CHECK(residual <= budget.direction * output_energy);
      CodecBuffer scalar_decoded(n, layout);
      scalar_decoded.upload(std::vector<C>(n, C(-3.25f, 7.5f)), context.stream());
      codec.decode(encoded.meta, packet.pointer, scalar_decoded.view());
      check_bits(actual, scalar_decoded.read(context.stream()));
    }
  }
}

TEST_CASE("split-stream reload rejects a corrupt later window before publishing",
          "[hip][codec][native][geometry][batched]") {
  // A packet corrupted in the last subpacket (second window at b=22) must
  // fail the whole reload without writing the sentinel output, matching
  // the single-window guard's no-publish-on-error property.
  test::HipContext context;
  constexpr std::size_t n = std::size_t{1} << 22;
  constexpr std::size_t chunks = n >> 16;
  const auto layout = WorkspaceLayout::kAoS;
  CodecBuffer source(n, layout), decoded(n, layout);
  std::vector<C> values(n);
  for (std::size_t i = 0; i < n; ++i)
    values[i] = C(float(int(i % 13) - 6) / 64, float(int(i % 9) - 4) / 128);
  source.upload(values, context.stream());
  const std::vector<C> sentinel(n, C(-17.5f, .23f));
  decoded.upload(sentinel, context.stream());
  backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;
  PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, 1);
  REQUIRE(codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr) ==
          chunks);
  const auto encoded = codec.encode_prepared(0, nullptr);
  REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
  DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
  REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                         hipMemcpyDeviceToDevice, context.stream()) == hipSuccess);
  REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
  auto bytes = packet.read(context.stream());
  const auto read_u32 = [&bytes](std::size_t at) {
    return std::uint32_t(bytes[at]) | (std::uint32_t(bytes[at + 1]) << 8) |
           (std::uint32_t(bytes[at + 2]) << 16) | (std::uint32_t(bytes[at + 3]) << 24);
  };
  const std::size_t last_entry = compression::kNativeChunkCountBytes +
      (chunks - 1) * compression::kNativeChunkDirectoryEntryBytes;
  const std::size_t last_offset = read_u32(last_entry);
  REQUIRE(last_offset + 8 < bytes.size());
  bytes[last_offset + 8] ^= std::byte{1};
  packet.upload(bytes, context.stream());
  const backend::hip::NativeDecodeItem item{&encoded.meta, packet.pointer,
                                            decoded.view()};
  CHECK_THROWS_AS(codec.decode_native_batch({item}), std::invalid_argument);
  check_bits(decoded.read(context.stream()), sentinel);
  bytes[last_offset + 8] ^= std::byte{1};

  // Payload-only corruption in the last subpacket (second reload window):
  // keep the subpacket header and every length intact, flip the first
  // payload byte of its first chunk. Header prevalidation cannot see
  // this; the reload must fail before the first window is published, so
  // the whole sentinel buffer survives.
  constexpr std::size_t subpacket_chunks = (1u << 16) * sizeof(C) / 16384;
  const std::size_t payload_start = last_offset + 16 + 2 * subpacket_chunks;
  REQUIRE(payload_start < bytes.size());
  bytes[payload_start] ^= std::byte{1};
  packet.upload(bytes, context.stream());
  CHECK_THROWS_AS(codec.decode_native_batch({item}), std::runtime_error);
  check_bits(decoded.read(context.stream()), sentinel);
  bytes[payload_start] ^= std::byte{1};
  packet.upload(bytes, context.stream());
  REQUIRE(codec.decode_native_batch({item}) == chunks);
  const auto restored = decoded.read(context.stream());
  double residual = 0.0, output_energy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    residual += std::norm(std::complex<double>(restored[i]) -
                          std::complex<double>(values[i]));
    output_energy += std::norm(std::complex<double>(restored[i]));
  }
  CHECK(residual <= budget.direction * output_energy);

  // The SoA route publishes by unpacking each window after its reload;
  // the same payload corruption must also leave its buffer untouched.
  {
    CodecBuffer soa_decoded(n, WorkspaceLayout::kSoA);
    soa_decoded.upload(sentinel, context.stream());
    PlanarCodec soa_codec(n, context.stream(), WorkspaceLayout::kSoA,
                          compqsim::compression::Representation::kQuantized, 1);
    const backend::hip::NativeDecodeItem soa_item{&encoded.meta, packet.pointer,
                                                  soa_decoded.view()};
    bytes[payload_start] ^= std::byte{1};
    packet.upload(bytes, context.stream());
    CHECK_THROWS_AS(soa_codec.decode_native_batch({soa_item}), std::runtime_error);
    check_bits(soa_decoded.read(context.stream()), sentinel);
    bytes[payload_start] ^= std::byte{1};
    packet.upload(bytes, context.stream());
    REQUIRE(soa_codec.decode_native_batch({soa_item}) == chunks);
    const auto soa_actual = soa_decoded.read(context.stream());
    residual = 0.0;
    output_energy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      residual += std::norm(std::complex<double>(soa_actual[i]) -
                            std::complex<double>(values[i]));
      output_energy += std::norm(std::complex<double>(soa_actual[i]));
    }
    CHECK(residual <= budget.direction * output_energy);
  }
}

TEST_CASE("prepared preview matches actual writeback representation", "[hip][codec][native]") {
  // The certified preview quality of a prepared block must describe the
  // packet that encode_prepared actually writes: when the native packet
  // is not shorter than Raw, writeback flips to Raw with exact moments,
  // and a preview-based precheck would certify the wrong moments.
  test::HipContext context;
  constexpr std::size_t n = 4096;
  bool saw_native = false, saw_raw = false;
  for (std::uint32_t seed = 1; seed <= 8; ++seed) {
    CAPTURE(seed);
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<C> values(n);
    for (auto& v : values) v = C(uniform(rng), uniform(rng));
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 2);
    (void)codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr);
    std::vector<std::size_t> quote_sizes;
    (void)codec.inspect_budget_packet_bytes({source.input()}, quote_sizes);
    const auto outcome = codec.prepared_outcome(0, true);
    REQUIRE(outcome.has_value());
    REQUIRE(outcome->quality.has_value());
    const auto encoded = codec.encode_prepared(0, nullptr);
    if (encoded.meta.representation == compqsim::compression::Representation::kRaw) saw_raw = true;
    if (encoded.meta.representation == compqsim::compression::Representation::kQuantized) saw_native = true;
    CHECK(outcome->meta.representation == encoded.meta.representation);
    CHECK(outcome->wire_bytes ==
          compression::envelope_header_size(encoded.meta) + encoded.meta.payload_len);
    REQUIRE(quote_sizes.size() == 1);
    CHECK(quote_sizes[0] == outcome->wire_bytes);
    CHECK(outcome->quality->moments.n == encoded.quality.moments.n);
    CHECK(outcome->quality->moments.o == encoded.quality.moments.o);
    CHECK(outcome->quality->moments.d_re == encoded.quality.moments.d_re);
    CHECK(outcome->quality->moments.d_im == encoded.quality.moments.d_im);
    CHECK(outcome->quality->moments.e == encoded.quality.moments.e);
    CHECK(outcome->quality->moments.nonfinite == encoded.quality.moments.nonfinite);
    if (encoded.meta.representation == compqsim::compression::Representation::kRaw) {
      codec.decode(encoded.meta, encoded.device_payload, decoded.view());
      check_bits(decoded.read(context.stream()), values);
    }
  }
  CHECK(saw_native);
  // A tiny direction cannot be certified: preparation falls back to the
  // exact path, whose slots carry no preview at all. Mixed-window
  // prechecks must still obtain their (exact) moments somehow instead of
  // revoking every structure candidate in the window.
  {
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<C> values(n);
    for (auto& v : values) v = C(uniform(rng), uniform(rng));
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 1e-12;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 1e-12L;
    budget.affine_slope = 2e-12L;
    budget.stage_gain_cap = 1e-12L;
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 2);
    (void)codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr);
    std::vector<std::size_t> quote_sizes;
    (void)codec.inspect_budget_packet_bytes({source.input()}, quote_sizes);
    const auto outcome = codec.prepared_outcome(0, true);
    REQUIRE(outcome.has_value());
    REQUIRE(outcome->quality.has_value());
    const auto encoded = codec.encode_prepared(0, nullptr);
    CHECK(outcome->meta.representation == encoded.meta.representation);
    CHECK(outcome->quality->moments.e == encoded.quality.moments.e);
    CHECK(outcome->quality->moments.n == encoded.quality.moments.n);
    if (encoded.meta.representation == compqsim::compression::Representation::kRaw) {
      codec.decode(encoded.meta, encoded.device_payload, decoded.view());
      check_bits(decoded.read(context.stream()), values);
    }
  }
  // Nonfinite input: Raw outcome carrying the exact (nonfinite) moments.
  {
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
    const std::vector<C> values(n, C(0.f, std::numeric_limits<float>::infinity()));
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 2);
    (void)codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr);
    std::vector<std::size_t> quote_sizes;
    (void)codec.inspect_budget_packet_bytes({source.input()}, quote_sizes);
    const auto outcome = codec.prepared_outcome(0, true);
    REQUIRE(outcome.has_value());
    REQUIRE(outcome->quality.has_value());
    CHECK(outcome->meta.representation == compqsim::compression::Representation::kRaw);
    const auto encoded = codec.encode_prepared(0, nullptr);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kRaw);
    CHECK(outcome->quality->moments.nonfinite == encoded.quality.moments.nonfinite);
    CHECK(outcome->quality->moments.nonfinite > 0);
    saw_raw = true;
    codec.decode(encoded.meta, encoded.device_payload, decoded.view());
    check_bits(decoded.read(context.stream()), values);
  }
  // Zero block: Zero outcome with zero moments and envelope-only wire size.
  {
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
    const std::vector<C> values(n);
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 2);
    (void)codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr);
    std::vector<std::size_t> quote_sizes;
    (void)codec.inspect_budget_packet_bytes({source.input()}, quote_sizes);
    const auto outcome = codec.prepared_outcome(0, true);
    REQUIRE(outcome.has_value());
    REQUIRE(outcome->quality.has_value());
    CHECK(outcome->meta.representation == compqsim::compression::Representation::kZero);
    CHECK(outcome->quality->moments.n == 0);
    CHECK(outcome->quality->moments.e == 0);
    const auto encoded = codec.encode_prepared(0, nullptr);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kZero);
    codec.decode(encoded.meta, nullptr, decoded.view());
    check_bits(decoded.read(context.stream()), values);
  }
  CHECK(saw_raw);
}

TEST_CASE("batched prepared quotes select the worker by logical block index",
          "[hip][codec][native][batched]") {
  // b=12 with width two puts one packet in each worker, so both blocks
  // carry packet_index 0. The second block's quote must come from worker
  // one; reading worker zero's length would quote the first packet for
  // both blocks and disagree with the committed writeback.
  test::HipContext context;
  constexpr std::size_t n = 1u << 12;
  const auto stream = context.stream();
  for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
    CAPTURE(int(layout));
    CodecBuffer first(n, layout), second(n, layout);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<C> values0(n), values1(n);
    for (auto& v : values0) v = C(uniform(rng), uniform(rng));
    for (std::size_t i = 0; i < n; ++i)
      values1[i] = C(float(int(i % 11) - 5) / 64, float(int(i % 7) - 3) / 128);
    first.upload(values0, stream);
    second.upload(values1, stream);
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    PlanarCodec codec(n, stream, layout, compqsim::compression::Representation::kQuantized, 2);
    REQUIRE(codec.prepare_budget_encode_batch({first.input(), second.input()}, budget,
                                              nullptr, nullptr) == 2);
    std::vector<std::size_t> quote_sizes;
    const auto quoted = codec.inspect_budget_packet_bytes(
        {first.input(), second.input()}, quote_sizes);
    REQUIRE(quote_sizes.size() == 2);
    const auto outcome0 = codec.prepared_outcome(0, true);
    const auto outcome1 = codec.prepared_outcome(1, true);
    REQUIRE(outcome0.has_value());
    REQUIRE(outcome1.has_value());
    REQUIRE(outcome0->meta.representation == compqsim::compression::Representation::kQuantized);
    REQUIRE(outcome1->meta.representation == compqsim::compression::Representation::kQuantized);
    const auto encoded0 = codec.encode_prepared(0, nullptr);
    const auto encoded1 = codec.encode_prepared(1, nullptr);
    REQUIRE(encoded0.meta.representation == compqsim::compression::Representation::kQuantized);
    REQUIRE(encoded1.meta.representation == compqsim::compression::Representation::kQuantized);
    REQUIRE(encoded0.meta.payload_len != encoded1.meta.payload_len);
    const auto wire = [](const auto& result) {
      return compression::envelope_header_size(result.meta) + result.meta.payload_len;
    };
    CHECK(outcome0->meta.payload_len == encoded0.meta.payload_len);
    CHECK(outcome1->meta.payload_len == encoded1.meta.payload_len);
    CHECK(outcome0->wire_bytes == wire(encoded0));
    CHECK(outcome1->wire_bytes == wire(encoded1));
    CHECK(quote_sizes[0] == wire(encoded0));
    CHECK(quote_sizes[1] == wire(encoded1));
    CHECK(quoted == wire(encoded0) + wire(encoded1));
  }
}

TEST_CASE("batched encode scan does not misclassify pure imaginary blocks as zero",
          "[hip][codec][native][geometry][batched]") {
  // Every amplitude is bitwise +0 real and nonzero imaginary. At b=21
  // (one 65536-amplitude scan tile) and b=22 (131072) the packed 16-bit
  // imaginary counter of the batched scan wrapped to zero, so the block
  // was committed as a Zero packet and fidelity acceptance failed.
  test::HipContext context;
  for (const std::uint32_t b : {21u, 22u}) {
    const std::size_t n = std::size_t{1} << b;
    for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA}) {
      CAPTURE(b, int(layout));
      CodecBuffer source(n, layout), decoded(n, layout);
      std::vector<C> values(n);
      for (std::size_t i = 0; i < n; ++i)
        values[i] = C(0.0f, 0.125f * float(1 + (i % 7)));
      source.upload(values, context.stream());
      decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
      // Width one exercises the batched scan; an empty budget keeps the
      // exact Raw fallback so the round trip must be bitwise.
      PlanarCodec codec(n, context.stream(), layout, compqsim::compression::Representation::kQuantized, 1);
      REQUIRE(codec.prepare_budget_encode_batch({source.input()}, {}, nullptr, nullptr) == 0);
      const auto encoded = codec.encode_prepared(0);
      REQUIRE(encoded.meta.representation != compqsim::compression::Representation::kZero);
      REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kRaw);
      codec.decode(encoded.meta, encoded.device_payload, decoded.view());
      check_bits(decoded.read(context.stream()), values);
    }
  }
  // Purely real nonzero input pins the real lane on the same b=21 tile.
  {
    constexpr std::size_t n = std::size_t{1} << 21;
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
    std::vector<C> values(n);
    for (std::size_t i = 0; i < n; ++i)
      values[i] = C(0.125f * float(1 + (i % 7)), 0.0f);
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 1);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, {}, nullptr, nullptr) == 0);
    const auto encoded = codec.encode_prepared(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kRaw);
    codec.decode(encoded.meta, encoded.device_payload, decoded.view());
    check_bits(decoded.read(context.stream()), values);
  }
  // All-imaginary-nonfinite input pins the invalid counters on the same
  // path: it must stay Raw, never Zero or Native.
  {
    constexpr std::size_t n = std::size_t{1} << 21;
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
    const std::vector<C> values(
        n, C(0.0f, std::numeric_limits<float>::infinity()));
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 1);
    REQUIRE(codec.prepare_budget_encode_batch({source.input()}, {}, nullptr, nullptr) == 0);
    const auto encoded = codec.encode_prepared(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kRaw);
    codec.decode(encoded.meta, encoded.device_payload, decoded.view());
    check_bits(decoded.read(context.stream()), values);
  }
  // A certified budget on the same pure imaginary input must produce a
  // decodable packet (Native or the exact fallback), never Zero.
  {
    constexpr std::size_t n = std::size_t{1} << 21;
    CodecBuffer source(n, WorkspaceLayout::kAoS), decoded(n, WorkspaceLayout::kAoS);
    std::vector<C> values(n);
    for (std::size_t i = 0; i < n; ++i)
      values[i] = C(0.0f, 0.125f * float(1 + (i % 7)));
    source.upload(values, context.stream());
    decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), context.stream());
    backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    PlanarCodec codec(n, context.stream(), WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 1);
    codec.prepare_budget_encode_batch({source.input()}, budget, nullptr, nullptr);
    const auto encoded = codec.encode_prepared(0);
    REQUIRE(encoded.meta.representation != compqsim::compression::Representation::kZero);
    DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
    if (encoded.meta.payload_len) {
      REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload,
                             encoded.meta.payload_len, hipMemcpyDeviceToDevice,
                             context.stream()) == hipSuccess);
      REQUIRE(hipStreamSynchronize(context.stream()) == hipSuccess);
    }
    codec.decode(encoded.meta, encoded.meta.payload_len ? packet.pointer : nullptr,
                 decoded.view());
    const auto actual = decoded.read(context.stream());
    double residual = 0.0, output_energy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      residual += std::norm(std::complex<double>(actual[i]) -
                            std::complex<double>(values[i]));
      output_energy += std::norm(std::complex<double>(actual[i]));
    }
    CHECK(residual <= budget.direction * output_energy);
  }
}

TEST_CASE("quantized dither keys replay byte-identically across codec instances",
          "[hip][codec][native][replay]") {
  test::HipContext context;
  const auto stream = context.stream();
  backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;

  const auto make_values = [](std::size_t n) {
    std::vector<C> values(n);
    for (std::size_t i = 0; i < n; ++i)
      values[i] = C(float(int(i % 13) - 6) / 32, float(int(i % 5) - 2) / 64);
    return values;
  };
  const auto read_u32 = [](const std::vector<std::byte>& bytes, std::size_t offset) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
  };
  // Independently computed splitmix64 sequence for the Quantized replay domain
  // (positions 1..8), pinned so code generator/domain changes are visible.
  constexpr std::uint32_t kQuantizedKeys[8] = {
      1107679298u, 1014026556u, 4377910u, 1163995113u,
      237902390u, 1792506576u, 1716280767u, 1373306759u};
  struct EncodedBatch {
    std::vector<compression::BlockMeta> metas;
    std::vector<std::vector<std::byte>> packets;
  };
  const auto encode_batch = [&](std::size_t n, std::size_t width, bool replay,
                                const std::vector<C>& values, std::size_t batch_count) {
    PlanarCodec codec(n, stream, WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, width, replay);
    std::vector<std::unique_ptr<CodecBuffer>> sources;
    sources.reserve(batch_count);
    std::vector<backend::hip::ConstComplexView> views;
    for (std::size_t i = 0; i < batch_count; ++i) {
      sources.push_back(std::make_unique<CodecBuffer>(n, WorkspaceLayout::kAoS));
      sources.back()->upload(values, stream);
      views.push_back(sources.back()->input());
    }
    EncodedBatch out;
    const std::size_t expected_streams =
        batch_count * std::max<std::size_t>(1, n >> 16);
    REQUIRE(codec.prepare_budget_encode_batch(views, budget, nullptr, nullptr) ==
            expected_streams);
    for (std::size_t i = 0; i < batch_count; ++i) {
      const auto encoded = codec.encode_prepared(i);
      REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
      DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
      REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                             hipMemcpyDeviceToDevice, stream) == hipSuccess);
      REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
      out.metas.push_back(encoded.meta);
      out.packets.push_back(packet.read(stream));
    }
    return out;
  };

  // n=4096, batch width 2: both workers encode identical nonzero inputs.
  // The single per-Impl replay cursor must feed worker 0 then worker 1.
  constexpr std::size_t n = 4096;
  const auto values = make_values(n);
  const auto first = encode_batch(n, 2, true, values, 2);
  REQUIRE(first.packets.size() == 2);
  for (std::size_t p = 0; p < 2; ++p) {
    const auto& bytes = first.packets[p];
    REQUIRE(bytes.size() >= 16);
    CHECK((read_u32(bytes, 0) >> 31) != 0);  // shifted dither header active
    CHECK(read_u32(bytes, 4) == kQuantizedKeys[2 * p]);
    CHECK((read_u32(bytes, 12) & 0x7fffffffu) == kQuantizedKeys[2 * p + 1]);
  }
  // Cross-worker keys differ despite identical inputs.
  CHECK(read_u32(first.packets[0], 4) != read_u32(first.packets[1], 4));

  // Cross-instance replay is byte-identical and decodes within budget.
  const auto second = encode_batch(n, 2, true, values, 2);
  REQUIRE(second.packets.size() == 2);
  CHECK(first.packets[0] == second.packets[0]);
  CHECK(first.packets[1] == second.packets[1]);
  const auto decode_packets = [&](const EncodedBatch& batch) {
    PlanarCodec decoder(n, stream, WorkspaceLayout::kAoS,
                        compqsim::compression::Representation::kQuantized, 2, true);
    for (std::size_t p = 0; p < batch.packets.size(); ++p) {
      DeviceTestBuffer<std::byte> packet(batch.packets[p].size());
      packet.upload(batch.packets[p], stream);
      CodecBuffer decoded(n, WorkspaceLayout::kAoS);
      decoded.upload(std::vector<C>(n, C(-17.5f, .23f)), stream);
      decoder.decode(batch.metas[p], packet.pointer, decoded.view());
      const auto actual = decoded.read(stream);
      double residual = 0.0, energy = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        residual +=
            std::norm(std::complex<double>(actual[i]) - std::complex<double>(values[i]));
        energy += std::norm(std::complex<double>(actual[i]));
      }
      CHECK(residual <= budget.direction * energy);
    }
  };
  decode_packets(first);

  // Two consecutive batches on one codec must continue the replay sequence
  // across batch boundaries and stay byte-reproducible across instances.
  const auto run_consecutive = [&]() {
    PlanarCodec codec(n, stream, WorkspaceLayout::kAoS,
                      compqsim::compression::Representation::kQuantized, 2, true);
    CodecBuffer source(n, WorkspaceLayout::kAoS);
    source.upload(values, stream);
    std::vector<EncodedBatch> rounds;
    for (int round = 0; round < 2; ++round) {
      REQUIRE(codec.prepare_budget_encode_batch({source.input(), source.input()}, budget,
                                                nullptr, nullptr) == 2);
      EncodedBatch out;
      for (std::size_t i = 0; i < 2; ++i) {
        const auto encoded = codec.encode_prepared(i);
        REQUIRE(encoded.meta.representation ==
                compqsim::compression::Representation::kQuantized);
        DeviceTestBuffer<std::byte> packet(encoded.meta.payload_len);
        REQUIRE(hipMemcpyAsync(packet.pointer, encoded.device_payload, packet.count,
                               hipMemcpyDeviceToDevice, stream) == hipSuccess);
        REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
        out.metas.push_back(encoded.meta);
        out.packets.push_back(packet.read(stream));
      }
      rounds.push_back(std::move(out));
    }
    return rounds;
  };
  const auto consecutive_a = run_consecutive();
  const auto consecutive_b = run_consecutive();
  REQUIRE(consecutive_a.size() == 2);
  REQUIRE(consecutive_b.size() == 2);
  for (std::size_t round = 0; round < 2; ++round) {
    REQUIRE(consecutive_a[round].packets.size() == 2);
    REQUIRE(consecutive_b[round].packets.size() == 2);
    for (std::size_t p = 0; p < 2; ++p) {
      const auto& bytes = consecutive_a[round].packets[p];
      REQUIRE(bytes.size() >= 16);
      CHECK(bytes == consecutive_b[round].packets[p]);
      CHECK((read_u32(bytes, 0) >> 31) != 0);
      const std::size_t key_index = 2 * (round * 2 + p);
      CHECK(read_u32(bytes, 4) == kQuantizedKeys[key_index]);
      CHECK((read_u32(bytes, 12) & 0x7fffffffu) == kQuantizedKeys[key_index + 1]);
    }
  }
  CHECK(consecutive_a[1].packets[0] != consecutive_a[0].packets[0]);

  // Entropy path still encodes valid shifted-dither packets and decodes
  // within budget; no random inequality is asserted on independent keys.
  const auto entropy_keyed = encode_batch(n, 2, false, values, 2);
  REQUIRE(entropy_keyed.packets.size() == 2);
  for (const auto& bytes : entropy_keyed.packets) {
    REQUIRE(bytes.size() >= 16);
    CHECK((read_u32(bytes, 0) >> 31) != 0);
  }
  decode_packets(entropy_keyed);

  // Control: n=1024 is below the whole-chunk preview threshold, so the
  // shifted dither header is not emitted and replay remains byte-stable.
  constexpr std::size_t small_n = 1u << 10;
  const auto small_values = make_values(small_n);
  const auto small_first = encode_batch(small_n, 2, true, small_values, 2);
  const auto small_second = encode_batch(small_n, 2, true, small_values, 2);
  REQUIRE(small_first.packets.size() == 2);
  CHECK((read_u32(small_first.packets[0], 0) >> 31) == 0);
  CHECK(small_first.packets[0] == small_second.packets[0]);
  CHECK(small_first.packets[1] == small_second.packets[1]);

  // Multi-subpacket (b=17, two 2^16 subpackets) end-to-end replay is also
  // deterministic across instances.
  constexpr std::size_t multi_n = 1u << 17;
  const auto multi_values = make_values(multi_n);
  const auto multi_first = encode_batch(multi_n, 1, true, multi_values, 1);
  const auto multi_second = encode_batch(multi_n, 1, true, multi_values, 1);
  REQUIRE(multi_first.packets.size() == 1);
  CHECK(multi_first.packets[0] == multi_second.packets[0]);
}

TEST_CASE("quantized and real replay key streams match fixed sequences",
          "[hip][codec][native][replay]") {
  using backend::hip::native_codec::detail::replay_dither_key;
  using backend::hip::native_codec::detail::replay_quantized_dither_key;
  std::uint64_t position = 0;
  constexpr std::uint32_t kQuantizedKeys[8] = {
      1107679298u, 1014026556u, 4377910u, 1163995113u,
      237902390u, 1792506576u, 1716280767u, 1373306759u};
  for (const auto expected : kQuantizedKeys) {
    CHECK(replay_quantized_dither_key(position) == expected);
  }
  position = 0;
  constexpr std::uint32_t kRealKeys[4] = {
      1063198245u, 2125112010u, 227671936u, 1667494720u};
  for (const auto expected : kRealKeys) {
    CHECK(replay_dither_key(position) == expected);
  }
  CHECK(kQuantizedKeys[0] != kRealKeys[0]);
}
