#include "planar_codec_test_fixture.hpp"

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

