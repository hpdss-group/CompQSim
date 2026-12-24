#include "planar_codec_test_fixture.hpp"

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

