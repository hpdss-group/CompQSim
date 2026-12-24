#include "planar_codec_test_fixture.hpp"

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
