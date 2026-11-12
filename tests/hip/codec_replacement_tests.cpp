// Regression: replacing the native codec must keep the encoded-input buffer
// that CodecSession owns. The pre-fix setter installed a null buffer on every
// replacement, so the next lossy upload failed and its allocation was lost.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "backend/execution_context.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"

namespace {

using namespace compqsim;

Options context_options(const char* codec) {
  Options options;
  options.codec = codec;
  options.device_id = 0;
  return options;
}

std::vector<StateAmplitude> dense_source(std::uint64_t amplitudes) {
  std::vector<StateAmplitude> source(amplitudes, StateAmplitude(0.125f, 0.25f));
  source[0] = StateAmplitude(0.5f, -0.25f);
  return source;
}

}  // namespace

TEST_CASE("codec replacement preserves the owned encoded-input buffer",
          "[hip][codec][replacement]") {
  const StateLayout layout(12, 12);
  const std::vector<StateAmplitude> source = dense_source(layout.block_amplitudes());
  compression::BlockMeta dense_meta;
  dense_meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  dense_meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());

  // Produce a real native packet with the pcodec codec.
  compression::BlockMeta packet_meta;
  std::vector<std::byte> packet;
  {
    auto encoder = create_query_context(context_options("pcodec"), layout);
    encoder->configure_trial(1.0 / 1024, false, 1);
    encoder->upload_block(0, dense_meta,
                          reinterpret_cast<const std::byte*>(source.data()),
                          dense_meta.payload_len);
    const EncodedResult encoded = encoder->encode_block(0, layout.block_qubits);
    packet_meta = encoded.meta;
    packet.resize(encoded.length);
    encoder->persist(encoded, packet.data(), packet.size());
    encoder->synchronize();
  }
  REQUIRE(packet_meta.codec == "pcodec");
  REQUIRE(packet.size() == packet_meta.payload_len);

  auto& manager = memory::MemoryManager::instance();
  const auto ledger_before = manager.host_usage().external_bytes;
  std::vector<StateAmplitude> decoded(layout.block_amplitudes());
  std::vector<std::byte> exported;
  {
    // The decoder starts with a different codec; uploading the pcodec packet
    // forces the replacement that used to overwrite the input buffer.
    auto decoder = create_query_context(context_options("pfpl_raw"), layout);
    decoder->upload_block(0, packet_meta, packet.data(), packet.size());
    decoder->decode_block(0, packet_meta);
    decoder->read_workspace(reinterpret_cast<std::byte*>(decoded.data()),
                            layout.block_bytes());
    decoder->synchronize();
    for (std::size_t i = 0; i < decoded.size(); ++i) {
      CAPTURE(i);
      CHECK(std::isfinite(decoded[i].real()));
      CHECK(std::isfinite(decoded[i].imag()));
      CHECK(std::abs(decoded[i].real() - source[i].real()) <= 0.02f);
      CHECK(std::abs(decoded[i].imag() - source[i].imag()) <= 0.02f);
    }

    // Switch back to the configured codec and export the current workspace
    // exactly. This second replacement must also keep the input buffer.
    decoder->configure_trial(0.0, true, 1);
    const EncodedResult raw = decoder->encode_block(0, layout.block_qubits);
    REQUIRE(raw.meta.codec == compression::kCodecRaw);
    REQUIRE(raw.length == layout.block_bytes());
    exported.resize(static_cast<std::size_t>(raw.length));
    decoder->persist(raw, exported.data(), exported.size());
    decoder->synchronize();
  }
  CHECK(manager.host_usage().external_bytes == ledger_before);

  // The exact export reproduces the decoded workspace bit-for-bit after a
  // plain Raw upload; this also checks that replacement did not disturb it.
  auto raw_decoder = create_query_context(context_options("raw"), layout);
  raw_decoder->upload_block(0, dense_meta, exported.data(), exported.size());
  raw_decoder->decode_block(0, dense_meta);
  std::vector<StateAmplitude> round_trip(layout.block_amplitudes());
  raw_decoder->read_workspace(reinterpret_cast<std::byte*>(round_trip.data()),
                              layout.block_bytes());
  raw_decoder->synchronize();
  CHECK(std::memcmp(round_trip.data(), decoded.data(),
                    static_cast<std::size_t>(layout.block_bytes())) == 0);
}
