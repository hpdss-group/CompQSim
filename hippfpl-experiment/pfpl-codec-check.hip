#include <hip/hip_runtime.h>
#include <hippfpl/batch_codec.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void check(hipError_t code) {
  if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Buffer {
  explicit Buffer(std::size_t size) : bytes(size) { check(hipMalloc(&data, bytes)); }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  float* floats() const { return static_cast<float*>(data); }
  void* data = nullptr;
  std::size_t bytes;
};

struct Stream {
  Stream() { check(hipStreamCreateWithFlags(&data, hipStreamNonBlocking)); }
  ~Stream() { (void)hipStreamDestroy(data); }
  hipStream_t data = nullptr;
};

std::vector<unsigned char> load(const Buffer& buffer) {
  std::vector<unsigned char> host(buffer.bytes);
  check(hipMemcpy(host.data(), buffer.data, host.size(), hipMemcpyDeviceToHost));
  return host;
}

}  // namespace

int main() try {
  constexpr std::size_t scalars = 2 * 65536, count = 2;
  constexpr unsigned chunk_bytes = 16384;
  const std::array<float, count> bounds{0.000003f, 0.000004f};
  Stream stream;
  hippfpl::BatchCodecF32 codec(hippfpl::CodecKind::kRaw, scalars, count, stream.data);
  const auto memory = codec.memory_requirements();
  Buffer input(count * memory.input_stride), packets(count * memory.packet_stride);
  Buffer preview(input.bytes), decoded(input.bytes);
  std::vector<float> source(count * scalars);
  std::uint32_t random = 12345;
  for (std::size_t i = 0; i < scalars; ++i) {
    source[i] = i % 7 ? 0.f : float(i % 127) * 0.00000328f;
    // Broad finite FP32 bits make at least one 16 KiB chunk take Raw.
    random = 1664525u * random + 1013904223u;
    const auto bits = (random & 0x807fffffu) | ((1u + (random >> 24) % 253u) << 23);
    std::memcpy(&source[scalars + i], &bits, sizeof(float));
  }
  check(hipMemcpy(input.data, source.data(), input.bytes, hipMemcpyHostToDevice));

  std::array<std::size_t, count> lengths{}, control{};
  codec.submit_compression(input.floats(), packets.data, count, bounds[0]);
  codec.finish_compression(control.data());
  const auto uniform = load(packets);
  codec.submit_compression(input.floats(), packets.data, count, bounds[0], preview.floats());
  codec.finish_compression(lengths.data());
  const auto uniform_with_preview = load(packets);
  require(control == lengths, "Uniform preview changed packet extents");
  for (std::size_t i = 0; i < count; ++i)
    require(!std::memcmp(uniform.data() + i * memory.packet_stride,
                         uniform_with_preview.data() + i * memory.packet_stride, lengths[i]),
            "Uniform preview changed actual packet bytes");

  auto* packet_slots = static_cast<unsigned char*>(packets.data);
  const auto scalar_stride = memory.input_stride / sizeof(float);
  for (std::size_t i = 0; i < count; ++i) {
    codec.submit_compression(input.floats() + i * scalar_stride, packet_slots + i * memory.packet_stride,
                             1, bounds[i], preview.floats() + i * scalar_stride);
    codec.finish_compression(&lengths[i]);
  }
  const auto mixed = load(packets);
  require(lengths[0] == control[0] && !std::memcmp(mixed.data(), uniform.data(), lengths[0]),
          "Singleton and batch encoders disagree at the same ABS and same input");
  bool compressed_chunk = false, raw_chunk = false;
  for (std::size_t i = 0; i < count; ++i) {
    const auto* packet = mixed.data() + i * memory.packet_stride;
    float header_bound;
    std::memcpy(&header_bound, packet + 8, sizeof(float));
    require(header_bound == bounds[i], "Stored native ABS disagrees with the packet's bound");
    for (std::size_t chunk = 0; chunk < memory.input_stride / chunk_bytes; ++chunk) {
      std::uint16_t extent;
      std::memcpy(&extent, packet + 16 + 2 * chunk, sizeof(extent));
      raw_chunk |= extent == chunk_bytes;
      compressed_chunk |= extent < chunk_bytes;
    }
  }
  require(raw_chunk && compressed_chunk, "Fixture must exercise both native chunk choices");

  // Standalone correctness audit. The regular simulation consumes the preview
  // during analysis and launches no decode of the candidate for that purpose.
  codec.submit_decompression(packets.data, lengths.data(), decoded.floats(), count);
  codec.finish_decompression();
  require(load(preview) == load(decoded), "Encoder preview differs bitwise from normal reload");

  std::array<int, count> status{};
  codec.submit_decompression_with_bounds(packets.data, lengths.data(), decoded.floats(), count, bounds.data());
  codec.finish_decompression(status.data());
  require(!status[0] && !status[1] && load(preview) == load(decoded),
          "Correct mixed bounds must decode both packets exactly as previewed");

  auto bad = bounds;
  bad[1] = bounds[0];
  codec.submit_decompression_with_bounds(packets.data, lengths.data(), decoded.floats(), count, bad.data());
  codec.finish_decompression(status.data());
  require(!status[0] && status[1], "Expected ABS mismatch must affect only the corresponding packet");
  std::cout << "PFPL Raw bounds, raw chunks, unchanged uniform wire and preview/reload identity passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
