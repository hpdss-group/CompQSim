// Persistent, single-device bridge for offline numerical research.
// Native little-endian protocol (x86_64): request <uint64 count, double ABS>
// followed by count complex FP32 amplitudes. count=0 ends the stream.
// Reply <uint64 serialized_bytes, raw_blocks, zero_blocks, native_blocks,
//        double encode_decode_ms, transfer_ms> followed by reconstructed AoS.
// Timings exclude process setup, pipe IO, and caller-side corrections.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "backend/hip/planar_codec.hpp"

namespace {
void checked(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Buffer {
  float2* value = nullptr;
  explicit Buffer(std::size_t count) { checked(hipMalloc(&value, count * sizeof(float2))); }
  ~Buffer() { if (value) static_cast<void>(hipFree(value)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
struct Stream {
  hipStream_t value{};
  Stream() { checked(hipStreamCreate(&value)); }
  ~Stream() { static_cast<void>(hipStreamDestroy(value)); }
};
template <typename T> bool read(T& value) {
  return bool(std::cin.read(reinterpret_cast<char*>(&value), sizeof(value)));
}
template <typename T> void write(const T& value) {
  std::cout.write(reinterpret_cast<const char*>(&value), sizeof(value));
  return;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: compqsim_research_roundtrip BLOCK_AMPLITUDES");
    const auto block = std::stoull(argv[1]);
    if (block < 2048 || block > (1u << 20) || (block & (block - 1)))
      throw std::invalid_argument("block must be a power of two in [2048,1048576]");
    checked(hipSetDevice(0));
    Stream stream;
    Buffer input(block), output(block);
    compqsim::backend::hip::PlanarCodec codec(
        "pfpl_raw", block, stream.value, compqsim::compression::PayloadLayout::kAoS);
    std::vector<float2> host_input(block), host_output;
    std::uint64_t count = 0;
    while (read(count) && count) {
      double bound = 0;
      if (!read(bound) || count > (1u << 24) || count % block ||
          !std::isfinite(bound) || bound < 0)
        throw std::invalid_argument("invalid research request");
      host_output.resize(count);
      std::uint64_t stored = 0, raw = 0, zero = 0, native = 0;
      double codec_ms = 0, transfer_ms = 0;
      for (std::size_t offset = 0; offset < count; offset += block) {
        if (!std::cin.read(reinterpret_cast<char*>(host_input.data()), block * sizeof(float2)))
          throw std::runtime_error("truncated request");
        auto start = Clock::now();
        checked(hipMemcpyAsync(input.value, host_input.data(), block * sizeof(float2),
                               hipMemcpyHostToDevice, stream.value));
        checked(hipStreamSynchronize(stream.value));
        transfer_ms += elapsed(start);
        start = Clock::now();
        const auto encoded = codec.encode(input.value, bound, false);
        codec.decode(encoded.meta, encoded.device_payload, output.value);
        checked(hipStreamSynchronize(stream.value));
        codec_ms += elapsed(start);
        // Matches corpus benchmark final-state accounting: block metadata is 21
        // bytes; PFPL AoS adds its eight-byte ABS parameter to the native payload.
        stored += 21 + encoded.meta.payload_len;
        if (encoded.meta.codec == "raw") ++raw;
        else if (encoded.meta.codec == "zero") ++zero;
        else if (encoded.meta.codec == "pfpl_raw") { ++native; stored += 8; }
        else throw std::runtime_error("unexpected codec");
        start = Clock::now();
        checked(hipMemcpyAsync(host_output.data() + offset, output.value,
                               block * sizeof(float2), hipMemcpyDeviceToHost, stream.value));
        checked(hipStreamSynchronize(stream.value));
        transfer_ms += elapsed(start);
      }
      write(stored); write(raw); write(zero); write(native);
      write(codec_ms); write(transfer_ms);
      std::cout.write(reinterpret_cast<const char*>(host_output.data()), count * sizeof(float2));
      std::cout.flush();
      if (!std::cout) throw std::runtime_error("reply pipe failed");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "research roundtrip: " << e.what() << '\n';
    return 1;
  }
}
