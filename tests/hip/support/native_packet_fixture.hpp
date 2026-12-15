#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backend/hip/codec/engine/batch_codec.hpp"
#include "backend/hip/codec/planar_device_buffer.hpp"
#include "backend/workspace_layout.hpp"
#include "compression/block_format.hpp"

namespace compqsim::test {

struct NativePacketFixture {
  compression::BlockMeta meta;
  std::vector<std::byte> payload;
};

// Build a historical Native packet at an independently chosen grid so the
// consumer can verify known reconstruction values without the budget encoder.
// Every persisted Native payload is AoS; the compute layout only changes where
// the caller stores the decoded amplitudes.
inline NativePacketFixture make_native_packet_fixture(
    const std::complex<float>* input, std::size_t count, WorkspaceLayout layout,
    hipStream_t stream, float half_step) {
  using namespace backend::hip;
  using namespace compression;
  (void)layout;
  if (!count || count > (1u << 16) || (count & (count - 1)))
    throw std::invalid_argument("native fixture requires one power-of-two chunk");
  NativePacketFixture output;
  output.meta.codec = kCodecNative;
  output.meta.amplitude_count = static_cast<std::uint32_t>(count);
  std::vector<float> scalars(2 * count);
  const std::size_t input_bytes = scalars.size() * sizeof(float);
  native_codec::BatchCodecF32 codec(scalars.size(), 1, stream);
  DeviceBuffer device_input, packet;
  device_input.allocate(input_bytes);
  packet.allocate(codec.memory_requirements().packet_stride);
  for (std::size_t i = 0; i < count; ++i) {
    scalars[2 * i] = input[i].real();
    scalars[2 * i + 1] = input[i].imag();
  }
  checked(hipMemcpyAsync(device_input.data, scalars.data(), input_bytes,
                         hipMemcpyHostToDevice, stream), "upload historical packet fixture");
  codec.submit_compression(static_cast<const float*>(device_input.data),
                           packet.data, 1, half_step);
  std::size_t length = 0;
  codec.finish_compression(&length);
  if (!length || length + compression::kInterleavedParamsBytes >= input_bytes)
    throw std::runtime_error("historical fixture did not produce a compact native packet");
  output.payload.resize(length);
  checked(hipMemcpyAsync(output.payload.data(), packet.data, length,
                         hipMemcpyDeviceToHost, stream), "read historical packet fixture");
  checked(hipStreamSynchronize(stream), "finish historical packet fixture");
  output.meta.payload_len = static_cast<std::uint32_t>(output.payload.size());
  output.meta.params = InterleavedParams{half_step};
  validate_block_meta(output.meta);
  return output;
}

}  // namespace compqsim::test
