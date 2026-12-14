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

// Build historical Native packets at an independently chosen grid so the
// consumer can verify known reconstruction values without the budget encoder.
inline NativePacketFixture make_native_packet_fixture(
    const std::complex<float>* input, std::size_t count, WorkspaceLayout layout,
    hipStream_t stream, float half_step) {
  using namespace backend::hip;
  using namespace compression;
  NativePacketFixture output;
  output.meta.codec = kCodecNative;
  output.meta.amplitude_count = static_cast<std::uint32_t>(count);
  const bool planar = layout == WorkspaceLayout::kSoA;
  const unsigned plane_count = planar ? 2 : 1;
  std::vector<float> scalars(count * (planar ? 1 : 2));
  const std::size_t input_bytes = scalars.size() * sizeof(float);
  native_codec::BatchCodecF32 codec(scalars.size(), 1, stream);
  DeviceBuffer device_input, packet;
  device_input.allocate(input_bytes);
  packet.allocate(codec.memory_requirements().packet_stride);
  PlanarParams params;
  for (unsigned plane = 0; plane < plane_count; ++plane) {
    for (std::size_t i = 0; i < count; ++i) {
      if (planar) {
        scalars[i] = plane == 0 ? input[i].real() : input[i].imag();
      } else {
        scalars[2 * i] = input[i].real();
        scalars[2 * i + 1] = input[i].imag();
      }
    }
    checked(hipMemcpyAsync(device_input.data, scalars.data(), input_bytes,
                           hipMemcpyHostToDevice, stream), "upload historical packet fixture");
    codec.submit_compression(static_cast<const float*>(device_input.data),
                             packet.data, 1, half_step);
    std::size_t length = 0;
    codec.finish_compression(&length);
    if (!length || length >= input_bytes)
      throw std::runtime_error("historical fixture did not produce a compact native packet");
    const auto offset = output.payload.size();
    output.payload.resize(offset + length);
    checked(hipMemcpyAsync(output.payload.data() + offset, packet.data, length,
                           hipMemcpyDeviceToHost, stream), "read historical packet fixture");
    checked(hipStreamSynchronize(stream), "finish historical packet fixture");
    if (planar)
      params.planes[plane] = {PlaneKind::kNative, half_step, static_cast<std::uint32_t>(length)};
  }
  output.meta.layout = planar ? PayloadLayout::kPlanar : PayloadLayout::kAoS;
  output.meta.payload_len = static_cast<std::uint32_t>(output.payload.size());
  if (planar) output.meta.params = params;
  else output.meta.params = InterleavedParams{half_step};
  validate_block_meta(output.meta);
  return output;
}

}  // namespace compqsim::test
