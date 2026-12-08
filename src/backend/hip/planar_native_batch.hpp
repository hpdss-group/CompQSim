// Native batch resource owner: worker stream, producer fence, per-slot input,
// packet and decode buffers. Packet selection and quality stay in the codec
// implementation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <memory>
#include <stdexcept>

#include "backend/hip/planar_codec.hpp"
#include "backend/hip/planar_device_buffer.hpp"

#if COMPQSIM_HIPPFPL
#include <hippfpl/batch_codec.hpp>

namespace compqsim::backend::hip {

struct NativeWorkerStream {
  hipStream_t handle = nullptr;
  NativeWorkerStream() {
    checked(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking), "allocate native batch worker");
  }
  ~NativeWorkerStream() { static_cast<void>(hipStreamDestroy(handle)); }
};

struct NativeProducerFence {
  hipEvent_t event = nullptr;
  ~NativeProducerFence() { if (event) static_cast<void>(hipEventDestroy(event)); }
};

struct NativeBatchSlot {
  NativeWorkerStream worker;
  hippfpl::BatchCodecF32 codec;
  const hippfpl::BatchMemoryRequirements requirements;
  DeviceBuffer inputs, packets, decoded, rate_literals;
  std::array<std::size_t, PlanarCodec::kPcodecBatchBlocks> lengths{};
  std::array<float, PlanarCodec::kPcodecBatchBlocks> packet_bounds{};
  std::array<const float*, PlanarCodec::kPcodecBatchBlocks> sources{};
  std::array<int, PlanarCodec::kPcodecBatchBlocks> decode_status{};
  const std::size_t capacity;
  std::size_t count = 0;

  NativeBatchSlot(hippfpl::CodecKind kind, std::size_t values, std::size_t max_packets)
      : codec(kind, values, max_packets, worker.handle), requirements(codec.memory_requirements()),
        capacity(max_packets) {
    if (requirements.input_stride != values * sizeof(float) || capacity > lengths.size())
      throw std::logic_error("compqsim: invalid native batch slot geometry");
    inputs.allocate(capacity * requirements.input_stride);
    packets.allocate(capacity * requirements.packet_stride);
    decoded.allocate(capacity * requirements.input_stride);
  }
  ~NativeBatchSlot() { static_cast<void>(hipStreamSynchronize(worker.handle)); }
  std::uint64_t device_bytes() const noexcept {
    return inputs.bytes + packets.bytes + decoded.bytes + rate_literals.bytes + requirements.workspace_bytes;
  }
  unsigned char* packet(std::size_t index) const {
    return static_cast<unsigned char*>(packets.data) + index * requirements.packet_stride;
  }
  float* decoded_plane(std::size_t index) const {
    return static_cast<float*>(decoded.data) + index * (requirements.input_stride / sizeof(float));
  }
  void prepare_rate_literals() {
    if (!rate_literals.data) rate_literals.allocate(capacity * requirements.input_stride / 32);
  }
  std::uint64_t* literal_flags(std::size_t index) const {
    return reinterpret_cast<std::uint64_t*>(static_cast<unsigned char*>(rate_literals.data) +
                                           index * requirements.input_stride / 32);
  }
  int append(const float* source, bool gather_now) {
    if (count >= capacity)
      throw std::logic_error("compqsim: native encode slot exceeds packet capacity");
    const auto index = count++;
    sources[index] = source;
    if (gather_now) gather(index);
    return static_cast<int>(index);
  }
  void gather(std::size_t index) {
    auto* destination = static_cast<unsigned char*>(inputs.data) + index * requirements.input_stride;
    checked(hipMemcpyAsync(destination, sources[index], requirements.input_stride,
                           hipMemcpyDeviceToDevice, worker.handle), "gather native batch input");
  }
};

}  // namespace compqsim::backend::hip
#endif
