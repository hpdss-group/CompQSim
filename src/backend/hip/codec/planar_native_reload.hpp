#pragma once

#include <exception>
#include <string>
#include <cstdint>

#include "backend/hip/codec/planar_native_batch.hpp"
#include "backend/hip/codec/planar_selection.hpp"
#include "compression/native_packet.hpp"

namespace compqsim::backend::hip {

// The same bounded byte validator serves host ingress and device decode.
__device__ inline bool valid_native_packet(const unsigned char* packet, std::size_t stored,
                                           std::size_t n, double eb) {
  return compression::native_packet_valid(packet, stored, n * sizeof(float),
                                          __float_as_uint(float(eb)));
}

struct NativeReloadPlane {
  const unsigned char* packet;
  float* output;
  std::size_t bytes;
  double bound;
};

template<std::size_t Width>
struct NativeReloadBatch {
  NativeReloadPlane planes[Width]{};
};

template<std::size_t Width>
__global__ void gather_native_reload(NativeReloadBatch<Width> batch, unsigned char* packets,
                                    std::size_t stride, std::size_t values,
                                    unsigned* invalid) {
  const unsigned plane = blockIdx.x;
  const auto input = batch.planes[plane];
  if (invalid && !blockIdx.y && !threadIdx.x)
    invalid[plane] = !valid_native_packet(input.packet, input.bytes, values, input.bound);
  if (!packets) return;
  auto* packet = packets + plane * stride;
  // Packet payloads may be unaligned. Only read complete vectors,
  // then let the first stripe copy the final partial vector.
  const auto tid = std::size_t(blockIdx.y) * blockDim.x + threadIdx.x;
  const auto step = std::size_t(gridDim.y) * blockDim.x;
  for (auto i = tid; i < input.bytes / 8; i += step)
    __builtin_memcpy(packet + 8 * i, input.packet + 8 * i, 8);
  if (tid < input.bytes % 8) {
    const auto tail = input.bytes - 1 - tid;
    packet[tail] = input.packet[tail];
  }
}

template<std::size_t Width>
__global__ void scatter_native_reload(NativeReloadBatch<Width> batch, const float* decoded,
                                     std::size_t values) {
  const unsigned plane = blockIdx.x;
  auto* output = batch.planes[plane].output;
  const auto* input = decoded + plane * values;
  const auto tid = std::size_t(blockIdx.y) * blockDim.x + threadIdx.x;
  const auto step = std::size_t(gridDim.y) * blockDim.x;
  // Native planes contain 65536 or 131072 floats. Output alignment can vary.
  const auto both = reinterpret_cast<std::uintptr_t>(input) |
                    reinterpret_cast<std::uintptr_t>(output);
  if (!(both & 15u)) {
    auto* dst = static_cast<float*>(__builtin_assume_aligned(output, 16));
    const auto* src = static_cast<const float*>(__builtin_assume_aligned(input, 16));
    for (auto i = tid; i < values / 4; i += step)
      __builtin_memcpy(dst + 4 * i, src + 4 * i, 16);
  } else {
    for (auto i = tid; i < values; i += step) output[i] = input[i];
  }
}

struct NativeReloadResult {
  std::size_t streams = 0;
};

// The caller validates descriptors and lends both slots and the producer fence
// exclusively through completion.
// The operator orders worker reads after the producer, checks native decode,
// then publishes output. Singleton slots use the existing scalar route.
template<std::size_t Width, class DecodeSingleton>
NativeReloadResult reload_native_batches(
    const std::array<NativeReloadBatch<Width>, kWorkerSlots>& batches,
    const std::array<std::size_t, kWorkerSlots>& counts,
    const std::array<std::unique_ptr<NativeBatchSlot>, kWorkerSlots>& slots,
    hipStream_t stream, hipEvent_t ready, std::size_t native_values, bool fast,
    DecodeSingleton decode_singleton, bool publish = true) {
  std::array<std::array<unsigned, Width>, kWorkerSlots> invalid{};
  std::array<std::array<float, Width>, kWorkerSlots> required_bounds{};
  std::array<std::array<int, Width>, kWorkerSlots> decode_statuses{};
  // Spread each 16 KiB chunk across a workgroup for large planes.
  constexpr unsigned values_per_chunk =
      static_cast<unsigned>(compression::kNativeSubchunkBytes) / unsigned(sizeof(float));
  const auto stripes = unsigned((native_values + values_per_chunk - 1) / values_per_chunk);
  NativeBatchDrain drain{stream, slots};
  const auto batched = [&](std::size_t i) {
    return counts[i] > 1;
  };

  // Enqueue the dependency on both workers without waiting on the host.
  checked(hipEventRecord(ready, stream), "record native reload producer");
  NativeReloadResult result;
  for (std::size_t i = 0; i < kWorkerSlots; ++i) {
    if (!batched(i)) continue;
    result.streams += counts[i];
    auto& slot = *slots[i];
    for (std::size_t plane = 0; plane < counts[i]; ++plane) {
      const auto& descriptor = batches[i].planes[plane];
      slot.lengths[plane] = descriptor.bytes;
      if (fast) required_bounds[i][plane] = static_cast<float>(descriptor.bound);
    }
    // The inactive encoder input staging doubles as per-packet guard output.
    auto* guard = static_cast<unsigned*>(slot.inputs.data);
    checked(hipStreamWaitEvent(slot.worker.handle, ready, 0), "order native reload gather after producer");
    hipLaunchKernelGGL((gather_native_reload<Width>), dim3(counts[i], stripes), dim3(kThreads),
                       0, slot.worker.handle, batches[i], static_cast<unsigned char*>(slot.packets.data),
                       slot.requirements.packet_stride, native_values, fast ? nullptr : guard);
    checked(hipGetLastError(), "native reload gather/guard launch");
    if (fast) {
      slot.codec.submit_decompression_with_bounds(slot.packets.data, slot.lengths.data(),
          static_cast<float*>(slot.decoded.data), counts[i], required_bounds[i].data());
    } else {
      checked(hipMemcpyAsync(invalid[i].data(), guard, counts[i] * sizeof(unsigned),
                             hipMemcpyDeviceToHost, slot.worker.handle), "read native reload guards");
    }
  }

  const auto finish_guards = [&](std::size_t i) {
    checked(hipStreamSynchronize(slots[i]->worker.handle), "finish native reload guard");
    for (std::size_t packet = 0; packet < counts[i]; ++packet)
      if (invalid[i][packet])
        throw std::invalid_argument("compqsim: invalid native plane header or extent");
  };
  if (!fast) {
    // A bad later header must not leave an earlier decoder pending.
    for (std::size_t i = 0; i < kWorkerSlots; ++i)
      if (batched(i)) finish_guards(i);
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!batched(i)) continue;
      auto& slot = *slots[i];
      slot.codec.submit_decompression(slot.packets.data, slot.lengths.data(),
          static_cast<float*>(slot.decoded.data), counts[i]);
    }
  }

  // A late RZE error can throw after a worker has finished. Join all the
  // other batches before propagating the first error or publishing output.
  std::exception_ptr error;
  bool decode_failed = false;
  for (std::size_t i = 0; i < kWorkerSlots; ++i) {
    if (!batched(i)) continue;
    try {
      slots[i]->codec.finish_decompression(fast ? decode_statuses[i].data() : nullptr);
    } catch (...) {
      if (!error) error = std::current_exception();
    }
    if (fast)
      for (std::size_t packet = 0; packet < counts[i]; ++packet)
        decode_failed |= decode_statuses[i][packet] != 0;
  }
  if (error) std::rethrow_exception(error);
  // Replay the outer guard only on a fast parser failure so malformed
  // headers retain the same exception type on both paths.
  if (decode_failed) {
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!batched(i)) continue;
      auto& slot = *slots[i];
      auto* guard = static_cast<unsigned*>(slot.inputs.data);
      hipLaunchKernelGGL((gather_native_reload<Width>), dim3(counts[i]), dim3(kThreads),
                         0, slot.worker.handle, batches[i], nullptr, std::size_t(0), native_values, guard);
      checked(hipGetLastError(), "native reload failure guard launch");
      checked(hipMemcpyAsync(invalid[i].data(), guard, counts[i] * sizeof(unsigned),
                             hipMemcpyDeviceToHost, slot.worker.handle), "read native reload failure guards");
    }
    for (std::size_t i = 0; i < kWorkerSlots; ++i)
      if (batched(i)) finish_guards(i);
    for (std::size_t i = 0; i < kWorkerSlots; ++i)
      for (std::size_t packet = 0; packet < counts[i]; ++packet)
        if (decode_statuses[i][packet])
          throw std::runtime_error("Invalid native batch packet at slot " + std::to_string(packet));
  }

  // Decode singleton slots into their decoded scratch first, exactly like
  // batched slots, so a failing singleton (a 2+1 split's tail packet)
  // cannot leave an earlier slot's scatter already published. Only after
  // every slot has decoded successfully does the scatter below publish,
  // batched and singleton alike.
  for (std::size_t i = 0; i < kWorkerSlots; ++i) {
    if (!counts[i] || batched(i)) continue;
    auto plane = batches[i].planes[0];
    plane.output = static_cast<float*>(slots[i]->decoded.data);
    decode_singleton(plane);
  }
  if (publish) {
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!counts[i]) continue;
      const auto* decoded = static_cast<const float*>(slots[i]->decoded.data);
      hipLaunchKernelGGL((scatter_native_reload<Width>), dim3(counts[i], stripes), dim3(kThreads),
                         0, stream, batches[i], decoded, native_values);
      checked(hipGetLastError(), "native reload scatter launch");
    }
  }
  checked(hipStreamSynchronize(stream), "finish native reload scatter");
  drain.complete = true;
  return result;
}

}  // namespace compqsim::backend::hip
