#pragma once

#include <string>

#include "backend/hip/planar_native_batch.hpp"
#include "backend/hip/planar_selection.hpp"
#include "compression/native_packet.hpp"

namespace compqsim::backend::hip {

// The same bounded byte validator serves host ingress and device decode.
__device__ inline bool valid_native_packet(const unsigned char* packet, std::size_t stored,
                                           std::size_t n, bool pcodec, double eb) {
  const auto bound_bits = pcodec ? static_cast<unsigned long long>(__double_as_longlong(eb))
                                : static_cast<unsigned long long>(__float_as_uint(float(eb)));
  return compression::native_packet_valid(packet, stored, n * sizeof(float), pcodec, bound_bits);
}

#if COMPQSIM_HIPPFPL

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
                                    std::size_t stride, std::size_t values, bool pcodec,
                                    unsigned* invalid) {
  const unsigned plane = blockIdx.x;
  const auto input = batch.planes[plane];
  if (invalid && !blockIdx.y && !threadIdx.x)
    invalid[plane] = !valid_native_packet(input.packet, input.bytes, values, pcodec, input.bound);
  if (!packets) return;
  auto* packet = packets + plane * stride;
  for (std::size_t i = std::size_t(blockIdx.y) * blockDim.x + threadIdx.x;
       i < input.bytes; i += std::size_t(gridDim.y) * blockDim.x)
    packet[i] = input.packet[i];
}

template<std::size_t Width>
__global__ void scatter_native_reload(NativeReloadBatch<Width> batch, const float* decoded,
                                     std::size_t values) {
  const unsigned plane = blockIdx.x;
  auto* output = batch.planes[plane].output;
  const auto* input = decoded + plane * values;
  for (std::size_t i = std::size_t(blockIdx.y) * blockDim.x + threadIdx.x;
       i < values; i += std::size_t(gridDim.y) * blockDim.x)
    output[i] = input[i];
}

struct NativeReloadResult {
  std::size_t streams = 0, workers = 0;
};

// The caller validates descriptors and lends both slots and the producer fence
// exclusively through completion.
// The operator orders worker reads after the producer, checks native decode,
// then publishes output. PFPL singleton slots use the existing scalar route.
template<std::size_t Width, class DecodeSingleton>
NativeReloadResult reload_native_batches(
    const std::array<NativeReloadBatch<Width>, kWorkerSlots>& batches,
    const std::array<std::size_t, kWorkerSlots>& counts,
    const std::array<std::unique_ptr<NativeBatchSlot>, kWorkerSlots>& slots,
    hipStream_t stream, hipEvent_t ready, std::size_t native_values, bool pfpl, bool fast,
    DecodeSingleton decode_singleton) {
  std::array<std::array<unsigned, Width>, kWorkerSlots> invalid{};
  std::array<std::array<float, Width>, kWorkerSlots> required_bounds{};
  std::array<std::array<int, Width>, kWorkerSlots> decode_statuses{};
  NativeBatchDrain drain{stream, slots};
  const auto batched = [&](std::size_t i) {
    return counts[i] && (!pfpl || counts[i] > 1);
  };

  // Enqueue the dependency on both workers without waiting on the host.
  checked(hipEventRecord(ready, stream), "record native reload producer");
  NativeReloadResult result;
  for (std::size_t i = 0; i < kWorkerSlots; ++i) {
    if (!batched(i)) continue;
    result.streams += counts[i];
    ++result.workers;
    auto& slot = *slots[i];
    for (std::size_t plane = 0; plane < counts[i]; ++plane) {
      const auto& descriptor = batches[i].planes[plane];
      slot.lengths[plane] = descriptor.bytes;
      if (fast) required_bounds[i][plane] = static_cast<float>(descriptor.bound);
    }
    // The inactive encoder input staging doubles as per-packet guard output.
    auto* guard = static_cast<unsigned*>(slot.inputs.data);
    checked(hipStreamWaitEvent(slot.worker.handle, ready, 0), "order native reload gather after producer");
    hipLaunchKernelGGL((gather_native_reload<Width>), dim3(counts[i], 4), dim3(kThreads),
                       0, slot.worker.handle, batches[i], static_cast<unsigned char*>(slot.packets.data),
                       slot.requirements.packet_stride, native_values, !pfpl, fast ? nullptr : guard);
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
  if (!fast)
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!batched(i)) continue;
      auto& slot = *slots[i];
      finish_guards(i);
      slot.codec.submit_decompression(slot.packets.data, slot.lengths.data(),
          static_cast<float*>(slot.decoded.data), counts[i]);
    }

  // Replay the outer guard only on a fast parser failure, so bad headers
  // retain their legacy exception type and no native output is published.
  bool decode_failed = false;
  for (std::size_t i = 0; i < kWorkerSlots; ++i) {
    if (!batched(i)) continue;
    auto& codec = slots[i]->codec;
    if (!fast) {
      codec.finish_decompression();
      continue;
    }
    codec.finish_decompression(decode_statuses[i].data());
    for (std::size_t packet = 0; packet < counts[i]; ++packet)
      decode_failed |= decode_statuses[i][packet] != 0;
  }
  if (decode_failed) {
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!batched(i)) continue;
      auto& slot = *slots[i];
      auto* guard = static_cast<unsigned*>(slot.inputs.data);
      hipLaunchKernelGGL((gather_native_reload<Width>), dim3(counts[i]), dim3(kThreads),
                         0, slot.worker.handle, batches[i], nullptr, std::size_t(0), native_values, false, guard);
      checked(hipGetLastError(), "native reload failure guard launch");
      checked(hipMemcpyAsync(invalid[i].data(), guard, counts[i] * sizeof(unsigned),
                             hipMemcpyDeviceToHost, slot.worker.handle), "read native reload failure guards");
    }
    for (std::size_t i = 0; i < kWorkerSlots; ++i)
      if (batched(i)) finish_guards(i);
    for (std::size_t i = 0; i < kWorkerSlots; ++i)
      for (std::size_t packet = 0; packet < counts[i]; ++packet)
        if (decode_statuses[i][packet])
          throw std::runtime_error("Invalid PFPL batch packet at slot " + std::to_string(packet));
  }

  for (std::size_t i = 0; i < kWorkerSlots; ++i) {
    if (!counts[i]) continue;
    if (!batched(i)) {
      decode_singleton(batches[i].planes[0]);
      continue;
    }
    const auto* decoded = static_cast<const float*>(slots[i]->decoded.data);
    hipLaunchKernelGGL((scatter_native_reload<Width>), dim3(counts[i], 4), dim3(kThreads),
                       0, stream, batches[i], decoded, native_values);
    checked(hipGetLastError(), "native reload scatter launch");
  }
  checked(hipStreamSynchronize(stream), "finish native reload scatter");
  drain.complete = true;
  return result;
}
#endif

}  // namespace compqsim::backend::hip
