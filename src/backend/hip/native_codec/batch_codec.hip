#include "batch_codec.hpp"
#include "batch_backend.hpp"
#include "dither_grid.hpp"
#include "rate_probe.hpp"

#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace compqsim::backend::hip::native_codec {
namespace {
using detail::batch_chunk_bytes;
using detail::batch_packet_bound;
using detail::checked;
constexpr unsigned kCopyThreads = 256;

enum class Pending { idle, compression, decompression };

std::size_t align8(std::size_t bytes) { return (bytes + 7) & ~std::size_t(7); }
std::size_t chunks_for(std::size_t bytes) { return (bytes + batch_chunk_bytes - 1) / batch_chunk_bytes; }
std::size_t native_capacity(std::size_t bytes) { return 16 + 2 * chunks_for(bytes) + bytes; }

void check_encode_bound(float bound) {
  if (!(bound >= std::numeric_limits<float>::min() && bound <= std::numeric_limits<float>::max() / 2))
    throw std::invalid_argument("ABS bound is outside the native normal scalar range");
}

detail::BatchPacketBounds packet_bounds_copy(const float* bounds, std::size_t count) {
  if (!bounds) throw std::invalid_argument("Missing native packet bounds");
  detail::BatchPacketBounds result{};
  for (std::size_t i = 0; i < count; ++i) {
    check_encode_bound(bounds[i]);
    result.values[i] = bounds[i];
  }
  return result;
}

struct DeviceBuffer {
  void* data = nullptr;
  const std::size_t bytes;
  explicit DeviceBuffer(std::size_t n) : bytes(n) { if (n) checked(hipMalloc(&data, n)); }
  ~DeviceBuffer() { if (data) static_cast<void>(hipFree(data)); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  template<class T> T* as() const { return static_cast<T*>(data); }
};

struct PinnedBuffer {
  void* data = nullptr;
  const std::size_t bytes;
  explicit PinnedBuffer(std::size_t n) : bytes(n) { if (n) checked(hipHostMalloc(&data, n)); }
  ~PinnedBuffer() { if (data) static_cast<void>(hipHostFree(data)); }
  PinnedBuffer(const PinnedBuffer&) = delete;
  template<class T> T* as() const { return static_cast<T*>(data); }
};

template <bool CheckExtent>
__global__ void prepare_packet(unsigned char* packets, std::size_t stride, int bytes,
                               int chunks, float bound, int* offsets, int* sizes, bool rice_enabled, bool shifted) {
  const std::size_t packet = blockIdx.x;
  auto* native = packets + packet * stride;
  auto* header = reinterpret_cast<unsigned long long*>(native);
  if (!shifted) {
    header[0]=bytes;
    header[1]=__float_as_uint(bound);
  } else reinterpret_cast<unsigned*>(native)[2]=__float_as_uint(bound);
  const auto* directory = reinterpret_cast<const unsigned short*>(native + 16);
  int position = 16 + 2 * chunks;
  int stock_position = position, rice_chunks = 0;
  bool predicted = false;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const auto entry = directory[chunk];
    const int extent = entry & detail::batch_extent_mask;
    if (rice_enabled) {
      const auto stock = offsets[packet * chunks + chunk];
      stock_position += stock & 0x7fff;
      predicted |= (stock & 0x8000) != 0;
      rice_chunks += (entry & detail::batch_rice_bit) != 0;
    }
    if constexpr (CheckExtent) {
      if (extent <= 0 || extent > min(batch_chunk_bytes, bytes - chunk * batch_chunk_bytes)) {
        sizes[packet] = 0;
        return;
      }
    }
    offsets[packet * chunks + chunk] = position;
    position += extent;
  }
  if (rice_chunks) header[1] |= static_cast<unsigned long long>(shifted?0x80000000u:detail::batch_rice_tag) << 32;
  // CompQSim's AOS preview can decline an otherwise valid nested packet when
  // the stock packet plus its eight parameter bytes would be whole-block Raw.
  const bool preserve_raw = rice_chunks && stock_position + 8 >= bytes && position + 8 < bytes;
  sizes[packet] = position | (rice_chunks << detail::batch_rice_size_bits) | (int(preserve_raw) << 26) | (int(predicted) << 27);
  return;
}

template <bool CheckExtent>
__global__ void compact_packet(const unsigned char* scratch, unsigned char* packets,
                               std::size_t input_stride, std::size_t packet_stride,
                               const int* offsets, int chunks, const int* sizes) {
  const std::size_t packet = blockIdx.y;
  if constexpr (CheckExtent) {
    if (!sizes[packet]) return;
  }
  const int chunk = blockIdx.x;
  auto* native = packets + packet * packet_stride;
  const auto* directory = reinterpret_cast<const unsigned short*>(native + 16);
  auto* destination = native + offsets[packet * chunks + chunk];
  const auto* source = scratch + packet * input_stride + chunk * batch_chunk_bytes;
  for (int i = threadIdx.x; i < (directory[chunk] & detail::batch_extent_mask); i += blockDim.x)
    destination[i] = source[i];
  return;
}

__device__ bool rice_group_valid_fast(detail::RiceGroup group) {
  // Once a group has exactly 512 delimiters, its total zeros (including any
  // padding) bound every individual quotient. This makes the label-range
  // test redundant for a group with no escape placeholders and a small span.
  const auto max_gap = 8 * group.unary_bytes - detail::batch_rice_group;
  if (group.escape_count || max_gap >= (detail::batch_escape >> group.k))
    return detail::rice_group_valid(group);
  if (!group.unary[group.unary_bytes - 1]) return false;

  unsigned ones = 0, i = 0;
  for (; i + 4 <= group.unary_bytes; i += 4)
    ones += __popc(detail::rice_u32(group.unary + i));
  for (; i < group.unary_bytes; ++i)
    ones += __popc(unsigned(group.unary[i]));
  return ones == detail::batch_rice_group;
}

template <class Bounds>
__global__ void check_packet(const unsigned char* packets, std::size_t stride, int bytes,
                             int chunks, const int* sizes, int* offsets, int* statuses,
                             Bounds required_bounds) {
  const std::size_t packet = blockIdx.x;
  const int stored = sizes[packet];
  const int frame = 16 + 2 * chunks;
  const auto* native = packets + packet * stride;
  const auto* header = reinterpret_cast<const unsigned long long*>(native);
  const auto* directory = reinterpret_cast<const unsigned short*>(native + 16);
  const float eb = reinterpret_cast<const float*>(native)[2];
  const double required_bound = batch_packet_bound(required_bounds, packet);
  __shared__ bool layout_ok, has_rice;
  if (threadIdx.x == 0) {
    statuses[packet] = 1;
    const bool shifted=(unsigned(header[0])>>31)!=0;
    const bool tagged=shifted?bool(header[1]>>63):unsigned(header[1]>>32)==detail::batch_rice_tag;
    bool valid = stored >= frame && stored <= frame + bytes &&
                 (shifted ? (unsigned(header[0])&detail::dgrid_bytes_mask)==unsigned(bytes) : header[0]==static_cast<unsigned long long>(bytes)) &&
                 eb >= FLT_MIN && eb <= FLT_MAX / 2 &&
                 (required_bound == 0.0 || double(eb) == required_bound);
    int position = frame;
    bool rice = false;
    for (int chunk = 0; valid && chunk < chunks; ++chunk) {
      const int raw = min(batch_chunk_bytes, bytes - chunk * batch_chunk_bytes);
      const auto entry = directory[chunk];
      const bool rice_chunk = (entry & detail::batch_rice_bit) != 0;
      const int extent = entry & detail::batch_extent_mask;
      valid = extent > 0 && extent <= raw && extent <= stored - position &&
              (!rice_chunk || (tagged && raw == batch_chunk_bytes &&
                               extent >= detail::batch_rice_min && extent < raw));
      offsets[packet * chunks + chunk] = position;
      position += extent;
      rice |= rice_chunk;
    }
    has_rice = rice;
    layout_ok = valid && rice == tagged && position == stored;
    if (layout_ok && !has_rice) statuses[packet] = 0;
  }
  __syncthreads();
  if (!layout_ok || !has_rice) return;

  // Validate every Rice group before any decode block can write this packet.
  const auto chunk = threadIdx.x / detail::batch_rice_groups;
  const auto group = threadIdx.x % detail::batch_rice_groups;
  bool valid = true;
  if (chunk < unsigned(chunks) && (directory[chunk] & detail::batch_rice_bit)) {
    const auto offset = offsets[packet * chunks + chunk];
    detail::RiceGroup view{};
    valid = detail::rice_group(native + offset, directory[chunk] & detail::batch_extent_mask, group, view) &&
            rice_group_valid_fast(view);
  }
  const auto invalid = __syncthreads_or(!valid);
  if (threadIdx.x == 0) statuses[packet] = invalid;
  return;
}

}  // namespace

std::size_t BatchCodecF32::packet_capacity(std::size_t values) {
  if (!values || values > detail::batch_max_values)
    throw std::invalid_argument("Unsupported native FP32 packet geometry");
  return native_capacity(values * sizeof(float));
}

BatchMemoryRequirements BatchCodecF32::estimate(std::size_t values, std::size_t max_packets) {
  if (!max_packets || max_packets > detail::batch_max_packets)
    throw std::invalid_argument("Unsupported native FP32 batch count");
  const auto capacity = packet_capacity(values);
  const auto bytes = values * sizeof(float);
  const auto stride = align8(bytes);
  return {stride, align8(capacity),
          max_packets * (stride + (chunks_for(bytes) + 2) * sizeof(int)),
          max_packets * sizeof(int)};
}

struct BatchCodecF32::Impl {
  const BatchMemoryRequirements memory;
  const std::size_t maximum;
  const bool rice_enabled;
  const bool predict_enabled;
  std::uint64_t rice_chunks = 0, rice_packets = 0, predict_packets = 0;
  const int bytes, chunks;
  const hipStream_t stream;
  DeviceBuffer scratch, offsets, sizes, statuses;
  PinnedBuffer host_sizes;
  int device = 0;
  std::size_t active = 0;
  Pending pending = Pending::idle;

  Impl(std::size_t values, std::size_t count, hipStream_t borrowed,
       BatchMemoryRequirements requirements, EncodeOptions options)
      : memory(requirements), maximum(count), rice_enabled(options.rice),
        predict_enabled(options.rice && options.predict),
        bytes(values * sizeof(float)), chunks(chunks_for(bytes)), stream(borrowed),
        scratch(count * memory.input_stride), offsets(count * chunks * sizeof(int)),
        sizes(count * sizeof(int)), statuses(count * sizeof(int)), host_sizes(sizes.bytes) {
    checked(hipGetDevice(&device));
    const auto workspace = scratch.bytes + offsets.bytes + sizes.bytes + statuses.bytes;
    if (workspace != memory.workspace_bytes || host_sizes.bytes != memory.host_workspace_bytes)
      throw std::runtime_error("Native batch workspace estimate mismatch");
  }

  ~Impl() {
    static_cast<void>(hipStreamSynchronize(stream));
    if (rice_enabled && rice_packets)
      std::fprintf(stderr, "PFPL_RICE chunks=%llu packets=%llu\n",
                   static_cast<unsigned long long>(rice_chunks), static_cast<unsigned long long>(rice_packets));
    if (predict_enabled && predict_packets)
      std::fprintf(stderr, "PFPL_PREDICT packets=%llu\n", static_cast<unsigned long long>(predict_packets));
  }

  void require_device() const {
    int current = 0;
    checked(hipGetDevice(&current));
    if (current != device) throw std::logic_error("Select the batch construction device before use");
  }

  void require_submit(const void* input, const void* output, std::size_t count) const {
    require_device();
    if (pending != Pending::idle) throw std::logic_error("A codec batch is already pending");
    const auto aligned = reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(output);
    if (!input || !output || input == output || !count || count > maximum || (aligned & 7))
      throw std::invalid_argument("Batch requires aligned slots, disjoint buffers and a valid count");
  }

  void require_preview(const float* input, const void* packets, const float* preview) const {
    if (preview && (bytes != int(detail::batch_preview_values * sizeof(float)) ||
                    preview == input || static_cast<const void*>(preview) == packets ||
                    (reinterpret_cast<std::uintptr_t>(preview) & 7)))
      throw std::invalid_argument("Encode preview requires full aligned disjoint native slots");
  }

  void launch_compression(const float* input, void* packets, std::size_t count, float bound,
                               float* preview) {
    active = count;
    pending = Pending::compression;
    const auto stride = memory.packet_stride;
    auto* data = static_cast<unsigned char*>(packets);
    auto* scratch_bytes = scratch.as<unsigned char>();
    auto* encoded_offsets = offsets.as<int>();
    auto* encoded_sizes = sizes.as<int>();
    detail::encode_batch_chunks(input, scratch_bytes, data, bytes, chunks,
                                memory.input_stride, stride, count, bound, stream, preview,
                                preview && rice_enabled ? encoded_offsets : nullptr,
                                preview && predict_enabled ? encoded_sizes : nullptr);
    if (preview) {
      prepare_packet<true><<<count, 1, 0, stream>>>(
          data, stride, bytes, chunks, bound, encoded_offsets, encoded_sizes,
          rice_enabled, detail::in_dither_grid_scope());
      checked(hipGetLastError());
      compact_packet<true><<<dim3(chunks, count), kCopyThreads, 0, stream>>>(
          scratch_bytes, data, memory.input_stride, stride, encoded_offsets, chunks, encoded_sizes);
    } else {
      prepare_packet<false><<<count, 1, 0, stream>>>(
          data, stride, bytes, chunks, bound, encoded_offsets, encoded_sizes, false, false);
      checked(hipGetLastError());
      compact_packet<false><<<dim3(chunks, count), kCopyThreads, 0, stream>>>(
          scratch_bytes, data, memory.input_stride, stride, encoded_offsets, chunks, nullptr);
    }
    checked(hipGetLastError());
    checked(hipMemcpyAsync(host_sizes.data, encoded_sizes, count * sizeof(int),
                           hipMemcpyDeviceToHost, stream));
  }

  template <class Bounds>
  void launch_decompression(const void* packets, const std::size_t* lengths,
                                 float* output, std::size_t count, const Bounds& bounds,
                                 bool defer_invalid_lengths) {
    auto* encoded_sizes = sizes.as<int>();
    auto* host = host_sizes.as<int>();
    const auto capacity = native_capacity(bytes);
    for (std::size_t i = 0; i < count; ++i) {
      if (lengths[i] < static_cast<std::size_t>(16 + 2 * chunks) || lengths[i] > capacity) {
        if (!defer_invalid_lengths) throw std::invalid_argument("Invalid native batch input packet length");
        host[i] = 0;
      } else {
        host[i] = lengths[i];
      }
    }
    active = count;
    pending = Pending::decompression;
    auto* encoded_offsets = offsets.as<int>();
    auto* decoded_statuses = statuses.as<int>();
    const auto* data = static_cast<const unsigned char*>(packets);
    const auto stride = memory.packet_stride;
    checked(hipMemcpyAsync(encoded_sizes, host, count * sizeof(int), hipMemcpyHostToDevice, stream));
    check_packet<Bounds><<<count, detail::batch_max_packets * detail::batch_rice_groups, 0, stream>>>(data, stride, bytes, chunks, encoded_sizes,
                                                 encoded_offsets, decoded_statuses, bounds);
    checked(hipGetLastError());
    detail::decode_batch_chunks(data, output, encoded_offsets, decoded_statuses, bytes,
                                chunks, memory.input_stride, stride, count, stream);
    checked(hipMemcpyAsync(host, decoded_statuses, count * sizeof(int), hipMemcpyDeviceToHost, stream));
  }

  void wait(Pending expected) {
    require_device();
    if (pending != expected) throw std::logic_error("No matching batch operation is pending");
    checked(hipStreamSynchronize(stream));
    pending = Pending::idle;
  }
};

BatchCodecF32::BatchCodecF32(std::size_t values, std::size_t max_packets, hipStream_t borrowed,
                             EncodeOptions options)
    : impl_(std::make_unique<Impl>(values, max_packets, borrowed,
                                  estimate(values, max_packets), options)) {}
BatchCodecF32::~BatchCodecF32() = default;

BatchMemoryRequirements BatchCodecF32::memory_requirements() const noexcept { return impl_->memory; }
hipStream_t BatchCodecF32::stream() const noexcept { return impl_->stream; }

void BatchCodecF32::submit_compression(const float* input, void* packets, std::size_t count,
                                      float bound) {
  submit_compression(input, packets, count, bound, nullptr);
}

void BatchCodecF32::submit_compression(const float* input, void* packets, std::size_t count,
                                      float bound, float* encoded_preview) {
  auto& p = *impl_;
  p.require_submit(input, packets, count);
  p.require_preview(input, packets, encoded_preview);
  check_encode_bound(bound);
  p.launch_compression(input, packets, count, bound, encoded_preview);
}

void BatchCodecF32::finish_compression(std::size_t* lengths, bool defer_invalid_extent) {
  auto& p = *impl_;
  if (!lengths) throw std::invalid_argument("Batch output lengths are required");
  p.wait(Pending::compression);
  const auto capacity = native_capacity(p.bytes);
  for (std::size_t i = 0; i < p.active; ++i) {
    const auto encoded = p.host_sizes.as<int>()[i];
    const auto chunks = (encoded >> detail::batch_rice_size_bits) & 63;
    const bool preserve_raw = (encoded & (1 << 26)) != 0;
    const auto length = encoded & detail::batch_rice_size_mask;
    if (preserve_raw && defer_invalid_extent) {
      lengths[i] = 0;
      continue;
    }
    p.rice_chunks += chunks;
    p.rice_packets += chunks != 0;
    p.predict_packets += (encoded & (1 << 27)) != 0;
    if (length < 16 + 2 * p.chunks || static_cast<std::size_t>(length) > capacity) {
      if (!defer_invalid_extent) throw std::runtime_error("Invalid native batch output packet length");
      lengths[i] = 0;
    } else {
      lengths[i] = length;
    }
  }
}

void BatchCodecF32::submit_decompression(const void* packets, const std::size_t* lengths,
                                         float* output, std::size_t count, double required_bound) {
  auto& p = *impl_;
  p.require_submit(packets, output, count);
  if (!lengths) throw std::invalid_argument("Batch input lengths are required");

  p.launch_decompression(packets, lengths, output, count, required_bound, required_bound != 0.0);
}

void BatchCodecF32::submit_decompression_with_bounds(const void* packets, const std::size_t* lengths,
                                                    float* output, std::size_t count,
                                                    const float* packet_required_bounds) {
  auto& p = *impl_;
  p.require_submit(packets, output, count);
  if (!lengths) throw std::invalid_argument("Batch input lengths are required");
  p.launch_decompression(packets, lengths, output, count,
                              packet_bounds_copy(packet_required_bounds, count), true);
}

void BatchCodecF32::finish_decompression(int* statuses) {
  auto& p = *impl_;
  p.wait(Pending::decompression);
  const auto* errors = p.host_sizes.as<int>();
  for (std::size_t i = 0; i < p.active; ++i) {
    if (statuses) {
      statuses[i] = errors[i];
    } else if (errors[i]) {
      throw std::runtime_error("Invalid native batch packet at slot " + std::to_string(i));
    }
  }
}
}  // namespace compqsim::backend::hip::native_codec
