#include "hippfpl/batch_codec.hpp"
#include <hippfpl/rate_probe.hpp>
#include <hippfpl/dither_grid.hpp>
#include "pcodec/detail/batch_backend.hpp"
#include "pfpl/backend.hpp"
#include "pfpl/batch_backend.hpp"

#include <hip/hip_runtime.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace hippfpl {
namespace {
using detail::batch_chunk_bytes;
using detail::batch_packet_bound;
using detail::checked;
constexpr unsigned kCopyThreads = 256;
constexpr std::size_t kPcodecMinPacket = 88;

enum class Pending { idle, compression, decompression };

std::size_t align8(std::size_t bytes) { return (bytes + 7) & ~std::size_t(7); }
std::size_t chunks_for(std::size_t bytes) { return (bytes + batch_chunk_bytes - 1) / batch_chunk_bytes; }
std::size_t pfpl_capacity(std::size_t bytes) { return 16 + 2 * chunks_for(bytes) + bytes; }

std::size_t direct_quote_plan_bytes(CodecKind kind, std::size_t values, std::size_t packets) {
  static const bool enabled = [] {
    const auto on = [](const char* key) {
      const auto* value = std::getenv(key);
      return value && value[0] == '1' && value[1] == '\0';
    };
    return on("COMPQSIM_PFPL_BUDGET_LATE_PACK") && on("COMPQSIM_PFPL_BUDGET_LATE_PACK_DIRECT") &&
           on("COMPQSIM_PFPL_RICE");
  }();
  if (!enabled || kind != CodecKind::kRaw || values != 2 * 65536) return 0;
  return packets * chunks_for(values * sizeof(float)) * detail::batch_rice_groups *
         detail::batch_deferred_rice_plan_bytes;
}


void check_encode_bound(float bound) {
  if (!(bound >= std::numeric_limits<float>::min() && bound <= std::numeric_limits<float>::max() / 2))
    throw std::invalid_argument("ABS bound is outside the native normal scalar range");
}

detail::BatchPacketBounds packet_bounds_copy(const float* bounds, std::size_t count) {
  if (!bounds) throw std::invalid_argument("Missing PFPL packet bounds");
  detail::BatchPacketBounds result{};
  for (std::size_t i = 0; i < count; ++i) {
    check_encode_bound(bounds[i]);
    result.values[i] = bounds[i];
  }
  return result;
}

const pcodec::detail::BatchBackend& pcodec_backend(std::size_t values) {
  return values == 65536 ? pcodec::detail::batch_f32_half_backend()
                         : pcodec::detail::batch_f32_full_backend();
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

template <bool CheckExtent, class Bounds>
__global__ void prepare_packet(unsigned char* packets, std::size_t stride, int bytes,
                               int chunks, Bounds bounds, int* offsets, int* sizes, bool rice_enabled, bool shifted) {
  const std::size_t packet = blockIdx.x;
  auto* native = packets + packet * stride;
  auto* header = reinterpret_cast<unsigned long long*>(native);
  if (!shifted) {
    header[0]=bytes;
    header[1]=__float_as_uint(batch_packet_bound(bounds,packet));
  } else reinterpret_cast<unsigned*>(native)[2]=__float_as_uint(batch_packet_bound(bounds,packet));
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
                               const int* offsets, int chunks, const int* sizes, int deferred_raw_bytes = 0) {
  const std::size_t packet = blockIdx.y;
  if constexpr (CheckExtent) {
    const auto encoded = sizes[packet];
    if (!encoded || (deferred_raw_bytes && ((encoded & (1 << 26)) ||
        (encoded & detail::batch_rice_size_mask) + 8 >= deferred_raw_bytes))) return;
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
                             Bounds required_bounds, bool allow_rice) {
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
                 (shifted ? (unsigned(header[0])&detail::dgrid_bytes_mask)==unsigned(bytes) && allow_rice : header[0]==static_cast<unsigned long long>(bytes)) &&
                 eb >= FLT_MIN && eb <= FLT_MAX / 2 &&
                 (required_bound == 0.0 || double(eb) == required_bound) && (!tagged || allow_rice);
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

BatchMemoryRequirements BatchCodecF32::estimate(CodecKind kind, std::size_t values,
                                                std::size_t max_packets) {
  switch (kind) {
    case CodecKind::kRaw:
    case CodecKind::kXor: {
      if (!values || values > detail::batch_max_values ||
          !max_packets || max_packets > detail::batch_max_packets)
        throw std::invalid_argument("Unsupported PFPL FP32 Raw/XOR batch geometry");
      const auto bytes = values * sizeof(float);
      const auto stride = align8(bytes);
      return {stride, align8(pfpl_capacity(bytes)),
              max_packets * (stride + (chunks_for(bytes) + 2) * sizeof(int)) +
                  direct_quote_plan_bytes(kind, values, max_packets),
              max_packets * sizeof(int)};
    }
    case CodecKind::kPcodec: {
      if ((values != 65536 && values != 131072) || !max_packets ||
          max_packets > std::size_t(INT_MAX - 262176) / (values * sizeof(float)))
        throw std::invalid_argument("Pcodec batch requires 65536 or 131072 FP32 words per packet");
      const auto stride = values * sizeof(float);
      const auto lengths = max_packets * sizeof(unsigned long long);
      return {stride, values * 16 + 65536,
              pcodec_backend(values).estimate_workspace(max_packets * stride) + lengths,
              lengths + max_packets * sizeof(int)};
    }
    default:
      throw std::invalid_argument("Unknown batch codec kind");
  }
}

struct BatchCodecF32::Impl {
  const BatchMemoryRequirements memory;
  const std::size_t maximum;
  const bool use_xor;
  const bool rice_enabled;
  const bool predict_enabled;
  std::uint64_t rice_chunks = 0, rice_packets = 0, predict_packets = 0;
  const int bytes, chunks;
  const hipStream_t stream;
  const pcodec::detail::BatchBackend* pcodec;
  DeviceBuffer scratch, offsets, sizes, statuses, deferred_rice_plans;
  PinnedBuffer host_sizes, host_statuses;
  int device = 0;
  void* model_workspace = nullptr;
  std::size_t active = 0;
  Pending pending = Pending::idle;
  void* deferred_packet_buffer = nullptr;

  Impl(CodecKind kind, std::size_t values, std::size_t count, hipStream_t borrowed,
       BatchMemoryRequirements requirements)
      : memory(requirements), maximum(count), use_xor(kind == CodecKind::kXor),
        rice_enabled(kind == CodecKind::kRaw && [] {
          const auto* value = std::getenv("COMPQSIM_PFPL_RICE");
          return value && value[0] == '1' && value[1] == '\0';
        }()), predict_enabled(rice_enabled && [] {
          const auto* value = std::getenv("COMPQSIM_PFPL_PREDICT");
          return value && value[0] == '1' && value[1] == '\0';
        }()),
        bytes(values * sizeof(float)), chunks(chunks_for(bytes)), stream(borrowed),
        pcodec(kind == CodecKind::kPcodec ? &pcodec_backend(values) : nullptr),
        scratch(pcodec ? 0 : count * memory.input_stride),
        offsets(pcodec ? 0 : count * chunks * sizeof(int)),
        sizes(count * (pcodec ? sizeof(unsigned long long) : sizeof(int))),
        statuses(pcodec ? 0 : count * sizeof(int)),
        deferred_rice_plans(direct_quote_plan_bytes(kind, values, count)),
        host_sizes(sizes.bytes), host_statuses(pcodec ? count * sizeof(int) : 0) {
    checked(hipGetDevice(&device));
    if (pcodec) model_workspace = pcodec->create(count * memory.input_stride);
    const auto workspace = scratch.bytes + offsets.bytes + sizes.bytes + statuses.bytes + deferred_rice_plans.bytes +
        (pcodec ? pcodec->workspace(model_workspace) : 0);
    if (workspace != memory.workspace_bytes ||
        host_sizes.bytes + host_statuses.bytes != memory.host_workspace_bytes) {
      if (pcodec) pcodec->destroy(model_workspace);
      throw std::runtime_error("Native batch workspace estimate mismatch");
    }
  }

  ~Impl() {
    static_cast<void>(hipStreamSynchronize(stream));
    if (pcodec) pcodec->destroy(model_workspace);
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

  void require_submit(const void* input, const void* output, const void* packets,
                      std::size_t count) const {
    require_device();
    if (pending != Pending::idle) throw std::logic_error("A codec batch is already pending");
    const auto aligned = pcodec ? reinterpret_cast<std::uintptr_t>(packets)
        : reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(output);
    if (!input || !output || input == output || !count || count > maximum || (aligned & 7))
      throw std::invalid_argument("Batch requires aligned slots, disjoint buffers and a valid count");
  }

  void require_preview(const float* input, const void* packets, const float* preview) const {
    if (preview && (pcodec || use_xor || bytes != 2 * 65536 * int(sizeof(float)) ||
                    preview == input || static_cast<const void*>(preview) == packets ||
                    (reinterpret_cast<std::uintptr_t>(preview) & 7)))
      throw std::invalid_argument("Encode preview requires full aligned disjoint PFPL Raw slots");
  }

  template <class Bounds>
  void launch_pfpl_compression(const float* input, void* packets, std::size_t count, const Bounds& bounds,
                               float* preview, bool defer_payload = false) {
    const bool deferred = defer_payload && preview && rice_enabled;
    deferred_packet_buffer = deferred ? packets : nullptr;
    active = count;
    pending = Pending::compression;
    const auto stride = memory.packet_stride;
    auto* data = static_cast<unsigned char*>(packets);
    auto* scratch_bytes = scratch.as<unsigned char>();
    auto* encoded_offsets = offsets.as<int>();
    auto* encoded_sizes = sizes.as<int>();
    detail::encode_batch_chunks(use_xor, input, scratch_bytes, data, bytes, chunks,
                                memory.input_stride, stride, count, bounds, stream, preview,
                                preview && rice_enabled ? encoded_offsets : nullptr,
                                preview && predict_enabled ? encoded_sizes : nullptr, deferred,
                                deferred ? deferred_rice_plans.data : nullptr);
    if (preview) {
      prepare_packet<true, Bounds><<<count, 1, 0, stream>>>(
          data, stride, bytes, chunks, bounds, encoded_offsets, encoded_sizes,
          preview && rice_enabled,preview && !use_xor && detail::in_dither_grid_scope());
      checked(hipGetLastError());
      if (!deferred)
        compact_packet<true><<<dim3(chunks, count), kCopyThreads, 0, stream>>>(
            scratch_bytes, data, memory.input_stride, stride, encoded_offsets, chunks, encoded_sizes);
    } else {
      prepare_packet<false, Bounds><<<count, 1, 0, stream>>>(
          data, stride, bytes, chunks, bounds, encoded_offsets, encoded_sizes,
          preview && rice_enabled,preview && !use_xor && detail::in_dither_grid_scope());
      checked(hipGetLastError());
      compact_packet<false><<<dim3(chunks, count), kCopyThreads, 0, stream>>>(
          scratch_bytes, data, memory.input_stride, stride, encoded_offsets, chunks, nullptr);
    }
    checked(hipGetLastError());
    checked(hipMemcpyAsync(host_sizes.data, encoded_sizes, count * sizeof(int),
                           hipMemcpyDeviceToHost, stream));
  }

  template <class Bounds>
  void launch_pfpl_decompression(const void* packets, const std::size_t* lengths,
                                 float* output, std::size_t count, const Bounds& bounds,
                                 bool defer_invalid_lengths) {
    auto* encoded_sizes = sizes.as<int>();
    auto* host = host_sizes.as<int>();
    const auto capacity = pfpl_capacity(bytes);
    for (std::size_t i = 0; i < count; ++i) {
      if (lengths[i] < static_cast<std::size_t>(16 + 2 * chunks) || lengths[i] > capacity) {
        if (!defer_invalid_lengths) throw std::invalid_argument("Invalid PFPL batch input packet length");
        host[i] = 0;
      } else {
        host[i] = lengths[i];
      }
    }
    active = count;
    pending = Pending::decompression;
    deferred_packet_buffer = nullptr;
    auto* encoded_offsets = offsets.as<int>();
    auto* decoded_statuses = statuses.as<int>();
    const auto* data = static_cast<const unsigned char*>(packets);
    const auto stride = memory.packet_stride;
    checked(hipMemcpyAsync(encoded_sizes, host, count * sizeof(int), hipMemcpyHostToDevice, stream));
    check_packet<Bounds><<<count, detail::batch_max_packets * detail::batch_rice_groups, 0, stream>>>(data, stride, bytes, chunks, encoded_sizes,
                                                 encoded_offsets, decoded_statuses, bounds, !use_xor);
    checked(hipGetLastError());
    detail::decode_batch_chunks(use_xor, data, output, encoded_offsets, decoded_statuses, bytes,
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

BatchCodecF32::BatchCodecF32(CodecKind kind, std::size_t values, std::size_t max_packets,
                             hipStream_t borrowed) {
  if (!borrowed) throw std::invalid_argument("Batch requires a non-null caller-owned HIP stream");
  impl_ = std::make_unique<Impl>(kind, values, max_packets, borrowed,
                                 estimate(kind, values, max_packets));
}
BatchCodecF32::~BatchCodecF32() = default;

BatchMemoryRequirements BatchCodecF32::memory_requirements() const noexcept { return impl_->memory; }
hipStream_t BatchCodecF32::stream() const noexcept { return impl_->stream; }

void BatchCodecF32::submit_compression(const float* input, void* packets, std::size_t count,
                                      float bound) {
  submit_compression(input, packets, count, bound, nullptr);
}

void BatchCodecF32::submit_compression(const float* input, void* packets, std::size_t count,
                                      float bound, float* encoded_preview, bool defer_payload) {
  auto& p = *impl_;
  p.require_submit(input, packets, packets, count);
  p.require_preview(input, packets, encoded_preview);
  check_encode_bound(bound);
  if (p.pcodec) {
    p.active = count;
    p.pending = Pending::compression;
    p.pcodec->encode(p.model_workspace, input, packets, p.memory.packet_stride, count, double(bound),
                     p.host_sizes.as<unsigned long long>(), stream());
    return;
  }
  p.launch_pfpl_compression(input, packets, count, bound, encoded_preview, defer_payload);
}

void BatchCodecF32::submit_compression(const float* input, void* packets, std::size_t count,
                                      const float* packet_bounds, float* encoded_preview) {
  auto& p = *impl_;
  p.require_submit(input, packets, packets, count);
  if (p.pcodec) throw std::invalid_argument("Only PFPL supports distinct packet bounds");
  p.require_preview(input, packets, encoded_preview);
  p.launch_pfpl_compression(input, packets, count, packet_bounds_copy(packet_bounds, count), encoded_preview);
}

bool BatchCodecF32::materialize_compression(void* packets, hipStream_t consumer_stream) {
  auto& p = *impl_;
  if (!p.deferred_packet_buffer) return false;
  p.require_device();
  if (!consumer_stream || p.pending != Pending::idle || packets != p.deferred_packet_buffer)
    throw std::logic_error("Deferred PFPL payload requires a finished matching quote");
  auto* data = static_cast<unsigned char*>(packets);
  auto* scratch = p.scratch.as<unsigned char>();
  const auto* sizes = p.sizes.as<int>();
  const auto stride = p.memory.packet_stride;
  if (p.deferred_rice_plans.data) {
    detail::emit_deferred_direct_chunks(scratch, data, p.bytes, p.chunks, p.memory.input_stride,
        stride, p.active, sizes, p.offsets.as<int>(), p.deferred_rice_plans.data,
        p.predict_enabled, consumer_stream);
  } else {
    detail::emit_deferred_chunks(scratch, data, p.bytes, p.chunks, p.memory.input_stride,
                                 stride, p.active, sizes, p.predict_enabled, consumer_stream);
    compact_packet<true><<<dim3(p.chunks, p.active), kCopyThreads, 0, consumer_stream>>>(
        scratch, data, p.memory.input_stride, stride, p.offsets.as<int>(), p.chunks, sizes, p.bytes);
    checked(hipGetLastError());
  }
  p.deferred_packet_buffer = nullptr;
  return true;
}

void BatchCodecF32::finish_compression(std::size_t* lengths, bool defer_invalid_extent) {
  auto& p = *impl_;
  if (!lengths || (p.pcodec && defer_invalid_extent))
    throw std::invalid_argument("Batch output lengths are required and only PFPL can defer invalid extents");
  p.wait(Pending::compression);
  if (p.pcodec) {
    const auto* sizes = p.host_sizes.as<unsigned long long>();
    for (std::size_t i = 0; i < p.active; ++i) {
      if (!sizes[i] || sizes[i] > p.memory.packet_stride)
        throw std::runtime_error("Invalid Pcodec batch packet size");
      lengths[i] = sizes[i];
    }
    return;
  }
  const auto capacity = pfpl_capacity(p.bytes);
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
      if (!defer_invalid_extent) throw std::runtime_error("Invalid PFPL batch output packet length");
      lengths[i] = 0;
    } else {
      lengths[i] = length;
    }
  }
}

void BatchCodecF32::submit_decompression(const void* packets, const std::size_t* lengths,
                                         float* output, std::size_t count, double required_bound) {
  auto& p = *impl_;
  p.require_submit(packets, output, packets, count);
  if (!lengths || (p.pcodec && required_bound != 0.0))
    throw std::invalid_argument("Batch input lengths are required and only PFPL can check a required bound");
  const auto stride = p.memory.packet_stride;
  if (p.pcodec) {
    auto* sizes = p.host_sizes.as<unsigned long long>();
    for (std::size_t i = 0; i < count; ++i) {
      if (lengths[i] < kPcodecMinPacket || lengths[i] > stride)
        throw std::invalid_argument("Invalid Pcodec batch input packet size");
      sizes[i] = lengths[i];
    }
    p.active = count;
    p.pending = Pending::decompression;
    checked(hipMemcpyAsync(p.sizes.data, sizes, count * sizeof(*sizes),
                           hipMemcpyHostToDevice, stream()));
    p.pcodec->decode(p.model_workspace, packets, stride, p.sizes.as<unsigned long long>(),
                     output, count, p.host_statuses.as<int>(), stream());
    return;
  }

  p.launch_pfpl_decompression(packets, lengths, output, count, required_bound, required_bound != 0.0);
}

void BatchCodecF32::submit_decompression_with_bounds(const void* packets, const std::size_t* lengths,
                                                    float* output, std::size_t count,
                                                    const float* packet_required_bounds) {
  auto& p = *impl_;
  p.require_submit(packets, output, packets, count);
  if (!lengths || p.pcodec)
    throw std::invalid_argument("Batch input lengths are required and only PFPL checks packet bounds");
  p.launch_pfpl_decompression(packets, lengths, output, count,
                              packet_bounds_copy(packet_required_bounds, count), true);
}

void BatchCodecF32::finish_decompression(int* statuses) {
  auto& p = *impl_;
  if (p.pcodec && statuses)
    throw std::invalid_argument("Only PFPL can defer batch packet status");
  p.wait(Pending::decompression);
  const auto* errors = (p.pcodec ? p.host_statuses : p.host_sizes).as<int>();
  for (std::size_t i = 0; i < p.active; ++i) {
    if (statuses) {
      statuses[i] = errors[i];
    } else if (errors[i]) {
      if (p.pcodec)
        throw std::runtime_error("Pcodec batch packet " + std::to_string(i) +
                                 " failed decode with status " + std::to_string(errors[i]));
      throw std::runtime_error("Invalid PFPL batch packet at slot " + std::to_string(i));
    }
  }
}
}  // namespace hippfpl
