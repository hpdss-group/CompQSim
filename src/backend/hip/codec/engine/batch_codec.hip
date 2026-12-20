#include "batch_codec.hpp"
#include "batch_backend.hpp"
#include "dither_grid.hpp"
#include "preview_moments.hpp"

#include <hip/hip_runtime.h>
#include <cfloat>
#include <cstdint>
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
  explicit PinnedBuffer(std::size_t n) : bytes(n) {
    if (n) checked(hipHostMalloc(&data, n, hipHostMallocMapped));
  }
  ~PinnedBuffer() { if (data) static_cast<void>(hipHostFree(data)); }
  PinnedBuffer(const PinnedBuffer&) = delete;
  template<class T> T* as() const { return static_cast<T*>(data); }
};

// One 32-lane subgroup covers the full directory. Even a malformed
// directory has at most 32 * 32767 bytes, so its inclusive size fits
// in 20 bits. The next two 6-bit fields count Rice and invalid entries.
constexpr unsigned kDirectoryWidth = BatchQuality::kChunks;
static_assert(kDirectoryWidth == 32 &&
              kDirectoryWidth * batch_chunk_bytes == detail::batch_preview_values * sizeof(float));
constexpr unsigned kSizeMask = detail::batch_rice_size_mask;
constexpr unsigned kPackSlots = 2;
constexpr unsigned kVerifyLanes = 4;
static_assert(detail::batch_max_values * sizeof(float) <= kDirectoryWidth * batch_chunk_bytes);
static_assert(kDirectoryWidth * detail::batch_extent_mask <= kSizeMask);
static_assert(kCopyThreads % kPackSlots == 0 && kCopyThreads / kPackSlots >= 8);
static_assert(detail::batch_rice_size_bits == 20 && detail::batch_rice_groups == 8);

__device__ inline unsigned directory_prefix(unsigned value, unsigned lane) {
  for (unsigned d = 1; d < kDirectoryWidth; d <<= 1) {
    const auto previous = __shfl_up(value, d, kDirectoryWidth);
    if (lane >= d) value += previous;
  }
  return value;
}

struct ChunkPrefix {
  unsigned extent, start, sum;
  __device__ unsigned rice_count() const { return (sum >> 20) & 63u; }
  __device__ bool invalid() const { return sum >> 26; }
};

__device__ inline ChunkPrefix scan_directory(const unsigned short* directory, int chunks,
                                              int bytes, unsigned lane) {
  const bool live = lane < unsigned(chunks);
  const unsigned entry = live ? directory[lane] : 0;
  const unsigned extent = entry & detail::batch_extent_mask;
  const int raw = min(batch_chunk_bytes, bytes - int(lane) * batch_chunk_bytes);
  const bool rice = (entry & detail::batch_rice_bit) != 0;
  const bool bad = live && (!extent || int(extent) > raw ||
      (rice && (raw != batch_chunk_bytes || extent < detail::batch_rice_min || int(extent) == raw)));
  const auto sum = directory_prefix(extent | (unsigned(rice) << 20) | (unsigned(bad) << 26), lane);
  return {extent, (sum & kSizeMask) - extent, sum};
}

// Each block computes offsets for its own stripe. The directory and stock
// lengths stay read-only, so no global offset pass or inter-block wait is needed.
__global__ void scan_pack_staged(const unsigned char* scratch, unsigned char* packets,
                                 std::size_t input_stride, std::size_t packet_stride,
                                 int bytes, int chunks, float bound, const int* stock,
                                 int* sizes, bool shifted, BatchQuality quality) {
  constexpr unsigned width = kCopyThreads / kPackSlots;
  const unsigned tid = threadIdx.x, stripe = blockIdx.x * kPackSlots;
  const std::size_t packet = blockIdx.y;
  auto* native = packets + packet * packet_stride;
  const auto* directory = reinterpret_cast<const unsigned short*>(native + 16);
  __shared__ unsigned starts[kPackSlots], lengths[kPackSlots], invalid;
  if (tid < kDirectoryWidth) {
    const auto prefix = scan_directory(directory, chunks, bytes, tid);
    const unsigned frame = 16 + 2 * chunks;
    if (tid >= stripe && tid < stripe + kPackSlots) {
      starts[tid - stripe] = frame + prefix.start;
      lengths[tid - stripe] = prefix.extent;
    }
    unsigned prior = 0;
    if (!stripe && stock) {
      // Sum original lengths and count prediction flags in separate fields.
      const unsigned saved = tid < unsigned(chunks) ? stock[packet * chunks + tid] : 0;
      prior = directory_prefix((saved & 0x7fffu) | ((saved & 0x8000u) << 5), tid);
    }
    if (tid == kDirectoryWidth - 1) {
      invalid = prefix.invalid();
      if (!stripe) {
        const unsigned stored = frame + (prefix.sum & kSizeMask);
        const unsigned rice = prefix.rice_count();
        // Keep the outer codec's whole-block Raw decision and predictor flag.
        const bool raw = rice && frame + (prior & kSizeMask) + 8 >= unsigned(bytes) &&
                         stored + 8 < unsigned(bytes);
        const unsigned flags = (unsigned(raw) << 26) | (unsigned((prior >> 20) != 0) << 27);
        auto* header = reinterpret_cast<unsigned*>(native);
        if (shifted) {
          if (rice) header[3] |= 0x80000000u;  // Preserve keys and zero-plane flags.
        } else {
          header[0] = bytes;
          header[1] = 0;
          header[3] = rice ? detail::batch_rice_tag : 0u;
        }
        header[2] = __float_as_uint(bound);
        sizes[packet] = prefix.invalid() ? 0 : int(stored | (rice << 20) | flags);
      }
    }
  }
  __syncthreads();
  // Stripe zero has published the header. No other stripe changes the
  // directory, so the packet report needs no grid-wide barrier.
  if (!stripe && quality.reports && tid < kDirectoryWidth)
    finalize_packet<true>(quality.partials, chunks, quality.reports, packets, packet_stride,
                          bound, bytes);
  const unsigned slot = tid / width;
  const unsigned chunk = stripe + slot;
  if (chunk >= unsigned(chunks) || invalid) return;
  const unsigned offset = starts[slot], length = lengths[slot], lane = tid % width;
  const auto* source = scratch + packet * input_stride + chunk * batch_chunk_bytes;
  auto* destination = native + offset;

  // Head and tail use exact byte stores. The middle uses aligned word
  // accesses on both sides. Never fetch past the last complete source word.
  const unsigned head = min(length, (0u - offset) & 3u);
  const unsigned shift = head * 8u;
  const unsigned extra = unsigned(head != 0);
  const unsigned n = length / 4 > extra ? length / 4 - extra : 0;
  if (lane < head) destination[lane] = source[lane];
  const auto* src = reinterpret_cast<const unsigned*>(source);
  auto* dst = reinterpret_cast<unsigned*>(destination + head);
  for (unsigned i = lane; i < n; i += width) {
    const unsigned lo = src[i];
    dst[i] = extra ? __funnelshift_r(lo, src[i + 1], shift) : lo;
  }
  const unsigned tail = head + 4u * n + lane;
  if (tail < length) destination[tail] = source[tail];
}

__device__ bool rice_group_valid_fast(detail::RiceGroup group) {
  // Long codes and literals need the full ordered range check. Only
  // one lane performs it; the final block vote includes its result.
  const unsigned lane = threadIdx.x % kVerifyLanes;
  const auto max_gap = 8 * group.unary_bytes - detail::batch_rice_group;
  if (group.escape_count || max_gap >= (detail::batch_escape >> group.k))
    return lane != 0 || detail::rice_group_valid(group);
  if (!group.unary[group.unary_bytes - 1]) return false;

  // Each subgroup checks a single field. Only aligned, fully contained
  // words use wide loads. Both boundary fragments use byte reads.
  const auto* data = group.unary;
  const unsigned head = (0u - unsigned(reinterpret_cast<std::uintptr_t>(data))) & 3u;
  const auto* words = reinterpret_cast<const unsigned*>(data + head);
  const unsigned n = (group.unary_bytes - head) / 4;
  unsigned ones = lane < head ? __popc(unsigned(data[lane])) : 0;
  const unsigned tail = head + n * 4 + lane;
  if (tail < group.unary_bytes) ones += __popc(unsigned(data[tail]));
  #pragma unroll 4
  for (unsigned j = lane; j < n; j += kVerifyLanes) ones += __popc(words[j]);
  for (int d = kVerifyLanes / 2; d; d >>= 1) ones += __shfl_xor(ones, d, kVerifyLanes);
  return ones == detail::batch_rice_group;
}

// At most 128 bytes. Pass the validated directory lengths with the
// launch instead of staging a separate host-to-device copy.
struct PacketLengths {
  int values[detail::batch_max_packets];
};

template <class Bounds, class Packets>
__global__
__launch_bounds__(kDirectoryWidth* detail::batch_rice_groups* kVerifyLanes) void check_packet(
    Packets packets, std::size_t stride, int bytes, int chunks, PacketLengths sizes, int* offsets,
    int* statuses, int* reported, detail::RiceGroup* descriptors, Bounds required_bounds) {
  const std::size_t packet = blockIdx.x;
  const int stored = sizes.values[packet];
  const int frame = 16 + 2 * chunks;
  const auto* native = detail::packet_at(packets, packet, stride);
  const auto* header = reinterpret_cast<const unsigned long long*>(native);
  const auto* directory = reinterpret_cast<const unsigned short*>(native + 16);
  const float eb = reinterpret_cast<const float*>(native)[2];
  const double required_bound = batch_packet_bound(required_bounds, packet);
  __shared__ int starts[kDirectoryWidth];
  __shared__ bool check_rice;
  const unsigned i = threadIdx.x;
  if (i < kDirectoryWidth) {
    const auto prefix = scan_directory(directory, chunks, bytes, i);
    if (i < unsigned(chunks)) {
      starts[i] = frame + prefix.start;
      offsets[packet * chunks + i] = frame + prefix.start;
    }
    if (i == kDirectoryWidth - 1) {
      const bool shifted = (unsigned(header[0]) >> 31) != 0;
      const bool tagged = shifted ? bool(header[1] >> 63)
                                  : unsigned(header[1] >> 32) == detail::batch_rice_tag;
      const bool any_rice = prefix.rice_count() != 0;
      // Positive extents and exact total imply every prefix fits in stored.
      const bool valid = !prefix.invalid() && any_rice == tagged &&
          stored >= frame && stored <= frame + bytes && frame + int(prefix.sum & kSizeMask) == stored &&
          (shifted ? (unsigned(header[0]) & detail::dgrid_bytes_mask) ==
                         (unsigned(bytes) & detail::dgrid_bytes_mask)
                   : header[0] == static_cast<unsigned long long>(bytes)) &&
          eb >= FLT_MIN && eb <= FLT_MAX / 2 &&
          (required_bound == 0.0 || double(eb) == required_bound);
      check_rice = valid && any_rice;
      if (!check_rice) statuses[packet] = reported[packet] = !valid;
    }
  }
  __syncthreads();
  if (!check_rice) return;

  // Validate every Rice group before any decode block can write this packet.
  const auto chunk = threadIdx.x / kVerifyLanes / detail::batch_rice_groups;
  const auto group = threadIdx.x / kVerifyLanes % detail::batch_rice_groups;
  bool valid = true;
  if (chunk < unsigned(chunks) && (directory[chunk] & detail::batch_rice_bit)) {
    const auto offset = starts[chunk];
    detail::RiceGroup view{};
    valid = detail::rice_group(native + offset, directory[chunk] & detail::batch_extent_mask, group, view) &&
            rice_group_valid_fast(view);
    if (valid && i % kVerifyLanes == 0)
      descriptors[(packet * chunks + chunk) * detail::batch_rice_groups + group] =
          view;
  }
  const auto invalid = __syncthreads_or(!valid);
  if (threadIdx.x == 0) statuses[packet] = reported[packet] = invalid;
  return;
}

}  // namespace

void detail::submit_resident(const detail::ResidentBatch& batch, unsigned count, int bytes,
                             float* output, detail::ResidentScratch* scratch, int* reported,
                             hipStream_t stream) {
  constexpr unsigned threads = kDirectoryWidth * detail::batch_rice_groups * kVerifyLanes;
  static_assert(detail::resident_max_chunks == kDirectoryWidth);
  const int chunks = chunks_for(bytes);
  if (bytes <= 0 || bytes > detail::resident_max_bytes || chunks > detail::resident_max_chunks)
    throw std::invalid_argument("Unsupported resident native FP32 packet geometry");
  PacketLengths sizes{};
  for (unsigned i = 0; i < count; ++i)
    sizes.values[i] = batch.sizes[i];
  check_packet<detail::BatchPacketBounds><<<count, threads, 0, stream>>>(
      batch.packets, 0, bytes, chunks, sizes, scratch->offsets,
      scratch->status, reported, scratch->descriptors, batch.bounds);
  checked(hipGetLastError());
  detail::decode_resident(batch.packets, count, bytes, output, scratch, reported, stream);
}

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
          max_packets * (stride + (chunks_for(bytes) + 1) * sizeof(int)),
          max_packets * sizeof(int)};
}

struct BatchCodecF32::Impl {
  const BatchMemoryRequirements memory;
  const std::size_t maximum;
  const bool rice_enabled;
  const bool predict_enabled;
  const int bytes, chunks;
  const hipStream_t stream;
  // A batch has only one pending operation. Reuse the per-packet word
  // for the encoder's predictor model or the decoder's error status.
  DeviceBuffer scratch, offsets, packet_state;
  PinnedBuffer host_results;
  void* mapped_results = nullptr;
  int device = 0;
  bool dither_replay = false;
  std::uint64_t dither_position = 0;
  std::size_t active = 0;
  Pending pending = Pending::idle;

  Impl(std::size_t values, std::size_t count, hipStream_t borrowed,
       BatchMemoryRequirements requirements, EncodeOptions options)
      : memory(requirements), maximum(count), rice_enabled(options.rice),
        predict_enabled(options.rice && options.predict),
        bytes(values * sizeof(float)), chunks(chunks_for(bytes)), stream(borrowed),
        scratch(count * memory.input_stride), offsets(count * chunks * sizeof(int)),
        packet_state(count * sizeof(int)), host_results(packet_state.bytes) {
    checked(hipGetDevice(&device));
    // Each packet publishes one result in the existing pinned buffer. It
    // is consumed only after the matching stream has completed.
    checked(hipHostGetDevicePointer(&mapped_results, host_results.data, 0));
    const auto workspace = scratch.bytes + offsets.bytes + packet_state.bytes;
    if (workspace != memory.workspace_bytes || host_results.bytes != memory.host_workspace_bytes)
      throw std::runtime_error("Native batch workspace estimate mismatch");
  }

  ~Impl() {
    static_cast<void>(hipStreamSynchronize(stream));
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

  void require_preview(const float* input, const void* packets, const float* preview,
                       BatchQuality quality) const {
    if (bool(quality.partials) != bool(quality.reports))
      throw std::invalid_argument("Quality requires packet reports and chunk workspace");
    // Preview/Rice/predict/dither encode whole 16 KiB chunks, so any
    // whole-chunk byte length qualifies (not only the full 512 KiB slot);
    // a partial final chunk cannot be previewed.
    if ((preview || quality.reports) && (bytes % detail::batch_chunk_bytes != 0 ||
                    preview == input || static_cast<const void*>(preview) == packets ||
                    (reinterpret_cast<std::uintptr_t>(preview) & 7)))
      throw std::invalid_argument(
          "Encode preview requires whole-chunk aligned disjoint native slots");
  }

  void launch_compression(const float* input, void* packets, std::size_t count, float bound,
                          float* preview, bool enable_dither_grid, DitherRuns support,
                          BatchQuality quality) {
    active = count;
    pending = Pending::compression;
    const auto stride = memory.packet_stride;
    auto* data = static_cast<unsigned char*>(packets);
    auto* scratch_bytes = scratch.as<unsigned char>();
    auto* encoded_offsets = offsets.as<int>();
    auto* models = packet_state.as<int>();
    const bool measured = preview || quality.reports;
    detail::encode_batch_chunks(input, scratch_bytes, data, bytes, chunks,
                                memory.input_stride, stride, count, bound, stream, preview,
                                measured && rice_enabled ? encoded_offsets : nullptr,
                                measured && predict_enabled ? models : nullptr,
                                enable_dither_grid, support, quality.partials, dither_replay,
                                dither_replay ? &dither_position : nullptr);
    const dim3 stripes((chunks + kPackSlots - 1) / kPackSlots, count);
    scan_pack_staged<<<stripes, kCopyThreads, 0, stream>>>(
        scratch_bytes, data, memory.input_stride, stride, bytes, chunks, bound,
        measured && rice_enabled ? encoded_offsets : nullptr, static_cast<int*>(mapped_results),
        measured && enable_dither_grid, quality);
    checked(hipGetLastError());
  }

  template <class Bounds>
  void launch_decompression(const void* packets, const std::size_t* lengths,
                                 float* output, std::size_t count, const Bounds& bounds,
                                 bool defer_invalid_lengths) {
    PacketLengths encoded_sizes{};
    const auto capacity = native_capacity(bytes);
    for (std::size_t i = 0; i < count; ++i) {
      if (lengths[i] < static_cast<std::size_t>(16 + 2 * chunks) || lengths[i] > capacity) {
        if (!defer_invalid_lengths) throw std::invalid_argument("Invalid native batch input packet length");
        encoded_sizes.values[i] = 0;
      } else {
        encoded_sizes.values[i] = static_cast<int>(lengths[i]);
      }
    }
    active = count;
    pending = Pending::decompression;
    auto* encoded_offsets = offsets.as<int>();
    auto* decoded_statuses = packet_state.as<int>();
    const auto* data = static_cast<const unsigned char*>(packets);
    const auto stride = memory.packet_stride;
    constexpr unsigned threads = kDirectoryWidth * detail::batch_rice_groups * kVerifyLanes;
    // Reuse idle encode scratch. Rice implies at least one full 16-KiB
    // chunk; the complete set of validated views fits within that space.
    static_assert(kDirectoryWidth * detail::batch_rice_groups * sizeof(detail::RiceGroup) <= batch_chunk_bytes);
    auto* descriptors = scratch.as<detail::RiceGroup>();
    // The preflight publishes one result per packet. A subsequent
    // RZE failure can replace it. Host consumption still waits on the stream.
    auto* reported = static_cast<int*>(mapped_results);
    check_packet<Bounds><<<count, threads, 0, stream>>>(
        data, stride, bytes, chunks, encoded_sizes, encoded_offsets, decoded_statuses, reported, descriptors, bounds);
    checked(hipGetLastError());
    detail::decode_batch_chunks(data, output, encoded_offsets, decoded_statuses, reported,
                                descriptors, bytes, chunks, memory.input_stride, stride, count, stream);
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

void BatchCodecF32::set_dither_replay(bool enabled) { impl_->dither_replay = enabled; }

void BatchCodecF32::submit_compression(const float* input, void* packets, std::size_t count,
                                      float bound) {
  submit_compression(input, packets, count, bound, nullptr);
}

void BatchCodecF32::submit_compression(const float* input, void* packets, std::size_t count,
                                      float bound, float* encoded_preview,
                                      bool enable_dither_grid, DitherRuns support,
                                      BatchQuality quality) {
  auto& p = *impl_;
  p.require_submit(input, packets, count);
  p.require_preview(input, packets, encoded_preview, quality);
  check_encode_bound(bound);
  p.launch_compression(input, packets, count, bound, encoded_preview, enable_dither_grid, support, quality);
}

void BatchCodecF32::finish_compression(std::size_t* lengths, bool defer_invalid_extent) {
  auto& p = *impl_;
  if (!lengths) throw std::invalid_argument("Batch output lengths are required");
  p.wait(Pending::compression);
  const auto capacity = native_capacity(p.bytes);
  for (std::size_t i = 0; i < p.active; ++i) {
    const auto encoded = p.host_results.as<int>()[i];
    const bool preserve_raw = (encoded & (1 << 26)) != 0;
    const auto length = encoded & detail::batch_rice_size_mask;
    if (preserve_raw && defer_invalid_extent) {
      lengths[i] = 0;
      continue;
    }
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
  const auto* errors = p.host_results.as<int>();
  for (std::size_t i = 0; i < p.active; ++i) {
    // Precheck failures leave the slot untouched. A malformed inner RZE
    // stream discovered during parallel expansion invalidates the batch.
    if (errors[i] == 2) throw std::runtime_error("Corrupt RZE stream in native batch");
    if (statuses) {
      statuses[i] = errors[i];
    } else if (errors[i]) {
      throw std::runtime_error("Invalid native batch packet at slot " + std::to_string(i));
    }
  }
}
}  // namespace compqsim::backend::hip::native_codec
