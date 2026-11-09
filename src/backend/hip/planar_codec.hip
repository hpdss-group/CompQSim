#include "backend/hip/planar_codec.hpp"
#include "compression/native_packet.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if COMPQSIM_HIPPFPL
#include <hippfpl/batch_codec.hpp>
#include <hippfpl/codec.hpp>
#endif

namespace compqsim::backend::hip {
namespace {
using compression::BlockQuality;
using compression::PayloadLayout;
using compression::PlaneKind;
constexpr unsigned kThreads = 256;
constexpr unsigned kMaxPartials = 512;
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void checked(hipError_t result, const char* operation) {
  if (result != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: planar ") + operation + ": " +
                             hipGetErrorString(result));
  }
}

// The first five values and value[7] are sums; values[5:7] are maxima.
// Flags are counts. Shared memory and host readback use this fixed POD only.
struct Reduction {
  double value[8];
  unsigned long long flags[4];
};
static_assert(sizeof(Reduction) == 96);

// Preserve moments while the second, numerically stable residual pass reuses
// partials. Both reductions and the exact projection used on device return in
// one readback. This adds only 112 bytes to the existing reduction workspace.
struct QualityReduction {
  Reduction sums;
  Reduction tail;
  double projection[2];
};
static_assert(sizeof(QualityReduction) == 208);
constexpr std::uint64_t reduction_bytes(unsigned blocks) {
  return std::uint64_t(blocks) * sizeof(Reduction) +
      sizeof(QualityReduction);
}

__device__ void combine(Reduction& a, const Reduction& b) {
  for (unsigned j = 0; j < 5; ++j) a.value[j] += b.value[j];
  a.value[5] = fmax(a.value[5], b.value[5]);
  a.value[6] = fmax(a.value[6], b.value[6]);
  a.value[7] += b.value[7];
  for (unsigned j = 0; j < 4; ++j) a.flags[j] += b.flags[j];
  return;
}

__device__ void finish_partial(Reduction local, Reduction* shared, Reduction* out) {
  shared[threadIdx.x] = local;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) combine(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = shared[0];
  return;
}

__device__ void reduce_final_partials(const Reduction* partial, unsigned count,
                                      Reduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial(local, shared, out);
  return;
}

__global__ void reduce_final(const Reduction* partial, unsigned count, Reduction* out) {
  __shared__ Reduction shared[kThreads];
  reduce_final_partials(partial, count, out, shared);
}

__device__ void project_partials(const Reduction* partial, unsigned count,
                                 QualityReduction* out, Reduction* shared) {
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial(local, shared, &out->sums);
  if (threadIdx.x == 0) {
    out->projection[0] = 0.0;
    out->projection[1] = 0.0;
    if (!shared[0].flags[0] && shared[0].value[0] > 0.0) {
      // Match std::complex<double> / double: separate rounded component
      // divisions, not multiplication by an approximate reciprocal.
      out->projection[0] = __ddiv_rn(shared[0].value[2], shared[0].value[0]);
      out->projection[1] = __ddiv_rn(shared[0].value[3], shared[0].value[0]);
    }
  }
}

__global__ void reduce_quality_moments(const Reduction* partial, unsigned count,
                                      QualityReduction* out) {
  __shared__ Reduction shared[kThreads];
  project_partials(partial, count, out, shared);
}

__device__ bool invalid_quantization(float value, float inverse) {
  const float scaled = value * inverse;
  const float rounded = roundf(scaled);
  bool invalid = !isfinite(value) || !isfinite(scaled) || !isfinite(rounded) ||
                 double(rounded) < -2147483648.0 || double(rounded) >= 2147483648.0;
  return invalid;
}

template<bool CheckRange, bool PerPlaneRange = false, WorkspaceLayout InputLayout = WorkspaceLayout::kAoS>
__device__ void scan_components_partial(ConstComplexView input, std::size_t n,
                                        Reduction* partial, float bound, Reduction* shared) {
  Reduction local{};
  const float inverse = CheckRange ? 0.5f / bound : 0.0f;
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 v = load<InputLayout>(input, i);
    const float values[2] = {v.x, v.y};
    for (unsigned p = 0; p < 2; ++p) {
      const unsigned bits = __float_as_uint(values[p]);
      local.flags[p + 2] += bits != 0u;
      // value[7] is an otherwise unused additive slot. The integer count is
      // exactly representable for every supported native input extent.
      if constexpr (CheckRange) {
        const bool invalid = invalid_quantization(values[p], inverse);
        if constexpr (PerPlaneRange) local.flags[p] += invalid;
        else local.value[7] += invalid;
      }
      if (!isfinite(values[p])) {
        ++local.flags[p];
      }
    }
  }
  finish_partial(local, shared, partial);
  return;
}

template<bool CheckRange, bool PerPlaneRange = false, WorkspaceLayout InputLayout = WorkspaceLayout::kAoS>
__global__ void scan_components(ConstComplexView input, std::size_t n,
                                Reduction* partial, float bound) {
  __shared__ Reduction shared[kThreads];
  scan_components_partial<CheckRange, PerPlaneRange, InputLayout>(input, n, partial, bound, shared);
}



template <WorkspaceLayout InputLayout>
__device__ void moments_partial(ConstComplexView input, const float* real, const float* imaginary,
                                std::size_t n, bool exact, bool interleaved,
                                Reduction* partial, Reduction* shared) {
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 u = load<InputLayout>(input, i);
    const float2 v = exact ? u : interleaved ? reinterpret_cast<const float2*>(real)[i]
                                           : make_float2(real[i], imaginary[i]);
    if (!isfinite(u.x) || !isfinite(u.y) || !isfinite(v.x) || !isfinite(v.y)) {
      ++local.flags[0];
      continue;
    }
    const double ar = double(u.x), ai = double(u.y), br = double(v.x), bi = double(v.y);
    const double nn = ar * ar + ai * ai;
    local.value[0] += nn;
    // Explicit exact expressions avoid contraction residue in a*b-b*a.
    local.value[1] += exact ? nn : br * br + bi * bi;
    local.value[2] += exact ? nn : ar * br + ai * bi;
    local.value[3] += exact ? 0.0 : ar * bi - ai * br;
    const double re = br - ar, im = bi - ai;
    local.value[4] += re * re + im * im;
    local.value[5] = fmax(local.value[5], fabs(re));
    local.value[6] = fmax(local.value[6], fabs(im));
  }
  finish_partial(local, shared, partial);
  return;
}

template <WorkspaceLayout InputLayout>
__global__ void moments(ConstComplexView input, const float* real, const float* imaginary,
                        std::size_t n,
                        bool exact, bool interleaved, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  moments_partial<InputLayout>(input, real, imaginary, n, exact, interleaved, partial, shared);
}

__device__ Reduction plane_error_values(const float* input, const float* decoded, std::size_t n) {
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    if (!isfinite(input[i]) || !isfinite(decoded[i])) {
      ++local.flags[0];
    } else {
      local.value[5] = fmax(local.value[5], fabs(double(decoded[i]) - double(input[i])));
    }
  }
  return local;
}

__global__ void plane_error(const float* input, const float* decoded, std::size_t n,
                            Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  finish_partial(plane_error_values(input, decoded, n), shared, partial);
}

template <WorkspaceLayout InputLayout>
__device__ void residuals_partial(ConstComplexView input, const float* real, const float* imaginary,
                                  std::size_t n, bool exact, bool interleaved,
                                  Reduction* partial, const QualityReduction* quality,
                                  Reduction* shared) {
  Reduction local{};
  if (quality->sums.flags[0]) {
    if (threadIdx.x == 0) partial[blockIdx.x] = local;
    return;
  }
  const double cr = quality->projection[0];
  const double ci = quality->projection[1];
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 u = load<InputLayout>(input, i);
    const float2 v = exact ? u : interleaved ? reinterpret_cast<const float2*>(real)[i]
                                           : make_float2(real[i], imaginary[i]);
    if (!isfinite(u.x) || !isfinite(u.y) || !isfinite(v.x) || !isfinite(v.y)) continue;
    const double ar = double(u.x), ai = double(u.y);
    const double rr = exact ? 0.0 : double(v.x) - (cr * ar - ci * ai);
    const double ri = exact ? 0.0 : double(v.y) - (cr * ai + ci * ar);
    local.value[0] += rr * rr + ri * ri;
    local.value[1] += ar * rr + ai * ri;
    local.value[2] += ar * ri - ai * rr;
  }
  finish_partial(local, shared, partial);
  return;
}

template <WorkspaceLayout InputLayout>
__global__ void residuals(ConstComplexView input, const float* real, const float* imaginary,
                          std::size_t n,
                          bool exact, bool interleaved,
                          Reduction* partial, const QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  residuals_partial<InputLayout>(input, real, imaginary, n, exact, interleaved, partial, quality, shared);
}



__global__ void pack_planes(ConstComplexView input, std::size_t n, float2* output) {
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step)
    output[i] = load<WorkspaceLayout::kSoA>(input, i);
  return;
}

__global__ void unpack_planes(const float2* input, std::size_t n, ComplexView output) {
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step)
    store<WorkspaceLayout::kSoA>(output, i, input[i]);
  return;
}

// The same bounded byte validator serves host ingress and device decode.
__device__ bool valid_native_packet(const unsigned char* packet, std::size_t stored,
                                    std::size_t n, bool pcodec, double eb) {
  const auto bound_bits = pcodec ? static_cast<unsigned long long>(__double_as_longlong(eb))
                                : static_cast<unsigned long long>(__float_as_uint(float(eb)));
  return compression::native_packet_valid(packet, stored, n * sizeof(float), pcodec, bound_bits);
}

__global__ void validate_native_packet(const unsigned char* packet, std::size_t stored,
                                       std::size_t n, bool pcodec, double eb, Reduction* result) {
  Reduction out{};
  out.flags[0] = !valid_native_packet(packet, stored, n, pcodec, eb);
  *result = out;
}

#if COMPQSIM_HIPPFPL
template<std::size_t Width>
struct EncodeScanViews {
  ConstComplexView inputs[Width];
};

template<WorkspaceLayout Layout, std::size_t Width>
__global__ void scan_encode_batch_kernel(EncodeScanViews<Width> views, std::size_t n,
                                       Reduction* partial, float bound) {
  __shared__ Reduction shared[kThreads];
  // gridDim.x and blockIdx.x preserve the existing per-input lane traversal.
  scan_components_partial<true, Layout == WorkspaceLayout::kSoA, Layout>(
      views.inputs[blockIdx.y], n,
      partial + std::size_t(blockIdx.y) * gridDim.x, bound, shared);
  return;
}

__global__ void reduce_final_encode_batch(const Reduction* partial, unsigned count,
                                         Reduction* out) {
  __shared__ Reduction shared[kThreads];
  reduce_final_partials(partial + std::size_t(blockIdx.y) * count, count,
                        out + blockIdx.y, shared);
  return;
}

struct PcodecQualityView {
  ConstComplexView original;
  const float* real;
  const float* imaginary;
};
template<std::size_t Width>
struct PcodecQualityViews {
  PcodecQualityView blocks[Width]{};
};

template <WorkspaceLayout Layout, std::size_t Width>
__global__ void moments_pcodec_batch(PcodecQualityViews<Width> views, std::size_t n, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  const auto view = views.blocks[blockIdx.y];
  moments_partial<Layout>(view.original, view.real, view.imaginary, n, false,
                          Layout == WorkspaceLayout::kAoS,
                          partial + std::size_t(blockIdx.y) * gridDim.x, shared);
  return;
}

__global__ void project_pcodec_batch(const Reduction* partial, unsigned count,
                                     QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  project_partials(partial + std::size_t(blockIdx.y) * count, count,
                                 quality + blockIdx.y, shared);
  return;
}

template <WorkspaceLayout Layout, std::size_t Width>
__global__ void residuals_pcodec_batch(PcodecQualityViews<Width> views, std::size_t n,
                                       Reduction* partial, const QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  const auto view = views.blocks[blockIdx.y];
  residuals_partial<Layout>(view.original, view.real, view.imaginary, n, false,
                            Layout == WorkspaceLayout::kAoS,
                            partial + std::size_t(blockIdx.y) * gridDim.x,
                            quality + blockIdx.y, shared);
  return;
}

__global__ void finish_quality_pcodec_batch(const Reduction* partial, unsigned count,
                                            QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  reduce_final_partials(partial + std::size_t(blockIdx.y) * count, count,
                        &quality[blockIdx.y].tail, shared);
  return;
}

struct NativePreparedInput {
  const unsigned char* packet;
  const float* original;
  const float* decoded;
  std::size_t bytes;
};
template<std::size_t Width>
struct NativePreparedInputs {
  NativePreparedInput planes[2 * Width]{};
};

template<bool CheckPlaneError, std::size_t Width>
__global__ void validate_prepared_native(NativePreparedInputs<Width> inputs, std::size_t values,
                                        double bound, bool pcodec, Reduction* out) {
  const auto input = inputs.planes[blockIdx.y];
  if constexpr (CheckPlaneError) {
    __shared__ Reduction shared[kThreads];
    auto local = plane_error_values(input.original, input.decoded, values);
    if (blockIdx.x == 0 && threadIdx.x == 0)
      local.flags[1] = !valid_native_packet(input.packet, input.bytes, values, pcodec, bound);
    finish_partial(local, shared, out + std::size_t(blockIdx.y) * gridDim.x);
  } else {
    Reduction result{};
    result.flags[1] = !valid_native_packet(input.packet, input.bytes, values, pcodec, bound);
    out[blockIdx.y] = result;
  }
  return;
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
                                    std::size_t stride, std::size_t values, bool pcodec,
                                    unsigned* invalid) {
  const unsigned plane = blockIdx.x;
  const auto input = batch.planes[plane];
  if (!blockIdx.y && !threadIdx.x)
    invalid[plane] = !valid_native_packet(input.packet, input.bytes, values, pcodec, input.bound);
  auto* packet = packets + plane * stride;
  for (std::size_t i = std::size_t(blockIdx.y) * blockDim.x + threadIdx.x;
       i < input.bytes; i += std::size_t(gridDim.y) * blockDim.x)
    packet[i] = input.packet[i];
  return;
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
  return;
}
#endif

unsigned partial_count(std::size_t n) {
  return unsigned(std::min<std::size_t>(kMaxPartials, (n + 2047) / 2048));
}

bool geometry_supported(const std::string& codec, std::size_t n) {
  return n <= std::size_t(2147483647 - 262176) / sizeof(float) &&
      (codec != compression::kCodecPcodec || (n >= 4096 && n % 4096 == 0));
}
void validate_configuration(const std::string& codec, std::size_t n) {
  if (!compression::is_lossy_codec(codec))
    throw std::invalid_argument("compqsim: unknown native codec");
  if (!n || n > std::numeric_limits<std::uint32_t>::max() / sizeof(float2))
    throw std::invalid_argument("compqsim: amplitude count exceeds packet size domain");
#if !COMPQSIM_HIPPFPL
  throw std::invalid_argument("compqsim: native compression support is disabled");
#endif
}
#if COMPQSIM_HIPPFPL
hippfpl::CodecKind native_kind(const std::string& codec) {
  if (codec == compression::kCodecPFPLRaw) return hippfpl::CodecKind::kRaw;
  if (codec == compression::kCodecPFPLXor) return hippfpl::CodecKind::kXor;
  if (codec == compression::kCodecPcodec) return hippfpl::CodecKind::kPcodec;
  throw std::invalid_argument("compqsim: unknown native codec");
}
#endif

struct NativeMemory {
  std::uint64_t packet_bytes = 0, workspace_bytes = 0, host_workspace_bytes = 0;
};
NativeMemory native_memory(const std::string& codec, std::size_t n) {
  if (!geometry_supported(codec, n)) return {};
#if COMPQSIM_HIPPFPL
  const auto memory = hippfpl::Codec<float>::estimate(native_kind(codec), n);
  return {memory.packet_bytes, memory.workspace_bytes, memory.host_workspace_bytes};
#else
  return {};
#endif
}
bool normalize_bound(double requested, float& bound) {
  if (!(requested > 0.0) || !std::isfinite(requested) ||
      requested > double(std::numeric_limits<float>::max())) return false;
  float eb = static_cast<float>(requested);
  if (double(eb) > requested) eb = std::nextafter(eb, 0.0f);
  if (eb < std::numeric_limits<float>::min() || !std::isfinite(2.0f * eb) ||
      !std::isfinite(0.5f / eb)) return false;
  bound = eb;
  return true;
}

std::shared_ptr<std::mutex> native_device_mutex(int device) {
  static std::mutex registry_mutex;
  static std::map<int, std::shared_ptr<std::mutex>> registry;
  std::lock_guard<std::mutex> guard(registry_mutex);
  auto& entry = registry[device];
  if (!entry) entry = std::make_shared<std::mutex>();
  return entry;
}

#if COMPQSIM_HIPPFPL
constexpr std::size_t kWorkerSlots = 2;
constexpr std::size_t blocks_per_slot(std::size_t width) { return (width + 1) / kWorkerSlots; }

template<typename F>
auto with_batch_width(std::size_t width, F&& run) {
  if (width <= PlanarCodec::kScanBatchBlocks)
    return run(std::integral_constant<std::size_t, PlanarCodec::kScanBatchBlocks>{});
  if (width <= PlanarCodec::kPfplBatchBlocks)
    return run(std::integral_constant<std::size_t, PlanarCodec::kPfplBatchBlocks>{});
  return run(std::integral_constant<std::size_t, PlanarCodec::kPcodecBatchBlocks>{});
}

std::size_t packets_per_slot(WorkspaceLayout layout, std::size_t width) {
  return blocks_per_slot(width) * (layout == WorkspaceLayout::kSoA ? 2 : 1);
}
#endif

NativeMemory batch_memory(const std::string& codec, std::size_t n,
                          WorkspaceLayout layout, std::size_t width) {
  if (!width) return {};
#if COMPQSIM_HIPPFPL
  const auto limit = codec == compression::kCodecPcodec ? PlanarCodec::kPcodecBatchBlocks
                                                       : PlanarCodec::kPfplBatchBlocks;
  if (n != (1u << 16) || width < 2 || width > limit)
    throw std::invalid_argument("compqsim: unsupported native batch geometry");
  const auto packets = packets_per_slot(layout, width);
  const auto values = layout == WorkspaceLayout::kSoA ? n : 2 * n;
  const auto req = hippfpl::BatchCodecF32::estimate(native_kind(codec), values, packets);
  return {0, kWorkerSlots * (req.workspace_bytes + packets * (req.packet_stride + 2 * req.input_stride)),
             kWorkerSlots * req.host_workspace_bytes};
#else
  (void)codec; (void)n; (void)layout;
  throw std::invalid_argument("compqsim: native compression support is disabled");
#endif
}

struct DeviceBuffer {
  void* data = nullptr;
  std::uint64_t bytes = 0;
  void allocate(std::uint64_t count) {
    if (count) checked(hipMalloc(&data, std::size_t(count)), "allocate workspace");
    bytes = count;
    return;
  }
  ~DeviceBuffer() { if (data) static_cast<void>(hipFree(data)); }
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
struct PreparedPlaneCheck {
  bool invalid_header = false;
  bool nonfinite = false;
  double max_abs_error = 0.0;
};

struct PreparedBlock {
  ConstComplexView input{};
  Reduction scan{};
  QualityReduction quality{};
  std::array<int, 2> packet_index{-1, -1};
  std::array<PreparedPlaneCheck, 2> plane_checks{};
  bool has_scan = false;
  bool quality_ready = false;
  bool quality_consumed = false;
  double scan_ms = 0.0, encode_ms = 0.0, decode_ms = 0.0, quality_ms = 0.0;
};

#if COMPQSIM_HIPPFPL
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
  DeviceBuffer inputs, packets, decoded;
  std::array<std::size_t, PlanarCodec::kPcodecBatchBlocks> lengths{};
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
    return inputs.bytes + packets.bytes + decoded.bytes + requirements.workspace_bytes;
  }
  unsigned char* packet(std::size_t index) const {
    return static_cast<unsigned char*>(packets.data) + index * requirements.packet_stride;
  }
  float* decoded_plane(std::size_t index) const {
    return static_cast<float*>(decoded.data) + index * (requirements.input_stride / sizeof(float));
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
#endif
}  // namespace

struct PlanarCodec::Impl {
  std::string codec;
  std::size_t n;
  PayloadLayout layout;
  WorkspaceLayout workspace_layout;
  std::size_t native_values;
  const std::size_t batch_width;
  hipStream_t stream;
  int device = 0;
  unsigned blocks;
  std::uint64_t total_bytes = 0, host_bytes = 0;
  DeviceBuffer trial[2], packets[2], concat, reduction;
  std::shared_ptr<std::mutex> device_mutex;
  std::array<PreparedBlock, PlanarCodec::kPcodecBatchBlocks> prepared;
  std::size_t prepared_count = 0, next_prepared = 0;
  double prepared_bound = 0.0;
  PreparedBlock* current_prepared = nullptr;
#if COMPQSIM_HIPPFPL
  std::unique_ptr<hippfpl::Codec<float>> native;
  NativeProducerFence reload_ready;
  std::array<std::unique_ptr<NativeBatchSlot>, kWorkerSlots> batch_slots;
#endif
  Impl(const std::string& name, std::size_t count, hipStream_t producing_stream,
       WorkspaceLayout working_layout, std::size_t width)
      : codec(name), n(count), layout(working_layout == WorkspaceLayout::kSoA ? PayloadLayout::kPlanar : PayloadLayout::kAoS),
        workspace_layout(working_layout), native_values(working_layout == WorkspaceLayout::kSoA ? count : 2 * count),
        batch_width(width), stream(producing_stream), blocks(partial_count(count)) {
    const auto expected = PlanarCodec::estimate_device_bytes(n, workspace_layout, codec, width);
    checked(hipGetDevice(&device), "get device");
    device_mutex = native_device_mutex(device);
    if (workspace_layout == WorkspaceLayout::kSoA) {
      for (auto& plane : trial) plane.allocate(std::uint64_t(n) * sizeof(float));
      concat.allocate(std::uint64_t(n) * sizeof(float2));
    } else {
      trial[0].allocate(std::uint64_t(n) * sizeof(float2));
    }
    reduction.allocate(reduction_bytes(blocks));
    const auto requirements = native_memory(codec, native_values);
    const auto capacity = requirements.packet_bytes;
    host_bytes = requirements.host_workspace_bytes;
    packets[0].allocate(capacity);
    if (workspace_layout == WorkspaceLayout::kSoA) packets[1].allocate(capacity);
    std::uint64_t scratch = 0;
#if COMPQSIM_HIPPFPL
    if (capacity) {
      std::lock_guard<std::mutex> lock(*device_mutex);
      native = std::make_unique<hippfpl::Codec<float>>(native_kind(codec), native_values);
      scratch = native->workspace_bytes();
      if (native->max_compressed_bytes() != capacity)
        throw std::runtime_error("compqsim: native packet capacity changed");
    }
#endif
    total_bytes = trial[0].bytes + trial[1].bytes + concat.bytes + reduction.bytes +
                  packets[0].bytes + packets[1].bytes + scratch;
#if COMPQSIM_HIPPFPL
    if (batch_width) {
      checked(hipEventCreateWithFlags(&reload_ready.event, hipEventDisableTiming),
              "allocate native batch producer fence");
      for (auto& slot : batch_slots) {
        slot = std::make_unique<NativeBatchSlot>(native_kind(codec), native_values,
                                                packets_per_slot(workspace_layout, batch_width));
        total_bytes += slot->device_bytes();
        host_bytes += slot->requirements.host_workspace_bytes;
      }
    }
#endif
    if (total_bytes != expected) throw std::runtime_error("compqsim: native workspace estimate mismatch");
  }
  ~Impl() {
    // Context owners keep the construction device selected through destruction.
    static_cast<void>(hipStreamSynchronize(stream));
    std::lock_guard<std::mutex> lock(*device_mutex);
#if COMPQSIM_HIPPFPL
    native.reset();
#endif
  }

  void require_device() const {
    int current = -1;
    checked(hipGetDevice(&current), "get current device");
    if (current != device) throw std::logic_error("compqsim: select planar context device");
  }
  Reduction* partial() { return static_cast<Reduction*>(reduction.data); }
  Reduction* reduced() { return partial() + blocks; }
  float* trial_plane(unsigned p) { return static_cast<float*>(trial[p].data); }
  Reduction read_result() {
    Reduction out{};
    checked(hipMemcpyAsync(&out, reduced(), sizeof(out), hipMemcpyDeviceToHost, stream),
            "read reduction");
    checked(hipStreamSynchronize(stream), "finish reduction");
    return out;
  }
  Reduction finish_reduction() {
    checked(hipGetLastError(), "partial reduction launch");
    hipLaunchKernelGGL(reduce_final, dim3(1), dim3(kThreads), 0, stream,
                       partial(), blocks, reduced());
    checked(hipGetLastError(), "final reduction launch");
    return read_result();
  }
  static BlockQuality unpack_quality(const QualityReduction& measured,
                                     std::array<double, 2>* abs_error) {
    BlockQuality q;
    const auto& sums = measured.sums;
    const auto& tail = measured.tail;
    q.projection = {measured.projection[0], measured.projection[1]};
    q.moments = {sums.value[0], sums.value[1], sums.value[2], sums.value[3],
                 sums.value[4], sums.flags[0]};
    if (abs_error) *abs_error = {sums.value[5], sums.value[6]};
    if (q.moments.nonfinite) return q;
    q.residual = tail.value[0];
    q.residual_overlap = {tail.value[1], tail.value[2]};
    if (!std::isfinite(q.moments.n) || !std::isfinite(q.moments.o) ||
        !std::isfinite(q.moments.d_re) || !std::isfinite(q.moments.d_im) ||
        !std::isfinite(q.moments.e) || !std::isfinite(q.residual) ||
        !std::isfinite(q.residual_overlap.real()) || !std::isfinite(q.residual_overlap.imag()))
      ++q.moments.nonfinite;
    return q;
  }

  template <WorkspaceLayout InputLayout>
  BlockQuality quality_impl(ConstComplexView input, bool exact, std::array<double, 2>* abs_error) {
    if (!exact && current_prepared && current_prepared->quality_ready) {
      current_prepared->quality_consumed = true;
      return unpack_quality(current_prepared->quality, abs_error);
    }
    hipLaunchKernelGGL((moments<InputLayout>), dim3(blocks), dim3(kThreads), 0, stream,
                       input, trial_plane(0), trial_plane(1), n, exact,
                       layout == PayloadLayout::kAoS, partial());
    auto* device_quality = reinterpret_cast<QualityReduction*>(reduced());
    checked(hipGetLastError(), "moments partial launch");
    hipLaunchKernelGGL(reduce_quality_moments, dim3(1), dim3(kThreads), 0, stream,
                       partial(), blocks, device_quality);
    checked(hipGetLastError(), "moments projection reduction launch");
    hipLaunchKernelGGL((residuals<InputLayout>), dim3(blocks), dim3(kThreads), 0, stream,
                       input, trial_plane(0), trial_plane(1), n, exact,
                       layout == PayloadLayout::kAoS, partial(), device_quality);
    checked(hipGetLastError(), "residual partial launch");
    hipLaunchKernelGGL(reduce_final, dim3(1), dim3(kThreads), 0, stream,
                       partial(), blocks, &device_quality->tail);
    checked(hipGetLastError(), "residual final launch");
    QualityReduction measured{};
    checked(hipMemcpyAsync(&measured, device_quality, sizeof(measured), hipMemcpyDeviceToHost, stream),
            "read complete quality");
    checked(hipStreamSynchronize(stream), "finish complete quality");
    return unpack_quality(measured, abs_error);
  }

  BlockQuality quality(ConstComplexView input, bool exact, std::array<double, 2>* abs_error) {
    if (workspace_layout == WorkspaceLayout::kSoA)
      return quality_impl<WorkspaceLayout::kSoA>(input, exact, abs_error);
    return quality_impl<WorkspaceLayout::kAoS>(input, exact, abs_error);
  }


  const void* pack_raw(ConstComplexView input, std::size_t count) {
    if (!count || count > n) throw std::invalid_argument("compqsim: Raw pack extent exceeds codec block");
    if (workspace_layout == WorkspaceLayout::kAoS) {
      if (!input.aos) throw std::invalid_argument("compqsim: null AoS Raw pack input");
      return input.aos;
    }
    pack_interleaved(input, workspace_layout, count, static_cast<float2*>(concat.data), stream);
    return concat.data;
  }

#if COMPQSIM_HIPPFPL
  template<std::size_t Width>
  double scan_encode_batch(const std::vector<ConstComplexView>& inputs, float eb,
                           DeviceBuffer& scratch) {
    if (inputs.size() > Width)
      throw std::logic_error("compqsim: encode scan exceeds descriptor capacity");
    const auto start = Clock::now();
    EncodeScanViews<Width> views{};
    const bool planar = layout == PayloadLayout::kPlanar;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto input = inputs[i];
      if (planar ? (!input.real || !input.imaginary) : !input.aos)
        throw std::invalid_argument("compqsim: null batch encode window input");
      views.inputs[i] = input;
    }
    const auto partials = inputs.size() * blocks;
    if ((partials + inputs.size()) * sizeof(Reduction) > scratch.bytes)
      throw std::logic_error("compqsim: encode preflight scratch exceeds batch allocation");
    auto* partial = static_cast<Reduction*>(scratch.data);
    auto* reduced = partial + partials;
    const auto count = static_cast<unsigned>(inputs.size());
    const dim3 scan_grid(blocks, count);
    if (planar) {
      hipLaunchKernelGGL((scan_encode_batch_kernel<WorkspaceLayout::kSoA, Width>),
                         scan_grid, dim3(kThreads), 0, stream, views, n, partial, eb);
    } else {
      hipLaunchKernelGGL((scan_encode_batch_kernel<WorkspaceLayout::kAoS, Width>),
                         scan_grid, dim3(kThreads), 0, stream, views, n, partial, eb);
    }
    checked(hipGetLastError(), "batch encode scan launch");
    hipLaunchKernelGGL(reduce_final_encode_batch, dim3(1, count), dim3(kThreads), 0,
                       stream, partial, blocks, reduced);
    checked(hipGetLastError(), "batch encode scan reduction launch");
    std::array<Reduction, Width> scans{};
    checked(hipMemcpyAsync(scans.data(), reduced, inputs.size() * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read batch encode scans");
    checked(hipStreamSynchronize(stream), "finish batch encode scans");
    const double elapsed = elapsed_ms(start);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      prepared[i].scan = scans[i];
      prepared[i].scan_ms = elapsed / inputs.size();
      prepared[i].has_scan = true;
    }
    return elapsed;
  }

  template<std::size_t Width>
  void check_prepared_native(double bound, std::size_t streams) {
    NativePreparedInputs<Width> inputs;
    std::array<PreparedPlaneCheck*, 2 * Width> checks{};
    std::size_t count = 0, submitted = 0;
    const bool planar = layout == PayloadLayout::kPlanar;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      const float* original[2] = {
          planar ? block.input.real : reinterpret_cast<const float*>(block.input.aos),
          block.input.imaginary};
      for (unsigned plane = 0; plane < 2; ++plane) {
        const auto index = block.packet_index[plane];
        if (index < 0) continue;
        if (std::size_t(index) >= slot.count)
          throw std::logic_error("compqsim: native prepared index exceeds submitted packet count");
        ++submitted;
        // A rejected real plane can skip its imaginary candidate. Keep a
        // packet-local failure until that plane is consumed in scalar order.
        if (codec != compression::kCodecPcodec && slot.decode_status[index]) {
          block.plane_checks[plane].invalid_header = true;
          continue;
        }
        const auto bytes = slot.lengths[index];
        if (count >= checks.size() || !bytes || bytes > slot.requirements.packet_stride)
          throw std::logic_error("compqsim: invalid prepared native validation extent");
        inputs.planes[count] = {slot.packet(index), original[plane],
                                slot.decoded_plane(index), bytes};
        checks[count++] = &block.plane_checks[plane];
      }
    }
    if (submitted != streams)
      throw std::logic_error("compqsim: prepared native validation stream count changed");
    if (!count) return;

    // The native slots have finished both real decodes. Their input staging
    // is now free and disjoint from the packets and decoded scalar outputs.
    auto& scratch = batch_slots[0]->inputs;
    const auto partial_count = planar ? count * blocks : 0;
    if ((partial_count + count) * sizeof(Reduction) > scratch.bytes)
      throw std::logic_error("compqsim: native validation scratch exceeds batch allocation");
    auto* partials = static_cast<Reduction*>(scratch.data);
    auto* reduced = partials + partial_count;
    if (planar) {
      hipLaunchKernelGGL((validate_prepared_native<true, Width>), dim3(blocks, count), dim3(kThreads),
                         0, stream, inputs, native_values, bound, codec == "pcodec", partials);
      checked(hipGetLastError(), "prepared native plane validation launch");
      hipLaunchKernelGGL(reduce_final_encode_batch, dim3(1, count), dim3(kThreads),
                         0, stream, partials, blocks, reduced);
    } else {
      hipLaunchKernelGGL((validate_prepared_native<false, Width>), dim3(1, count), dim3(1),
                         0, stream, inputs, native_values, bound, codec == "pcodec", reduced);
    }
    checked(hipGetLastError(), "prepared native validation final launch");
    std::array<Reduction, 2 * Width> measured{};
    checked(hipMemcpyAsync(measured.data(), reduced, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read prepared native checks");
    checked(hipStreamSynchronize(stream), "finish prepared native checks");
    for (std::size_t i = 0; i < count; ++i)
      *checks[i] = {bool(measured[i].flags[1]), bool(measured[i].flags[0]), measured[i].value[5]};
  }

  template<std::size_t Width>
  void measure_prepared_pcodec_quality(double bound) {
    const auto started = Clock::now();
    const bool planar = layout == PayloadLayout::kPlanar;
    PcodecQualityViews<Width> views;
    std::array<PreparedBlock*, Width> measured_blocks{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      const float* reconstructed[2] = {block.input.real, block.input.imaginary};
      bool eligible = false;
      bool rejected = false;
      for (unsigned plane = 0; plane < 2; ++plane) {
        const auto index = block.packet_index[plane];
        if (index < 0) continue;
        const auto& check = block.plane_checks[plane];
        if (check.invalid_header ||
            (planar && (check.nonfinite || check.max_abs_error > bound))) {
          rejected = true;
          break;
        }
        eligible = true;
        // A Zero plane's original bits are already all +0. Raw planes use the
        // same original bytes copied into the scalar trial buffer. A retained
        // native plane uses actual output from the completed native decoder.
        if (!planar || slot.lengths[index] < n * sizeof(float))
          reconstructed[plane] = slot.decoded_plane(index);
      }
      if (!eligible || rejected) continue;
      views.blocks[count] = {block.input, reconstructed[0], reconstructed[1]};
      measured_blocks[count++] = &block;
    }
    if (!count) return;

    // The prepared packet and true decoded data are separate allocations. The
    // drained input staging can hold all independent per-block partials/results.
    auto& scratch = batch_slots[0]->inputs;
    const auto partial_count = count * blocks;
    if (partial_count * sizeof(Reduction) + count * sizeof(QualityReduction) > scratch.bytes)
      throw std::logic_error("compqsim: Pcodec quality scratch exceeds batch allocation");
    auto* partial = static_cast<Reduction*>(scratch.data);
    auto* quality = reinterpret_cast<QualityReduction*>(partial + partial_count);
    const dim3 per_block(blocks, count);
    const dim3 reductions(1, count);
    if (planar) {
      hipLaunchKernelGGL((moments_pcodec_batch<WorkspaceLayout::kSoA, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
    } else {
      hipLaunchKernelGGL((moments_pcodec_batch<WorkspaceLayout::kAoS, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
    }
    checked(hipGetLastError(), "Pcodec batch quality moments launch");
    hipLaunchKernelGGL(project_pcodec_batch, reductions, dim3(kThreads),
                       0, stream, partial, blocks, quality);
    checked(hipGetLastError(), "Pcodec batch quality projection launch");
    if (planar) {
      hipLaunchKernelGGL((residuals_pcodec_batch<WorkspaceLayout::kSoA, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
    } else {
      hipLaunchKernelGGL((residuals_pcodec_batch<WorkspaceLayout::kAoS, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
    }
    checked(hipGetLastError(), "Pcodec batch quality residuals launch");
    hipLaunchKernelGGL(finish_quality_pcodec_batch, reductions, dim3(kThreads),
                       0, stream, partial, blocks, quality);
    checked(hipGetLastError(), "Pcodec batch quality final launch");
    std::array<QualityReduction, Width> measured{};
    checked(hipMemcpyAsync(measured.data(), quality, count * sizeof(QualityReduction),
                           hipMemcpyDeviceToHost, stream), "read Pcodec batch quality");
    checked(hipStreamSynchronize(stream), "finish Pcodec batch quality");
    const auto share_ms = elapsed_ms(started) / count;
    for (std::size_t i = 0; i < count; ++i) {
      auto& block = *measured_blocks[i];
      block.quality = measured[i];
      block.quality_ready = true;
      block.quality_ms = share_ms;
    }
  }

  struct DrainBatchOnError {
    Impl& impl;
    bool complete = false;
    ~DrainBatchOnError() {
      if (complete) return;
      static_cast<void>(hipStreamSynchronize(impl.stream));
      for (const auto& slot : impl.batch_slots)
        static_cast<void>(hipStreamSynchronize(slot->worker.handle));
    }
  };

  std::size_t prepare_batch(const std::vector<ConstComplexView>& inputs, double bound) {
    const auto width = batch_width ? batch_width : PlanarCodec::kScanBatchBlocks;
    if (current_prepared || next_prepared != prepared_count || inputs.size() > width)
      throw std::logic_error("compqsim: invalid native encode window");
    prepared_count = inputs.size();
    next_prepared = 0;
    prepared_bound = bound;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      prepared[i] = {};
      prepared[i].input = inputs[i];
    }
    float eb = 0.0f;
    if (inputs.size() < 2 || !normalize_bound(bound, eb)) return 0;
    const bool pcodec = codec == compression::kCodecPcodec;
    const bool planar = layout == PayloadLayout::kPlanar;
    if (!batch_width) {
      if (!pcodec && n == (1u << 16)) {
        auto& scratch = planar ? concat : trial[0];
        scan_encode_batch<PlanarCodec::kScanBatchBlocks>(inputs, eb, scratch);
      }
      return 0;
    }

    DrainBatchOnError drain{*this};
    for (auto& slot : batch_slots) slot->count = 0;
    const auto started = Clock::now();
    const auto scan_ms = with_batch_width(inputs.size(), [&](auto shape) {
      return scan_encode_batch<decltype(shape)::value>(inputs, eb, batch_slots[0]->inputs);
    });
    const auto per_slot = blocks_per_slot(batch_width);
    // Queue all Pcodec inputs before either worker submits compression.
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& block = prepared[i];
      auto& slot = *batch_slots[i / per_slot];
      const auto input = block.input;
      if (planar) {
        if (!block.scan.flags[0] && block.scan.flags[2])
          block.packet_index[0] = slot.append(input.real, pcodec);
        if (!block.scan.flags[1] && block.scan.flags[3])
          block.packet_index[1] = slot.append(input.imaginary, pcodec);
      } else if (!block.scan.flags[0] && !block.scan.flags[1] && block.scan.value[7] == 0.0 &&
                 (block.scan.flags[2] || block.scan.flags[3])) {
        block.packet_index[0] = slot.append(reinterpret_cast<const float*>(input.aos), pcodec);
      }
    }
    // A single PFPL scalar stream is faster on its original path.
    if (!pcodec) {
      for (std::size_t i = 0; i < batch_slots.size(); ++i) {
        auto& slot = *batch_slots[i];
        if (slot.count != 1) continue;
        slot.count = 0;
        const auto end = std::min(prepared_count, (i + 1) * per_slot);
        for (std::size_t block = i * per_slot; block < end; ++block)
          prepared[block].packet_index = {-1, -1};
      }
    }

    std::size_t planes = 0;
    for (auto& slot : batch_slots) {
      if (!slot->count) continue;
      planes += slot->count;
      if (!pcodec) {
        for (std::size_t i = 0; i < slot->count; ++i) slot->gather(i);
      }
      slot->codec.submit_compression(static_cast<const float*>(slot->inputs.data),
                                     slot->packets.data, slot->count, eb);
    }
    double encode_ms = std::max(0.0, elapsed_ms(started) - scan_ms);
    double decode_ms = 0.0;
    for (auto& slot : batch_slots) {
      if (!slot->count) continue;
      const auto finish = Clock::now();
      slot->codec.finish_compression(slot->lengths.data(), !pcodec);
      encode_ms += elapsed_ms(finish);
      const auto submit = Clock::now();
      slot->codec.submit_decompression(slot->packets.data, slot->lengths.data(),
          static_cast<float*>(slot->decoded.data), slot->count, pcodec ? 0.0 : double(eb));
      decode_ms += elapsed_ms(submit);
    }
    for (auto& slot : batch_slots) {
      if (!slot->count) continue;
      const auto finish = Clock::now();
      slot->codec.finish_decompression(pcodec ? nullptr : slot->decode_status.data());
      decode_ms += elapsed_ms(finish);
    }
    if (planes) {
      with_batch_width(prepared_count, [&](auto shape) {
        constexpr auto Width = decltype(shape)::value;
        const auto validate = Clock::now();
        check_prepared_native<Width>(double(eb), planes);
        decode_ms += elapsed_ms(validate);
        if (pcodec) measure_prepared_pcodec_quality<Width>(double(eb));
      });
      for (std::size_t i = 0; i < prepared_count; ++i) {
        auto& block = prepared[i];
        const auto count = (block.packet_index[0] >= 0) + (block.packet_index[1] >= 0);
        block.encode_ms = encode_ms * count / planes;
        block.decode_ms = decode_ms * count / planes;
      }
    }
    drain.complete = true;
    return planes;
  }

  const NativeBatchSlot& prepared_slot() const {
    return *batch_slots[(next_prepared - 1) / blocks_per_slot(batch_width)];
  }
#endif

  Reduction scan_input(ConstComplexView input, float eb, bool check_range) {
    if (current_prepared && current_prepared->has_scan) return current_prepared->scan;
    const dim3 grid(blocks), threads(kThreads);
    if (layout == PayloadLayout::kPlanar) {
      if (check_range)
        hipLaunchKernelGGL((scan_components<true, true, WorkspaceLayout::kSoA>),
                           grid, threads, 0, stream, input, n, partial(), eb);
      else
        hipLaunchKernelGGL((scan_components<false, false, WorkspaceLayout::kSoA>),
                           grid, threads, 0, stream, input, n, partial(), 0.0f);
    } else if (check_range) {
      hipLaunchKernelGGL(scan_components<true>, grid, threads, 0, stream, input, n, partial(), eb);
    } else {
      hipLaunchKernelGGL(scan_components<false>, grid, threads, 0, stream, input, n, partial(), 0.0f);
    }
    return finish_reduction();
  }

  const void* plane_packet(unsigned plane) const {
#if COMPQSIM_HIPPFPL
    if (current_prepared && current_prepared->packet_index[plane] >= 0)
      return prepared_slot().packet(current_prepared->packet_index[plane]);
#endif
    return packets[plane].data;
  }

  const PreparedPlaneCheck* prepared_plane_check(unsigned plane) const {
    if (!current_prepared || current_prepared->packet_index[plane] < 0) return nullptr;
    return &current_prepared->plane_checks[plane];
  }

  PreparedPlaneCheck measure_plane_error(unsigned plane, const float* original) {
    if (const auto* cached = prepared_plane_check(plane)) return *cached;
    hipLaunchKernelGGL(plane_error, dim3(blocks), dim3(kThreads), 0, stream,
                       original, trial_plane(plane), n, partial());
    const auto errors = finish_reduction();
    return {false, bool(errors.flags[0]), errors.value[5]};
  }

  std::size_t compress_plane(unsigned p, float eb, const float* input) {
#if COMPQSIM_HIPPFPL
    if (current_prepared && current_prepared->packet_index[p] >= 0) {
      const auto length = prepared_slot().lengths[current_prepared->packet_index[p]];
      if (!length || length > packets[p].bytes)
        throw std::runtime_error("compqsim: invalid native batch packet length");
      return length;
    }
#endif
    checked(hipStreamSynchronize(stream), "order producer before native encode");
    std::size_t length = 0;
#if COMPQSIM_HIPPFPL
    std::lock_guard<std::mutex> lock(*device_mutex);
    if (codec != compression::kCodecPcodec)
      checked(hipMemsetAsync(static_cast<unsigned char*>(packets[p].data) + 12, 0, 4,
                            nullptr), "clear native FP32 header padding");
    length = native->compress(input, packets[p].data, std::size_t(packets[p].bytes), eb);
#endif
    if (!length || length > packets[p].bytes)
      throw std::runtime_error("compqsim: native compression returned invalid length");
    return length;
  }
  void decompress_plane(unsigned p, std::size_t length, double eb, float* output) {
    if (!length || length > packets[p].bytes) throw std::invalid_argument("compqsim: native plane exceeds decode workspace");
#if COMPQSIM_HIPPFPL
    if (const auto* cached = prepared_plane_check(p)) {
      if (cached->invalid_header)
        throw std::invalid_argument("compqsim: invalid native plane header or extent");
      const auto& slot = prepared_slot();
      checked(hipMemcpyAsync(output, slot.decoded_plane(current_prepared->packet_index[p]),
                             slot.requirements.input_stride, hipMemcpyDeviceToDevice, stream),
              "stage actual batch-decoded native output");
      return;
    }
    hipLaunchKernelGGL(validate_native_packet, dim3(1), dim3(1), 0, stream,
                       static_cast<const unsigned char*>(packets[p].data), length, native_values, codec == compression::kCodecPcodec, eb, reduced());
    checked(hipGetLastError(), "native packet validation launch");
    if (read_result().flags[0]) throw std::invalid_argument("compqsim: invalid native plane header or extent");
    std::lock_guard<std::mutex> lock(*device_mutex);
    native->decompress(packets[p].data, length, output);
#endif
  }
  PlanarEncodeResult encode_interleaved(ConstComplexView input, double bound) {
    PlanarEncodeStats stats;
    auto started = Clock::now();
    float eb = 0.0f;
    const bool fused_preflight = normalize_bound(bound, eb);
    const auto scan = scan_input(input, eb, fused_preflight);
    stats.validation_ms += elapsed_ms(started);
    if (scan.flags[2] == 0 && scan.flags[3] == 0) {
      PlanarEncodeResult result;
      result.meta.codec = compression::kCodecZero;
      result.meta.amplitude_count = std::uint32_t(n);
      result.meta.params = compression::ZeroParams{};
      started = Clock::now();
      result.quality = quality(input, true, nullptr);
      stats.validation_ms += elapsed_ms(started);
      result.stats = stats;
      return result;
    }
    if (scan.flags[0] || scan.flags[1] || !geometry_supported(codec, native_values) ||
        (!fused_preflight && !normalize_bound(bound, eb))) return raw(input, stats);
    if (fused_preflight) {
      if (scan.value[7] != 0.0) return raw(input, stats);
    }
    started = Clock::now();
    const auto length = compress_plane(0, eb, reinterpret_cast<const float*>(input.aos));
    stats.compress_ms += elapsed_ms(started);
    ++stats.native_compress_calls;
    // Input is immutable. Quality describes the actual candidate decoded into
    // a distinct AoS buffer, including both norm and complex phase information.
    started = Clock::now();
    decompress_plane(0, length, double(eb), trial_plane(0));
    const auto measured = quality(input, false, &stats.max_abs_error);
    stats.validation_ms += elapsed_ms(started);
    if (measured.moments.nonfinite || stats.max_abs_error[0] > double(eb) ||
        stats.max_abs_error[1] > double(eb)) {
      stats.abs_rejected = true;
      return raw(input, stats);
    }
    const auto param_bytes = compression::kInterleavedParamsBytes;
    if (length + param_bytes >= n * sizeof(float2)) return raw(input, stats);
    PlanarEncodeResult result;
    result.meta.codec = codec;
    result.meta.layout = PayloadLayout::kAoS;
    result.meta.amplitude_count = std::uint32_t(n);
    result.meta.payload_len = std::uint32_t(length);
    result.meta.params = compression::InterleavedParams{double(eb)};
    result.device_payload = plane_packet(0);
    result.quality = measured;
    stats.native_streams = 1;
    stats.effective_bounds = {double(eb), double(eb)};
    result.stats = stats;
    compression::validate_block_meta(result.meta);
    return result;
  }
  PlanarEncodeResult raw(ConstComplexView input, PlanarEncodeStats stats, bool fallback = true) {
    PlanarEncodeResult result;
    result.meta.amplitude_count = std::uint32_t(n);
    result.meta.payload_len = std::uint32_t(n * sizeof(float2));
    result.device_payload = pack_raw(input, n);
    stats.raw_fallback = fallback;
    stats.native_planes = 0;
    stats.native_streams = 0;
    stats.zero_planes = 0;
    stats.raw_planes = layout == PayloadLayout::kPlanar ? 2 : 0;
    stats.effective_bounds = {};
    const auto started = Clock::now();
    result.quality = quality(input, true, nullptr);
    stats.validation_ms += elapsed_ms(started);
    result.stats = stats;
    return result;
  }
};
PlanarCodec::PlanarCodec(std::size_t n, hipStream_t stream, WorkspaceLayout workspace_layout,
                         const std::string& codec, std::size_t batch_width)
    : impl_(std::make_unique<Impl>(codec, n, stream, workspace_layout, batch_width)) {}
PlanarCodec::~PlanarCodec() = default;
std::uint64_t PlanarCodec::estimate_device_bytes(std::size_t n, WorkspaceLayout workspace_layout,
                                               const std::string& codec, std::size_t batch_width) {
  validate_configuration(codec, n);
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  const auto memory = native_memory(codec, workspace_layout == WorkspaceLayout::kAoS ? 2 * n : n);
  const auto batch = batch_memory(codec, n, workspace_layout, batch_width).workspace_bytes;
  if (workspace_layout == WorkspaceLayout::kAoS)
    return std::uint64_t(n) * sizeof(float2) + memory.packet_bytes +
           reduction_bytes(partial_count(n)) + memory.workspace_bytes + batch;
  return std::uint64_t(n) * sizeof(float2) * 2 + 2 * memory.packet_bytes +
         reduction_bytes(partial_count(n)) + memory.workspace_bytes + batch;
}
std::uint64_t PlanarCodec::estimate_host_bytes(std::size_t n, WorkspaceLayout workspace_layout,
                                             const std::string& codec, std::size_t batch_width) {
  validate_configuration(codec, n);
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  return native_memory(codec, workspace_layout == WorkspaceLayout::kAoS ? 2 * n : n).host_workspace_bytes +
         batch_memory(codec, n, workspace_layout, batch_width).host_workspace_bytes;
}
std::uint64_t PlanarCodec::workspace_bytes() const noexcept { return impl_->total_bytes; }
std::uint64_t PlanarCodec::host_workspace_bytes() const noexcept { return impl_->host_bytes; }
std::size_t PlanarCodec::prepare_encode_batch(const std::vector<ConstComplexView>& inputs, double bound) {
  impl_->require_device();
#if COMPQSIM_HIPPFPL
  return impl_->prepare_batch(inputs, bound);
#else
  (void)inputs; (void)bound;
  throw std::logic_error("compqsim: native compression support is disabled");
#endif
}

PlanarEncodeResult PlanarCodec::encode_prepared(std::size_t index) {
  auto& p = *impl_;
  if (p.current_prepared || index != p.next_prepared || index >= p.prepared_count)
    throw std::logic_error("compqsim: invalid prepared block order");
  auto& block = p.prepared[index];
  ++p.next_prepared;
  p.current_prepared = &block;
  struct ResetPrepared {
    PreparedBlock*& pointer;
    ~ResetPrepared() { pointer = nullptr; }
  } reset{p.current_prepared};
  auto result = encode(block.input, p.prepared_bound);
  result.stats.prepared_scan = block.has_scan;
  result.stats.prepared_quality = block.quality_consumed;
  result.stats.compress_ms += block.encode_ms;
  result.stats.validation_ms += block.decode_ms + block.quality_ms;
  if (p.layout == PayloadLayout::kAoS) result.stats.validation_ms += block.scan_ms;
  else result.stats.prepare_ms += block.scan_ms;
  return result;
}

PlanarEncodeResult PlanarCodec::encode_raw(ConstComplexView input) {
  impl_->require_device();
  return impl_->raw(input, {}, false);
}
const void* PlanarCodec::pack_raw(ConstComplexView input, std::size_t count) {
  impl_->require_device();
  return impl_->pack_raw(input, count);
}
void pack_interleaved(ConstComplexView input, WorkspaceLayout layout, std::size_t n,
                      float2* output, hipStream_t stream) {
  if (!n) return;
  if (!output) throw std::invalid_argument("compqsim: null Raw pack output");
  if (layout == WorkspaceLayout::kAoS) {
    if (!input.aos) throw std::invalid_argument("compqsim: null Raw pack input");
    if (output != input.aos)
      checked(hipMemcpyAsync(output, input.aos, n * sizeof(float2), hipMemcpyDeviceToDevice, stream),
              "pack AoS Raw input");
  } else if (layout == WorkspaceLayout::kSoA) {
    if (!input.real || !input.imaginary) throw std::invalid_argument("compqsim: null SoA Raw pack input");
    hipLaunchKernelGGL(pack_planes, dim3(partial_count(n)), dim3(kThreads), 0, stream,
                       input, n, output);
    checked(hipGetLastError(), "pack SoA Raw input");
  } else throw std::invalid_argument("compqsim: unsupported Raw pack layout");
  return;
}
PlanarEncodeResult PlanarCodec::encode(ConstComplexView input, double bound) {
  auto& p = *impl_;
  p.require_device();
  const bool valid_input = p.workspace_layout == WorkspaceLayout::kSoA
      ? input.real && input.imaginary : input.aos != nullptr;
  if (!valid_input || !std::isfinite(bound) || bound < 0.0)
    throw std::invalid_argument("compqsim: invalid planar encode input or bound");
  PlanarEncodeStats stats;
  if (p.layout == PayloadLayout::kAoS) return p.encode_interleaved(input, bound);
  const auto prepare_started = Clock::now();
  float absolute_eb = 0.0f;
  const bool fused_preflight = normalize_bound(bound, absolute_eb);
  const auto scan = p.scan_input(input, absolute_eb, fused_preflight);
  stats.prepare_ms += elapsed_ms(prepare_started);
  if (scan.flags[2] == 0 && scan.flags[3] == 0) {
    PlanarEncodeResult zero;
    zero.meta.codec = compression::kCodecZero;
    zero.meta.amplitude_count = std::uint32_t(p.n);
    zero.meta.params = compression::ZeroParams{};
    zero.stats = stats;
    zero.stats.zero_planes = 2;
    const auto started = Clock::now();
    zero.quality = p.quality(input, true, nullptr);
    zero.stats.validation_ms += elapsed_ms(started);
    return zero;
  }
  if (!geometry_supported(p.codec, p.n)) return p.raw(input, stats);
  compression::PlanarParams params;
  const float* original[2] = {input.real, input.imaginary};
  const void* chosen[2]{};
  std::size_t total = 0;
  for (unsigned plane = 0; plane < 2; ++plane) {
    auto& meta = params.planes[plane];
    meta.kind = PlaneKind::kRaw;
    meta.payload_len = std::uint32_t(p.n * sizeof(float));
    chosen[plane] = original[plane];
    if (scan.flags[plane + 2] == 0) {
      meta.kind = PlaneKind::kZero;
      meta.payload_len = 0;
      checked(hipMemsetAsync(p.trial_plane(plane), 0, p.n * sizeof(float), p.stream),
              "clear exact zero plane");
    } else {
      float eb = absolute_eb;
      if (!scan.flags[plane] && (fused_preflight || normalize_bound(bound, eb))) {
        auto started = Clock::now();
        const std::size_t length = p.compress_plane(plane, eb, original[plane]);
        stats.compress_ms += elapsed_ms(started);
        ++stats.native_compress_calls;
        // Verify every actual native attempt, including packets later rejected for size.
        started = Clock::now();
        p.decompress_plane(plane, length, double(eb), p.trial_plane(plane));
        const auto errors = p.measure_plane_error(plane, original[plane]);
        stats.validation_ms += elapsed_ms(started);
        stats.max_abs_error[plane] = errors.max_abs_error;
        if (errors.nonfinite || errors.max_abs_error > double(eb)) {
          stats.abs_rejected = true;
          return p.raw(input, stats);
        }
        if (length < p.n * sizeof(float)) {
          meta.kind = PlaneKind::kNative;
          meta.payload_len = std::uint32_t(length);
          meta.error_bound = double(eb);
          chosen[plane] = p.plane_packet(plane);
        }
      }
      if (meta.kind == PlaneKind::kRaw) {
        checked(hipMemcpyAsync(p.trial_plane(plane), original[plane],
                               p.n * sizeof(float), hipMemcpyDeviceToDevice, p.stream),
                "restore Raw trial plane");
      }
    }
    total += meta.payload_len;
    stats.effective_bounds[plane] = meta.error_bound;
    stats.native_planes += meta.kind == PlaneKind::kNative;
    stats.raw_planes += meta.kind == PlaneKind::kRaw;
    stats.zero_planes += meta.kind == PlaneKind::kZero;
  }
  auto started = Clock::now();
  BlockQuality quality = p.quality(input, false, &stats.max_abs_error);
  stats.validation_ms += elapsed_ms(started);
  for (unsigned plane = 0; plane < 2; ++plane) {
    if (quality.moments.nonfinite ||
        stats.max_abs_error[plane] > params.planes[plane].error_bound) {
      stats.abs_rejected = true;
      return p.raw(input, stats);
    }
  }
  // Prefix 21 bytes is identical on both sides; parameters add 26 only to planar.
  if (total + compression::kPlanarParamsBytes >= p.n * sizeof(float2))
    return p.raw(input, stats);
  started = Clock::now();
  std::size_t offset = 0;
  for (unsigned plane = 0; plane < 2; ++plane) {
    const std::size_t length = params.planes[plane].payload_len;
    if (length) checked(hipMemcpyAsync(static_cast<unsigned char*>(p.concat.data) + offset,
                                      chosen[plane], length, hipMemcpyDeviceToDevice, p.stream),
                        "concatenate component packets");
    offset += length;
  }
  checked(hipStreamSynchronize(p.stream), "finish planar packet");
  stats.prepare_ms += elapsed_ms(started);
  PlanarEncodeResult result;
  result.meta.codec = p.codec;
  result.meta.layout = PayloadLayout::kPlanar;
  result.meta.amplitude_count = std::uint32_t(p.n);
  result.meta.payload_len = std::uint32_t(total);
  result.meta.params = std::move(params);
  result.device_payload = p.concat.data;
  result.quality = quality;
  result.stats = stats;
  compression::validate_block_meta(result.meta);
  return result;
}
void PlanarCodec::decode(const compression::BlockMeta& meta, const void* packet, ComplexView output) {
  auto& p = *impl_;
  p.require_device();
  compression::validate_block_meta(meta);
  const bool valid_output = p.workspace_layout == WorkspaceLayout::kSoA
      ? output.real && output.imaginary : output.aos != nullptr;
  if (!valid_output || meta.amplitude_count != p.n || (meta.payload_len && !packet))
    throw std::invalid_argument("compqsim: invalid decode buffers or count");
  if (meta.codec == compression::kCodecRaw) {
    if (p.workspace_layout == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL(unpack_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                         static_cast<const float2*>(packet), p.n, output);
      checked(hipGetLastError(), "unpack Raw block");
    } else if (output.aos != packet)
      checked(hipMemcpyAsync(output.aos, packet, p.n * sizeof(float2), hipMemcpyDeviceToDevice,
                            p.stream), "decode Raw block");
  } else if (meta.codec == compression::kCodecZero) {
    if (p.workspace_layout == WorkspaceLayout::kSoA) {
      checked(hipMemsetAsync(output.real, 0, p.n * sizeof(float), p.stream), "decode zero real plane");
      checked(hipMemsetAsync(output.imaginary, 0, p.n * sizeof(float), p.stream), "decode zero imaginary plane");
    } else checked(hipMemsetAsync(output.aos, 0, p.n * sizeof(float2), p.stream), "decode zero block");
  } else {
    if (meta.codec != p.codec || meta.layout != p.layout)
      throw std::invalid_argument("compqsim: packet layout differs from the selected profile");
    if (p.layout == PayloadLayout::kAoS) {
      const auto* params = std::get_if<compression::InterleavedParams>(&meta.params);
      float effective = 0.0f;
      if (!params || meta.payload_len > p.packets[0].bytes || !normalize_bound(params->error_bound, effective) ||
          double(effective) != params->error_bound)
        throw std::invalid_argument("compqsim: invalid interleaved decode metadata");
      if (packet != p.packets[0].data)
        checked(hipMemcpyAsync(p.packets[0].data, packet, meta.payload_len, hipMemcpyDeviceToDevice, p.stream), "align interleaved packet");
      p.decompress_plane(0, meta.payload_len, params->error_bound, reinterpret_cast<float*>(output.aos));
    } else {
      const auto* params = std::get_if<compression::PlanarParams>(&meta.params);
      if (!params) throw std::invalid_argument("compqsim: missing planar codec parameters");
      float* destination[2] = {output.real, output.imaginary};
      std::size_t offset = 0;
      for (unsigned plane = 0; plane < 2; ++plane) {
        const auto& desc = params->planes[plane];
        if (desc.kind == PlaneKind::kZero) {
          checked(hipMemsetAsync(destination[plane], 0, p.n * sizeof(float), p.stream), "decode zero plane");
        } else if (desc.kind == PlaneKind::kRaw) {
          checked(hipMemcpyAsync(destination[plane], static_cast<const unsigned char*>(packet) + offset,
                                 desc.payload_len, hipMemcpyDeviceToDevice, p.stream), "decode Raw plane");
        } else {
          float effective = 0.0f;
          if (desc.payload_len > p.packets[plane].bytes || !normalize_bound(desc.error_bound, effective) ||
              double(effective) != desc.error_bound)
            throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
          checked(hipMemcpyAsync(p.packets[plane].data, static_cast<const unsigned char*>(packet) + offset,
                                 desc.payload_len, hipMemcpyDeviceToDevice, p.stream), "align native decode packet");
          p.decompress_plane(plane, desc.payload_len, desc.error_bound, destination[plane]);
        }
        offset += desc.payload_len;
      }
    }
  }
  checked(hipStreamSynchronize(p.stream), "finish decode");
}
std::size_t PlanarCodec::decode_native_batch(const std::vector<NativeDecodeItem>& items) {
  auto& p = *impl_;
  p.require_device();
  const auto width = p.batch_width;
  if (width && items.size() > width)
    throw std::invalid_argument("compqsim: native reload batch exceeds block capacity");
  for (const auto& item : items)
    if (!item.meta) throw std::invalid_argument("compqsim: missing native reload metadata");
#if COMPQSIM_HIPPFPL
  const auto decode_batch = [&](auto shape) {
    constexpr auto Width = decltype(shape)::value;
    if (p.current_prepared || p.next_prepared < p.prepared_count)
      throw std::logic_error("compqsim: native reload overlaps prepared encoding");
    std::array<NativeReloadBatch<Width>, kWorkerSlots> batches{};
    std::array<std::size_t, kWorkerSlots> counts{};
    std::array<std::array<unsigned, Width>, kWorkerSlots> invalid{};
    Impl::DrainBatchOnError drain{p};
    const bool pfpl = p.codec != compression::kCodecPcodec;
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& item = items[i];
      const auto& meta = *item.meta;
      compression::validate_block_meta(meta);
      const bool valid_output = p.workspace_layout == WorkspaceLayout::kSoA
          ? item.output.real && item.output.imaginary : item.output.aos != nullptr;
      if (!valid_output || meta.amplitude_count != p.n || (meta.payload_len && !item.device_payload))
        throw std::invalid_argument("compqsim: invalid native reload buffers or count");
      if (meta.codec != p.codec || meta.layout != p.layout)
        throw std::invalid_argument("compqsim: native reload metadata does not match context");
      const auto slot_index = i / blocks_per_slot(width);
      auto& slot = *p.batch_slots[slot_index];
      auto add_native = [&](const unsigned char* packet, std::size_t length, double bound,
                            float* output, unsigned plane) {
        float effective = 0.0f;
        if (!length || length > p.packets[plane].bytes || !normalize_bound(bound, effective) ||
            double(effective) != bound)
          throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
        auto& count = counts[slot_index];
        if (count >= Width || count >= slot.capacity)
          throw std::logic_error("compqsim: native reload slot exceeds descriptor capacity");
        const auto index = count++;
        batches[slot_index].planes[index] = {packet, output, length, bound};
        slot.lengths[index] = length;
      };
      const auto* packet = static_cast<const unsigned char*>(item.device_payload);
      if (meta.layout == PayloadLayout::kAoS) {
        const auto* params = std::get_if<compression::InterleavedParams>(&meta.params);
        if (!params) throw std::invalid_argument("compqsim: missing native interleaved parameters");
        add_native(packet, meta.payload_len, params->error_bound,
                   reinterpret_cast<float*>(item.output.aos), 0);
      } else {
        const auto* params = std::get_if<compression::PlanarParams>(&meta.params);
        if (!params) throw std::invalid_argument("compqsim: missing native planar parameters");
        float* output[] = {item.output.real, item.output.imaginary};
        std::size_t offset = 0;
        for (unsigned plane = 0; plane < 2; ++plane) {
          const auto& desc = params->planes[plane];
          if (desc.kind == PlaneKind::kZero) {
            checked(hipMemsetAsync(output[plane], 0, p.n * sizeof(float), p.stream),
                    "decode zero plane");
          } else if (desc.kind == PlaneKind::kRaw) {
            checked(hipMemcpyAsync(output[plane], packet + offset, desc.payload_len,
                                   hipMemcpyDeviceToDevice, p.stream), "decode Raw plane");
          } else {
            add_native(packet + offset, desc.payload_len, desc.error_bound, output[plane], plane);
          }
          offset += desc.payload_len;
        }
      }
    }

    // Enqueue the dependency on both workers without waiting on the host.
    checked(hipEventRecord(p.reload_ready.event, p.stream), "record native reload producer");
    std::size_t streams = 0;
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!counts[i] || (pfpl && counts[i] == 1)) continue;
      streams += counts[i];
      auto& slot = *p.batch_slots[i];
      // The inactive encoder input staging doubles as the per-packet guard
      // output. The outer checks run before the native parser sees the packet.
      auto* guard = static_cast<unsigned*>(slot.inputs.data);
      checked(hipStreamWaitEvent(slot.worker.handle, p.reload_ready.event, 0),
              "order native reload gather after producer");
      hipLaunchKernelGGL((gather_native_reload<Width>), dim3(counts[i], 4), dim3(kThreads),
                         0, slot.worker.handle, batches[i],
                         static_cast<unsigned char*>(slot.packets.data),
                         slot.requirements.packet_stride, p.native_values, !pfpl, guard);
      checked(hipGetLastError(), "native reload gather/guard launch");
      checked(hipMemcpyAsync(invalid[i].data(), guard, counts[i] * sizeof(unsigned),
                             hipMemcpyDeviceToHost, slot.worker.handle),
              "read native reload guards");
    }
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!counts[i] || (pfpl && counts[i] == 1)) continue;
      auto& slot = *p.batch_slots[i];
      checked(hipStreamSynchronize(slot.worker.handle), "finish native reload guard");
      for (std::size_t packet = 0; packet < counts[i]; ++packet)
        if (invalid[i][packet])
          throw std::invalid_argument("compqsim: invalid native plane header or extent");
      slot.codec.submit_decompression(slot.packets.data, slot.lengths.data(),
          static_cast<float*>(slot.decoded.data), counts[i]);
    }
    for (std::size_t i = 0; i < kWorkerSlots; ++i)
      if (counts[i] && !(pfpl && counts[i] == 1))
        p.batch_slots[i]->codec.finish_decompression();
    // Do not publish data from either native slot until all statuses pass.
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!counts[i]) continue;
      if (pfpl && counts[i] == 1) {
        const auto& plane = batches[i].planes[0];
        checked(hipMemcpyAsync(p.packets[0].data, plane.packet, plane.bytes,
                               hipMemcpyDeviceToDevice, p.stream), "align singleton native reload");
        p.decompress_plane(0, plane.bytes, plane.bound, plane.output);
        continue;
      }
      auto* decoded = static_cast<const float*>(p.batch_slots[i]->decoded.data);
      hipLaunchKernelGGL((scatter_native_reload<Width>), dim3(counts[i], 4), dim3(kThreads),
                         0, p.stream, batches[i], decoded, p.native_values);
      checked(hipGetLastError(), "native reload scatter launch");
    }
    checked(hipStreamSynchronize(p.stream), "finish native reload scatter");
    drain.complete = true;
    return streams;
  };
  if (items.size() >= 2 && width) return with_batch_width(width, decode_batch);
#endif
  for (const auto& item : items) decode(*item.meta, item.device_payload, item.output);
  return 0;
}

}  // namespace compqsim::backend::hip
