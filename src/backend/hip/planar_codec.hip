#include "backend/hip/planar_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#if COMPQSIM_HIPPFPL
#include <hippfpl/codec.hpp>
#include <hippfpl/fp32_format.hpp>
#include "backend/hip/native_workspace.hpp"
#endif
#if COMPQSIM_HIPSZ
#include "backend/hip/hipsz_codec.hpp"
#endif

namespace compqsim::backend::hip {
namespace {
#if COMPQSIM_HIPPFPL
static_assert(compression::kPfplFp32GridPacketMagic == hippfpl::kFp32GridPacketMagic);
static_assert(compression::kPfplFp32SelectiveGridPacketMagic == hippfpl::kFp32SelectiveGridPacketMagic);
static_assert(compression::kPfplFp32ChunkGridFlag == hippfpl::kFp32ChunkGridFlag);
static_assert(compression::kPfplFp32ChunkLengthMask == hippfpl::kFp32ChunkLengthMask);
#endif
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

__global__ void reduce_final(const Reduction* partial, unsigned count, Reduction* out) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  for (unsigned i = threadIdx.x; i < count; i += kThreads) combine(local, partial[i]);
  finish_partial(local, shared, out);
  return;
}

__global__ void reduce_quality_moments(const Reduction* partial, unsigned count,
                                      QualityReduction* out) {
  __shared__ Reduction shared[kThreads];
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

__device__ bool invalid_quantization(float value, float inverse, bool hipsz) {
  const float scaled = value * inverse;
  const float rounded = roundf(scaled);
  bool invalid = !isfinite(value) || !isfinite(scaled) || !isfinite(rounded) ||
                 double(rounded) < -2147483648.0 || double(rounded) >= 2147483648.0;
  if (hipsz) invalid |= double(fabsf(scaled)) + 1.0 > 2147483647.0 / 4.0;
  return invalid;
}

template<bool CheckRange, bool PerPlaneRange = false, WorkspaceLayout InputLayout = WorkspaceLayout::kAoS>
__global__ void split_scan(ConstComplexView input, float* real, float* imaginary, std::size_t n,
                           Reduction* partial, float bound, bool hipsz) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  const float inverse = CheckRange ? 0.5f / bound : 0.0f;
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 v = load<InputLayout>(input, i);
    // SoA input already is the component stream. Preserve scan arithmetic
    // while AoS retains its original split destination and traversal.
    if constexpr (InputLayout == WorkspaceLayout::kAoS) {
      if (real) real[i] = v.x;
      if (imaginary) imaginary[i] = v.y;
    }
    const float values[2] = {v.x, v.y};
    for (unsigned p = 0; p < 2; ++p) {
      const unsigned bits = __float_as_uint(values[p]);
      local.flags[p + 2] += bits != 0u;
      // value[7] is an otherwise unused additive slot. The integer count is
      // exactly representable for every supported native input extent.
      if constexpr (CheckRange) {
        const bool invalid = invalid_quantization(values[p], inverse, hipsz);
        if constexpr (PerPlaneRange) local.flags[p] += invalid;
        else local.value[7] += invalid;
      }
      if (!isfinite(values[p])) {
        ++local.flags[p];
      } else {
        const double promoted = double(values[p]);
        local.value[p] += promoted * promoted;
      }
    }
  }
  finish_partial(local, shared, partial);
  return;
}

__global__ void preflight(const float* input, std::size_t n, float eb, bool hipsz,
                          Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  const float inverse = 0.5f / eb;
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float value = input[i];
    local.flags[0] += invalid_quantization(value, inverse, hipsz);
  }
  finish_partial(local, shared, partial);
  return;
}

template <WorkspaceLayout InputLayout>
__global__ void moments(ConstComplexView input, const float* real, const float* imaginary,
                        std::size_t n,
                        bool exact, bool interleaved, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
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

__global__ void plane_error(const float* input, const float* decoded, std::size_t n,
                            Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    if (!isfinite(input[i]) || !isfinite(decoded[i])) {
      ++local.flags[0];
    } else {
      local.value[5] = fmax(local.value[5], fabs(double(decoded[i]) - double(input[i])));
    }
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

__global__ void join_planes(const float* real, const float* imaginary, std::size_t n, float2* output) {
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step)
    output[i] = make_float2(real[i], imaginary[i]);
  return;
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

// Packet extent validation reads only bounded header/directory bytes. Native
// bitstreams must still originate from this adapter and remain unchanged.
__device__ unsigned long long load_le(const unsigned char* data, unsigned width) {
  unsigned long long value = 0;
  for (unsigned i = 0; i < width; ++i) value |= (unsigned long long)data[i] << (8 * i);
  return value;
}

__global__ void validate_native_packet(const unsigned char* packet, std::size_t stored,
                                       std::size_t n, bool pcodec, double eb,
                                       Reduction* result) {
  Reduction out{};
  bool valid = stored >= (pcodec ? 64u : 16u);
  if (valid && !pcodec) {
    const std::size_t bytes = n * sizeof(float), chunks = (bytes + 16383) / 16384;
    const auto header = load_le(packet, 8);
    const auto version = unsigned(header >> 32);
    const bool selective = version == compression::kPfplFp32SelectiveGridPacketMagic;
    constexpr std::size_t header_bytes = 16;
    const float advertised = __uint_as_float(unsigned(load_le(packet + 8, 4)));
    bool format_valid = version == 0 && load_le(packet + 12, 4) == 0;
#if COMPQSIM_HIPPFPL
    if (version == hippfpl::kFp32GridPacketMagic || selective) {
      const float grid = __uint_as_float(unsigned(load_le(packet + 12, 4)));
      // The smaller grid is a reconstruction parameter. The block metadata
      // and strict round-trip check retain the advertised ABS allowance.
      format_valid = grid >= std::numeric_limits<float>::min() &&
                     isfinite(grid) && grid <= advertised;
    }
#endif
    valid = (header & 0xffffffffULL) == bytes && format_valid &&
            stored >= header_bytes + 2 * chunks && double(advertised) == eb;
    std::size_t total = header_bytes + 2 * chunks;
    for (std::size_t i = 0; valid && i < chunks; ++i) {
      const auto entry = load_le(packet + header_bytes + 2 * i, 2);
      const std::size_t len = std::size_t(selective ? entry & compression::kPfplFp32ChunkLengthMask : entry);
      const std::size_t left = bytes - i * 16384;
      valid = len && len <= (left < 16384 ? left : 16384) && total <= stored &&
              len <= stored - total &&
              !(selective && (entry & compression::kPfplFp32ChunkGridFlag) &&
                len == (left < 16384 ? left : 16384));
      total += len;
    }
    valid &= total == stored;
  } else if (valid) {
    const std::size_t bytes = n * sizeof(float), chunks = (n + 131071) / 131072;
    valid = load_le(packet, 8) == 0x323350474f435042ULL &&
            load_le(packet + 8, 8) == bytes && load_le(packet + 16, 8) == 131072 &&
            load_le(packet + 24, 8) == chunks && load_le(packet + 32, 8) == stored &&
            load_le(packet + 40, 8) == 0 && load_le(packet + 56, 8) == 512 &&
            __longlong_as_double((long long)load_le(packet + 48, 8)) == eb &&
            stored >= 64 + 16 * chunks + 8;
    std::size_t end = 64 + 16 * chunks;
    for (std::size_t i = 0; valid && i < chunks; ++i) {
      const auto offset = load_le(packet + 64 + 16 * i, 8);
      const auto len = load_le(packet + 72 + 16 * i, 8);
      valid = offset == end && offset % 8 == 0 && offset <= stored - 8 &&
              len >= 16 && len % 8 == 0 && len <= stored - 8 - offset;
      end = std::size_t(offset + len);
    }
    valid = valid && end == stored - 8 && load_le(packet + stored - 8, 8) == 0;
  }
  out.flags[0] = !valid;
  *result = out;
  return;
}

__global__ void validate_hipsz_packet(const unsigned char* packet, std::size_t stored,
                                     std::size_t n, Reduction* result) {
  Reduction out{};
  const std::size_t rates = ((n + 32767) / 32768) * 1024;
  bool valid = stored >= rates;
  std::size_t total = rates;
  for (std::size_t i = 0; valid && i < rates; ++i) {
    const unsigned rate = packet[i];
    valid = rate <= 31 && (i < (n + 31) / 32 || rate == 0);
    const std::size_t bytes = rate ? 4 + 4 * rate : 0;
    valid = valid && total <= stored && bytes <= stored - total;
    total += bytes;
  }
  out.flags[0] = !(valid && total == stored);
  *result = out;
  return;
}

unsigned partial_count(std::size_t n) {
  return unsigned(std::min<std::size_t>(kMaxPartials, (n + 2047) / 2048));
}

bool geometry_supported(const std::string& codec, std::size_t n) {
  if (codec == "raw") return false;
  if (codec == "hipsz") return true;
  if (n > std::size_t(2147483647 - 262176) / sizeof(float)) return false;
  return codec != "pcodec" || (n >= 4096 && n % 4096 == 0);
}

void validate_configuration(const std::string& codec, std::size_t n) {
  if (!n || n > std::numeric_limits<std::uint32_t>::max() / sizeof(float2))
    throw std::invalid_argument("compqsim: planar amplitude count exceeds packet size domain");
  if (codec == "raw") {
    return;
  } else if (codec == "hipsz") {
#if !COMPQSIM_HIPSZ
    throw std::invalid_argument("compqsim: hipSZ support is disabled");
#endif
  } else if (codec == "pfpl" || codec == "pfpl_raw" || codec == "pfpl_xor" || codec == "pcodec") {
#if !COMPQSIM_HIPPFPL
    throw std::invalid_argument("compqsim: hipPFPL support is disabled");
#endif
  } else {
    throw std::invalid_argument("compqsim: unknown planar codec: " + codec);
  }
}

std::uint64_t packet_capacity(const std::string& codec, std::size_t n) {
  if (!geometry_supported(codec, n)) return 0;
  if (codec == "pcodec") return std::uint64_t(n) * 16 + 65536;
  if (codec == "hipsz") return 129 * ((std::uint64_t(n) + 31) / 32) +
                               1024 * ((std::uint64_t(n) + 32767) / 32768);
  const std::uint64_t bytes = std::uint64_t(n) * sizeof(float);
  return 16 + 2 * ((bytes + 16383) / 16384) + bytes;
}

std::uint64_t native_scratch_bytes(const std::string& codec, std::size_t n) {
  if (!geometry_supported(codec, n)) return 0;
  if (codec == "hipsz") {
    const auto offsets = (std::uint64_t(n) + 32767) / 32768 + 1;
    return 3 * ((offsets * 4 + 255) & ~std::uint64_t(255));
  }
#if COMPQSIM_HIPPFPL
  return hippfpl_native_workspace_bytes(codec, n);
#else
  return 0;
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
}  // namespace

struct PlanarCodec::Impl {
  std::string codec;
  std::size_t n;
  PayloadLayout layout;
  WorkspaceLayout workspace_layout;
  std::size_t native_values;
  hipStream_t stream;
  int device = 0;
  unsigned blocks;
  std::uint64_t total_bytes = 0;
  DeviceBuffer split[2], trial[2], packets[2], concat, reduction;
  std::shared_ptr<std::mutex> device_mutex;
#if COMPQSIM_HIPPFPL
  std::unique_ptr<hippfpl::Codec> native;
#endif
#if COMPQSIM_HIPSZ
  std::unique_ptr<HipSZCodecScratch> hipsz;
#endif

  Impl(const std::string& name, std::size_t count, hipStream_t producing_stream,
       PayloadLayout packet_layout, WorkspaceLayout working_layout)
      : codec(name), n(count), layout(packet_layout), workspace_layout(working_layout),
        native_values(packet_layout == PayloadLayout::kAoS ? 2 * count : count),
        stream(producing_stream), blocks(partial_count(count)) {
    validate_configuration(codec, n);
    const auto expected = PlanarCodec::estimate_device_bytes(codec, n, layout, workspace_layout);
    checked(hipGetDevice(&device), "get device");
    device_mutex = native_device_mutex(device);
    // AoS borrows the original input and needs only its distinct roundtrip
    // destination. Planar keeps aligned component and concatenation buffers.
    if (layout == PayloadLayout::kPlanar) {
      if (workspace_layout == WorkspaceLayout::kAoS)
        for (auto& plane : split) plane.allocate(std::uint64_t(n) * sizeof(float));
      for (auto& plane : trial) plane.allocate(std::uint64_t(n) * sizeof(float));
      concat.allocate(std::uint64_t(n) * sizeof(float2));
    } else {
      trial[0].allocate(std::uint64_t(n) * sizeof(float2));
    }
    reduction.allocate(reduction_bytes(blocks));
    const auto capacity = packet_capacity(codec, native_values);
    packets[0].allocate(capacity);
    if (layout == PayloadLayout::kPlanar) packets[1].allocate(capacity);
    std::uint64_t scratch = 0;
    if (capacity) {
      if (codec == "hipsz") {
#if COMPQSIM_HIPSZ
        hipsz = std::make_unique<HipSZCodecScratch>();
        hipsz->ensure((native_values + 32767) / 32768 + 1, stream);
        hipsz->ensure_len_readback();
        scratch = hipsz->bytes();
#endif
      } else {
#if COMPQSIM_HIPPFPL
        const auto backend = codec == "pfpl" ? hippfpl::Backend::pfpl
                           : codec == "pfpl_raw" ? hippfpl::Backend::raw
                           : codec == "pfpl_xor" ? hippfpl::Backend::xor_predictor
                                                 : hippfpl::Backend::pcodec;
        std::lock_guard<std::mutex> lock(*device_mutex);
        native = std::make_unique<hippfpl::Codec>(backend, hippfpl::ScalarType::fp32, native_values);
        scratch = native->workspace_bytes();
        if (native->max_compressed_bytes() != capacity)
          throw std::runtime_error("compqsim: native packet capacity changed");
#endif
      }
    }
    total_bytes = split[0].bytes + split[1].bytes + trial[0].bytes + trial[1].bytes +
                  concat.bytes + reduction.bytes +
                  packets[0].bytes + packets[1].bytes + scratch;
    if (total_bytes != expected)
      throw std::runtime_error("compqsim: planar native workspace estimate mismatch");
  }

  ~Impl() {
    // Context owners keep the construction device selected through destruction.
    static_cast<void>(hipStreamSynchronize(stream));
    std::lock_guard<std::mutex> lock(*device_mutex);
#if COMPQSIM_HIPPFPL
    native.reset();
#endif
#if COMPQSIM_HIPSZ
    hipsz.reset();
#endif
  }

  void require_device() const {
    int current = -1;
    checked(hipGetDevice(&current), "get current device");
    if (current != device) throw std::logic_error("compqsim: select planar context device");
  }
  Reduction* partial() { return static_cast<Reduction*>(reduction.data); }
  Reduction* reduced() { return partial() + blocks; }
  float* original_plane(unsigned p) { return static_cast<float*>(split[p].data); }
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
  template <WorkspaceLayout InputLayout>
  BlockQuality quality_impl(ConstComplexView input, bool exact, std::array<double, 2>* abs_error) {
    BlockQuality q;
    Reduction sums{}, tail{};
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
    sums = measured.sums;
    tail = measured.tail;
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

  BlockQuality quality(ConstComplexView input, bool exact, std::array<double, 2>* abs_error) {
    if (workspace_layout == WorkspaceLayout::kSoA)
      return quality_impl<WorkspaceLayout::kSoA>(input, exact, abs_error);
    return quality_impl<WorkspaceLayout::kAoS>(input, exact, abs_error);
  }
  BlockQuality quality(const float2* input, bool exact, std::array<double, 2>* abs_error) {
    return quality(ConstComplexView{input, nullptr, nullptr}, exact, abs_error);
  }

  const void* pack_raw(ConstComplexView input, std::size_t count) {
    if (!count || count > n) throw std::invalid_argument("compqsim: Raw pack extent exceeds codec block");
    if (workspace_layout == WorkspaceLayout::kAoS) {
      if (!input.aos) throw std::invalid_argument("compqsim: null AoS Raw pack input");
      return input.aos;
    }
    if (layout != PayloadLayout::kPlanar)
      throw std::invalid_argument("compqsim: interleaved packet contexts only decode to SoA");
    pack_interleaved(input, workspace_layout, count, static_cast<float2*>(concat.data), stream);
    return concat.data;
  }

  std::size_t compress_plane(unsigned p, float eb, const float* input) {
    checked(hipStreamSynchronize(stream), "order producer before native encode");
    std::size_t length = 0;
    if (codec == "hipsz") {
#if COMPQSIM_HIPSZ
      hipsz_compress(input, static_cast<unsigned char*>(packets[p].data), native_values,
                     double(eb), &length, stream, *hipsz);
#endif
    } else {
#if COMPQSIM_HIPPFPL
      std::lock_guard<std::mutex> lock(*device_mutex);
      if (codec != "pcodec") {
        checked(hipMemsetAsync(static_cast<unsigned char*>(packets[p].data) + 12, 0, 4,
                               native->stream()), "clear native FP32 header padding");
      }
      length = native->compress(input, packets[p].data,
                                std::size_t(packets[p].bytes), double(eb));
      checked(hipStreamSynchronize(native->stream()), "finish native encode");
#endif
    }
    if (!length || length > packets[p].bytes)
      throw std::runtime_error("compqsim: planar native compression returned invalid length");
    return length;
  }

  void decompress_plane(unsigned p, std::size_t length, double eb, float* output) {
    if (!length || length > packets[p].bytes)
      throw std::invalid_argument("compqsim: native plane exceeds decode workspace");
    if (codec == "hipsz") {
#if COMPQSIM_HIPSZ
      hipLaunchKernelGGL(validate_hipsz_packet, dim3(1), dim3(1), 0, stream,
                         static_cast<const unsigned char*>(packets[p].data), length, native_values,
                         reduced());
      checked(hipGetLastError(), "hipSZ packet validation launch");
      if (read_result().flags[0])
        throw std::invalid_argument("compqsim: invalid hipSZ plane rate or extent");
      checked(hipMemsetAsync(output, 0, native_values * sizeof(float), stream), "clear hipSZ output");
      hipsz_decompress(output, static_cast<const unsigned char*>(packets[p].data), native_values,
                       length, eb, stream, *hipsz);
      checked(hipStreamSynchronize(stream), "finish hipSZ decode");
#endif
    } else {
#if COMPQSIM_HIPPFPL
      hipLaunchKernelGGL(validate_native_packet, dim3(1), dim3(1), 0, stream,
                         static_cast<const unsigned char*>(packets[p].data), length, native_values,
                         codec == "pcodec", eb, reduced());
      checked(hipGetLastError(), "native packet validation launch");
      if (read_result().flags[0])
        throw std::invalid_argument("compqsim: invalid native plane header or extent");
      // read_result also establishes producing-stream completion.
      std::lock_guard<std::mutex> lock(*device_mutex);
      native->decompress(packets[p].data, length, output);
      checked(hipStreamSynchronize(native->stream()), "finish native decode");
#endif
    }
  }

  PlanarEncodeResult encode_interleaved(const float2* input, double bound, bool relative) {
    PlanarEncodeStats stats;
    auto started = Clock::now();
    float eb = 0.0f;
    const bool fused_preflight = !relative &&
        normalize_bound(bound, eb);
    if (fused_preflight) {
      hipLaunchKernelGGL(split_scan<true>, dim3(blocks), dim3(kThreads), 0, stream,
                         ConstComplexView{input, nullptr, nullptr}, nullptr, nullptr, n, partial(), eb, codec == "hipsz");
    } else {
      hipLaunchKernelGGL(split_scan<false>, dim3(blocks), dim3(kThreads), 0, stream,
                         ConstComplexView{input, nullptr, nullptr}, nullptr, nullptr, n, partial(), 0.0f, false);
    }
    const auto scan = finish_reduction();
    stats.validation_ms += elapsed_ms(started);
    for (unsigned p = 0; p < 2; ++p)
      stats.plane_rms[p] = std::sqrt(scan.value[p] / double(n));
    stats.joint_scalar_rms = std::sqrt((scan.value[0] + scan.value[1]) / double(native_values));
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
    const double requested = relative ? bound * stats.joint_scalar_rms : bound;
    if (scan.flags[0] || scan.flags[1] || !geometry_supported(codec, native_values) ||
        (!fused_preflight && !normalize_bound(requested, eb))) return raw(input, stats);
    if (fused_preflight) {
      if (scan.value[7] != 0.0) return raw(input, stats);
    } else {
      started = Clock::now();
      hipLaunchKernelGGL(preflight, dim3(blocks), dim3(kThreads), 0, stream,
                         reinterpret_cast<const float*>(input), native_values, eb,
                         codec == "hipsz", partial());
      const auto guard = finish_reduction();
      stats.validation_ms += elapsed_ms(started);
      if (guard.flags[0]) return raw(input, stats);
    }
    started = Clock::now();
    const auto length = compress_plane(0, eb, reinterpret_cast<const float*>(input));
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
    const auto param_bytes = codec == "hipsz" ? compression::kHipSZParamsBytes
                                               : compression::kInterleavedParamsBytes;
    if (length + param_bytes >= n * sizeof(float2)) return raw(input, stats);
    PlanarEncodeResult result;
    result.meta.codec = codec;
    result.meta.layout = PayloadLayout::kAoS;
    result.meta.amplitude_count = std::uint32_t(n);
    result.meta.payload_len = std::uint32_t(length);
    if (codec == "hipsz") result.meta.params = compression::HipSZParams{0, double(eb), 0};
    else result.meta.params = compression::InterleavedParams{double(eb)};
    result.device_payload = packets[0].data;
    result.quality = measured;
    stats.native_streams = 1;
    stats.effective_bounds = {double(eb), double(eb)};
    result.stats = stats;
    compression::validate_block_meta(result.meta);
    return result;
  }

  PlanarEncodeResult raw(ConstComplexView input, PlanarEncodeStats stats) {
    PlanarEncodeResult result;
    result.meta.amplitude_count = std::uint32_t(n);
    result.meta.payload_len = std::uint32_t(n * sizeof(float2));
    result.device_payload = pack_raw(input, n);
    stats.raw_fallback = codec != "raw";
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
  PlanarEncodeResult raw(const float2* input, PlanarEncodeStats stats) {
    return raw(ConstComplexView{input, nullptr, nullptr}, stats);
  }
};

PlanarCodec::PlanarCodec(const std::string& codec, std::size_t n, hipStream_t stream,
                         PayloadLayout layout, WorkspaceLayout workspace_layout)
    : impl_(std::make_unique<Impl>(codec, n, stream, layout, workspace_layout)) {}
PlanarCodec::~PlanarCodec() = default;

std::uint64_t PlanarCodec::estimate_device_bytes(const std::string& codec, std::size_t n,
                                               PayloadLayout layout, WorkspaceLayout workspace_layout) {
  validate_configuration(codec, n);
  if (layout != PayloadLayout::kPlanar && layout != PayloadLayout::kAoS)
    throw std::invalid_argument("compqsim: unsupported native packet layout");
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  if (layout == PayloadLayout::kAoS)
    return std::uint64_t(n) * sizeof(float2) + packet_capacity(codec, 2 * n) +
           reduction_bytes(partial_count(n)) +
           native_scratch_bytes(codec, 2 * n);
  return std::uint64_t(n) * sizeof(float2) *
             (workspace_layout == WorkspaceLayout::kSoA ? 2 : 3) + 2 * packet_capacity(codec, n) +
         reduction_bytes(partial_count(n)) +
         native_scratch_bytes(codec, n);
}
std::uint64_t PlanarCodec::workspace_bytes() const noexcept { return impl_->total_bytes; }
std::uint64_t PlanarCodec::host_workspace_bytes() const noexcept {
  if (!geometry_supported(impl_->codec, impl_->native_values)) return 0;
  return impl_->codec == "pcodec" ? 16 : impl_->codec == "hipsz" ? 4 : 0;
}

PlanarEncodeResult PlanarCodec::encode(const float2* input, double bound, bool relative) {
  return encode(ConstComplexView{input, nullptr, nullptr}, bound, relative);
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

PlanarEncodeResult PlanarCodec::encode(ConstComplexView input, double bound, bool relative) {
  auto& p = *impl_;
  p.require_device();
  if (p.workspace_layout == WorkspaceLayout::kSoA && p.layout != PayloadLayout::kPlanar)
    throw std::invalid_argument("compqsim: interleaved packet contexts only decode to SoA");
  const bool valid_input = p.workspace_layout == WorkspaceLayout::kSoA
      ? input.real && input.imaginary : input.aos != nullptr;
  if (!valid_input || !std::isfinite(bound) || bound < 0.0)
    throw std::invalid_argument("compqsim: invalid planar encode input or bound");
  PlanarEncodeStats stats;
  if (p.codec == "raw") return p.raw(input, stats);
  if (p.layout == PayloadLayout::kAoS) return p.encode_interleaved(input.aos, bound, relative);
  const auto split_started = Clock::now();
  float absolute_eb = 0.0f;
  const bool fused_preflight = !relative &&
      normalize_bound(bound, absolute_eb);
  if (p.workspace_layout == WorkspaceLayout::kSoA) {
    if (fused_preflight) {
      hipLaunchKernelGGL((split_scan<true, true, WorkspaceLayout::kSoA>),
                         dim3(p.blocks), dim3(kThreads), 0, p.stream,
                         input, nullptr, nullptr, p.n, p.partial(), absolute_eb, p.codec == "hipsz");
    } else {
      hipLaunchKernelGGL((split_scan<false, false, WorkspaceLayout::kSoA>),
                         dim3(p.blocks), dim3(kThreads), 0, p.stream,
                         input, nullptr, nullptr, p.n, p.partial(), 0.0f, false);
    }
  } else if (fused_preflight) {
    hipLaunchKernelGGL((split_scan<true, true>), dim3(p.blocks), dim3(kThreads), 0, p.stream,
                       input, p.original_plane(0), p.original_plane(1), p.n, p.partial(),
                       absolute_eb, p.codec == "hipsz");
  } else {
    hipLaunchKernelGGL(split_scan<false>, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                       input, p.original_plane(0), p.original_plane(1), p.n, p.partial(), 0.0f, false);
  }
  const auto scan = p.finish_reduction();
  stats.split_join_ms += elapsed_ms(split_started);
  for (unsigned plane = 0; plane < 2; ++plane)
    stats.plane_rms[plane] = std::sqrt(scan.value[plane] / double(p.n));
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
  params.codec = p.codec;
  const float* original[2] = {
      p.workspace_layout == WorkspaceLayout::kSoA ? input.real : p.original_plane(0),
      p.workspace_layout == WorkspaceLayout::kSoA ? input.imaginary : p.original_plane(1)};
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
      const double requested = relative ? bound * stats.plane_rms[plane] : bound;
      if (!scan.flags[plane] && (fused_preflight || normalize_bound(requested, eb))) {
        bool range_valid = true;
        if (!fused_preflight) {
          const auto started = Clock::now();
          hipLaunchKernelGGL(preflight, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                             original[plane], p.n, eb, p.codec == "hipsz", p.partial());
          range_valid = p.finish_reduction().flags[0] == 0;
          stats.validation_ms += elapsed_ms(started);
        }
        if (range_valid) {
          auto started = Clock::now();
          const std::size_t length = p.compress_plane(plane, eb, original[plane]);
          stats.compress_ms += elapsed_ms(started);
          ++stats.native_compress_calls;
          // Verify every actual native attempt, including packets later rejected for size.
          started = Clock::now();
          p.decompress_plane(plane, length, double(eb), p.trial_plane(plane));
          hipLaunchKernelGGL(plane_error, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                             original[plane], p.trial_plane(plane), p.n, p.partial());
          const auto errors = p.finish_reduction();
          stats.validation_ms += elapsed_ms(started);
          stats.max_abs_error[plane] = errors.value[5];
          if (errors.flags[0] || errors.value[5] > double(eb)) {
            stats.abs_rejected = true;
            return p.raw(input, stats);
          }
          if (length < p.n * sizeof(float)) {
            meta.kind = PlaneKind::kNative;
            meta.payload_len = std::uint32_t(length);
            meta.error_bound = double(eb);
            chosen[plane] = p.packets[plane].data;
          }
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
  stats.split_join_ms += elapsed_ms(started);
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

void PlanarCodec::decode(const compression::BlockMeta& meta, const void* packet, float2* output) {
  decode(meta, packet, ComplexView{output, nullptr, nullptr});
  return;
}

void PlanarCodec::decode(const compression::BlockMeta& meta, const void* packet, ComplexView output) {
  auto& p = *impl_;
  p.require_device();
  compression::validate_block_meta(meta);
  const bool valid_output = p.workspace_layout == WorkspaceLayout::kSoA
      ? output.real && output.imaginary : output.aos != nullptr;
  if (!valid_output || meta.amplitude_count != p.n || (meta.payload_len && !packet))
    throw std::invalid_argument("compqsim: invalid planar decode buffers or count");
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
  } else if (meta.layout == PayloadLayout::kAoS) {
    if (p.layout != PayloadLayout::kAoS || meta.codec != p.codec)
      throw std::invalid_argument("compqsim: interleaved codec metadata does not match context");
    double bound = 0.0;
    if (const auto* params = std::get_if<compression::InterleavedParams>(&meta.params))
      bound = params->error_bound;
    else if (const auto* params = std::get_if<compression::HipSZParams>(&meta.params))
      bound = params->error_bound;
    else
      throw std::invalid_argument("compqsim: missing interleaved codec parameters");
    float effective = 0.0f;
    if (meta.payload_len > p.packets[0].bytes || !normalize_bound(bound, effective) ||
        double(effective) != bound)
      throw std::invalid_argument("compqsim: interleaved packet exceeds decode capacity");
    if (packet != p.packets[0].data)
      checked(hipMemcpyAsync(p.packets[0].data, packet, meta.payload_len,
                             hipMemcpyDeviceToDevice, p.stream), "align interleaved packet");
    // Historical AoS streams retain their own scalar ordering. The existing
    // roundtrip buffer is sufficient for decode-only layout conversion.
    auto* decoded = p.workspace_layout == WorkspaceLayout::kSoA
        ? reinterpret_cast<float2*>(p.trial_plane(0)) : output.aos;
    p.decompress_plane(0, meta.payload_len, bound, reinterpret_cast<float*>(decoded));
    if (p.workspace_layout == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL(unpack_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                         decoded, p.n, output);
      checked(hipGetLastError(), "unpack historical interleaved stream");
    }
  } else {
    const auto* params = std::get_if<compression::PlanarParams>(&meta.params);
    if (p.layout != PayloadLayout::kPlanar || meta.codec != p.codec || !params)
      throw std::invalid_argument("compqsim: planar codec metadata does not match context");
    float* destination[2] = {
        p.workspace_layout == WorkspaceLayout::kSoA ? output.real : p.original_plane(0),
        p.workspace_layout == WorkspaceLayout::kSoA ? output.imaginary : p.original_plane(1)};
    std::size_t offset = 0;
    for (unsigned plane = 0; plane < 2; ++plane) {
      const auto& desc = params->planes[plane];
      if (desc.kind == PlaneKind::kZero) {
        checked(hipMemsetAsync(destination[plane], 0, p.n * sizeof(float), p.stream),
                "decode zero plane");
      } else if (desc.kind == PlaneKind::kRaw) {
        checked(hipMemcpyAsync(destination[plane],
                               static_cast<const unsigned char*>(packet) + offset,
                               desc.payload_len, hipMemcpyDeviceToDevice, p.stream),
                "decode Raw plane");
      } else {
        float effective = 0.0f;
        if (desc.payload_len > p.packets[plane].bytes ||
            !normalize_bound(desc.error_bound, effective) ||
            double(effective) != desc.error_bound)
          throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
        // Concat offsets need not satisfy a native codec's alignment. Each
        // native input is copied into its separately allocated aligned buffer.
        checked(hipMemcpyAsync(p.packets[plane].data,
                               static_cast<const unsigned char*>(packet) + offset,
                               desc.payload_len, hipMemcpyDeviceToDevice, p.stream),
                "align native decode packet");
        p.decompress_plane(plane, desc.payload_len, desc.error_bound, destination[plane]);
      }
      offset += desc.payload_len;
    }
    if (p.workspace_layout == WorkspaceLayout::kAoS) {
      hipLaunchKernelGGL(join_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                         destination[0], destination[1], p.n, output.aos);
      checked(hipGetLastError(), "join component planes");
    }
  }
  checked(hipStreamSynchronize(p.stream), "finish planar decode");
}

}  // namespace compqsim::backend::hip
