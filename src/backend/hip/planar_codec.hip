#include "backend/hip/planar_codec.hpp"
#include "compression/native_packet.hpp"
#include "backend/hip/planar_device_buffer.hpp"
#include "backend/hip/planar_native_batch.hpp"
#include "backend/hip/planar_native_scalar.hpp"
#include "backend/hip/planar_reduction.hpp"
#include "backend/hip/planar_quality.hpp"
#include "backend/hip/planar_selection.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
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
__device__ bool invalid_quantization(float value, float inverse) {
  const float scaled = value * inverse;
  const float rounded = roundf(scaled);
  bool invalid = !isfinite(value) || !isfinite(scaled) || !isfinite(rounded) ||
                 double(rounded) < -2147483648.0 || double(rounded) >= 2147483648.0;
  return invalid;
}

template<bool CheckRange, bool PerPlaneRange = false, WorkspaceLayout InputLayout = WorkspaceLayout::kAoS,
         bool MeasureDensity = false, bool MeasureDirect = false, bool MeasureZeroPeak = false>
__device__ void scan_components_partial(ConstComplexView input, std::size_t n,
                                        Reduction* partial, float bound, Reduction* shared) {
  Reduction local{};
  unsigned peak_bits = 0u;
  const float inverse = CheckRange ? 0.5f / bound : 0.0f;
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const float2 v = load<InputLayout>(input, i);
    const float values[2] = {v.x, v.y};
    for (unsigned p = 0; p < 2; ++p) {
      const unsigned bits = __float_as_uint(values[p]);
      local.flags[p + 2] += bits != 0u;
      if constexpr (MeasureZeroPeak) {
        const unsigned magnitude = bits & 0x7fffffffu;
        if (magnitude > peak_bits) peak_bits = magnitude;
      }
      if constexpr (MeasureDensity || MeasureDirect) {
        const double value = values[p];
        local.value[0] += value * value;
        local.value[1] += (bits & 0x7fffffffu) != 0u;
        local.value[5] = fmax(local.value[5], value);
        local.value[6] = fmax(local.value[6], -value);
      }
      // value[7] is an otherwise unused additive slot. The integer count is
      // exactly representable for every supported native input extent.
      if constexpr (CheckRange) {
        bool invalid;
        if constexpr (MeasureDirect) {
          // HIPPFPL Raw d_QABS_4 uses FP32 nearest (ties away), and stores
          // the scalar exactly when its bin or resulting error cannot fit.
          const float rounded = roundf(__fmul_rn(values[p], inverse));
          invalid = !isfinite(rounded) || rounded < -2147483648.0f || rounded >= 2147483648.0f;
          if (!invalid) {
            const int bin = static_cast<int>(rounded);
            const float pitch = 2.f * bound;
            const float reconstructed = __fmul_rn(static_cast<float>(bin), pitch);
            const bool keep_bin = bin > -(1 << 22) && bin < (1 << 22) &&
                fabsf(__fsub_rn(values[p], reconstructed)) <= bound;
            // The device decoded word convention reserves low unsigned
            // words for zigzag bins, including an exceptional passthrough.
            float q = keep_bin ? reconstructed : values[p];
            if (!keep_bin && bits < (1u << 23)) {
              const int code = static_cast<int>(bits);
              q = __fmul_rn(static_cast<float>((code >> 1) ^ -(code & 1)), pitch);
            }
            const double residual = double(values[p]) - q;
            local.value[4] += residual * residual;
          }
        } else {
          invalid = invalid_quantization(values[p], inverse);
        }
        if constexpr (PerPlaneRange) local.flags[p] += invalid;
        else local.value[7] += invalid;
      }
      if (!isfinite(values[p])) {
        ++local.flags[p];
      }
    }
  }
  if constexpr (MeasureZeroPeak) local.value[5] = __uint_as_float(peak_bits);
  finish_partial(local, shared, partial);
  return;
}

template<bool CheckRange, bool PerPlaneRange = false, WorkspaceLayout InputLayout = WorkspaceLayout::kAoS>
__global__ void scan_components(ConstComplexView input, std::size_t n,
                                Reduction* partial, float bound) {
  __shared__ Reduction shared[kThreads];
  scan_components_partial<CheckRange, PerPlaneRange, InputLayout>(input, n, partial, bound, shared);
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
  if (!out.flags[0] && !pcodec)
    out.flags[1] = compression::native_packet_le(packet + 12, 4) == 0x45434952u;
  *result = out;
}

#if COMPQSIM_HIPPFPL
enum class BlockAbsMode { uniform, energy, energy_stable };

bool needs_rice_readback(std::size_t n, WorkspaceLayout layout, const std::string& codec,
                         std::size_t batch_width) {
  return !batch_width && n == (1u << 16) && layout == WorkspaceLayout::kAoS &&
         codec == compression::kCodecPFPLRaw;
}

bool pfpl_direct_enabled() {
  static const bool enabled = [] {
    const auto* value = std::getenv("COMPQSIM_PFPL_DIRECT");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

BlockAbsMode block_abs_mode() {
  static const auto mode = [] {
    const auto* value = std::getenv("COMPQSIM_PFPL_BLOCK_ABS");
    const std::string_view setting = value ? value : "";
    if (setting == "energy") return BlockAbsMode::energy;
    if (setting == "energy-stable") return BlockAbsMode::energy_stable;
    return BlockAbsMode::uniform;
  }();
  return mode;
}

bool valid_quantization_extrema(const Reduction& scan, float bound) {
  const float inverse = 0.5f / bound;
  const float highest = std::round(static_cast<float>(scan.value[5]) * inverse);
  const float lowest = std::round(-static_cast<float>(scan.value[6]) * inverse);
  // The existing PFPL preflight admits INT_MIN and excludes INT_MAX + 1.
  return std::isfinite(highest) && std::isfinite(lowest) &&
         highest < 2147483648.0f && lowest >= -2147483648.0f;
}

template<std::size_t Width>
struct EncodeScanViews {
  ConstComplexView inputs[Width];
};

template<WorkspaceLayout Layout, std::size_t Width, bool MeasureDensity = false, bool MeasureDirect = false, bool MeasureZeroPeak = false>
__global__ void scan_encode_batch_kernel(EncodeScanViews<Width> views, std::size_t n,
                                       Reduction* partial, float bound) {
  __shared__ Reduction shared[kThreads];
  // gridDim.x and blockIdx.x preserve the existing per-input lane traversal.
  scan_components_partial<!MeasureDensity, Layout == WorkspaceLayout::kSoA, Layout, MeasureDensity,
                          MeasureDirect, MeasureZeroPeak>(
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
  double bound;
};
template<std::size_t Width>
struct NativePreparedInputs {
  NativePreparedInput planes[2 * Width]{};
};

template<bool CheckPlaneError, std::size_t Width>
__global__ void validate_prepared_native(NativePreparedInputs<Width> inputs, std::size_t values,
                                        bool pcodec, Reduction* out) {
  const auto input = inputs.planes[blockIdx.y];
  if constexpr (CheckPlaneError) {
    __shared__ Reduction shared[kThreads];
    auto local = plane_error_values(input.original, input.decoded, values);
    if (blockIdx.x == 0 && threadIdx.x == 0)
      local.flags[1] = !valid_native_packet(input.packet, input.bytes, values, pcodec, input.bound);
    finish_partial(local, shared, out + std::size_t(blockIdx.y) * gridDim.x);
  } else {
    Reduction result{};
    result.flags[1] = !valid_native_packet(input.packet, input.bytes, values, pcodec, input.bound);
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
  double bound = 0.;
  double direct_residual_limit = -1.;
  bool direct_force_raw = false;
  double scan_ms = 0.0, encode_ms = 0.0, decode_ms = 0.0, quality_ms = 0.0;
};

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
  PreparedBlock* current_prepared = nullptr;
#if COMPQSIM_HIPPFPL
  std::unique_ptr<NativeScalarSession> native;
  std::unique_ptr<hippfpl::BatchCodecF32> rice_readback;
  NativeProducerFence reload_ready;
  std::array<std::unique_ptr<NativeBatchSlot>, kWorkerSlots> batch_slots;
  struct {
    std::size_t windows = 0, mixed_windows = 0, active = 0, zeros = 0, tighter = 0, looser = 0;
    std::size_t nominal_identity_windows = 0;
    double min_scale = std::numeric_limits<double>::infinity(), max_scale = 0., max_envelope = 0.;
  } block_abs;
  std::size_t validation_previews = 0, validation_physical = 0, preview_raw_fallbacks = 0;
  double direct_target = 0., direct_seed = 0.;
  bool zero_guard_enabled = false;
  double zero_guard_target = 0.;
  struct {
    std::size_t windows = 0, collapse = 0, recovered = 0, certified = 0, locally_exact = 0;
    std::size_t peak_grid = 0, rms_grid = 0, exact_blocks = 0;
    double max_actual_fraction = 0.;
  } zero_guard;
  struct {
    std::size_t windows = 0, probes = 0, cap_fallbacks = 0, raw_guard = 0;
    std::size_t underestimated_blocks = 0;
    double min_bound = std::numeric_limits<double>::infinity(), max_bound = 0.;
    double max_probe_fraction = 0., max_actual_fraction = 0., max_angle_fraction = 0.;
    double max_relative_underestimate = 0.;
  } direct;
  struct {
    long double n = 0., q = 0., re = 0., im = 0., e = 0.;
  } direct_actual;

  bool uses_pfpl_preview() const {
    return codec == compression::kCodecPFPLRaw && layout == PayloadLayout::kAoS &&
           PlanarCodec::pfpl_encode_preview_enabled();
  }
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
      native = std::make_unique<NativeScalarSession>(
          native_kind(codec), native_values, device_mutex, capacity,
          codec == compression::kCodecPcodec);
      scratch = native->workspace_bytes();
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
#if COMPQSIM_HIPPFPL
    if (needs_rice_readback(n, workspace_layout, codec, batch_width)) {
      rice_readback = std::make_unique<hippfpl::BatchCodecF32>(hippfpl::CodecKind::kRaw, native_values, 1, stream);
      const auto memory = rice_readback->memory_requirements();
      total_bytes += memory.workspace_bytes;
      host_bytes += memory.host_workspace_bytes;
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
  BlockQuality quality_impl(ConstComplexView input, bool exact, std::array<double, 2>* abs_error,
                            const float* real_or_interleaved) {
    if (!exact && current_prepared && current_prepared->quality_ready) {
      current_prepared->quality_consumed = true;
      return unpack_quality(current_prepared->quality, abs_error);
    }
    hipLaunchKernelGGL((moments<InputLayout>), dim3(blocks), dim3(kThreads), 0, stream,
                       input, real_or_interleaved, trial_plane(1), n, exact,
                       layout == PayloadLayout::kAoS, partial());
    auto* device_quality = reinterpret_cast<QualityReduction*>(reduced());
    checked(hipGetLastError(), "moments partial launch");
    hipLaunchKernelGGL(reduce_quality_moments, dim3(1), dim3(kThreads), 0, stream,
                       partial(), blocks, device_quality);
    checked(hipGetLastError(), "moments projection reduction launch");
    hipLaunchKernelGGL((residuals<InputLayout>), dim3(blocks), dim3(kThreads), 0, stream,
                       input, real_or_interleaved, trial_plane(1), n, exact,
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

  BlockQuality quality(ConstComplexView input, bool exact, std::array<double, 2>* abs_error,
                       const float* preview = nullptr) {
    const auto* reconstructed = preview ? preview : trial_plane(0);
    if (workspace_layout == WorkspaceLayout::kSoA)
      return quality_impl<WorkspaceLayout::kSoA>(input, exact, abs_error, reconstructed);
    return quality_impl<WorkspaceLayout::kAoS>(input, exact, abs_error, reconstructed);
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
  void apply_block_abs(std::size_t count, float nominal) {
    long double window_energy = 0., support = 0.;
    for (std::size_t i = 0; i < count; ++i) {
      const auto& scan = prepared[i].scan;
      window_energy += scan.value[0];
      support += scan.value[1];
    }
    ++block_abs.windows;
    const bool comparable = window_energy > 0. && std::isfinite(window_energy) && support > 0.;
    const long double mean_density = comparable ? window_energy / support : 0.;
    const float predecessor = std::nextafter(nominal, 0.f);
    bool nominal_identity = block_abs_mode() == BlockAbsMode::energy_stable;
    bool any_predecessor = false;
    for (std::size_t i = 0; i < count; ++i) {
      auto& block = prepared[i];
      const long double active = block.scan.value[1];
      float effective = nominal;
      if (comparable && active > 0.) {
        // Assign each block its share of the window's nominal squared ABS
        // envelope by energy, then divide by its active scalar count.
        const long double density = block.scan.value[0] / active;
        const long double requested = nominal * std::sqrt(density / mean_density);
        double downward = static_cast<double>(requested);
        if (downward > requested) downward = std::nextafter(downward, 0.);
        if (!normalize_bound(downward, effective)) effective = 0.;
      }
      block.bound = effective;
      nominal_identity &= effective == nominal || effective == predecessor;
      any_predecessor |= effective == predecessor;
    }
    // When all mapped bounds fit in the same nominal one-ULP interval,
    // retain the original uniform quantizer and exact squared ABS envelope.
    block_abs.nominal_identity_windows += nominal_identity && any_predecessor;
    long double used = 0.;
    bool any_changed = false;
    for (std::size_t i = 0; i < count; ++i) {
      auto& block = prepared[i];
      const auto effective = nominal_identity ? nominal : static_cast<float>(block.bound);
      const auto active = block.scan.value[1];
      block.bound = effective;
      block.scan.value[7] = !effective || !valid_quantization_extrema(block.scan, effective);
      if (active == 0.) {
        ++block_abs.zeros;
        continue;
      }
      ++block_abs.active;
      const double scale = double(effective) / nominal;
      block_abs.min_scale = std::min(block_abs.min_scale, scale);
      block_abs.max_scale = std::max(block_abs.max_scale, scale);
      block_abs.tighter += effective < nominal;
      block_abs.looser += effective > nominal;
      any_changed |= effective != nominal;
      used += static_cast<long double>(active) * effective * effective;
    }
    block_abs.mixed_windows += any_changed;
    if (support > 0.) {
      const double envelope = used / (support * nominal * nominal);
      block_abs.max_envelope = std::max(block_abs.max_envelope, envelope);
    }
  }

  template<std::size_t Width>
  double scan_encode_batch(const std::vector<ConstComplexView>& inputs, float eb,
                           DeviceBuffer& scratch, bool measure_density = false,
                           bool measure_direct = false, bool measure_zero_peak = false) {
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
    } else if (measure_direct) {
      hipLaunchKernelGGL((scan_encode_batch_kernel<WorkspaceLayout::kAoS, Width, false, true>),
                         scan_grid, dim3(kThreads), 0, stream, views, n, partial, eb);
    } else if (measure_zero_peak) {
      hipLaunchKernelGGL((scan_encode_batch_kernel<WorkspaceLayout::kAoS, Width, false, false, true>),
                         scan_grid, dim3(kThreads), 0, stream, views, n, partial, eb);
    } else if (measure_density) {
      hipLaunchKernelGGL((scan_encode_batch_kernel<WorkspaceLayout::kAoS, Width, true>),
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
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      prepared[i].scan = scans[i];
      prepared[i].has_scan = true;
    }
    if (measure_density) apply_block_abs(inputs.size(), eb);
    const double elapsed = elapsed_ms(start);
    for (std::size_t i = 0; i < inputs.size(); ++i)
      prepared[i].scan_ms = elapsed / inputs.size();
    return elapsed;
  }


  template<std::size_t Width>
  double scan_zero_guard_batch(const std::vector<ConstComplexView>& inputs, float& bound,
                               DeviceBuffer& scratch, bool& certify) {
    double scan_ms = scan_encode_batch<Width>(inputs, bound, scratch, false, false, true);
    ++zero_guard.windows;
    float peak = 0.f;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& scan = prepared[i].scan;
      if (scan.flags[0] || scan.flags[1]) return scan_ms;
      peak = std::max(peak, static_cast<float>(scan.value[5]));
    }
    const float scaled_peak = peak * (0.5f / bound);
    if (!(peak > 0.f && scaled_peak < 0.5f)) return scan_ms;
    ++zero_guard.collapse;

    auto probe = [&](float candidate) {
      scan_ms += scan_encode_batch<Width>(inputs, candidate, scratch, false, true);
      long double error = 0.;
      for (std::size_t i = 0; i < inputs.size(); ++i) error += prepared[i].scan.value[4];
      return error;
    };
    float candidate = 0.f;
    if (zero_guard_target > 0. && normalize_bound(double(peak) * 0.5, candidate)) {
      const auto error = probe(candidate);
      long double energy = 0., active = 0.;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        energy += prepared[i].scan.value[0];
        active += prepared[i].scan.value[1];
      }
      const auto cap = energy * zero_guard_target * (1. - 2e-10L);
      if (cap > 0. && error >= 0. && error <= cap) {
        certify = true;
        ++zero_guard.peak_grid;
      } else if (cap > 0. && active > 0.) {
        // A per-scalar bound inferred from the measured support is always
        // safe for normal QABS labels. The packet preview below also covers
        // the representation's exceptional literal words.
        const auto root = std::sqrt(cap / active);
        double proposal = static_cast<double>(root);
        if (proposal > root) proposal = std::nextafter(proposal, 0.);
        float safe = 0.f;
        if (normalize_bound(proposal, safe) && safe < candidate) {
          const auto error = probe(safe);
          if (error >= 0. && error <= cap) {
            certify = true;
            candidate = safe;
            ++zero_guard.rms_grid;
          }
        }
      }
    }
    if (certify) {
      bound = candidate;
    } else {
      ++zero_guard.locally_exact;
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& block = prepared[i];
      block.scan_ms = scan_ms / inputs.size();
      if (certify) {
        block.bound = candidate;
      } else {
        block.direct_force_raw = true;
        zero_guard.exact_blocks += bool(block.scan.flags[2] || block.scan.flags[3]);
      }
    }
    return scan_ms;
  }

  template<std::size_t Width>
  double scan_direct_batch(const std::vector<ConstComplexView>& inputs, float& bound,
                           DeviceBuffer& scratch) {
    constexpr long double headroom = 2e-10L;
    double scan_ms = 0.;
    auto probe = [&](float candidate) {
      scan_ms += scan_encode_batch<Width>(inputs, candidate, scratch, false, true);
      long double error = 0.;
      for (std::size_t i = 0; i < inputs.size(); ++i) error += prepared[i].scan.value[4];
      ++direct.probes;
      return error;
    };
    float seed = bound;
    if (float nominated = 0.f; normalize_bound(direct_seed, nominated)) seed = nominated;
    const long double seed_error = probe(seed);
    long double energy = 0., active = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      energy += prepared[i].scan.value[0];
      active += prepared[i].scan.value[1];
    }
    const long double cap = direct_target * energy * (1. - headroom);
    std::array<Reduction, Width> best_scans{};
    float best = 0.f;
    long double best_error = 0.;
    struct Rejected {
      float bound = 0.f;
      long double error = 0.;
    } upper, previous;
    auto consider = [&](float candidate, long double error) {
      if (candidate <= best) return;
      if (error <= cap) {
        best = candidate;
        best_error = error;
        if (upper.bound <= best) upper = {};
        if (previous.bound <= best) previous = {};
        for (std::size_t i = 0; i < inputs.size(); ++i) best_scans[i] = prepared[i].scan;
      } else if (std::isfinite(error)) {
        if (!upper.bound || candidate < upper.bound) {
          previous = upper;
          upper = {candidate, error};
        } else {
          previous = {candidate, error};
        }
      }
    };
    auto floor_bound = [](long double proposal) {
      double downward = static_cast<double>(proposal);
      if (downward > proposal) downward = std::nextafter(downward, 0.);
      float effective = 0.f;
      if (!normalize_bound(downward, effective)) return 0.f;
      return effective;
    };
    consider(seed, seed_error);
    if (cap > 0. && std::isfinite(cap) && active > 0.) {
      const auto proportional = [&](float candidate, long double error) {
        if (!(error > 0.)) return 0.f;
        return floor_bound(candidate * std::sqrt(cap / error));
      };
      const float safe = floor_bound(std::sqrt(cap / active));
      constexpr std::size_t max_probes = 5;
      std::array<float, max_probes> tried{seed};
      for (std::size_t pass = 1; pass < max_probes && best_error < cap * .9975L; ++pass) {
        float candidate = 0.f;
        if (pass == 1) {
          candidate = std::max(safe, proportional(seed, seed_error));
        } else if (best > 0.f && upper.bound > best) {
          // Fit in squared pitch, where high-resolution squared error is
          // linear. Measured coefficient disagreement moves the offer inward.
          const long double low = best, high = upper.bound;
          const long double low_sq = low * low, high_sq = high * high;
          const auto weight = (cap - best_error) / (upper.error - best_error);
          const auto secant = std::sqrt(low_sq + weight * (high_sq - low_sq));
          const auto coefficient = std::max(best_error / low_sq, upper.error / high_sq);
          candidate = floor_bound(std::min(secant, std::sqrt(cap / coefficient)));
          if (candidate <= best || candidate >= upper.bound)
            candidate = floor_bound(std::sqrt(low * high));
        } else if (best > 0.f) {
          candidate = proportional(best, best_error);
        } else if (upper.bound > 0.f && previous.bound > 0.f && pass + 1 < max_probes) {
          const long double u = upper.bound, p = previous.bound;
          const auto a = upper.error / (u * u), b = previous.error / (p * p);
          // Two overshoots need not jump straight to the worst-case support
          // limit. Try inside the lower failure using observed slope spread.
          candidate = floor_bound(std::sqrt(cap / (std::max(a, b) + std::abs(a - b))));
        }
        if (candidate <= best || (upper.bound > 0.f && candidate >= upper.bound) ||
            candidate == 0.f || std::find(tried.begin(), tried.begin() + pass, candidate) != tried.begin() + pass) {
          candidate = safe;
          if (candidate <= best || candidate == 0.f ||
              std::find(tried.begin(), tried.begin() + pass, candidate) != tried.begin() + pass)
            break;
        }
        if (candidate == safe) ++direct.cap_fallbacks;
        tried[pass] = candidate;
        const auto error = probe(candidate);
        consider(candidate, error);
      }
      if (best == 0.f && safe > 0.f) {
        // The final iteration normally reserves this fallback. If all
        // admissible candidates were rounded onto prior pitches, reusing the
        // most conservative probe is still preferable to an unchecked grid.
        if (tried.back() == 0.f && std::find(tried.begin(), tried.end(), safe) == tried.end()) {
          ++direct.cap_fallbacks;
          const auto error = probe(safe);
          consider(safe, error);
        }
      }
    }
    if (best > 0.f) bound = best;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& block = prepared[i];
      if (best > 0.f) {
        block.scan = best_scans[i];
        block.direct_residual_limit = block.scan.value[4] * (1. + 2.e-11);
      } else {
        // No uncertified pitch reaches the encoder, including underflow and
        // malformed numerical inputs. The ordinary Raw/Zero path remains.
        block.scan.value[7] = 1.;
        block.direct_residual_limit = 0.;
      }
      block.bound = best;
      block.scan_ms = scan_ms / inputs.size();
    }
    ++direct.windows;
    direct.min_bound = std::min(direct.min_bound, double(best));
    direct.max_bound = std::max(direct.max_bound, double(best));
    if (cap > 0. && std::isfinite(cap))
      direct.max_probe_fraction = std::max(direct.max_probe_fraction, double(best_error / cap));
    direct_actual = {};
    return scan_ms;
  }

  template<std::size_t Width>
  void check_prepared_native(double bound, std::size_t streams, bool mixed_bounds) {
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
        const double packet_bound = mixed_bounds ? slot.packet_bounds[index] : bound;
        inputs.planes[count] = {slot.packet(index), original[plane],
                                slot.decoded_plane(index), bytes, packet_bound};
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
                         0, stream, inputs, native_values, codec == "pcodec", partials);
      checked(hipGetLastError(), "prepared native plane validation launch");
      hipLaunchKernelGGL(reduce_final_encode_batch, dim3(1, count), dim3(kThreads),
                         0, stream, partials, blocks, reduced);
    } else {
      hipLaunchKernelGGL((validate_prepared_native<false, Width>), dim3(1, count), dim3(1),
                         0, stream, inputs, native_values, codec == "pcodec", reduced);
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
  void measure_prepared_quality(double bound) {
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

  double certify_pfpl_preview(float bound, double error_target, std::size_t& exact_blocks,
                              bool direct_trial) {
    long double input_energy = 0., error = 0.;
    struct Candidate { double error = 0.; std::size_t penalty = 0; };
    std::array<Candidate, PlanarCodec::kPcodecBatchBlocks> candidates{};
    const auto raw_bytes = n * sizeof(float2);
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto input = block.scan.value[0];
      input_energy += input;
      if (!block.quality_ready || block.packet_index[0] < 0) continue;
      std::array<double, 2> abs_error;
      const auto quality = unpack_quality(block.quality, &abs_error);
      if (quality.moments.nonfinite || abs_error[0] > bound || abs_error[1] > bound) continue;
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      const auto bytes = slot.lengths[block.packet_index[0]] + compression::kInterleavedParamsBytes;
      if (bytes >= raw_bytes) continue;
      const double residual = quality.moments.e;
      if (!(residual >= 0.) || !std::isfinite(residual)) {
        block.direct_force_raw = true;
        ++exact_blocks;
        continue;
      }
      const double predicted = block.scan.value[4];
      if (direct_trial && residual > predicted * (1. + 2.e-11)) {
        ++direct.underestimated_blocks;
        if (input > 0.) {
          const auto fraction = (residual - predicted) / (input * direct_target);
          direct.max_relative_underestimate = std::max(direct.max_relative_underestimate, fraction);
        }
      }
      candidates[i] = {residual, raw_bytes - bytes};
      error += residual;
    }
    const auto cap = input_energy * error_target * (1. - 2e-10L);
    while (error > cap) {
      std::size_t chosen = prepared_count;
      long double price = std::numeric_limits<long double>::infinity();
      for (std::size_t i = 0; i < prepared_count; ++i) {
        const auto& candidate = candidates[i];
        if (!(candidate.error > 0.)) continue;
        const auto score = candidate.penalty / std::min<long double>(candidate.error, error - cap);
        if (score < price) {
          price = score;
          chosen = i;
        }
      }
      if (chosen == prepared_count)
        throw std::logic_error("compqsim: cannot certify PFPL preview window with exact fallback");
      prepared[chosen].direct_force_raw = true;
      error -= candidates[chosen].error;
      candidates[chosen] = {};
      ++exact_blocks;
    }
    return cap > 0. ? static_cast<double>(std::max(0.L, error) / cap) : 0.;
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

  std::size_t prepare_batch(const std::vector<ConstComplexView>& inputs, double bound,
                            void (*after_submit)(void*), void* user) {
    const auto width = batch_width ? batch_width : PlanarCodec::kScanBatchBlocks;
    if (current_prepared || next_prepared != prepared_count || inputs.size() > width)
      throw std::logic_error("compqsim: invalid native encode window");
    prepared_count = inputs.size();
    next_prepared = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      prepared[i] = {};
      prepared[i].input = inputs[i];
      prepared[i].bound = bound;
    }
    float eb = 0.0f;
    const bool preview = uses_pfpl_preview();
    const bool block_bounds = block_abs_mode() != BlockAbsMode::uniform && codec == compression::kCodecPFPLRaw &&
                              layout == PayloadLayout::kAoS;
    const bool direct_bound = direct_target > 0. && preview;
    if (direct_bound && block_bounds)
      throw std::logic_error("compqsim: PFPL direct and block ABS modes are separate experiments");
    if ((!preview && inputs.size() < 2) || inputs.empty() || !normalize_bound(bound, eb)) return 0;
    const bool pcodec = codec == compression::kCodecPcodec;
    const bool planar = layout == PayloadLayout::kPlanar;
    if (!batch_width) {
      if (!pcodec && n == (1u << 16)) {
        auto& scratch = planar ? concat : trial[0];
        if (direct_bound) scan_direct_batch<PlanarCodec::kScanBatchBlocks>(inputs, eb, scratch);
        else scan_encode_batch<PlanarCodec::kScanBatchBlocks>(inputs, eb, scratch, block_bounds);
      }
      return 0;
    }

    DrainBatchOnError drain{*this};
    for (auto& slot : batch_slots) slot->count = 0;
    const auto started = Clock::now();
    bool certify_zero_guard = false;
    const auto scan_ms = with_batch_width(inputs.size(), [&](auto shape) {
      if (direct_bound) return scan_direct_batch<decltype(shape)::value>(inputs, eb, batch_slots[0]->inputs);
      if (zero_guard_enabled && preview && !block_bounds)
        return scan_zero_guard_batch<decltype(shape)::value>(
            inputs, eb, batch_slots[0]->inputs, certify_zero_guard);
      return scan_encode_batch<decltype(shape)::value>(inputs, eb, batch_slots[0]->inputs,
                                                        block_bounds);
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
      } else if (!block.direct_force_raw && !block.scan.flags[0] &&
                 !block.scan.flags[1] && block.scan.value[7] == 0.0 &&
                 (block.scan.flags[2] || block.scan.flags[3])) {
        block.packet_index[0] = slot.append(reinterpret_cast<const float*>(input.aos), pcodec);
        if (block_bounds) slot.packet_bounds[block.packet_index[0]] = static_cast<float>(block.bound);
      }
    }
    // A single PFPL scalar stream is faster on its original path.
    if (!pcodec && !preview) {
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
      const auto* source = static_cast<const float*>(slot->inputs.data);
      auto* reconstruction = static_cast<float*>(slot->decoded.data);
      if (block_bounds) {
        slot->codec.submit_compression(source, slot->packets.data, slot->count,
                                       slot->packet_bounds.data(), reconstruction);
      } else if (preview) {
        slot->codec.submit_compression(source, slot->packets.data, slot->count, eb, reconstruction);
      } else {
        slot->codec.submit_compression(source, slot->packets.data, slot->count, eb);
      }
    }
    double encode_ms = std::max(0.0, elapsed_ms(started) - scan_ms);
    if (planes && after_submit) after_submit(user);
    double decode_ms = 0.0;
    for (auto& slot : batch_slots) {
      if (!slot->count) continue;
      const auto finish = Clock::now();
      slot->codec.finish_compression(slot->lengths.data(), !pcodec);
      encode_ms += elapsed_ms(finish);
      const auto submit = Clock::now();
      if (preview) {
        for (std::size_t i = 0; i < slot->count; ++i) slot->decode_status[i] = slot->lengths[i] == 0;
      } else {
        slot->codec.submit_decompression(slot->packets.data, slot->lengths.data(),
            static_cast<float*>(slot->decoded.data), slot->count, pcodec ? 0.0 : double(eb));
        if (codec == compression::kCodecPFPLRaw && !planar) validation_physical += slot->count;
      }
      decode_ms += elapsed_ms(submit);
    }
    for (auto& slot : batch_slots) {
      if (!slot->count || preview) continue;
      const auto finish = Clock::now();
      slot->codec.finish_decompression(pcodec ? nullptr : slot->decode_status.data());
      decode_ms += elapsed_ms(finish);
    }
    if (planes) {
      with_batch_width(prepared_count, [&](auto shape) {
        constexpr auto Width = decltype(shape)::value;
        const auto validate = Clock::now();
        check_prepared_native<Width>(double(eb), planes, block_bounds);
        decode_ms += elapsed_ms(validate);
        if (pcodec || direct_bound || certify_zero_guard) measure_prepared_quality<Width>(double(eb));
      });
      if (direct_bound) certify_pfpl_preview(eb, direct_target, direct.raw_guard, true);
      for (std::size_t i = 0; i < prepared_count; ++i) {
        auto& block = prepared[i];
        const auto count = (block.packet_index[0] >= 0) + (block.packet_index[1] >= 0);
        block.encode_ms = encode_ms * count / planes;
        block.decode_ms = decode_ms * count / planes;
      }
    }
    if (certify_zero_guard) {
      // An empty candidate set is all exact. The same certificate then has
      // zero residual. Any unmeasured/ineligible stock block also routes Raw.
      const auto fraction = certify_pfpl_preview(eb, zero_guard_target, zero_guard.exact_blocks, false);
      zero_guard.max_actual_fraction = std::max(zero_guard.max_actual_fraction, fraction);
      ++zero_guard.recovered;
      ++zero_guard.certified;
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
    const auto guard = read_result();
    if (guard.flags[0]) throw std::invalid_argument("compqsim: invalid native plane header or extent");
    if (guard.flags[1]) {
      // The legacy scalar decoder only accepts the old wire. Use the batch
      // parser for persisted Rice packets even when this run encodes stock.
      if (rice_readback) {
        rice_readback->submit_decompression(packets[p].data, &length, output, 1, eb);
        rice_readback->finish_decompression();
        return;
      }
      if (!batch_width) throw std::invalid_argument("compqsim: Rice reload requires native batch workspace");
      auto& slot = *batch_slots[0];
      if (length > slot.requirements.packet_stride)
        throw std::invalid_argument("compqsim: Rice packet exceeds native reload stride");
      DrainBatchOnError drain{*this};
      checked(hipMemcpyAsync(slot.packets.data, packets[p].data, length, hipMemcpyDeviceToDevice,
                             slot.worker.handle), "gather singleton Rice packet");
      slot.lengths[0] = length;
      slot.codec.submit_decompression(slot.packets.data, slot.lengths.data(), slot.decoded_plane(0), 1);
      slot.codec.finish_decompression();
      checked(hipMemcpyAsync(output, slot.decoded_plane(0), slot.requirements.input_stride,
                             hipMemcpyDeviceToDevice, stream), "scatter singleton Rice packet");
      drain.complete = true;
      return;
    }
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
        !fused_preflight) return raw(input, stats);
    if (scan.value[7] != 0.0) return raw(input, stats);
    const float* preview = nullptr;
#if COMPQSIM_HIPPFPL
    if (current_prepared && current_prepared->direct_force_raw) return raw(input, stats);
    const auto* prepared_check = prepared_plane_check(0);
    if (uses_pfpl_preview()) {
      if (!prepared_check || prepared_check->invalid_header) {
        ++preview_raw_fallbacks;
        return raw(input, stats);
      }
      ++validation_previews;
      preview = prepared_slot().decoded_plane(current_prepared->packet_index[0]);
    } else if (codec == compression::kCodecPFPLRaw && !prepared_check) {
      ++validation_physical;
    }
#endif
    started = Clock::now();
    const auto length = compress_plane(0, eb, reinterpret_cast<const float*>(input.aos));
    stats.compress_ms += elapsed_ms(started);
    ++stats.native_compress_calls;
    started = Clock::now();
    if (!preview) decompress_plane(0, length, double(eb), trial_plane(0));
    const auto measured = quality(input, false, &stats.max_abs_error, preview);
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
PlanarCodec::~PlanarCodec() {
#if COMPQSIM_HIPPFPL
  if (impl_->uses_pfpl_preview() || impl_->validation_physical) {
    std::fprintf(stderr, "PFPL_ENCODE_QUALITY previews=%zu physical=%zu preview_raw_fallbacks=%zu\n",
                 impl_->validation_previews, impl_->validation_physical, impl_->preview_raw_fallbacks);
  }
#endif
}

bool PlanarCodec::pfpl_encode_preview_enabled() {
#if COMPQSIM_HIPPFPL
  static const bool enabled = [] {
    const auto* value = std::getenv("COMPQSIM_PFPL_ENCODE_SKIP");
    return value && std::string_view(value) == "1";
  }();
  return enabled || block_abs_mode() != BlockAbsMode::uniform || pfpl_direct_enabled();
#else
  return false;
#endif
}

void PlanarCodec::report_block_abs_trial() noexcept {
#if COMPQSIM_HIPPFPL
  auto& guard = impl_->zero_guard;
  if (guard.windows) {
    std::fprintf(stderr, "PFPL_ZERO_GUARD windows=%zu collapse=%zu recovered=%zu certified=%zu "
                 "locally_exact=%zu peak_grid=%zu rms_grid=%zu exact_blocks=%zu "
                 "max_actual_fraction=%.17g\n",
                 guard.windows, guard.collapse, guard.recovered, guard.certified, guard.locally_exact,
                 guard.peak_grid, guard.rms_grid, guard.exact_blocks, guard.max_actual_fraction);
    guard = {};
  }
  auto& used = impl_->block_abs;
  if (used.windows) {
    std::fprintf(stderr, "PFPL_BLOCK_ABS windows=%zu mixed=%zu active=%zu zeros=%zu tighter=%zu "
                 "looser=%zu min_scale=%.17g max_scale=%.17g max_envelope=%.17g nominal_identity_windows=%zu\n",
                 used.windows,
                 used.mixed_windows, used.active, used.zeros, used.tighter, used.looser,
                 used.active ? used.min_scale : 0., used.max_scale, used.max_envelope,
                 used.nominal_identity_windows);
    used = {};
  }
  auto& direct = impl_->direct;
  if (direct.windows) {
    std::fprintf(stderr, "PFPL_DIRECT_WINDOWS windows=%zu probes=%zu cap_fallbacks=%zu raw_guard=%zu "
                 "min_pitch=%.17g max_pitch=%.17g max_prepack_fraction=%.17g "
                 "max_actual_fraction=%.17g max_angle_fraction=%.17g underestimated_blocks=%zu "
                 "max_relative_underestimate=%.17g\n",
                 direct.windows, direct.probes, direct.cap_fallbacks, direct.raw_guard,
                 2. * direct.min_bound, 2. * direct.max_bound, direct.max_probe_fraction,
                 direct.max_actual_fraction, direct.max_angle_fraction, direct.underestimated_blocks,
                 direct.max_relative_underestimate);
    direct = {};
  }
#endif
}

void PlanarCodec::configure_pfpl_zero_guard(double direction, double norm_lo, double norm_hi) {
#if COMPQSIM_HIPPFPL
  static const bool enabled = [] {
    const auto* value = std::getenv("COMPQSIM_PFPL_ZERO_GUARD");
    return value && std::string_view(value) == "1";
  }();
  impl_->zero_guard_enabled = enabled && impl_->uses_pfpl_preview();
  if (!impl_->zero_guard_enabled) return;
  impl_->zero_guard_target = 0.;
  if (!std::isfinite(direction) || !std::isfinite(norm_lo) || !std::isfinite(norm_hi) ||
      !(direction > 0. && norm_lo > 0. && norm_lo <= 1. && norm_hi >= 1.))
    return;
  // With ||q - x|| <= rho ||x||, the norm ratio is in [1-rho,1+rho].
  // Preserve the offer's additive bound E/Q <= (rho/(1-rho))².
  const auto root = std::sqrt(direction);
  const auto rho = std::min({(1. - norm_lo) / (1. + std::sqrt(norm_lo)),
                             (norm_hi - 1.) / (1. + std::sqrt(norm_hi)),
                             root / (1. + root)});
  impl_->zero_guard_target = rho * rho;
#else
  (void)direction;
  (void)norm_lo;
  (void)norm_hi;
#endif
}

void PlanarCodec::configure_pfpl_direct(double target_squared, double seed_abs) {
#if COMPQSIM_HIPPFPL
  if (!(target_squared >= 0.) || !std::isfinite(target_squared) ||
      !(seed_abs >= 0.) || !std::isfinite(seed_abs))
    throw std::invalid_argument("compqsim: invalid PFPL direct target or seed");
  if (pfpl_direct_enabled() && impl_->codec == compression::kCodecPFPLRaw &&
      impl_->layout == PayloadLayout::kAoS) {
    impl_->direct_target = target_squared;
    impl_->direct_seed = seed_abs;
  }
#else
  (void)target_squared;
  (void)seed_abs;
#endif
}
std::uint64_t PlanarCodec::estimate_device_bytes(std::size_t n, WorkspaceLayout workspace_layout,
                                               const std::string& codec, std::size_t batch_width) {
  validate_configuration(codec, n);
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  const auto memory = native_memory(codec, workspace_layout == WorkspaceLayout::kAoS ? 2 * n : n);
  auto batch = batch_memory(codec, n, workspace_layout, batch_width).workspace_bytes;
#if COMPQSIM_HIPPFPL
  if (needs_rice_readback(n, workspace_layout, codec, batch_width))
    batch += hippfpl::BatchCodecF32::estimate(hippfpl::CodecKind::kRaw, 2 * n, 1).workspace_bytes;
#endif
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
  auto batch = batch_memory(codec, n, workspace_layout, batch_width).host_workspace_bytes;
#if COMPQSIM_HIPPFPL
  if (needs_rice_readback(n, workspace_layout, codec, batch_width))
    batch += hippfpl::BatchCodecF32::estimate(hippfpl::CodecKind::kRaw, 2 * n, 1).host_workspace_bytes;
#endif
  return native_memory(codec, workspace_layout == WorkspaceLayout::kAoS ? 2 * n : n).host_workspace_bytes + batch;
}
std::uint64_t PlanarCodec::workspace_bytes() const noexcept { return impl_->total_bytes; }
std::uint64_t PlanarCodec::host_workspace_bytes() const noexcept { return impl_->host_bytes; }
std::size_t PlanarCodec::prepare_encode_batch(const std::vector<ConstComplexView>& inputs, double bound,
                                            void (*after_submit)(void*), void* user) {
  impl_->require_device();
#if COMPQSIM_HIPPFPL
  return impl_->prepare_batch(inputs, bound, after_submit, user);
#else
  (void)inputs; (void)bound; (void)after_submit; (void)user;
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
  auto result = encode(block.input, block.bound);
#if COMPQSIM_HIPPFPL
  if (block.direct_residual_limit >= 0.) {
    const auto& moments = result.quality.moments;
    auto& actual = p.direct_actual;
    actual.n += moments.n;
    actual.q += moments.o;
    actual.re += moments.d_re;
    actual.im += moments.d_im;
    actual.e += moments.e;
    if (p.next_prepared == p.prepared_count && actual.n > 0.) {
      const auto cap = p.direct_target * actual.n;
      if (!(actual.e <= cap * (1. + 2.e-11)))
        throw std::runtime_error("compqsim: PFPL encoded window exceeded its direct residual certificate");
      p.direct.max_actual_fraction = std::max(p.direct.max_actual_fraction, double(actual.e / cap));
      if (actual.q > 0.) {
        const auto drift = actual.re - actual.n;
        const auto transverse = std::max(0.L, actual.e - (drift * drift + actual.im * actual.im) / actual.n);
        p.direct.max_angle_fraction = std::max(p.direct.max_angle_fraction,
                                              double(transverse / (actual.q * p.direct_target)));
      }
    }
  }
#endif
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
      const float eb = absolute_eb;
      if (!scan.flags[plane] && fused_preflight) {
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
    stats.native_planes += meta.kind == PlaneKind::kNative;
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
