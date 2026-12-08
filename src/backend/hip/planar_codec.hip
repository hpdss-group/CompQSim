#include "compression/unified_window_budget.hpp"
#include "backend/hip/planar_codec.hpp"
#include "compression/native_packet.hpp"
#include "communication/wire_format.hpp"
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
#include <hippfpl/rate_probe.hpp>
#include <hippfpl/dither_grid.hpp>
#include <cstring>
#include <hippfpl/codec.hpp>
#endif

namespace compqsim::backend::hip {

namespace {
struct FinalProofInput { const void* pointer; std::uint64_t id; };
thread_local std::array<FinalProofInput, PlanarCodec::kPcodecBatchBlocks> final_proof_inputs{};
thread_local std::size_t final_proof_count=0, final_proof_stage=0;
thread_local unsigned final_proof_attempt=0;
thread_local bool final_proof_use_stock=false;
std::uint64_t final_proof_id(const void* address) {
  for (std::size_t i=0;i<final_proof_count;++i)
    if (final_proof_inputs[i].pointer==address) return final_proof_inputs[i].id;
  return ~std::uint64_t{0};
}
}
extern "C" void compqsim_final_proof_begin(std::size_t stage,unsigned attempt) {
  final_proof_stage=stage;
  final_proof_attempt=attempt;
  final_proof_count=0;
  final_proof_use_stock=false;
}
extern "C" void compqsim_final_proof_clear_inputs() { final_proof_count=0; }
extern "C" void compqsim_final_proof_epoch(std::size_t* stage,unsigned* trial) {
  *stage=final_proof_stage;
  *trial=final_proof_attempt;
}
extern "C" void compqsim_final_proof_input(const void* pointer,std::uint64_t id) {
  if (final_proof_count<final_proof_inputs.size()) final_proof_inputs[final_proof_count++]={pointer,id};
}
extern "C" void compqsim_final_proof_use_stock() { final_proof_use_stock=true; }


namespace {
bool shadow_selection_enabled() {
  static const bool enabled=[] {
    const auto* setting=std::getenv("COMPQSIM_SHADOW_DEBIT");
    return setting && std::string_view(setting)=="1";
  }();
  return enabled;
}
constexpr double shadow_unknown=std::numeric_limits<double>::quiet_NaN();
thread_local double shadow_prepared_e=shadow_unknown;
double shadow_upper(long double value) {
  if (value==0.L) return 0.;
  // Enclose the existing positive moment reduction, as in guarded_credit.
  return std::nextafter(static_cast<double>(value/(1.L-0x1p-35L)),
                        std::numeric_limits<double>::infinity());
}
}
extern "C" double compqsim_shadow_prepared_budget_e_upper() { return shadow_prepared_e; }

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
    out.flags[1] = (compression::native_packet_le(packet,4)>>31) || compression::native_packet_le(packet + 12, 4) == 0x45434952u;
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


template<std::size_t Width>
__global__ void abs_free_sketch(EncodeScanViews<Width> views, std::size_t n,
                                float half_pitch, Reduction* output) {
  __shared__ Reduction partial[kThreads];
  const auto block = unsigned(blockIdx.x);
  const auto lane = unsigned(threadIdx.x);
  const auto begin = std::size_t(lane) * n / kThreads;
  const auto end = std::size_t(lane + 1) * n / kThreads;
  auto hash = 0x9e3779b9u * (1u + lane + 17u * block);
  hash ^= hash >> 16;
  hash *= 0x7feb352du;
  hash ^= hash >> 15;
  const auto value = views.inputs[block].aos[begin + hash % (end - begin)];
  Reduction local{};
  const float values[] = {value.x, value.y};
  for (const float x : values) {
    if (!isfinite(x)) {
      ++local.flags[0];
      continue;
    }
    local.value[0] += double(x) * x;
    local.value[1] += x != 0.f;
    if (!(half_pitch > 0.f)) continue;
    const auto label = roundf(__fmul_rn(x, .5f / half_pitch));
    const auto q = __fmul_rn(label, 2.f * half_pitch);
    if (fabsf(label) >= (1u << 22) || !isfinite(q) || fabsf(x - q) > half_pitch) continue;
    const auto e = double(x) - q;
    local.value[2] += e * e;
  }
  finish_partial(local, partial, output);
}

// The preview contains the exact FP32 decoder value for the selected label.
// Integer labels are within 22 bits, so nearest inversion with an FP64
// division recovers the original integer. Verify the inverse before use.
template <bool Fast = false>
static __device__ __forceinline__ void rescale_abs_free_integer_chunk(
    const std::uint64_t* literals, float* preview, unsigned char* packet,
    float previous, float updated, unsigned* unsuitable, float inverse = 0.f) {
  constexpr unsigned kChunkBytes = 16384;
  constexpr unsigned kChunkScalars = kChunkBytes / sizeof(float);
  const auto length = compression::native_packet_le(packet + 16 + 2 * blockIdx.x, 2) & 0x7fffu;
  if (!blockIdx.x && !threadIdx.x) {
    const auto bits = __float_as_uint(updated);
    for (unsigned i = 0; i < 4; ++i) packet[8 + i] = static_cast<unsigned char>(bits >> (8 * i));
  }
  if (length == kChunkBytes) return;
  for (unsigned lane = threadIdx.x; lane < kChunkScalars; lane += blockDim.x) {
    const auto index = blockIdx.x * kChunkScalars + lane;
    if ((literals[index / 64] >> (index % 64)) & 1u) continue;
    const auto q = preview[index];
    const auto dg=hippfpl::detail::dgrid_read(packet);
    if(dg.on){
      if (hippfpl::detail::dgrid_zero_slot(dg,index) || (dg.mixed && q==0.f)) continue;
      const double u=hippfpl::detail::dgrid_offset(dg,index);
      const int k=int(nearbyint(double(q)/(2.*previous)+u));
      const auto word=hippfpl::detail::dgrid_zz(k)+unsigned(dg.mixed);
      if(word>=(1u<<23) || __float_as_uint(hippfpl::detail::dgrid_value(word,2*previous,dg,index))!=__float_as_uint(q)){
        atomicOr(unsuitable,1u);continue;
      }
      preview[index]=hippfpl::detail::dgrid_value(word,2*updated,dg,index);
      continue;
    }
    if constexpr (Fast) {
      const float guess=nearbyintf(__fmul_rn(q,inverse));
      // A verified forward product at |label| < 2^22 is within a quarter
      // grid step of the exact product. It is thus on the same side of
      // both half-step boundaries in the original double-precision inverse.
      if (fabsf(guess)<float(1<<22) &&
          __float_as_uint(__fmul_rn(guess,2.f*previous))==__float_as_uint(q)) {
        preview[index]=__fmul_rn(guess,2.f*updated);
        continue;
      }
    }
    const double label = nearbyint(double(q) / (2. * previous));
    if (!(label > -(1 << 22) && label < (1 << 22)) ||
        __float_as_uint(__fmul_rn(float(label), 2.f * previous)) != __float_as_uint(q)) {
      atomicOr(unsuitable, 1u);
      continue;
    }
    preview[index] = __fmul_rn(float(label), 2.f * updated);
  }
}

static __global__ void rescale_abs_free_integer_packet(
    const std::uint64_t* literals, float* preview, unsigned char* packet,
    float previous, float updated, unsigned* unsuitable) {
  rescale_abs_free_integer_chunk(literals,preview,packet,previous,updated,unsuitable);
}

struct NormRepairLaunch {
  struct Packet { const std::uint64_t* literals; float* preview; unsigned char* bytes; };
  Packet packets[PlanarCodec::kPfplBatchBlocks];
};

template <bool Fast>
static __global__ void rescale_abs_free_integer_batch(
    NormRepairLaunch batch, float previous, float updated, unsigned* unsuitable, float inverse) {
  const auto& packet=batch.packets[blockIdx.y];
  rescale_abs_free_integer_chunk<Fast>(packet.literals,packet.preview,packet.bytes,previous,updated,unsuitable,inverse);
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

template <WorkspaceLayout Layout, std::size_t Width, QualityWave Way = QualityWave::kNone>
__global__ void moments_pcodec_batch(PcodecQualityViews<Width> views, std::size_t n, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  const auto view = views.blocks[blockIdx.y];
  moments_partial<Layout, Way>(view.original, view.real, view.imaginary, n, false,
                          Layout == WorkspaceLayout::kAoS,
                          partial + std::size_t(blockIdx.y) * gridDim.x, shared);
  return;
}

template <QualityWave Way = QualityWave::kNone>
__global__ void project_pcodec_batch(const Reduction* partial, unsigned count,
                                     QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  project_partials<Way>(partial + std::size_t(blockIdx.y) * count, count,
                                 quality + blockIdx.y, shared);
  return;
}

template <WorkspaceLayout Layout, std::size_t Width, QualityWave Way = QualityWave::kNone>
__global__ void residuals_pcodec_batch(PcodecQualityViews<Width> views, std::size_t n,
                                       Reduction* partial, const QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  const auto view = views.blocks[blockIdx.y];
  residuals_partial<Layout, Way>(view.original, view.real, view.imaginary, n, false,
                            Layout == WorkspaceLayout::kAoS,
                            partial + std::size_t(blockIdx.y) * gridDim.x,
                            quality + blockIdx.y, shared);
  return;
}

template <QualityWave Way = QualityWave::kNone>
__global__ void finish_quality_pcodec_batch(const Reduction* partial, unsigned count,
                                            QualityReduction* quality) {
  __shared__ Reduction shared[kThreads];
  reduce_final_partials<Way>(partial + std::size_t(blockIdx.y) * count, count,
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

__device__ double shadow_exact_fp32(unsigned b) {
  const auto exponent=(b>>23)&255u, fraction=b&0x7fffffu;
  if (exponent==255) return INFINITY;
  const double m=double(exponent ? (0x800000u|fraction) : fraction);
  const double value=ldexp(m,exponent ? int(exponent)-150 : -149);
  return (b>>31) ? -value : value;
}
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

    // One wave per packet only in the probe build with the observer enabled.
    // The existing quality readback carries flags[2:4] and value[6:8].
    __shared__ int shadow_valid;
    if (!threadIdx.x)
      shadow_valid=valid_native_packet(input.packet,input.bytes,values,pcodec,input.bound);
    __syncthreads();
    Reduction result{};
    result.flags[1]=!shadow_valid;
    if (blockDim.x==64 && shadow_valid && !pcodec && values==131072 && input.original &&
        (compression::native_packet_le(input.packet,4)&0x80000000u)) {
      constexpr unsigned chunk_values=4096, chunks=32;
      const auto grid=hippfpl::detail::dgrid_read(input.packet);
      const float half=__uint_as_float(unsigned(compression::native_packet_le(input.packet+8,4)));
      const float step=2.f*half;
      unsigned raw=0;
      double total=0.;
      for (unsigned c=0;c<chunks;++c) {
        if (compression::native_packet_le(input.packet+16+2*c,2)!=16384u) continue;
        ++raw;
        for (unsigned j=c*chunk_values+threadIdx.x;j<(c+1)*chunk_values;j+=64) {
          const float x=input.original[j];
          const auto word=hippfpl::detail::dgrid_word(x,step,grid,j);
          const float q=hippfpl::detail::dgrid_value(word,step,grid,j);
          const auto bits_x=__float_as_uint(x), bits_q=__float_as_uint(q);
          if (bits_x==bits_q) continue;
          // Convert from bits to preserve the real value of binary32 subnormals
          // even on devices configured to flush binary32 arithmetic to zero.
          const double xr=shadow_exact_fp32(bits_x), qr=shadow_exact_fp32(bits_q);
          if (!isfinite(xr) || !isfinite(qr)) { total=INFINITY; continue; }
          const double diff=xr-qr;
          total+=diff*diff;
        }
      }
      __shared__ double terms[64];
      terms[threadIdx.x]=total;
      __syncthreads();
      for (unsigned offset=32;offset;offset/=2) {
        if (threadIdx.x<offset) terms[threadIdx.x]+=terms[threadIdx.x+offset];
        __syncthreads();
      }
      if (!threadIdx.x) {
        // Positive sums with <=2048 scalar terms per lane plus six tree
        // levels; the host applies the wider 2^-35 relative enclosure.
        result.flags[2]=1;
        result.flags[3]=raw;
        result.value[6]=half;
        result.value[7]=terms[0];
      }
    }
    if (!threadIdx.x) out[blockIdx.y]=result;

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
  if (invalid && !blockIdx.y && !threadIdx.x)
    invalid[plane] = !valid_native_packet(input.packet, input.bytes, values, pcodec, input.bound);
  if (!packets) return;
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
  bool shadow_observed = false;
  unsigned shadow_chunks = 0;
  double shadow_half = 0., shadow_raw2 = 0.;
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
  bool direct_force_raw = false, abs_free = false;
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
  struct ReloadMeasurements {
    std::size_t batches=0, workers=0, blocks=0, fast_batches=0, fast_workers=0;
    double guard_ms=0., finish_ms=0., scatter_ms=0.;
  } reload_measurements;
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
  std::array<double, 3> abs_free_offer{};
  double abs_rate_price = 0.;
  double abs_rate_stage_energy = 0., abs_rate_window_direction = 0.;
  long double unified_window_credit = 0., unified_window_budget = 0.;
  bool unified_preserve_nomination = false;
  double unified_stage_direction=0.;
  long double unified_affine_direction=0.L, unified_affine_slope=0.L, unified_stage_gain_cap=-1.L;

  bool unified_allows(long double n, long double q, long double error) const {
    namespace uw = compression::unified_window;
    if (uw::guarded_requested())
      return uw::guarded_proposal_accepts({n,q,error},unified_affine_direction,unified_affine_slope,
          abs_free_offer[1],abs_free_offer[2],unified_window_credit,unified_stage_gain_cap);
    if (unified_affine_slope>0.L)
      return error-unified_affine_slope*(q-n) <=
          unified_affine_direction*n+std::max(0.L,unified_window_credit);
    return error-unified_direction()*(q-n) <= unified_window_budget;
  }

  double unified_direction() const {
    return std::max(abs_free_offer[0],unified_stage_direction);
  }
  float unified_legacy_safe = 0.f;
  std::uint64_t abs_rate_stage_amplitudes = 0;
  std::size_t abs_rate_power_refits = 0, abs_rate_power_kept = 0;
  std::size_t abs_rate_finer = 0, abs_rate_coarser = 0;
  double abs_rate_share_min = std::numeric_limits<double>::infinity(), abs_rate_share_max = 0.;

  std::size_t abs_rate_probes = 0, abs_rate_nominated = 0;
  std::size_t abs_rate_batched_refits = 0;
  std::size_t device_grid_windows = 0, device_grid_paired = 0, device_grid_corrected = 0;
  std::unique_ptr<void, decltype(&hipHostFree)> pinned_rate_rows{nullptr, hipHostFree};
  std::size_t pinned_rate_downloads = 0;
  std::size_t abs_rate_legacy_compared = 0, abs_rate_legacy_skipped = 0;
  struct {
    std::size_t windows = 0, tried = 0, kept = 0;
    std::array<std::size_t, 5> rejected{};
    std::size_t gain_tried = 0, gain_kept = 0, gain_ineligible = 0;
    double min_pitch = std::numeric_limits<double>::infinity(), max_pitch = 0., ms = 0.;
    double max_direction_fraction = 0., min_norm = 1., max_norm = 1.;
  } abs_free_stats;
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
    if (const auto bytes = worker_quality_host_bytes(n, workspace_layout, codec, width)) {
      void* host = nullptr;
      checked(hipHostMalloc(&host, bytes, hipHostMallocDefault), "allocate native worker quality readback");
      worker_quality_host.reset(host);
      host_bytes += bytes;
    }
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
                           bool measure_direct = false, bool measure_zero_peak = false, bool set_block_bounds = true) {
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
    if (measure_density && set_block_bounds) apply_block_abs(inputs.size(), eb);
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
  struct PreparedHeaderBatch {
    NativePreparedInputs<Width> inputs;
    std::array<PreparedPlaneCheck*, 2 * Width> checks{};
    std::size_t count = 0;
  };

  std::size_t fused_check_windows = 0, fused_check_packets = 0;

  static constexpr std::size_t kWorkerQualityRecord = sizeof(QualityReduction) + sizeof(Reduction);
  std::unique_ptr<void, decltype(&hipHostFree)> worker_quality_host{nullptr, hipHostFree};
  std::size_t worker_quality_windows = 0, worker_quality_slots = 0, worker_quality_packets = 0;

  static std::size_t worker_quality_host_bytes(std::size_t n, WorkspaceLayout layout,
                                               const std::string& codec, std::size_t width) {
    static const bool enabled = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_WORKER_QUALITY");
      return value && std::string_view(value) == "1";
    }();
    if (!enabled || n != (1u << 16) || !width || layout != WorkspaceLayout::kAoS ||
        codec != compression::kCodecPFPLRaw || !PlanarCodec::pfpl_encode_preview_enabled()) return 0;
    return kWorkerSlots * blocks_per_slot(width) * kWorkerQualityRecord;
  }

  struct WorkerQualityReadback {
    unsigned char* host = nullptr;
    std::size_t count = 0;
    std::array<PreparedBlock*, PlanarCodec::kPfplBatchBlocks> rows{};
  };

  void submit_worker_quality(std::size_t worker, double bound, WorkerQualityReadback& readback) {
    constexpr auto Width = PlanarCodec::kPfplBatchBlocks;
    const auto width = blocks_per_slot(batch_width);
    const auto first = worker * width;
    const auto end = std::min(prepared_count, first + width);
    auto& slot = *batch_slots[worker];
    auto& count = readback.count;
    PcodecQualityViews<Width> views;
    NativePreparedInputs<Width> checks;
    std::size_t submitted = 0;
    for (std::size_t i = first; i < end; ++i) {
      auto& block = prepared[i];
      const auto index = block.packet_index[0];
      if (index < 0) continue;
      ++submitted;
      if (std::size_t(index) >= slot.count || block.packet_index[1] >= 0)
        throw std::logic_error("compqsim: invalid prepared AoS worker index");
      if (slot.decode_status[index]) {
        block.plane_checks[0].invalid_header = true;
        continue;
      }
      const auto length = slot.lengths[index];
      if (!length || length > slot.requirements.packet_stride)
        throw std::logic_error("compqsim: invalid prepared native validation extent");
      auto* preview = slot.decoded_plane(index);
      checks.planes[count] = {slot.packet(index), reinterpret_cast<const float*>(block.input.aos),
                              preview, length, bound};
      views.blocks[count] = {block.input, preview, block.input.imaginary};
      readback.rows[count++] = &block;
    }
    if (submitted != slot.count)
      throw std::logic_error("compqsim: prepared native worker count changed");
    if (!count) return;

    // Compression of this worker's packets has finished, so it no longer
    // needs its gathered inputs. The other worker owns a different slot.
    const auto partial_count = count * blocks;
    const auto readback_bytes = count * kWorkerQualityRecord;
    if (partial_count * sizeof(Reduction) + readback_bytes > slot.inputs.bytes)
      throw std::logic_error("compqsim: native worker quality scratch exceeds batch allocation");
    static_assert(alignof(QualityReduction) >= alignof(Reduction));
    auto* partial = static_cast<Reduction*>(slot.inputs.data);
    auto* quality = reinterpret_cast<QualityReduction*>(partial + partial_count);
    auto* headers = reinterpret_cast<Reduction*>(quality + count);
    const auto lane = slot.worker.handle;
    const dim3 per_block(blocks, count), reductions(1, count), threads(kThreads);
    hipLaunchKernelGGL((validate_prepared_native<false, Width>), reductions, dim3(shadow_selection_enabled()?64:1),
                       0, lane, checks, native_values, false, headers);
    checked(hipGetLastError(), "worker native header launch");
    static const bool wave = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_WAVE_QUALITY");
      return value && std::string_view(value) == "1";
    }();
    if (wave) {
      hipLaunchKernelGGL((moments_pcodec_batch<WorkspaceLayout::kAoS, Width, QualityWave::kMoments>),
                         per_block, threads, 0, lane, views, n, partial);
      checked(hipGetLastError(), "worker quality wave moments launch");
      hipLaunchKernelGGL((project_pcodec_batch<QualityWave::kMoments>), reductions, threads,
                         0, lane, partial, blocks, quality);
      checked(hipGetLastError(), "worker quality wave projection launch");
      hipLaunchKernelGGL((residuals_pcodec_batch<WorkspaceLayout::kAoS, Width, QualityWave::kResidual>),
                         per_block, threads, 0, lane, views, n, partial, quality);
      checked(hipGetLastError(), "worker quality wave residual launch");
      hipLaunchKernelGGL((finish_quality_pcodec_batch<QualityWave::kResidual>), reductions, threads,
                         0, lane, partial, blocks, quality);
    } else {
      hipLaunchKernelGGL((moments_pcodec_batch<WorkspaceLayout::kAoS, Width>),
                         per_block, threads, 0, lane, views, n, partial);
      checked(hipGetLastError(), "worker quality moments launch");
      hipLaunchKernelGGL((project_pcodec_batch<>), reductions, threads,
                         0, lane, partial, blocks, quality);
      checked(hipGetLastError(), "worker quality projection launch");
      hipLaunchKernelGGL((residuals_pcodec_batch<WorkspaceLayout::kAoS, Width>),
                         per_block, threads, 0, lane, views, n, partial, quality);
      checked(hipGetLastError(), "worker quality residual launch");
      hipLaunchKernelGGL((finish_quality_pcodec_batch<>), reductions, threads,
                         0, lane, partial, blocks, quality);
    }
    checked(hipGetLastError(), "worker quality final launch");
    readback.host = static_cast<unsigned char*>(worker_quality_host.get()) + first * kWorkerQualityRecord;
    checked(hipMemcpyAsync(readback.host, quality, readback_bytes, hipMemcpyDeviceToHost, lane),
            "read worker preview quality and headers");
  }

  void finish_worker_quality(const std::array<WorkerQualityReadback, kWorkerSlots>& jobs) {
    const auto started = Clock::now();
    std::size_t packets = 0, workers = 0;
    for (std::size_t worker = 0; worker < jobs.size(); ++worker) {
      if (!jobs[worker].count) continue;
      checked(hipStreamSynchronize(batch_slots[worker]->worker.handle), "finish worker preview quality");
      packets += jobs[worker].count;
      ++workers;
    }
    if (!packets) return;
    const auto share_ms = elapsed_ms(started) / packets;
    for (const auto& job : jobs) {
      for (std::size_t i = 0; i < job.count; ++i) {
        auto& block = *job.rows[i];
        Reduction header;
        std::memcpy(&header, job.host + job.count * sizeof(QualityReduction) + i * sizeof(header),
                    sizeof(header));
        block.plane_checks[0] = {bool(header.flags[1]), bool(header.flags[0]), header.value[5], bool(header.flags[2]), unsigned(header.flags[3]), header.value[6], shadow_upper(header.value[7])};
        if (block.plane_checks[0].invalid_header) continue;
        std::memcpy(&block.quality, job.host + i * sizeof(QualityReduction), sizeof(block.quality));
        block.quality_ready = true;
        block.quality_ms = share_ms;
      }
    }
    worker_quality_windows += workers == kWorkerSlots;
    worker_quality_slots += workers;
    worker_quality_packets += packets;
    ++fused_check_windows;
    fused_check_packets += packets;
  }


  std::size_t batch_norm_repairs = 0, batch_norm_avoided = 0, fast_label_repairs = 0;
  std::size_t wave_quality_windows = 0, wave_quality_packets = 0;

  static bool fused_checks_enabled() {
    static const bool enabled = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_FUSED_CHECKS");
      return value && std::string_view(value) == "1";
    }();
    return enabled;
  }

  template<std::size_t Width>
  void collect_prepared_native_checks(double bound, std::size_t streams, bool mixed_bounds,
                                      PreparedHeaderBatch<Width>& batch) {
    auto& inputs = batch.inputs;
    auto& checks = batch.checks;
    auto& count = batch.count;
    std::size_t submitted = 0;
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
  }

  template<std::size_t Width>
  void check_prepared_native(double bound, std::size_t streams, bool mixed_bounds) {
    PreparedHeaderBatch<Width> batch;
    collect_prepared_native_checks(bound, streams, mixed_bounds, batch);
    const auto& inputs = batch.inputs;
    const auto& checks = batch.checks;
    const auto count = batch.count;
    if (!count) return;
    const bool planar = layout == PayloadLayout::kPlanar;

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
      hipLaunchKernelGGL((validate_prepared_native<false, Width>), dim3(1, count), dim3(shadow_selection_enabled()?64:1),
                         0, stream, inputs, native_values, codec == "pcodec", reduced);
    }
    checked(hipGetLastError(), "prepared native validation final launch");
    std::array<Reduction, 2 * Width> measured{};
    checked(hipMemcpyAsync(measured.data(), reduced, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read prepared native checks");
    checked(hipStreamSynchronize(stream), "finish prepared native checks");
    for (std::size_t i = 0; i < count; ++i)
      *checks[i] = {bool(measured[i].flags[1]), bool(measured[i].flags[0]), measured[i].value[5], bool(measured[i].flags[2]), unsigned(measured[i].flags[3]), measured[i].value[6], shadow_upper(measured[i].value[7])};
  }

  template<std::size_t Width>
  void measure_prepared_quality(double bound,
                                const PreparedHeaderBatch<Width>* native_headers = nullptr) {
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
    if (native_headers && (planar || native_headers->count != count))
      throw std::logic_error("compqsim: fused native header and AoS quality candidates differ");
    if (!count) return;

    // The prepared packet and true decoded data are separate allocations. The
    // drained input staging can hold all independent per-block partials/results.
    auto& scratch = batch_slots[0]->inputs;
    const auto partial_count = count * blocks;
    const auto header_bytes = native_headers ? count * sizeof(Reduction) : 0;
    if (partial_count * sizeof(Reduction) + count * sizeof(QualityReduction) + header_bytes > scratch.bytes)
      throw std::logic_error("compqsim: Pcodec quality scratch exceeds batch allocation");
    auto* partial = static_cast<Reduction*>(scratch.data);
    auto* quality = reinterpret_cast<QualityReduction*>(partial + partial_count);
    if (native_headers) {
      static_assert(alignof(QualityReduction) >= alignof(Reduction));
      auto* headers = reinterpret_cast<Reduction*>(quality + count);
      hipLaunchKernelGGL((validate_prepared_native<false, Width>), dim3(1, count), dim3(shadow_selection_enabled()?64:1),
                         0, stream, native_headers->inputs, native_values, false, headers);
      checked(hipGetLastError(), "fused prepared native header launch");
    }

    static const bool use_quality_wave = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_WAVE_QUALITY");
      return value && std::string_view(value) == "1";
    }();
    const bool wave = native_headers && use_quality_wave;
    wave_quality_windows += wave;
    if (wave) wave_quality_packets += count;
    const dim3 per_block(blocks, count);
    const dim3 reductions(1, count);
    if (planar) {
      hipLaunchKernelGGL((moments_pcodec_batch<WorkspaceLayout::kSoA, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
    } else if (wave) {
      hipLaunchKernelGGL((moments_pcodec_batch<WorkspaceLayout::kAoS, Width, QualityWave::kMoments>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
    } else {
      hipLaunchKernelGGL((moments_pcodec_batch<WorkspaceLayout::kAoS, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
    }
    checked(hipGetLastError(), "Pcodec batch quality moments launch");
    if (wave)
      hipLaunchKernelGGL((project_pcodec_batch<QualityWave::kMoments>), reductions, dim3(kThreads),
                         0, stream, partial, blocks, quality);
    else
      hipLaunchKernelGGL((project_pcodec_batch<>), reductions, dim3(kThreads),
                         0, stream, partial, blocks, quality);
    checked(hipGetLastError(), "Pcodec batch quality projection launch");
    if (planar) {
      hipLaunchKernelGGL((residuals_pcodec_batch<WorkspaceLayout::kSoA, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
    } else if (wave) {
      hipLaunchKernelGGL((residuals_pcodec_batch<WorkspaceLayout::kAoS, Width, QualityWave::kResidual>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
    } else {
      hipLaunchKernelGGL((residuals_pcodec_batch<WorkspaceLayout::kAoS, Width>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
    }
    checked(hipGetLastError(), "Pcodec batch quality residuals launch");
    if (wave)
      hipLaunchKernelGGL((finish_quality_pcodec_batch<QualityWave::kResidual>), reductions, dim3(kThreads),
                         0, stream, partial, blocks, quality);
    else
      hipLaunchKernelGGL((finish_quality_pcodec_batch<>), reductions, dim3(kThreads),
                         0, stream, partial, blocks, quality);
    checked(hipGetLastError(), "Pcodec batch quality final launch");
    std::array<QualityReduction, Width> measured{};
    if (native_headers) {
      const auto quality_bytes = count * sizeof(QualityReduction);
      std::array<unsigned char, Width * (sizeof(QualityReduction) + sizeof(Reduction))> combined;
      checked(hipMemcpyAsync(combined.data(), quality, quality_bytes + header_bytes,
                             hipMemcpyDeviceToHost, stream), "read budget preview quality and headers");
      checked(hipStreamSynchronize(stream), "finish budget preview quality and headers");
      std::memcpy(measured.data(), combined.data(), quality_bytes);
      for (std::size_t i = 0; i < count; ++i) {
        Reduction header;
        std::memcpy(&header, combined.data() + quality_bytes + i * sizeof(header), sizeof(header));
        *native_headers->checks[i] = {bool(header.flags[1]), bool(header.flags[0]), header.value[5], bool(header.flags[2]), unsigned(header.flags[3]), header.value[6], shadow_upper(header.value[7])};
      }
      ++fused_check_windows;
      fused_check_packets += count;
    } else {
      checked(hipMemcpyAsync(measured.data(), quality, count * sizeof(QualityReduction),
                             hipMemcpyDeviceToHost, stream), "read Pcodec batch quality");
      checked(hipStreamSynchronize(stream), "finish Pcodec batch quality");
    }
    const auto share_ms = elapsed_ms(started) / count;
    for (std::size_t i = 0; i < count; ++i) {
      auto& block = *measured_blocks[i];
      // Device-invalid headers are excluded from the original quality path.
      // Their separate sums here are never consumed by the window certificate.
      if (native_headers && block.plane_checks[0].invalid_header) continue;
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


struct RateEncodeOptions {
  RateEncodeOptions(double price, std::uint64_t* flags) {
    hippfpl::detail::set_capture_bit_plane_price(price);
    hippfpl::detail::set_capture_bit_plane_guard(price > 0.);
    static const bool enable=[] { const char* p=std::getenv("COMPQSIM_DITHER_GRID");return p && std::string_view(p)=="1"; }();
    hippfpl::detail::set_dither_grid_scope(enable);
    hippfpl::detail::set_rate_literals(flags);
  }
  ~RateEncodeOptions() {
    hippfpl::detail::set_dither_grid_scope(false);
    hippfpl::detail::set_rate_literals(nullptr);
    hippfpl::detail::set_capture_bit_plane_guard(false);
    hippfpl::detail::set_capture_bit_plane_price(0.);
  }
};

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


  struct DirectInputStats {
    std::size_t inspected_slots = 0, contiguous_slots = 0, direct_slots = 0, direct_packets = 0;
    std::uint64_t avoided_bytes = 0;
  } direct_input_stats;

  const float* prepare_pfpl_raw_input(NativeBatchSlot& slot, bool preview_aos) {
    static const unsigned direct_mode = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_DIRECT_INPUT");
      if (!value) return 0u;
      const auto mode = std::string_view(value);
      return mode == "1" ? 1u : mode == "audit" ? 2u : 0u;
    }();
    if (direct_mode && preview_aos && n == (1u << 16) && codec == compression::kCodecPFPLRaw &&
        layout == PayloadLayout::kAoS && workspace_layout == WorkspaceLayout::kAoS &&
        slot.count && slot.requirements.input_stride == n * sizeof(float2)) {
      ++direct_input_stats.inspected_slots;
      const auto first = reinterpret_cast<std::uintptr_t>(slot.sources[0]);
      bool contiguous = first && !(first & 7u);
      for (std::size_t i = 1; i < slot.count && contiguous; ++i) {
        const auto address = reinterpret_cast<std::uintptr_t>(slot.sources[i]);
        contiguous = address >= first && address - first == i * slot.requirements.input_stride;
      }
      if (contiguous) {
        ++direct_input_stats.contiguous_slots;
        if (direct_mode == 1) {
          ++direct_input_stats.direct_slots;
          direct_input_stats.direct_packets += slot.count;
          direct_input_stats.avoided_bytes += std::uint64_t(slot.count) * slot.requirements.input_stride;
          // Native PFPL reads the input into per-chunk LDS and writes only
          // its own scratch, packet and preview. The current bank stays
          // live through finish_compression, which precedes slot reuse.
          return slot.sources[0];
        }
      }
    }
    for (std::size_t i = 0; i < slot.count; ++i) slot.gather(i);
    return static_cast<const float*>(slot.inputs.data);
  }

  std::size_t prepare_batch_impl(const std::vector<ConstComplexView>& inputs, double bound,
                                 void (*after_submit)(void*), void* user, bool abs_free_candidate,
                                 const Reduction* density_scans = nullptr,
                                 bool fuse_checks = false) {
    const auto width = batch_width ? batch_width : PlanarCodec::kScanBatchBlocks;
    if (current_prepared || next_prepared != prepared_count || inputs.size() > width)
      throw std::logic_error("compqsim: invalid native encode window");
    prepared_count = inputs.size();
    next_prepared = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      prepared[i] = {};
      prepared[i].input = inputs[i];
      prepared[i].bound = bound;
      prepared[i].abs_free = abs_free_candidate;
      if (density_scans) {
        prepared[i].scan = density_scans[i];
        prepared[i].has_scan = true;
      }
    }
    float eb = 0.0f;
    const bool preview = uses_pfpl_preview();
    const bool block_bounds = !abs_free_candidate && block_abs_mode() != BlockAbsMode::uniform && codec == compression::kCodecPFPLRaw &&
                              layout == PayloadLayout::kAoS;
    const bool direct_bound = !abs_free_candidate && direct_target > 0. && preview;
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
      if (density_scans) return 0.;
      if (abs_free_candidate)
        return scan_encode_batch<decltype(shape)::value>(inputs, eb, batch_slots[0]->inputs,
                                                         true, false, false, false);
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
      const auto* source = pcodec ? static_cast<const float*>(slot->inputs.data) :
          prepare_pfpl_raw_input(*slot, abs_free_candidate && preview && !block_bounds);
      auto* reconstruction = static_cast<float*>(slot->decoded.data);
      if (block_bounds) {
        slot->codec.submit_compression(source, slot->packets.data, slot->count,
                                       slot->packet_bounds.data(), reconstruction);
      } else if (preview) {
        if (abs_free_candidate) {
          std::uint64_t* literal_flags = nullptr;
          if (!compression::unified_window::stage_gain_requested()) {
            slot->prepare_rate_literals();
            literal_flags = slot->literal_flags(0);
          }
          const RateEncodeOptions options(abs_rate_price, literal_flags);
          slot->codec.submit_compression(source, slot->packets.data, slot->count, eb, reconstruction,
                                         late_pack_enabled());
        } else {
          slot->codec.submit_compression(source, slot->packets.data, slot->count, eb, reconstruction);
        }
      } else {
        slot->codec.submit_compression(source, slot->packets.data, slot->count, eb);
      }
    }
    double encode_ms = std::max(0.0, elapsed_ms(started) - scan_ms);
    if (planes && after_submit) after_submit(user);
    double decode_ms = 0.0;
    const bool worker_quality = fuse_checks && worker_quality_host && preview && !planar &&
        !pcodec && !block_bounds && abs_free_candidate && batch_slots[0]->count && batch_slots[1]->count;
    std::array<WorkerQualityReadback, kWorkerSlots> worker_jobs{};
    for (std::size_t worker = 0; worker < batch_slots.size(); ++worker) {
      auto& slot = batch_slots[worker];
      if (!slot->count) continue;
      const auto finish = Clock::now();
      slot->codec.finish_compression(slot->lengths.data(), !pcodec);
      encode_ms += elapsed_ms(finish);
      const auto submit = Clock::now();
      if (preview) {
        for (std::size_t i = 0; i < slot->count; ++i) slot->decode_status[i] = slot->lengths[i] == 0;
        if (worker_quality) submit_worker_quality(worker, double(eb), worker_jobs[worker]);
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
      if (worker_quality) finish_worker_quality(worker_jobs);
      else with_batch_width(prepared_count, [&](auto shape) {
        constexpr auto Width = decltype(shape)::value;
        const auto validate = Clock::now();
        if (fuse_checks && preview && !planar && !pcodec && !block_bounds && n == (1u << 16)) {
          PreparedHeaderBatch<Width> headers;
          collect_prepared_native_checks(double(eb), planes, false, headers);
          decode_ms += elapsed_ms(validate);
          measure_prepared_quality<Width>(double(eb), &headers);
        } else {
          check_prepared_native<Width>(double(eb), planes, block_bounds);
          decode_ms += elapsed_ms(validate);
          if (pcodec || direct_bound || certify_zero_guard || abs_free_candidate)
            measure_prepared_quality<Width>(double(eb));
        }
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



  std::size_t live_quote_screen_limit=0;
  bool prefer_live_quote_safe=false, live_quote_screen_skipped=false;
  unsigned early_live_quote_mode=0;
  bool early_live_quote_candidate=false;
  struct RateNomination {
    float half=0.f;
    double price=0.;
    float safe=0.f;
    bool screened=false;
  };

  template<std::size_t Width>
  RateNomination nominate_rate_pitch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch,
                                     double legacy_bound, bool budget_only = false) {
    using hippfpl::detail::RateChunkSample;
    hippfpl::detail::RateInputWindow views{};
    if (inputs.size() > views.capacity) return {};
    for (std::size_t i = 0; i < inputs.size(); ++i)
      views.blocks[i] = reinterpret_cast<const float*>(inputs[i].aos);
    // The scan at unit pitch is only for current-window energy and support.
    // Actual integer-range guards use the eventual selected pitch.
    scan_encode_batch<Width>(inputs, 1.f, scratch, true, false, false, false);
    long double energy = 0., support = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& s = prepared[i].scan;
      if (s.flags[0] || s.flags[1]) return {};
      energy += s.value[0];
      support += s.value[1];
    }
    if (!(energy > 0. && support > 0.)) return {};
    static const auto mass_mode = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_ABS_RATE_MASS");
      if (value && std::string_view(value) == "active") return 1;
      if (value && std::string_view(value) == "slots") return 2;
      return 0;
    }();
    static const bool fit_power = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_ABS_RATE_POWER");
      return value && std::string_view(value) == "1";
    }();
    long double mass = energy;
    if (mass_mode && abs_rate_stage_amplitudes && abs_rate_stage_energy > 0.) {
      const long double count = mass_mode == 1 ? support : 2.L * n * inputs.size();
      mass = abs_rate_stage_energy * count / (2.L * abs_rate_stage_amplitudes);
    }
    if (budget_only && compression::unified_window::mode()!=compression::unified_window::Mode::off) {
      const long double slot_energy = abs_rate_stage_amplitudes ?
          static_cast<long double>(abs_rate_stage_energy)*n*inputs.size()/abs_rate_stage_amplitudes : 0.L;
      const auto charge_direction=unified_affine_slope>0.L
          ? unified_affine_direction : unified_direction();
      unified_window_budget = compression::unified_window::allowance(charge_direction, energy,
                                                                     slot_energy, unified_window_credit);
      if (!unified_preserve_nomination &&
          compression::unified_window::mode()!=compression::unified_window::Mode::legacy_credit)
        mass = compression::unified_window::allowance(abs_free_offer[0], energy, slot_energy,
            unified_direction()==abs_free_offer[0] ? unified_window_credit : 0.L)/abs_free_offer[0];
    }
    const double target = std::min(std::nextafter(1., 0.),
        double(abs_free_offer[0] * mass / energy));
    abs_rate_window_direction = target;
    abs_rate_share_min = std::min(abs_rate_share_min, target / abs_free_offer[0]);
    abs_rate_share_max = std::max(abs_rate_share_max, target / abs_free_offer[0]);
    const auto density = target * energy / support;
    if (budget_only && compression::unified_window::mode()==compression::unified_window::Mode::legacy_credit) {
      const auto slope=unified_affine_slope>0.L ? unified_affine_slope : unified_direction();
      const auto ceiling = (unified_window_budget+slope*
          (abs_free_offer[1]-1.)*energy)/support;
      normalize_bound(double(std::sqrt(std::max(0.L,
          std::min(density * abs_free_offer[1], ceiling)))), unified_legacy_safe);
    }
    const auto price = double(16.L * std::log(2.L) * density);
    float seed = 0.f;
    if (!normalize_bound(double(std::sqrt(3.L * density)), seed) || !std::isfinite(price)) return {};

    constexpr auto offset = hippfpl::detail::RateInputWindow::capacity * sizeof(int);
    const auto records = 4 * inputs.size();
    if (scratch.bytes < offset + records * sizeof(RateChunkSample))
      throw std::logic_error("compqsim: insufficient native rate probe scratch");
    auto* topology = static_cast<int*>(scratch.data);
    auto* results = reinterpret_cast<RateChunkSample*>(static_cast<char*>(scratch.data) + offset);
    std::array<RateChunkSample, 4 * Width> measured{};
    const auto count = static_cast<unsigned>(inputs.size());
    static const bool pin_rate_rows = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_PINNED_PROBE");
      return value && std::string_view(value) == "1";
    }();
    if (budget_only && pin_rate_rows && !pinned_rate_rows) {
      void* memory = nullptr;
      checked(hipHostMalloc(&memory, 8 * views.capacity * sizeof(RateChunkSample), hipHostMallocDefault),
              "allocate pinned native rate probe rows");
      pinned_rate_rows.reset(memory);
    }
    const auto download_rate_rows = [&](RateChunkSample* destination, std::size_t count,
                                        const char* read_label, const char* wait_label) {
      const auto bytes = count * sizeof(RateChunkSample);
      auto* pinned = budget_only && pin_rate_rows ? pinned_rate_rows.get() : nullptr;
      checked(hipMemcpyAsync(pinned ? pinned : destination, results, bytes,
                             hipMemcpyDeviceToHost, stream), read_label);
      checked(hipStreamSynchronize(stream), wait_label);
      if (pinned) {
        std::copy_n(static_cast<const RateChunkSample*>(pinned), count, destination);
        ++pinned_rate_downloads;
      }
    };
    float last_rate_half=0.f;
    double last_rate_price=0.;
    const auto read = [&](float half, double local_price) {
      last_rate_half=half;
      last_rate_price=local_price;
      hippfpl::detail::submit_rate_probe(views, count, half, local_price, topology, results, stream);
      download_rate_rows(measured.data(), records, "read rate probe sums",
                         "finish native window rate probe");
      ++abs_rate_probes;
    };
    struct Estimate { long double loss, radius; std::size_t bytes; };
    const auto estimate_rows = [&](bool shaped, const RateChunkSample* rows) -> Estimate {
      long double sum = 0., variance = 0., correction = 0., correction_variance = 0.;
      std::size_t bytes = 0;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        long double block = 0., squares = 0., delta = 0., delta_squares = 0.;
        for (unsigned j = 0; j < 4; ++j) {
          const auto& row = rows[4 * i + j];
          const auto error = shaped ? row.selected_error : row.near_error;
          const long double extra = error - row.uncompressed_grid_error;
          delta += extra;
          delta_squares += extra * extra;
          for (long double scattered : row.dispersed_grid_errors) {
            block += scattered;
            squares += scattered * scattered;
          }
          bytes += shaped ? row.selected_bytes : row.near_bytes;
        }
        sum += block;
        correction += delta;
        variance += (16.L / 15.L) * std::max(0.L, squares - block * block / 16.L);
        correction_variance += (4.L / 3.L) * std::max(0.L, delta_squares - delta * delta / 4.L);
      }
      // 16 groups out of 256 for nearest residual, four full chunks out of
      // 32 for correction. No hypothesis about error enters acceptance.
      return {(16.L * sum + 8.L * correction) / energy,
              std::sqrt(256.L * variance + 64.L * correction_variance) / energy, bytes};
    };

    const auto estimate = [&](bool shaped) { return estimate_rows(shaped, measured.data()); };
    const auto lower_live_quote_bytes = [&](bool shaped_labels) {
      long double estimated=0., variance=0.;
      for (std::size_t i=0; i<inputs.size(); ++i) {
        long double sum=0., squares=0.;
        for (unsigned j=0; j<4; ++j) {
          const auto& row=measured[4*i+j];
          const long double bytes=shaped_labels ? row.selected_bytes : row.near_bytes;
          sum+=bytes;
          squares+=bytes*bytes;
        }
        // Four stratified chunks sample 32 chunks. Keep the raw cap and
        // count only the common outer envelope in the estimated lower side.
        estimated+=std::min(8.L*sum,static_cast<long double>(n*sizeof(float2)));
        variance+=(4.L/3.L)*std::max(0.L,squares-sum*sum/4.L);
      }
      return estimated+communication::kEnvelopePrefixSize*inputs.size()
          -16.L*std::sqrt(variance);
    };
    const auto screen_live_quote = [&](RateNomination plan) {
      if (!budget_only || !live_quote_screen_limit || !(plan.half>0.f)) return plan;
      const bool safe=prefer_live_quote_safe && plan.safe>0.f && plan.safe<plan.half;
      const auto half=safe ? plan.safe : plan.half;
      const auto price=safe ? 0. : plan.price;
      if (half!=last_rate_half || price!=last_rate_price) read(half,price);
      plan.screened=lower_live_quote_bytes(price>0.)>live_quote_screen_limit;
      return plan;
    };

    const auto enabled = [](const char* key) {
      const auto* value = std::getenv(key);
      return value && std::string_view(value) == "1";
    };
    static const bool shifted_grid_nomination =
        enabled("COMPQSIM_DITHER_GRID") && enabled("COMPQSIM_DITHER_MOMENT_NOMINATION");
    if (budget_only && shifted_grid_nomination) {
      const auto mode = compression::unified_window::mode();
      const bool legacy_offer = mode == compression::unified_window::Mode::off ||
                                mode == compression::unified_window::Mode::legacy_credit;
      const long double q_lower = abs_free_offer[1];
      const long double legacy_cap = target * energy * q_lower;
      const long double error_cap = mode == compression::unified_window::Mode::off
          ? legacy_cap : std::min(legacy_cap, unified_window_budget);
      const auto safe_cap = legacy_offer ? legacy_cap : std::max(0.L,
          unified_window_budget + static_cast<long double>(unified_direction()) *
              (q_lower-1.L) * energy);
      // Ideal continuous dither. For half-step h, sum(e_i^2) has mean
      // K*h^2/3 and variance 4*K*h^4/45. The nomination includes the
      // one-sided 5% second-moment allowance. The packet still has to pass
      // both actual quality checks, including the FP32 reconstruction.
      const long double second_moment = support/3.L + std::sqrt(19.L*4.L*support/45.L);
      float half = 0.f, safe = 0.f;
      normalize_bound(double(std::sqrt(safe_cap/support)), safe);
      if (!(error_cap > 0.L) ||
          !normalize_bound(double(std::sqrt(error_cap/second_moment)), half)) return {};
      ++budget_counters.shifted_moments;
      // A structure challenger can still be screened at the nominated
      // pitch, using the ordinary rate estimate as a heuristic only.
      return screen_live_quote({half, 0., safe});
    }
    static const bool simple_grid = enabled("COMPQSIM_PFPL_BUDGET_SIMPLE_GRID");
    static const bool nearest_only = enabled("COMPQSIM_PFPL_BUDGET_SIMPLE_NEAREST");
    // Rate comparisons that are already sampling for a Real or template
    // packet retain their existing screened budget quote in this experiment.
    const bool single_probe = budget_only && !live_quote_screen_limit && (simple_grid || nearest_only);
    static const bool device_grid = enabled("COMPQSIM_PFPL_BUDGET_DEVICE_GRID");
    if (device_grid && budget_only && !fit_power && !single_probe && !live_quote_screen_limit &&
        scratch.bytes >= hippfpl::detail::budget_grid_scratch_bytes(count)) {
      float safe = 0.f;
      normalize_bound(double(std::sqrt((compression::unified_window::mode()==compression::unified_window::Mode::off ||
              compression::unified_window::mode()==compression::unified_window::Mode::legacy_credit)
                  ? density * abs_free_offer[1] :
              std::max(0.L, (unified_window_budget+static_cast<long double>(unified_direction())*
                  (abs_free_offer[1]-1.)*energy)/support))), safe);
      hippfpl::detail::BudgetGridDecision decision{};
      hippfpl::detail::submit_budget_grid(views, count, seed, price, double(energy), target,
                                          scratch.data, &decision, stream);
      checked(hipStreamSynchronize(stream), "finish device budget pitch decisions");
      abs_rate_probes += decision.probes;
      ++device_grid_windows;
      device_grid_paired += decision.paired;
      device_grid_corrected += decision.corrected;
      return {decision.half, decision.price, safe};
    }
    read(seed, single_probe && nearest_only ? 0. : price);
    const auto near = estimate(false), shaped = estimate(true);
    if (budget_only && early_live_quote_mode && live_quote_screen_limit && !fit_power &&
        near.loss+2.L*near.radius>=target && shaped.loss+2.L*shaped.radius>=target) {
      // Both models propose the same grid or a finer grid. Use a byte
      // margin of one full bit of coding variation per active scalar.
      // Rate is a forecast here. The Real preview has already passed quality.
      const long double headroom=support/8.L;
      const long double lowest=std::min(lower_live_quote_bytes(false),lower_live_quote_bytes(true));
      early_live_quote_candidate=lowest>live_quote_screen_limit+headroom;
      if (early_live_quote_candidate && early_live_quote_mode==1) return {seed,price,0.f,true};
    }
    float safe = 0.f;
    if (budget_only)
      normalize_bound(double(std::sqrt((compression::unified_window::mode()==compression::unified_window::Mode::off ||
              compression::unified_window::mode()==compression::unified_window::Mode::legacy_credit)
                  ? density * abs_free_offer[1] :
              std::max(0.L, (unified_window_budget+static_cast<long double>(unified_direction())*
                  (abs_free_offer[1]-1.)*energy)/support))), safe);
    const auto nearest_plan = [&]() -> RateNomination {
      if (!budget_only) return {};
      float candidate = 0.f;
      const auto upper = near.loss + 2.L * near.radius;
      if (!(upper > 0.) ||
          !normalize_bound(double(seed * std::sqrt(target / upper)), candidate)) candidate = seed;
      return screen_live_quote({candidate, 0., safe});
    };
    const auto simple_nearest_plan = [&]() -> RateNomination {
      ++budget_counters.simple_nearest;
      const auto upper = near.loss + 2.L * near.radius;
      float candidate = seed;
      if (!std::isfinite(upper)) {
        candidate = safe;
      } else if (upper > target) {
        if (!normalize_bound(double(seed * std::sqrt(target / upper)), candidate)) candidate = safe;
        // An available worst-cell grid bounds direction without assuming
        // the sampled error follows the local quadratic response.
        candidate = std::max(candidate, safe);
      }
      budget_counters.simple_tightened += candidate > 0.f && candidate < seed;
      return {candidate, 0., safe};
    };
    if (single_probe && nearest_only) return simple_nearest_plan();
    if (shaped.bytes >= near.bytes)
      return single_probe ? simple_nearest_plan() : nearest_plan();
    // Only spend another quote on benefits larger than the observed
    // within-block variation of the paired byte difference.
    long double delta_variance = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      long double sum = 0., squares = 0.;
      for (unsigned j = 0; j < 4; ++j) {
        const auto& row = measured[4 * i + j];
        const long double delta = row.near_bytes - row.selected_bytes;
        sum += delta;
        squares += delta * delta;
      }
      delta_variance += (4.L / 3.L) * std::max(0.L, squares - sum * sum / 4.L);
    }
    if (near.bytes - shaped.bytes <= 2.L * std::sqrt(delta_variance))
      return single_probe ? simple_nearest_plan() : nearest_plan();
    if (single_probe) {
      // Keep a shape packet at the measured pitch only when the sampled
      // byte advantage and angle allowance both have a margin. The actual
      // packet still passes the same direction and norm certificates.
      if (!(shaped.loss + 2.L * shaped.radius <= target)) return simple_nearest_plan();
      ++budget_counters.simple_shaped;
      return {seed, price, safe};
    }
    const auto fit = [&](Estimate prior, float anchor, float& result) {
      const auto predicted = prior.loss + 2.L * prior.radius;
      return predicted > 0. && normalize_bound(double(anchor * std::sqrt(target / predicted)), result);
    };
    float near_half = 0.f, shaped_half = 0.f;
    if (!fit(near, seed, near_half) || !fit(shaped, seed, shaped_half)) return nearest_plan();

    static const bool batch_refits = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_FAST_SCAN");
      return value && std::string_view(value) == "1";
    }();
    Estimate near_refit{}, selected{};
    if (budget_only && batch_refits && scratch.bytes >= offset + 2 * records * sizeof(RateChunkSample)) {
      // The candidates are independent once their half steps are known. The
      // stream orders both topology writes before their respective probes.
      hippfpl::detail::submit_rate_probe(views, count, near_half, 0., topology, results, stream);
      hippfpl::detail::submit_rate_probe(views, count, shaped_half, price, topology, results + records, stream);
      std::array<RateChunkSample, 8 * Width> refits{};
      download_rate_rows(refits.data(), 2 * records, "read paired rate probe sums",
                         "finish paired native window rate probes");
      near_refit = estimate_rows(false, refits.data());
      std::copy_n(refits.data() + records, records, measured.data());
      selected = estimate(true);
      last_rate_half = shaped_half;
      last_rate_price = price;
      abs_rate_probes += 2;
      ++abs_rate_batched_refits;
    } else {
      read(near_half, 0.);
      near_refit = estimate(false);
      read(shaped_half, price);
      selected = estimate(true);
    }
    if (selected.bytes >= near_refit.bytes) return nearest_plan();
    const auto final_upper = selected.loss + 2.L * selected.radius;
    const auto seed_upper = shaped.loss + 2.L * shaped.radius;
    double power = .5;
    bool use_power = false;
    if (fit_power && shaped_half != seed && final_upper > 0. && seed_upper > 0. &&
        std::abs(selected.loss - shaped.loss) > 2.L * std::hypot(selected.radius, shaped.radius)) {
      const auto width = std::log(static_cast<long double>(shaped_half) / seed);
      const auto response = std::log(final_upper / seed_upper);
      const auto beta = response / width;
      if (std::isfinite(beta) && beta > 0.) {
        const auto offset = std::log(target / final_upper) / beta;
        if (std::abs(offset) <= std::abs(width)) {
          power = 1. / beta;
          use_power = true;
        }
      }
    }
    if (use_power && selected.loss + selected.radius <= target && final_upper < target) {
      float proposed = 0.f;
      if (normalize_bound(double(shaped_half * std::pow(target / final_upper, power)), proposed) &&
          proposed > shaped_half) {
        ++abs_rate_power_refits;
        const auto prior_samples = measured;
        read(proposed, price);
        const auto adjusted = estimate(true);
        if (adjusted.loss + adjusted.radius <= target && adjusted.bytes < selected.bytes) {
          shaped_half = proposed;
          ++abs_rate_power_kept;
        } else measured = prior_samples;
      }
    } else if (selected.loss + selected.radius > target) {
      float corrected = 0.f;
      if (use_power) {
        ++abs_rate_power_refits;
        if (!normalize_bound(double(shaped_half * std::pow(target / final_upper, power)), corrected)) return {};
      } else if (!fit(selected, shaped_half, corrected)) return {};
      if (corrected >= shaped_half) return nearest_plan();
      // Keep rate selection causal and measurable at the actual proposed grid.
      read(corrected, price);
      const auto adjusted = estimate(true);
      if (adjusted.bytes >= near_refit.bytes) return nearest_plan();
      if (use_power && adjusted.loss + adjusted.radius <= target) ++abs_rate_power_kept;
      shaped_half = corrected;
    }
    static const bool compare_legacy = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_ABS_RATE_LEGACY_QUOTE");
      return value && std::string_view(value) == "1";
    }();
    float legacy_half = 0.f;
    if (!budget_only && compare_legacy && normalize_bound(legacy_bound, legacy_half)) {
      std::array<unsigned, 4 * Width> nominated{};
      for (std::size_t i = 0; i < records; ++i) nominated[i] = measured[i].selected_bytes;
      read(legacy_half, 0.);
      long double improvement = 0., variation = 0.;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        long double sum = 0., squares = 0.;
        for (unsigned j = 0; j < 4; ++j) {
          const auto index = 4 * i + j;
          const long double saved = static_cast<long double>(measured[index].near_bytes) - nominated[index];
          sum += saved;
          squares += saved * saved;
        }
        improvement += sum;
        variation += (4.L / 3.L) * std::max(0.L, squares - sum * sum / 4.L);
      }
      ++abs_rate_legacy_compared;
      if (improvement <= 2.L * std::sqrt(variation)) {
        ++abs_rate_legacy_skipped;
        return {};
      }
    }
    return screen_live_quote({shaped_half, price, safe});
  }

  template<std::size_t Width>
  float nominate_common_pitch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch) {
    EncodeScanViews<Width> views{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (!inputs[i].aos) return 0.f;
      views.inputs[i] = inputs[i];
    }
    std::array<Reduction, Width> sketch{};
    const auto read = [&](float half_pitch) {
      hipLaunchKernelGGL((abs_free_sketch<Width>), dim3(unsigned(inputs.size())), dim3(kThreads),
                         0, stream, views, n, half_pitch, static_cast<Reduction*>(scratch.data));
      checked(hipGetLastError(), "launch absolute-free pitch sketch");
      checked(hipMemcpyAsync(sketch.data(), scratch.data, inputs.size() * sizeof(Reduction),
                             hipMemcpyDeviceToHost, stream), "read absolute-free pitch sketch");
      checked(hipStreamSynchronize(stream), "finish absolute-free pitch sketch");
    };
    read(0.f);
    long double energy = 0., active = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (sketch[i].flags[0]) return 0.f;
      energy += sketch[i].value[0];
      active += sketch[i].value[1];
    }
    if (!(energy > 0. && active > 0.)) return 0.f;
    const double guess = std::sqrt(3.L * abs_free_offer[0] * energy / active);
    float anchor = 0.f;
    if (!normalize_bound(guess, anchor)) return 0.f;
    read(anchor);
    long double error = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) error += sketch[i].value[2];
    const long double expected = active * anchor * anchor / 3.L;
    const long double coefficient = error / expected;
    long double variance = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto departure = sketch[i].value[2] / expected
          - coefficient * sketch[i].value[1] / active;
      variance += departure * departure;
    }
    const auto size = static_cast<long double>(inputs.size());
    const auto upper = coefficient + 1.64L * std::sqrt(variance * size / std::max(1.L, size - 1.L));
    float proposal = anchor;
    if (upper > 0.) {
      const auto modeled = double(guess / std::sqrt(upper));
      if (!normalize_bound(modeled, proposal)) return 0.f;
    }
    return proposal;
  }


  float repair_abs_free_norm(float half) {
    if (n != (1u << 16)) return 0.f;
    long double total_n = 0., fixed_q = 0., packed_q = 0.;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      const auto& block = prepared[i];
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      const auto index = block.packet_index[0];
      const auto input = block.scan.value[0];
      total_n += input;
      if (index < 0 || slot.lengths[index] + compression::kInterleavedParamsBytes >= n * sizeof(float2)) {
        fixed_q += input;
        continue;
      }
      if (!block.quality_ready || block.plane_checks[0].invalid_header) return 0.f;
      const auto m = unpack_quality(block.quality, nullptr).moments;
      if (m.nonfinite) return 0.f;
      packed_q += m.o;
    }
    // Nominate a scale towards Q/N=1 using the whole native packet as
    // an approximation. Its literal subset stays fixed on device. Exact
    // FP32 joint acceptance handles any resulting nomination error.
    if (!(packed_q > 0. && total_n > fixed_q)) return 0.f;
    const auto g = std::sqrt((total_n-fixed_q) / packed_q);
    float improved = 0.f;
    if (!normalize_bound(double(half * g), improved) || improved == half) return 0.f;
    if (shadow_selection_enabled()) shadow_measure_repair(half,improved,packed_q);

    auto* flag = static_cast<unsigned*>(batch_slots[0]->inputs.data);
    checked(hipMemsetAsync(flag, 0, sizeof(unsigned), stream), "clear fixed-label repair validation");
    static const bool batch_repair=[] {
      const auto* flag=std::getenv("COMPQSIM_PFPL_BATCH_NORM_REPAIR");
      return flag && std::string_view(flag)=="1";
    }();
    const bool use_batch=batch_repair && prepared_count<=PlanarCodec::kPfplBatchBlocks;
    NormRepairLaunch batch{};
    unsigned batch_count=0;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      const auto index = block.packet_index[0];
      if (index < 0 || slot.lengths[index] + compression::kInterleavedParamsBytes >= n * sizeof(float2)) continue;
      if (use_batch) {
        batch.packets[batch_count++]={slot.literal_flags(index),slot.decoded_plane(index),slot.packet(index)};
      } else {
        hipLaunchKernelGGL(rescale_abs_free_integer_packet, dim3(unsigned(n * sizeof(float2) / 16384)), dim3(256),
                          0, stream, slot.literal_flags(index),
                          slot.decoded_plane(index), slot.packet(index), half, improved, flag);
      }
      block.bound = improved;
    }
    if (batch_count) {
      static const bool fast_label=[] {
        const auto* flag=std::getenv("COMPQSIM_PFPL_NORM_FAST_LABEL");
        return flag && std::string_view(flag)=="1";
      }();
      const auto grid=dim3(unsigned(n*sizeof(float2)/16384),batch_count);
      if (fast_label) {
        hipLaunchKernelGGL((rescale_abs_free_integer_batch<true>),grid,dim3(256),0,stream,
                           batch,half,improved,flag,.5f/half);
        ++fast_label_repairs;
      } else {
        hipLaunchKernelGGL((rescale_abs_free_integer_batch<false>),grid,dim3(256),0,stream,
                           batch,half,improved,flag,0.f);
      }
      ++batch_norm_repairs;
      batch_norm_avoided+=batch_count-1;
    }
    checked(hipGetLastError(), "launch fixed-label norm repair");
    unsigned unsuitable = 0;
    checked(hipMemcpyAsync(&unsuitable, flag, sizeof(unsigned), hipMemcpyDeviceToHost, stream),
            "read fixed-label norm repair validation");
    checked(hipStreamSynchronize(stream), "finish fixed-label norm repair validation");
    if (unsuitable) return 0.f;
    with_batch_width(prepared_count, [&](auto shape) {
      measure_prepared_quality<decltype(shape)::value>(double(improved));
    });
    return improved;
  }

  bool certify_abs_free_window(std::size_t& reason) {
    shadow_current_e=shadow_unknown;
    shadow_quality_n=shadow_quality_q=shadow_quality_e=std::numeric_limits<long double>::quiet_NaN();
    long double n_total = 0., q_total = 0., error = 0.;
    bool coded = false;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto input_energy = block.scan.value[0];
      if (!std::isfinite(input_energy) || block.scan.flags[0] || block.scan.flags[1]) {
        reason = 2;
        return false;
      }
      const auto index = block.packet_index[0];
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      n_total += input_energy;
      if (index < 0 || slot.lengths[index] + compression::kInterleavedParamsBytes >= n * sizeof(float2)) {
        q_total += input_energy;
        continue;
      }
      if (!block.quality_ready || block.plane_checks[0].invalid_header) {
        reason = 2;
        return false;
      }
      const auto measured = unpack_quality(block.quality, nullptr).moments;
      if (measured.nonfinite || !(measured.e >= 0. && measured.o >= 0.)) {
        reason = 2;
        return false;
      }
      coded = true;
      q_total += measured.o;
      error += measured.e;
    }
    if (shadow_selection_enabled()) {
      shadow_current_e=shadow_upper(error);
      shadow_quality_n=n_total;
      shadow_quality_q=q_total;
      shadow_quality_e=error;
    }
    if (!coded || !(n_total > 0. && q_total > 0.)) {
      reason = 2;
      return false;
    }
    abs_free_stats.max_direction_fraction = std::max(abs_free_stats.max_direction_fraction,
        double(error / (abs_rate_window_direction * q_total)));
    const auto norm = double(q_total / n_total);
    abs_free_stats.min_norm = std::min(abs_free_stats.min_norm, norm);
    abs_free_stats.max_norm = std::max(abs_free_stats.max_norm, norm);
    const auto unified_mode=compression::unified_window::mode();
    const bool legacy_direction_ok=error <= abs_rate_window_direction * q_total;
    const bool unified_direction_ok=unified_allows(n_total,q_total,error);
    const bool stage_common_gain=compression::unified_window::stage_gain_requested();
    const bool direction_ok=stage_common_gain ? unified_direction_ok : unified_mode==compression::unified_window::Mode::off
        ? legacy_direction_ok : unified_direction_ok &&
          (unified_mode!=compression::unified_window::Mode::legacy_credit || legacy_direction_ok);
    const bool norm_ok = stage_common_gain ||
        (q_total >= abs_free_offer[1] * n_total && q_total <= abs_free_offer[2] * n_total);
    reason = (!direction_ok ? 1u : 0u) + (!norm_ok ? 3u : 0u);
    return direction_ok && norm_ok;
  }


  struct BudgetCounters {
    std::size_t windows = 0, shaped = 0, nearest = 0, safe = 0, exact = 0, tries = 0;
    std::size_t rejected = 0, consumed = 0, preserved = 0;
    double nomination_ms = 0.;
    std::size_t early_handoffs = 0, redundant_handoffs = 0;
    std::size_t simple_nearest = 0, simple_shaped = 0, simple_tightened = 0;
    std::size_t skipped_safe_retries = 0;
    std::size_t shifted_moments = 0;

    std::size_t shadow_retry=0,shadow_repair_checked=0,shadow_repair_changed=0,shadow_repair_accepted=0;
    std::size_t shadow_exact_after_draw=0,shadow_selected=0,shadow_observed=0,shadow_chunks=0;
    long double shadow_stage_raw2=0.L;
  } budget_counters;

  unsigned shadow_attempts=0,shadow_repair_checked=0,shadow_repair_changed=0;
  double shadow_first_e=shadow_unknown,shadow_current_e=shadow_unknown;
  std::size_t shadow_ordinal=0,shadow_native=0,shadow_observed=0,shadow_raw=0;
  std::size_t shadow_raw_blocks=0,shadow_zeros=0;
  long double shadow_window_raw2=0.L;

  std::array<PreparedPlaneCheck, PlanarCodec::kPcodecBatchBlocks> shadow_before_repair{};
  double shadow_old_half=shadow_unknown,shadow_new_half=shadow_unknown;
  double shadow_repair_q=shadow_unknown,shadow_repair_norm=shadow_unknown;

  void shadow_trace_proposal(float half,double price) {
    for (std::size_t i=0;i<prepared_count;++i) {
      const auto& block=prepared[i];
      const auto& slot=*batch_slots[i / blocks_per_slot(batch_width)];
      const int packet=block.packet_index[0];
      const auto& check=block.plane_checks[0];
      const bool prepared_packet=packet>=0;
      const bool measured=prepared_packet && block.quality_ready && !check.invalid_header;
      const bool native=measured && slot.lengths[packet]+compression::kInterleavedParamsBytes<n*sizeof(float2);
      const auto m=measured ? unpack_quality(block.quality,nullptr).moments : compression::QualityMoments{};
      std::fprintf(stderr,"PROOF_DRAW stage=%zu trial=%u block=%llu ordinal=%zu try=%u slots=%zu "
          "half=%.17g slot_half=%.17g price=%.17g worker=%zu packet_index=%d observed=%d measured=%d native=%d "
          "n=%.17g q=%.17g e=%.17g bad=%llu raw_chunks=%u raw_diff_upper=%.17g\n",
          final_proof_stage,final_proof_attempt,static_cast<unsigned long long>(final_proof_id(block.input.aos)),
          shadow_ordinal,shadow_attempts,std::size_t(2*n),double(half),double(block.bound),price,
          i/blocks_per_slot(batch_width),packet,
          int(check.shadow_observed),int(measured),int(native),block.scan.value[0],m.o,m.e,
          static_cast<unsigned long long>(m.nonfinite),check.shadow_chunks,check.shadow_raw2);
    }
  }

  bool shadow_first_repair_accepted=false;
  void shadow_measure_repair(float old_half, float new_half, long double packed_q) {
    shadow_old_half=old_half;
    shadow_new_half=new_half;
    shadow_repair_q=shadow_upper(packed_q);
    shadow_repair_norm=shadow_unknown;
    if (shadow_attempts==1) {
      for (std::size_t i=0;i<prepared_count;++i)
        shadow_before_repair[i]=prepared[i].plane_checks[0];
    }
    if (!std::isnormal(old_half) || !std::isnormal(new_half) ||
        old_half<=0.f || new_half<=0.f || !std::isfinite(2.f*old_half) ||
        !std::isfinite(2.f*new_half) || !std::isfinite(shadow_repair_q) || shadow_repair_q<0.)
      return;
    // Same integer and dither offset on each changed coordinate; literals and
    // original raw chunks stay fixed. Bound FP32 rounding and underflow in both
    // reconstructions. Sum positive terms outward, including numeric Q readback.
    const auto up=[](long double v) {
      return std::nextafter(v,std::numeric_limits<long double>::infinity());
    };
    constexpr long double r=0x1p-23L,eps=0x1p-126L;
    const long double h=old_half,hp=new_half;
    const long double ratio=up(hp/h),drift=up(std::abs(hp-h)/h);
    const long double allowance=up(eps*up(std::sqrt(2.L*n*prepared_count)));
    const long double xnorm=up(up(up(std::sqrt((long double)shadow_repair_q))+allowance)/(1.L-r));
    const long double coefficient=up(drift+up(r*up(1.L+ratio)));
    shadow_repair_norm=shadow_upper(up(up(coefficient*xnorm)+up(2.L*allowance)));
  }
  long double shadow_quality_n=0.L,shadow_quality_q=0.L,shadow_quality_e=0.L;
  void shadow_prepared(bool exact) {
    if (!shadow_selection_enabled()) return;
    shadow_prepared_e=exact ? 0. : shadow_current_e;
    std::fprintf(stderr,"SHADOW_PREPARED ordinal=%zu attempts=%u repair_checked=%u repair_changed=%u "
        "first_e_upper=%.17g final_e_upper=%.17g exact=%d\n",shadow_ordinal,shadow_attempts,
        shadow_repair_checked,shadow_repair_changed,shadow_first_e,shadow_prepared_e,int(exact));
  }


  struct BudgetHandoff {
    void (*callback)(void*);
    void* user;
    BudgetCounters& counters;

    static void after_first_submit(void* opaque) {
      auto& handoff = *static_cast<BudgetHandoff*>(opaque);
      const auto callback = handoff.callback;
      if (!callback) {
        ++handoff.counters.redundant_handoffs;
        return;
      }
      handoff.callback = nullptr;
      ++handoff.counters.early_handoffs;
      callback(handoff.user);
    }
  };

  compression::unified_window::Moments budget_actual;
  bool check_budget_output = false;
  struct LatePackStats {
    std::size_t attempts = 0, rejected_attempts = 0, emitted_windows = 0, emitted_slots = 0;
    double quote_ms = 0., submit_ms = 0.;
  } late_pack;

  static bool late_pack_enabled() {
    static const bool enabled = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_LATE_PACK");
      return value && std::string_view(value) == "1";
    }();
    return enabled;
  }

  void materialize_late_pack() {
    if (!late_pack_enabled()) return;
    const auto started = Clock::now();
    std::size_t emitted = 0;
    // All worker quotes are finished. Persist follows on this consumer stream,
    // and the existing next-window source fence orders reuse of slot scratch.
    for (auto& slot : batch_slots)
      if (slot->count && slot->codec.materialize_compression(slot->packets.data, stream)) ++emitted;
    if (emitted) {
      ++late_pack.emitted_windows;
      late_pack.emitted_slots += emitted;
      late_pack.submit_ms += elapsed_ms(started);
    }
  }
  std::size_t budget_density_reused = 0;

  std::size_t prepare_budget_batch(const std::vector<ConstComplexView>& inputs,
                                   void (*after_submit)(void*), void* user, bool prefer_safe) {
    if (inputs.empty()) return 0;
    if (current_prepared || next_prepared != prepared_count)
      throw std::logic_error("compqsim: unfinished budget-only window");
    ++budget_counters.windows;
    if (shadow_selection_enabled()) {
      shadow_ordinal=budget_counters.windows;
      shadow_attempts=shadow_repair_checked=shadow_repair_changed=0;
      shadow_first_repair_accepted=false;
      shadow_native=shadow_observed=shadow_raw=shadow_raw_blocks=shadow_zeros=0;
      shadow_window_raw2=0.L;
      shadow_prepared_e=shadow_first_e=shadow_current_e=shadow_unknown;
    }
    check_budget_output = false;
    budget_actual = {};
    static const bool fast_pipeline = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_FAST_PIPELINE");
      return value && std::string_view(value) == "1";
    }();
    // The callback runs synchronously at submit, restores this bank and
    // launches only independent gates in the other bank. It does not consume
    // the current packet, which may still be rejected by the certificate.
    BudgetHandoff handoff{after_submit, user, budget_counters};
    const auto early_submit = fast_pipeline && after_submit ? &BudgetHandoff::after_first_submit : nullptr;
    void* submit_user = early_submit ? static_cast<void*>(&handoff) : user;
    const auto exact = [&] {
      ++budget_counters.exact;
      if (shadow_selection_enabled() && shadow_attempts) ++budget_counters.shadow_exact_after_draw;
      shadow_prepared(true);
      next_prepared = prepared_count;
      // The existing prepared path preserves canonical Zero and Raw at a
      // disabled grid. It does not submit compression with a zero step.
      return prepare_batch_impl(inputs, 0., early_submit ? early_submit : after_submit,
                                submit_user, true);
    };
    if (!batch_width || inputs.size() > batch_width || !uses_pfpl_preview() ||
        n != (1u << 16) || layout != PayloadLayout::kAoS ||
        !(abs_free_offer[0] > 0. && abs_free_offer[0] < 1. &&
          abs_free_offer[1] > 0. && abs_free_offer[1] <= 1. &&
          abs_free_offer[2] >= 1. && std::isfinite(abs_free_offer[2])))
      return exact();
    prefer_live_quote_safe=prefer_safe;
    unified_legacy_safe=0.f;
    const auto started = Clock::now();
    const auto plan = with_batch_width(inputs.size(), [&](auto shape) {
      return nominate_rate_pitch<decltype(shape)::value>(inputs, batch_slots[0]->inputs, 0., true);
    });
    budget_counters.nomination_ms += elapsed_ms(started);
    if (plan.screened) {
      live_quote_screen_skipped=true;
      return 0;
    }
    if (!(plan.half > 0.f)) return exact();
    static const bool reuse_density = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_REUSE_DENSITY");
      return value && std::string_view(value) == "1";
    }();
    std::array<Reduction, PlanarCodec::kPcodecBatchBlocks> density_scans;
    if (reuse_density) {
      // Both paths use the same AoS density scan. It computes no
      // pitch-dependent range result and does not set per-block bounds.
      for (std::size_t i = 0; i < inputs.size(); ++i) density_scans[i] = prepared[i].scan;
    }
    std::size_t planes = 0;
    float last_half=0.f;
    double last_price=0.;
    const auto attempt = [&](float half, double price, std::size_t& counter) -> bool {
      last_half=half;
      last_price=price;
      ++budget_counters.tries;
      if (shadow_selection_enabled() && ++shadow_attempts>1) ++budget_counters.shadow_retry;
      const bool defer_payload = late_pack_enabled();
      const auto quote_started = defer_payload ? Clock::now() : Clock::time_point{};
      abs_rate_price = price;
      planes = prepare_batch_impl(inputs, half, early_submit, submit_user, true,
                                  reuse_density ? density_scans.data() : nullptr, fused_checks_enabled());
      budget_density_reused += reuse_density;
      if (shadow_selection_enabled()) shadow_trace_proposal(half,price);
      abs_rate_price = 0.;
      if (defer_payload && planes) {
        ++late_pack.attempts;
        late_pack.quote_ms += elapsed_ms(quote_started);
      }
      std::size_t reason = 0;
      bool valid = certify_abs_free_window(reason);
      if (shadow_selection_enabled() && shadow_attempts==1) shadow_first_e=shadow_current_e;
      if (!valid && reason >= 3) {
        if (shadow_selection_enabled()) { ++shadow_repair_checked; ++budget_counters.shadow_repair_checked; }
        const auto prior_n=shadow_quality_n,prior_q=shadow_quality_q,prior_e=shadow_quality_e;
        if (repair_abs_free_norm(half)) {
          if (shadow_selection_enabled()) { ++shadow_repair_changed; ++budget_counters.shadow_repair_changed; }
          valid=certify_abs_free_window(reason);
          if (shadow_selection_enabled() && valid) ++budget_counters.shadow_repair_accepted;
          if (shadow_selection_enabled()) {
            if (shadow_attempts==1 && valid) shadow_first_repair_accepted=true;
            std::fprintf(stderr,"SHADOW_REPAIR_MOMENTS ordinal=%zu attempt=%u accepted=%d "
                "n=%.17g q0=%.17g e0=%.17g q1=%.17g e1=%.17g same_n=%d\n",
                shadow_ordinal,shadow_attempts,int(valid),double(prior_n),double(prior_q),
                double(prior_e),double(shadow_quality_q),double(shadow_quality_e),
                int(prior_n==shadow_quality_n));
            const long double delta=shadow_repair_norm;
            std::fprintf(stderr,"SHADOW_REPAIR_DETAIL ordinal=%zu attempt=%u accepted=%d old_half=%.17g "
                "new_half=%.17g packed_q_upper=%.17g slots=%zu delta_l2_upper=%.17g delta2_upper=%.17g\n",
                shadow_ordinal,shadow_attempts,int(valid),shadow_old_half,shadow_new_half,
                shadow_repair_q,std::size_t(2*n*prepared_count),shadow_repair_norm,shadow_upper(delta*delta));
          }
        }
      }
      if (!valid) {
        ++budget_counters.rejected;
        late_pack.rejected_attempts += defer_payload && planes;
        next_prepared = prepared_count;
        return false;
      }
      ++counter;
      check_budget_output = true;
      shadow_prepared(false);
      if (planes && after_submit && !early_submit) after_submit(user);
      return true;
    };
    const auto certified_fallback = [&] {
      if (unified_legacy_safe > 0.f && (unified_legacy_safe < last_half || last_price > 0.) &&
          attempt(unified_legacy_safe, 0., budget_counters.safe)) return planes;
      return exact();
    };
    if (prefer_safe && plan.safe > 0.f && plan.safe < plan.half) {
      if (attempt(plan.safe, 0., budget_counters.preserved)) return planes;
      return certified_fallback();
    }
    if (attempt(plan.half, plan.price, plan.price > 0. ? budget_counters.shaped : budget_counters.nearest))
      return planes;
    if (plan.safe > 0.f && (plan.price > 0. || plan.safe < plan.half)) {
      static const bool exact_fallback = [] {
        const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_SIMPLE_EXACT_FALLBACK");
        return value && std::string_view(value) == "1";
      }();
      if (exact_fallback && !live_quote_screen_limit) {
        ++budget_counters.skipped_safe_retries;
        return exact();
      }
      if (attempt(plan.safe, 0., budget_counters.safe)) return planes;
    }
    return certified_fallback();
  }

  std::size_t prepare_batch(const std::vector<ConstComplexView>& inputs, double bound,
                            void (*after_submit)(void*), void* user) {
    static const bool enabled = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_ABS_FREE_GRID");
      return value && std::string_view(value) == "1";
    }();
    const bool offer_ok = abs_free_offer[0] > 0. && abs_free_offer[0] < 1. &&
        abs_free_offer[1] > 0. && abs_free_offer[1] <= 1. &&
        abs_free_offer[2] >= 1. && std::isfinite(abs_free_offer[2]);
    if (enabled && offer_ok && n >= kThreads && !inputs.empty() && batch_width &&
        inputs.size() <= batch_width && !current_prepared && next_prepared == prepared_count &&
        n == (1u << 16) && layout == PayloadLayout::kAoS && uses_pfpl_preview() &&
        block_abs_mode() == BlockAbsMode::uniform && direct_target == 0.) {
      ++abs_free_stats.windows;
      const auto start = Clock::now();
      const auto nomination = with_batch_width(inputs.size(), [&](auto shape) {
        return nominate_rate_pitch<decltype(shape)::value>(inputs, batch_slots[0]->inputs, bound);
      });
      const auto half = nomination.half;
      if (half > 0.f) {
        ++abs_rate_nominated;
        abs_rate_price = nomination.price;
        ++abs_free_stats.tried;
        const auto planes = prepare_batch_impl(inputs, half, nullptr, user, true);
        abs_rate_price = 0.;
        std::size_t reason = 0;
        bool valid = certify_abs_free_window(reason);
        float effective = half;
        static const bool gain_enabled = [] {
          const auto* value = std::getenv("COMPQSIM_PFPL_ABS_FREE_GRID_GAIN");
          return value && std::string_view(value) == "1";
        }();
        if (!valid && gain_enabled && reason >= 3) {
          ++abs_free_stats.gain_tried;
          const auto repaired = repair_abs_free_norm(half);
          if (repaired) {
            effective = repaired;
            valid = certify_abs_free_window(reason);
            abs_free_stats.gain_kept += valid;
          } else {
            ++abs_free_stats.gain_ineligible;
          }
        }
        if (valid) {
          ++abs_free_stats.kept;
          float stock_half = 0.f;
          if (normalize_bound(bound, stock_half)) {
            abs_rate_finer += half < stock_half;
            abs_rate_coarser += half > stock_half;
          }
          abs_free_stats.min_pitch = std::min(abs_free_stats.min_pitch, 2. * effective);
          abs_free_stats.max_pitch = std::max(abs_free_stats.max_pitch, 2. * effective);
          abs_free_stats.ms += elapsed_ms(start);
          if (planes && after_submit) after_submit(user);
          return planes;
        }
        ++abs_free_stats.rejected[reason];
        // All streams finished in the tentative prepare. Nothing was published.
        next_prepared = prepared_count;
      }
      abs_free_stats.ms += elapsed_ms(start);
    }
    return prepare_batch_impl(inputs, bound, after_submit, user, false);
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
    const bool abs_free = current_prepared && current_prepared->abs_free;
    if (measured.moments.nonfinite || (!abs_free &&
        (stats.max_abs_error[0] > double(eb) || stats.max_abs_error[1] > double(eb)))) {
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
  auto& reload=impl_->reload_measurements;
  if (reload.batches) {
    std::fprintf(stderr,"PFPL_BUDGET_FAST_RELOAD batches=%zu workers=%zu blocks=%zu fast_batches=%zu "
                        "fast_workers=%zu guard_wait_ms=%.6f finish_wait_ms=%.6f scatter_wait_ms=%.6f\n",
                 reload.batches,reload.workers,reload.blocks,reload.fast_batches,reload.fast_workers,
                 reload.guard_ms,reload.finish_ms,reload.scatter_ms);
    reload={};
  }
  const auto& a = impl_->abs_free_stats;
  const auto& budget = impl_->budget_counters;
  if (budget.windows)
    std::fprintf(stderr, "PFPL_BUDGET_ONLY windows=%zu shaped=%zu nearest=%zu safe=%zu exact=%zu "
                         "tries=%zu rejected=%zu consumed=%zu nomination_ms=%.6f\n",
        budget.windows, budget.shaped, budget.nearest, budget.safe, budget.exact,
        budget.tries, budget.rejected, budget.consumed, budget.nomination_ms);
  if (shadow_selection_enabled() && budget.windows) {
    std::fprintf(stderr,"SHADOW_SELECTION attempts=%zu retry_attempts=%zu rejected=%zu repair_checked=%zu "
        "repair_changed=%zu repair_accepted=%zu exact_after_draw=%zu selected_native=%zu observed_native=%zu "
        "uncovered_native=%zu raw_chunks=%zu raw_scalars=%zu raw_delta2_upper=%.17g\n",budget.tries,
        budget.shadow_retry,budget.rejected,budget.shadow_repair_checked,budget.shadow_repair_changed,
        budget.shadow_repair_accepted,budget.shadow_exact_after_draw,budget.shadow_selected,budget.shadow_observed,
        budget.shadow_selected-budget.shadow_observed,budget.shadow_chunks,budget.shadow_chunks*4096,
        shadow_upper(budget.shadow_stage_raw2));
  }
  if (budget.preserved)
    std::fprintf(stderr, "PFPL_BUDGET_PAIR_PRESERVE windows=%zu\n", budget.preserved);
  if (budget.early_handoffs)
    std::fprintf(stderr, "PFPL_BUDGET_PIPELINE early_handoffs=%zu redundant_handoffs=%zu\n",
                 budget.early_handoffs, budget.redundant_handoffs);
  if (impl_->budget_density_reused)
    std::fprintf(stderr,"PFPL_BUDGET_DENSITY_REUSE avoided_scans=%zu\n",impl_->budget_density_reused);
  impl_->budget_density_reused = 0;
  if (budget.simple_nearest || budget.simple_shaped || budget.skipped_safe_retries)
    std::fprintf(stderr, "PFPL_BUDGET_SIMPLE_GRID nearest=%zu shaped=%zu tightened=%zu skipped_safe=%zu\n",
                 budget.simple_nearest, budget.simple_shaped, budget.simple_tightened,
                 budget.skipped_safe_retries);
  const auto& late = impl_->late_pack;
  if (late.attempts)
    std::fprintf(stderr,"PFPL_BUDGET_LATE_PACK attempts=%zu rejected_attempts=%zu emitted_windows=%zu "
                        "emitted_slots=%zu quote_ms=%.6f emit_submit_ms=%.6f\n",
                 late.attempts,late.rejected_attempts,late.emitted_windows,late.emitted_slots,
                 late.quote_ms,late.submit_ms);
  impl_->late_pack = {};
  if (impl_->fused_check_windows)
    std::fprintf(stderr, "PFPL_BUDGET_FUSED_CHECKS windows=%zu packets=%zu\n",
                 impl_->fused_check_windows, impl_->fused_check_packets);
  if (impl_->wave_quality_windows)
    std::fprintf(stderr, "PFPL_BUDGET_WAVE_QUALITY windows=%zu packets=%zu\n",
                 impl_->wave_quality_windows, impl_->wave_quality_packets);
  impl_->wave_quality_windows = impl_->wave_quality_packets = 0;
  if (impl_->batch_norm_repairs)
    std::fprintf(stderr,"PFPL_BATCH_NORM_REPAIR windows=%zu avoided_launches=%zu\n",
                 impl_->batch_norm_repairs,impl_->batch_norm_avoided);
  if (impl_->fast_label_repairs)
    std::fprintf(stderr,"PFPL_NORM_FAST_LABEL windows=%zu\n",impl_->fast_label_repairs);
  impl_->fast_label_repairs=0;
  impl_->batch_norm_repairs=impl_->batch_norm_avoided=0;
  if (impl_->worker_quality_slots)
    std::fprintf(stderr, "PFPL_WORKER_QUALITY two_slot_windows=%zu slots=%zu packets=%zu\n",
                 impl_->worker_quality_windows, impl_->worker_quality_slots, impl_->worker_quality_packets);
  impl_->worker_quality_windows = impl_->worker_quality_slots = impl_->worker_quality_packets = 0;
  impl_->fused_check_windows = impl_->fused_check_packets = 0;
  const auto& direct_input = impl_->direct_input_stats;
  if (direct_input.inspected_slots)
    std::fprintf(stderr,"PFPL_DIRECT_INPUT inspected_slots=%zu contiguous_slots=%zu direct_slots=%zu "
                        "direct_packets=%zu avoided_d2d_bytes=%llu\n",
                 direct_input.inspected_slots, direct_input.contiguous_slots, direct_input.direct_slots,
                 direct_input.direct_packets, static_cast<unsigned long long>(direct_input.avoided_bytes));
  impl_->direct_input_stats = {};
  if (budget.shifted_moments)
    std::fprintf(stderr,"COMPQSIM_DITHER_NOMINATION windows=%zu\n",budget.shifted_moments);
  impl_->budget_counters = {};

  if (a.windows)
    std::fprintf(stderr, "PFPL_ABS_FREE_GRID windows=%zu tried=%zu kept=%zu rejected_direction=%zu "
                 "rejected_shape=%zu rejected_norm=%zu rejected_both=%zu min_pitch=%.17g max_pitch=%.17g "
                 "max_trial_direction_fraction=%.17g min_trial_norm=%.17g max_trial_norm=%.17g "
                 "gain_tried=%zu gain_kept=%zu gain_ineligible=%zu ms=%.6f\n",
                 a.windows, a.tried, a.kept, a.rejected[1], a.rejected[2], a.rejected[3], a.rejected[4],
                 a.kept ? a.min_pitch : 0., a.max_pitch,
                 a.max_direction_fraction, a.min_norm, a.max_norm, a.gain_tried, a.gain_kept, a.gain_ineligible, a.ms);
  if (a.windows)
    std::fprintf(stderr, "PFPL_ABS_RATE windows=%zu probes=%zu nominated=%zu legacy_compared=%zu legacy_skipped=%zu\n",
                 a.windows, impl_->abs_rate_probes, impl_->abs_rate_nominated,
                 impl_->abs_rate_legacy_compared, impl_->abs_rate_legacy_skipped);
  if (impl_->abs_rate_batched_refits)
    std::fprintf(stderr,"PFPL_BUDGET_FAST_SCAN paired_refits=%zu saved_host_waits=%zu\n",
                 impl_->abs_rate_batched_refits,impl_->abs_rate_batched_refits);
  if (impl_->pinned_rate_downloads)
    std::fprintf(stderr,"PFPL_BUDGET_PINNED_PROBE downloads=%zu\n",impl_->pinned_rate_downloads);
  impl_->pinned_rate_downloads = 0;
  if (impl_->device_grid_windows)
    std::fprintf(stderr, "PFPL_BUDGET_DEVICE_GRID windows=%zu paired=%zu corrected=%zu saved_host_waits=%zu\n",
                 impl_->device_grid_windows, impl_->device_grid_paired, impl_->device_grid_corrected,
                 impl_->device_grid_paired + impl_->device_grid_corrected);
  impl_->device_grid_windows = impl_->device_grid_paired = impl_->device_grid_corrected = 0;
  impl_->abs_rate_batched_refits = 0;
  impl_->abs_rate_probes = impl_->abs_rate_nominated = 0;
  impl_->abs_rate_legacy_compared = impl_->abs_rate_legacy_skipped = 0;
  if (a.windows)
    std::fprintf(stderr, "PFPL_ABS_STAGE_RATE finer=%zu coarser=%zu power_refits=%zu power_kept=%zu "
                         "min_relative_offer=%.17g max_relative_offer=%.17g\n",
        impl_->abs_rate_finer, impl_->abs_rate_coarser,
        impl_->abs_rate_power_refits, impl_->abs_rate_power_kept,
        std::isfinite(impl_->abs_rate_share_min) ? impl_->abs_rate_share_min : 0.,
        impl_->abs_rate_share_max);
  impl_->abs_rate_finer = impl_->abs_rate_coarser = 0;
  impl_->abs_rate_power_refits = impl_->abs_rate_power_kept = 0;
  impl_->abs_rate_share_min = std::numeric_limits<double>::infinity();
  impl_->abs_rate_share_max = 0.;
  impl_->abs_free_stats = {};
#endif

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

void PlanarCodec::configure_unified_window_credit(long double credit, bool preserve_nomination, double direction,
                                                   long double affine_direction, long double affine_slope,
                                                   long double stage_gain_cap) {
#if COMPQSIM_HIPPFPL
  impl_->unified_window_credit = credit;
  impl_->unified_preserve_nomination = preserve_nomination;
  impl_->unified_stage_direction = direction;
  impl_->unified_affine_direction = affine_direction;
  impl_->unified_affine_slope = affine_slope;
  impl_->unified_stage_gain_cap = stage_gain_cap;
#else
  (void)credit;
  (void)preserve_nomination;
  (void)direction;
  (void)affine_direction;
  (void)affine_slope;
  (void)stage_gain_cap;
#endif
}

void PlanarCodec::configure_abs_rate_stage(double energy, std::uint64_t amplitudes) {
#if COMPQSIM_HIPPFPL
  impl_->abs_rate_stage_energy = energy;
  impl_->abs_rate_stage_amplitudes = amplitudes;
#else
  (void)energy;
  (void)amplitudes;
#endif
}

void PlanarCodec::configure_pfpl_zero_guard(double direction, double norm_lo, double norm_hi) {
#if COMPQSIM_HIPPFPL
  static const bool enabled = [] {
    const auto* value = std::getenv("COMPQSIM_PFPL_ZERO_GUARD");
    return value && std::string_view(value) == "1";
  }();
  impl_->abs_free_offer = {direction, norm_lo, norm_hi};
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
  batch += Impl::worker_quality_host_bytes(n, workspace_layout, codec, batch_width);
  if (needs_rice_readback(n, workspace_layout, codec, batch_width))
    batch += hippfpl::BatchCodecF32::estimate(hippfpl::CodecKind::kRaw, 2 * n, 1).host_workspace_bytes;
#endif
  return native_memory(codec, workspace_layout == WorkspaceLayout::kAoS ? 2 * n : n).host_workspace_bytes + batch;
}
std::uint64_t PlanarCodec::workspace_bytes() const noexcept { return impl_->total_bytes; }
std::uint64_t PlanarCodec::host_workspace_bytes() const noexcept { return impl_->host_bytes; }
std::size_t PlanarCodec::prepare_budget_encode_batch(
    const std::vector<ConstComplexView>& inputs, void (*after_submit)(void*), void* user, bool prefer_safe) {
  impl_->require_device();
#if COMPQSIM_HIPPFPL
  return impl_->prepare_budget_batch(inputs, after_submit, user, prefer_safe);
#else
  (void)inputs; (void)after_submit; (void)user; (void)prefer_safe;
  throw std::logic_error("compqsim: native compression support is disabled");
#endif
}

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


std::size_t PlanarCodec::inspect_budget_packet_bytes(const std::vector<ConstComplexView>& inputs,
                                                     std::vector<std::size_t>& sizes) {
#if COMPQSIM_HIPPFPL
  auto& p=*impl_;
  if (inputs.empty() || inputs.size()!=p.prepared_count || p.current_prepared || p.next_prepared ||
      p.layout!=PayloadLayout::kAoS || !p.uses_pfpl_preview() || !p.batch_width)
    throw std::logic_error("compqsim: invalid prepared PFPL byte quote");
  if (!p.prepared[0].has_scan) {
    // The exact terminal path exits before its scan. Obtain actual Zero
    // flags without generating a new packet or interpreting empty flags.
    with_batch_width(inputs.size(), [&](auto shape) {
      p.scan_encode_batch<decltype(shape)::value>(inputs,1.f,p.batch_slots[0]->inputs,
                                                  true,false,false,false);
    });
  }
  sizes.resize(inputs.size());
  std::size_t sum=0;
  using communication::kEnvelopePrefixSize;
  const auto raw=p.n*sizeof(float2);
  for (std::size_t i=0; i<inputs.size(); ++i) {
    const auto& block=p.prepared[i];
    if (!block.has_scan) throw std::logic_error("compqsim: missing PFPL byte quote scan");
    std::size_t payload=0;
    if (block.scan.flags[2] || block.scan.flags[3]) {
      payload=raw;
      float eb=0.f;
      const int index=block.packet_index[0];
      if (index>=0 && !block.scan.flags[0] && !block.scan.flags[1] && !block.scan.value[7] &&
          !block.direct_force_raw && !block.plane_checks[0].invalid_header &&
          normalize_bound(block.bound,eb) && geometry_supported(p.codec,p.native_values)) {
        const auto& slot=*p.batch_slots[i/blocks_per_slot(p.batch_width)];
        const auto length=slot.lengths[index]+compression::kInterleavedParamsBytes;
        if (length<raw) {
          if (!block.quality_ready || !block.abs_free)
            throw std::logic_error("compqsim: PFPL byte quote requires certified preview");
          if (!p.unpack_quality(block.quality,nullptr).moments.nonfinite) payload=length;
        }
      }
    }
    sizes[i]=payload+kEnvelopePrefixSize;
    sum+=sizes[i];
  }
  return sum;
#else
  (void)inputs; (void)sizes;
  throw std::logic_error("compqsim: native compression support is disabled");
#endif
}

void PlanarCodec::configure_live_quote_screen(std::size_t real_bytes, bool allow_early) {
#if COMPQSIM_HIPPFPL
  static const auto early_mode=[] {
    const auto* value=std::getenv("COMPQSIM_PFPL_BUDGET_FAST_LIVE_GATE");
    if (value && std::string_view(value)=="1") return 1u;
    if (value && std::string_view(value)=="audit") return 2u;
    return 0u;
  }();
  impl_->live_quote_screen_limit=real_bytes;
  impl_->live_quote_screen_skipped=false;
  impl_->early_live_quote_mode=real_bytes && allow_early ? early_mode : 0u;
  impl_->early_live_quote_candidate=false;
#else
  (void)real_bytes;
  (void)allow_early;
#endif
}

bool PlanarCodec::live_quote_early_candidate() const {
#if COMPQSIM_HIPPFPL
  return impl_->early_live_quote_candidate;
#else
  return false;
#endif
}

bool PlanarCodec::live_quote_screen_skipped() const {
#if COMPQSIM_HIPPFPL
  return impl_->live_quote_screen_skipped;
#else
  return false;
#endif
}

void PlanarCodec::discard_budget_packet() {
#if COMPQSIM_HIPPFPL
  auto& p=*impl_;
  if (p.current_prepared || p.next_prepared)
    throw std::logic_error("compqsim: cannot discard a partially consumed PFPL quote");
  p.next_prepared=p.prepared_count;
  p.check_budget_output=false;
  p.budget_actual={};
#endif
}

PlanarEncodeResult PlanarCodec::encode_prepared(std::size_t index,
    std::optional<compression::unified_window::Moments>* final_moments) {
  if (final_moments) final_moments->reset();
  auto& p = *impl_;
  if (p.current_prepared || index != p.next_prepared || index >= p.prepared_count)
    throw std::logic_error("compqsim: invalid prepared block order");
  auto& block = p.prepared[index];
#if COMPQSIM_HIPPFPL
  if (index == 0 && p.check_budget_output) p.materialize_late_pack();
#endif
  ++p.next_prepared;
  p.current_prepared = &block;
  struct ResetPrepared {
    PreparedBlock*& pointer;
    ~ResetPrepared() { pointer = nullptr; }
  } reset{p.current_prepared};
  auto result = encode(block.input, block.bound);
#if COMPQSIM_HIPPFPL


  if (shadow_selection_enabled() && final_proof_use_stock) {
    final_proof_use_stock=false;
    const auto& y=result.quality.moments;
    std::fprintf(stderr,"PROOF_STOCK stage=%zu trial=%u block=%llu ordinal=%zu try=%u repaired=%d "
        "half=%.17g kind=%s n=%.17g q=%.17g e=%.17g\n",final_proof_stage,final_proof_attempt,
        static_cast<unsigned long long>(final_proof_id(block.input.aos)),p.shadow_ordinal,p.shadow_attempts,
        int(p.shadow_attempts==1 && p.shadow_first_repair_accepted),double(block.bound),
        result.meta.codec.c_str(),y.n,y.o,y.e);
  }
  if (shadow_selection_enabled() && p.shadow_ordinal) {
    if (result.meta.codec==compression::kCodecPFPLRaw) {
      ++p.shadow_native;
      const bool repaired=p.shadow_attempts==1 && p.shadow_first_repair_accepted;
      const auto& check=repaired ? p.shadow_before_repair[index] : block.plane_checks[0];
      const double original_half=repaired ? p.shadow_old_half : double(block.bound);
      const auto* params=std::get_if<compression::InterleavedParams>(&result.meta.params);
      if (p.shadow_attempts==1 && params && check.shadow_observed && check.shadow_half==original_half) {
        ++p.shadow_observed;
        p.shadow_raw+=check.shadow_chunks;
        if (check.shadow_raw2!=0.)
          p.shadow_window_raw2=std::nextafter(p.shadow_window_raw2+check.shadow_raw2,
                                               std::numeric_limits<long double>::infinity());
      }
    } else if (result.meta.codec==compression::kCodecZero) ++p.shadow_zeros;
    else if (result.meta.codec==compression::kCodecRaw) ++p.shadow_raw_blocks;
    if (p.next_prepared==p.prepared_count) {
      auto& c=p.budget_counters;
      c.shadow_selected+=p.shadow_native;
      c.shadow_observed+=p.shadow_observed;
      c.shadow_chunks+=p.shadow_raw;
      if (p.shadow_window_raw2!=0.L)
        c.shadow_stage_raw2=std::nextafter(c.shadow_stage_raw2+p.shadow_window_raw2,
                                           std::numeric_limits<long double>::infinity());
      std::fprintf(stderr,"SHADOW_SELECTED ordinal=%zu blocks=%zu selected_native=%zu observed_native=%zu "
          "uncovered_native=%zu raw_chunks=%zu raw_scalars=%zu raw_delta2_upper=%.17g "
          "raw_blocks=%zu zero_blocks=%zu\n",p.shadow_ordinal,p.prepared_count,p.shadow_native,
          p.shadow_observed,p.shadow_native-p.shadow_observed,p.shadow_raw,p.shadow_raw*4096,
          shadow_upper(p.shadow_window_raw2),p.shadow_raw_blocks,p.shadow_zeros);
    }
  }

  if (p.check_budget_output) {
    auto& actual = p.budget_actual;
    actual.add(result.quality.moments);
    if (p.next_prepared == p.prepared_count) {
      constexpr long double roundoff = 2.e-10L;
      if (!(actual.n > 0. && actual.q > 0.) ||
          !(compression::unified_window::mode()==compression::unified_window::Mode::off
              ? actual.error <= p.abs_rate_window_direction * actual.q * (1. + roundoff)
              : p.unified_allows(actual.n,actual.q,actual.error)) ||
          (!compression::unified_window::stage_gain_requested() &&
           !(actual.q >= p.abs_free_offer[1] * actual.n * (1. - roundoff) &&
             actual.q <= p.abs_free_offer[2] * actual.n * (1. + roundoff))))
        throw std::logic_error("compqsim: budget-only writeback disagrees with certified preview");
      ++p.budget_counters.consumed;
      p.check_budget_output = false;
      if (final_moments) *final_moments = actual;
    }
  }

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

    static const bool fast_reload=[] {
      const auto* value=std::getenv("COMPQSIM_PFPL_BUDGET_FAST_RELOAD");
      return value && std::string_view(value)=="1";
    }();
    static const bool profile_reload=[] {
      const auto* value=std::getenv("COMPQSIM_PFPL_BUDGET_RELOAD_PROFILE");
      return value && std::string_view(value)=="1";
    }();
    const bool b16_aos=p.codec==compression::kCodecPFPLRaw && p.n==(1u<<16) &&
                       p.layout==PayloadLayout::kAoS && p.workspace_layout==WorkspaceLayout::kAoS;
    const bool fast=b16_aos && fast_reload;
    const bool profile=b16_aos && profile_reload;
    std::array<std::array<float, Width>, kWorkerSlots> required_bounds{};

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
        if (fast) required_bounds[slot_index][index]=effective;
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
    std::size_t streams = 0, active_workers = 0;
    for (std::size_t i = 0; i < kWorkerSlots; ++i) {
      if (!counts[i] || (pfpl && counts[i] == 1)) continue;
      streams += counts[i];
      ++active_workers;
      auto& slot = *p.batch_slots[i];
      // The inactive encoder input staging doubles as the per-packet guard
      // output. The outer checks run before the native parser sees the packet.
      auto* guard = static_cast<unsigned*>(slot.inputs.data);
      checked(hipStreamWaitEvent(slot.worker.handle, p.reload_ready.event, 0),
              "order native reload gather after producer");
      hipLaunchKernelGGL((gather_native_reload<Width>), dim3(counts[i], 4), dim3(kThreads),
                         0, slot.worker.handle, batches[i],
                         static_cast<unsigned char*>(slot.packets.data),
                         slot.requirements.packet_stride, p.native_values, !pfpl, fast ? nullptr : guard);
      checked(hipGetLastError(), "native reload gather/guard launch");
      if (fast) {
        slot.codec.submit_decompression_with_bounds(slot.packets.data, slot.lengths.data(),
            static_cast<float*>(slot.decoded.data), counts[i], required_bounds[i].data());
      } else {
        checked(hipMemcpyAsync(invalid[i].data(), guard, counts[i] * sizeof(unsigned),
                               hipMemcpyDeviceToHost, slot.worker.handle), "read native reload guards");
      }
    }

    const auto submit_guards=[&](std::size_t i) {
      auto& slot=*p.batch_slots[i];
      auto* guard=static_cast<unsigned*>(slot.inputs.data);
      hipLaunchKernelGGL((gather_native_reload<Width>), dim3(counts[i]), dim3(kThreads),
                         0, slot.worker.handle, batches[i], nullptr, std::size_t(0),
                         p.native_values, false, guard);
      checked(hipGetLastError(), "native reload failure guard launch");
      checked(hipMemcpyAsync(invalid[i].data(), guard, counts[i]*sizeof(unsigned),
                             hipMemcpyDeviceToHost, slot.worker.handle), "read native reload failure guards");
    };
    const auto finish_guards=[&](std::size_t i) {
      const auto started=profile ? Clock::now() : Clock::time_point{};
      checked(hipStreamSynchronize(p.batch_slots[i]->worker.handle), "finish native reload guard");
      if (profile) p.reload_measurements.guard_ms+=elapsed_ms(started);
      for (std::size_t packet=0; packet<counts[i]; ++packet)
        if (invalid[i][packet])
          throw std::invalid_argument("compqsim: invalid native plane header or extent");
    };
    if (!fast)
      for (std::size_t i=0; i<kWorkerSlots; ++i) {
        if (!counts[i] || (pfpl && counts[i]==1)) continue;
        auto& slot=*p.batch_slots[i];
        finish_guards(i);
        slot.codec.submit_decompression(slot.packets.data, slot.lengths.data(),
            static_cast<float*>(slot.decoded.data), counts[i]);
      }

    // The bounded native parser checks these same PFPL header fields and
    // exact FP32 bounds before the device decoder may write its scratch.
    // Keep the legacy error distinction by replaying only the outer guard
    // on a failure, before any output is scattered to the workspace.
    std::array<std::array<int, Width>, kWorkerSlots> decode_statuses{};
    bool decode_failed=false;
    const auto decode_wait=profile ? Clock::now() : Clock::time_point{};
    for (std::size_t i=0; i<kWorkerSlots; ++i) {
      if (!counts[i] || (pfpl && counts[i]==1)) continue;
      auto& codec=p.batch_slots[i]->codec;
      if (!fast) {
        codec.finish_decompression();
        continue;
      }
      codec.finish_decompression(decode_statuses[i].data());
      for (std::size_t packet=0; packet<counts[i]; ++packet)
        decode_failed |= decode_statuses[i][packet]!=0;
    }
    if (profile) p.reload_measurements.finish_ms+=elapsed_ms(decode_wait);
    if (decode_failed) {
      for (std::size_t i=0; i<kWorkerSlots; ++i)
        if (counts[i]>1) submit_guards(i);
      for (std::size_t i=0; i<kWorkerSlots; ++i)
        if (counts[i]>1) finish_guards(i);
      for (std::size_t i=0; i<kWorkerSlots; ++i)
        for (std::size_t packet=0; packet<counts[i]; ++packet)
          if (decode_statuses[i][packet])
            throw std::runtime_error("Invalid PFPL batch packet at slot " + std::to_string(packet));
    }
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
    const auto scatter_wait=profile ? Clock::now() : Clock::time_point{};
    checked(hipStreamSynchronize(p.stream), "finish native reload scatter");
    if (profile) p.reload_measurements.scatter_ms+=elapsed_ms(scatter_wait);
    if ((fast || profile) && streams) {
      auto& metrics=p.reload_measurements;
      ++metrics.batches;
      metrics.workers+=active_workers;
      metrics.blocks+=streams;
      metrics.fast_batches+=fast;
      metrics.fast_workers+=fast ? active_workers : 0;
    }
    drain.complete = true;
    return streams;
  };
  if (items.size() >= 2 && width) return with_batch_width(width, decode_batch);
#endif
  for (const auto& item : items) decode(*item.meta, item.device_payload, item.output);
  return 0;
}

}  // namespace compqsim::backend::hip
