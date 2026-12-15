#include "compression/fidelity_policy.hpp"
#include "compression/unified_window_budget.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "compression/native_packet.hpp"
#include "communication/wire_format.hpp"
#include "backend/hip/codec/planar_bound.hpp"
#include "backend/hip/codec/planar_device_buffer.hpp"
#include "backend/hip/codec/planar_native_batch.hpp"
#include "backend/hip/codec/planar_native_reload.hpp"
#include "backend/hip/codec/planar_reduction.hpp"
#include "backend/hip/codec/planar_quality.hpp"
#include "backend/hip/codec/planar_selection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>
#include <utility>

#include "backend/hip/codec/engine/batch_codec.hpp"
#include "backend/hip/codec/engine/dither_grid.hpp"
#include "backend/hip/codec/engine/rate_probe.hpp"

namespace compqsim::backend::hip {

namespace {
struct FinalProofInput { const void* pointer; std::uint64_t id; };
thread_local std::array<FinalProofInput, PlanarCodec::kNativeBatchBlocks> final_proof_inputs{};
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
using compression::shadow_debit_enabled;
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
template<WorkspaceLayout InputLayout>
__global__ void scan_components(ConstComplexView input, std::size_t n, Reduction* partial) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  const std::size_t step = std::size_t(gridDim.x) * kThreads;
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += step) {
    const auto v = load<InputLayout>(input, i);
    const unsigned x = __float_as_uint(v.x), y = __float_as_uint(v.y);
    local.flags[0] += !isfinite(v.x);
    local.flags[1] += !isfinite(v.y);
    local.flags[2] += x != 0;
    local.flags[3] += y != 0;
    local.value[0] += double(v.x) * v.x + double(v.y) * v.y;
    local.value[1] += unsigned((x & 0x7fffffffu) != 0) + unsigned((y & 0x7fffffffu) != 0);
  }
  finish_partial(local, shared, partial);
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

__global__ void validate_native_packet(const unsigned char* packet, std::size_t stored,
                                       std::size_t n, double eb, Reduction* result) {
  Reduction out{};
  out.flags[0] = !valid_native_packet(packet, stored, n, eb);
  *result = out;
}

template<std::size_t Width>
struct EncodeScanViews {
  ConstComplexView inputs[Width];
};

// A partial tile covers at most 2048 amplitudes, so each packed 16-bit count
// stays below 65536. The loop handles every legal block width, not only b=16.
template<std::size_t Width, WorkspaceLayout InputLayout>
__global__ void scan_encode_batch_kernel(EncodeScanViews<Width> views, std::size_t n,
                                        Reduction* partial) {
  static_assert(kThreads == 256);
  const unsigned tid = threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * kThreads;
  const auto input = views.inputs[blockIdx.y];
  double energy = 0.;
  unsigned invalid = 0, nonzero = 0, support = 0;
  // Packet flags preserve the sign of zero; density ignores it.
  for (std::size_t i = std::size_t(blockIdx.x) * kThreads + tid; i < n; i += stride) {
    const auto v = load<InputLayout>(input, i);
    const unsigned x = __float_as_uint(v.x), y = __float_as_uint(v.y);
    nonzero += unsigned(x != 0) | (unsigned(y != 0) << 16);
    invalid += unsigned(!isfinite(v.x)) | (unsigned(!isfinite(v.y)) << 16);
    support += unsigned((x & 0x7fffffffu) != 0) + unsigned((y & 0x7fffffffu) != 0);
    const double re = v.x, im = v.y;
    energy += re * re;
    energy += im * im;
  }
  __shared__ double sum[kThreads];
  __shared__ unsigned flags[3][kThreads];
  #pragma unroll
  for (unsigned d = 128; d >= kQualityWidth; d >>= 1) {
    if (tid >= d && tid < 2 * d) {
      sum[tid] = energy;
      flags[0][tid] = invalid;
      flags[1][tid] = nonzero;
      flags[2][tid] = support;
    }
    __syncthreads();
    if (tid < d) {
      energy += sum[tid + d];
      invalid += flags[0][tid + d];
      nonzero += flags[1][tid + d];
      support += flags[2][tid + d];
    }
  }
  if (tid < kQualityWidth) {
    #pragma unroll
    for (int d = kQualityWidth / 2; d; d >>= 1) {
      energy += __shfl_down(energy, d, kQualityWidth);
      invalid += __shfl_down(invalid, d, kQualityWidth);
      nonzero += __shfl_down(nonzero, d, kQualityWidth);
      support += __shfl_down(support, d, kQualityWidth);
    }
    if (!tid) {
      Reduction result{};
      result.value[0] = energy;
      result.value[1] = support;
      result.flags[0] = invalid & 65535u;
      result.flags[1] = invalid >> 16;
      result.flags[2] = nonzero & 65535u;
      result.flags[3] = nonzero >> 16;
      partial[blockIdx.y * gridDim.x + blockIdx.x] = result;
    }
  }
}

// Reduce one row of `blocks` partials per blockIdx.x into out[blockIdx.x].
__global__ void reduce_batch_rows(const Reduction* partial, unsigned blocks, Reduction* out) {
  __shared__ Reduction shared[kThreads];
  Reduction local{};
  const Reduction* row = partial + std::size_t(blockIdx.x) * blocks;
  for (unsigned i = threadIdx.x; i < blocks; i += kThreads) combine(local, row[i]);
  finish_partial(local, shared, out);
}

struct NativeQualityView {
  ConstComplexView original;
  const float2* reconstructed;
};
template<std::size_t Width>
struct NativeQualityViews {
  NativeQualityView blocks[Width]{};
};

template <WorkspaceLayout InputLayout>
__global__ void chunk_moments(ConstComplexView input, const float2* reconstructed,
                              std::size_t n, Reduction* partial) {
  moments_partial<InputLayout, false>(input, reconstructed, n, partial);
}

template <WorkspaceLayout InputLayout>
__global__ void chunk_residuals(ConstComplexView input, const float2* reconstructed,
                                std::size_t n, QualityReduction quality, Reduction* partial) {
  residuals_partial_value<InputLayout>(input, reconstructed, n, quality, partial);
}

template <std::size_t Width, WorkspaceLayout InputLayout>
__global__ void moments_native_batch(NativeQualityViews<Width> views, std::size_t n, Reduction* partial) {
  const auto view = views.blocks[blockIdx.y];
  moments_partial<InputLayout, false>(
      view.original, view.reconstructed, n, partial + std::size_t(blockIdx.y) * gridDim.x);
  return;
}

template <std::size_t Width, WorkspaceLayout InputLayout>
__global__ void residuals_native_batch(NativeQualityViews<Width> views, std::size_t n,
                                       Reduction* partial, const QualityReduction* quality) {
  const auto view = views.blocks[blockIdx.y];
  residuals_partial<InputLayout>(
      view.original, view.reconstructed, n, partial + std::size_t(blockIdx.y) * gridDim.x,
      quality + blockIdx.y);
  return;
}

struct NativePreparedInput {
  const unsigned char* packet;
  const float* original;
  std::size_t bytes;
  double bound;
};
template<std::size_t Width>
struct NativePreparedInputs {
  NativePreparedInput packets[Width]{};
};

__device__ double shadow_exact_fp32(unsigned b) {
  const auto exponent=(b>>23)&255u, fraction=b&0x7fffffu;
  if (exponent==255) return INFINITY;
  const double m=double(exponent ? (0x800000u|fraction) : fraction);
  const double value=ldexp(m,exponent ? int(exponent)-150 : -149);
  return (b>>31) ? -value : value;
}
template<std::size_t Width>
__global__ void validate_prepared_native(NativePreparedInputs<Width> inputs, std::size_t values,
                                        Reduction* out) {
  const auto input = inputs.packets[blockIdx.y];
  // One wave per packet only in the probe build with the observer enabled.
  // The existing quality readback carries flags[2:4] and value[6:8].
  __shared__ int shadow_valid;
  if (!threadIdx.x)
    shadow_valid=valid_native_packet(input.packet,input.bytes,values,input.bound);
  __syncthreads();
  Reduction result{};
  result.flags[1]=!shadow_valid;
  if (blockDim.x==64 && shadow_valid && values==131072 && input.original &&
      (compression::native_packet_le(input.packet,4)&0x80000000u)) {
    constexpr unsigned chunk_values=4096, chunks=32;
    const auto grid=native_codec::detail::dgrid_read(input.packet);
    const float half=__uint_as_float(unsigned(compression::native_packet_le(input.packet+8,4)));
    const float step=2.f*half;
    unsigned raw=0;
    double total=0.;
    for (unsigned c=0;c<chunks;++c) {
      if (compression::native_packet_le(input.packet+16+2*c,2)!=16384u) continue;
      ++raw;
      for (unsigned j=c*chunk_values+threadIdx.x;j<(c+1)*chunk_values;j+=64) {
        const float x=input.original[j];
        const auto word=native_codec::detail::dgrid_word(x,step,grid,j);
        const float q=native_codec::detail::dgrid_value(word,step,grid,j);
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


struct PreparedPacketCheck {
  bool invalid_header = false;
  bool shadow_observed = false;
  unsigned shadow_chunks = 0;
  double shadow_half = 0., shadow_raw2 = 0.;
};

PreparedPacketCheck unpack_prepared_check(const Reduction& measured) {
  return {bool(measured.flags[1]), bool(measured.flags[2]), unsigned(measured.flags[3]),
          measured.value[6], shadow_upper(measured.value[7])};
}

struct PreparedBlock {
  ConstComplexView input{};
  Reduction scan{};
  QualityReduction quality{};
  int packet_index = -1;
  PreparedPacketCheck packet_check{};
  bool has_scan = false;
  bool quality_ready = false;
  double bound = 0.;
  bool multichunk_native = false;
  std::uint32_t multichunk_length = 0;
  float multichunk_bound = 0.f;
  double scan_ms = 0.0, encode_ms = 0.0, decode_ms = 0.0, quality_ms = 0.0;
};

}  // namespace

struct PlanarCodec::Impl {
  std::string codec;
  std::size_t n;
  std::size_t chunk_amplitudes;
  std::uint32_t chunk_count;
  bool multichunk;
  WorkspaceLayout workspace_layout;
  std::size_t native_values;
  const std::size_t batch_width;
  hipStream_t stream;
  int device = 0;
  unsigned blocks;
  std::uint64_t total_bytes = 0, host_bytes = 0;
  DeviceBuffer trial[2], packets[2], concat, reduction;
  DeviceBuffer chunk_buffer, chunk_decoded, generic_payload, batch_scratch;
  std::array<PreparedBlock, PlanarCodec::kNativeBatchBlocks> prepared;
  std::size_t prepared_count = 0, next_prepared = 0;
  struct ReloadMeasurements {
    std::size_t batches=0, workers=0, blocks=0;
  } reload_measurements;
  PreparedBlock* current_prepared = nullptr;
  std::unique_ptr<native_codec::BatchCodecF32> scalar;
  NativeProducerFence reload_ready, encode_ready;
  std::array<std::unique_ptr<NativeBatchSlot>, kWorkerSlots> batch_slots;
  std::size_t validation_previews = 0, preview_raw_fallbacks = 0;
  PlanarWindowBudget window_budget;
  double offered_direction = 0.;
  long double unified_window_budget = 0.;

  bool unified_allows(long double n, long double q, long double error) const {
    namespace uw = compression::unified_window;
    return uw::guarded_proposal_accepts({n,q,error},window_budget.affine_direction,window_budget.affine_slope,
        window_budget.norm_lo,window_budget.norm_hi,window_budget.credit,window_budget.stage_gain_cap,
        nullptr, window_budget.bound);
  }
  float credit_safe_half = 0.f;
  Impl(const std::string& name, std::size_t count, hipStream_t producing_stream,
       WorkspaceLayout working_layout, std::size_t width)
      : codec(name), n(count),
        chunk_amplitudes(std::min(count, std::size_t{1u << 16})),
        chunk_count(compression::native_chunk_count(static_cast<std::uint32_t>(count))),
        multichunk(chunk_count > 1), workspace_layout(working_layout),
        native_values(2 * chunk_amplitudes), batch_width(width), stream(producing_stream),
        blocks(partial_count(chunk_amplitudes)) {
    const auto expected = PlanarCodec::estimate_device_bytes(n, workspace_layout, codec, width);
    checked(hipGetDevice(&device), "get device");
    trial[0].allocate(std::uint64_t(chunk_amplitudes) * sizeof(float2));
    if (workspace_layout == WorkspaceLayout::kSoA)
      concat.allocate(std::uint64_t(n) * sizeof(float2));
    reduction.allocate(reduction_bytes(blocks));
    const auto requirements = native_memory(native_values);
    const auto capacity = requirements.packet_bytes;
    host_bytes = requirements.host_workspace_bytes;
    packets[0].allocate(capacity);
    if (capacity)
      scalar = std::make_unique<native_codec::BatchCodecF32>(native_values, 1, stream);
    if (multichunk) {
      // Per-chunk AoS staging and decoded reconstruction scratch.
      chunk_buffer.allocate(std::uint64_t(native_values) * sizeof(float));
      chunk_decoded.allocate(std::uint64_t(native_values) * sizeof(float));
      // A whole-block persisted native payload is strictly smaller than Raw.
      generic_payload.allocate(std::uint64_t(n) * sizeof(float2));
    }
    total_bytes = trial[0].bytes + trial[1].bytes + concat.bytes + reduction.bytes +
                  packets[0].bytes + packets[1].bytes +
                  chunk_buffer.bytes + chunk_decoded.bytes + generic_payload.bytes +
                  (scalar ? scalar->memory_requirements().workspace_bytes : 0);
    if (batch_width) {
      checked(hipEventCreateWithFlags(&reload_ready.event, hipEventDisableTiming),
              "allocate native batch producer fence");
      if (!multichunk)
        checked(hipEventCreateWithFlags(&encode_ready.event, hipEventDisableTiming),
                "allocate native encode producer fence");
      batch_scratch.allocate(batch_scratch_bytes(blocks));
      total_bytes += batch_scratch.bytes;
      for (auto& slot : batch_slots) {
        slot = std::make_unique<NativeBatchSlot>(native_values,
                                                packets_per_slot(workspace_layout, batch_width));
        total_bytes += slot->device_bytes();
        host_bytes += slot->requirements.host_workspace_bytes;
      }
    }
    if (total_bytes != expected) throw std::runtime_error("compqsim: native workspace estimate mismatch");
  }
  ~Impl() {
    // Context owners keep the construction device selected through destruction.
    static_cast<void>(hipStreamSynchronize(stream));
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
  static BlockQuality unpack_quality(const QualityReduction& measured) {
    BlockQuality q;
    const auto& sums = measured.sums;
    const auto& tail = measured.tail;
    q.projection = {measured.projection[0], measured.projection[1]};
    q.moments = {sums.value[0], sums.value[1], sums.value[2], sums.value[3],
                 sums.value[4], sums.flags[0]};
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
  BlockQuality exact_quality(ConstComplexView input) {
    hipLaunchKernelGGL((exact_moments<InputLayout>), dim3(blocks), dim3(kThreads), 0, stream,
                       input, n, partial());
    auto* device_quality = reinterpret_cast<QualityReduction*>(reduced());
    checked(hipGetLastError(), "moments partial launch");
    hipLaunchKernelGGL(reduce_quality_moments, dim3(1), dim3(kThreads), 0, stream,
                       partial(), blocks, device_quality);
    checked(hipGetLastError(), "moments projection reduction launch");
    // The exact reconstruction has a zero residual and residual overlap.
    QualityReduction measured{};
    checked(hipMemcpyAsync(&measured, device_quality, kExactQualityBytes, hipMemcpyDeviceToHost, stream),
            "read exact quality moments");
    checked(hipStreamSynchronize(stream), "finish exact quality");
    return unpack_quality(measured);
  }

  BlockQuality exact_quality(ConstComplexView input) {
    if (workspace_layout == WorkspaceLayout::kSoA)
      return exact_quality<WorkspaceLayout::kSoA>(input);
    return exact_quality<WorkspaceLayout::kAoS>(input);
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

  template<std::size_t Width>
  double scan_encode_batch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch) {
    if (inputs.size() > Width)
      throw std::logic_error("compqsim: encode scan exceeds descriptor capacity");
    const auto start = Clock::now();
    EncodeScanViews<Width> views{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto input = inputs[i];
      const bool valid = workspace_layout == WorkspaceLayout::kSoA
          ? input.real && input.imaginary : input.aos != nullptr;
      if (!valid)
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
    if (workspace_layout == WorkspaceLayout::kSoA)
      hipLaunchKernelGGL((scan_encode_batch_kernel<Width, WorkspaceLayout::kSoA>), scan_grid,
                         dim3(kThreads), 0, stream, views, n, partial);
    else
      hipLaunchKernelGGL((scan_encode_batch_kernel<Width, WorkspaceLayout::kAoS>), scan_grid,
                         dim3(kThreads), 0, stream, views, n, partial);
    checked(hipGetLastError(), "batch encode scan launch");
    hipLaunchKernelGGL(reduce_batch_rows, dim3(count), dim3(kThreads), 0,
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
    const double elapsed = elapsed_ms(start);
    for (std::size_t i = 0; i < inputs.size(); ++i)
      prepared[i].scan_ms = elapsed / inputs.size();
    return elapsed;
  }


  template<std::size_t Width>
  struct PreparedHeaderBatch {
    NativePreparedInputs<Width> inputs;
    std::array<PreparedPacketCheck*, Width> checks{};
    std::size_t count = 0;
  };

  std::size_t fused_check_windows = 0, fused_check_packets = 0;

  static bool fused_checks_enabled() {
    static const bool enabled = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_FUSED_CHECKS");
      return !value || value[0] == '1';
    }();
    return enabled;
  }

  template<std::size_t Width>
  void collect_prepared_native_checks(double bound, std::size_t streams,
                                      PreparedHeaderBatch<Width>& batch) {
    auto& inputs = batch.inputs;
    auto& checks = batch.checks;
    auto& count = batch.count;
    std::size_t submitted = 0;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto index = block.packet_index;
      if (index < 0) continue;
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      if (std::size_t(index) >= slot.count)
        throw std::logic_error("compqsim: native prepared index exceeds submitted packet count");
      ++submitted;
      const auto bytes = slot.lengths[index];
      if (!bytes) {
        block.packet_check.invalid_header = true;
        continue;
      }
      if (count >= checks.size() || bytes > slot.requirements.packet_stride)
        throw std::logic_error("compqsim: invalid prepared native validation extent");
      inputs.packets[count] =
          {slot.packet(index), reinterpret_cast<const float*>(block.input.aos), bytes, bound};
      checks[count++] = &block.packet_check;
    }
    if (submitted != streams)
      throw std::logic_error("compqsim: prepared native validation stream count changed");
  }

  template<std::size_t Width>
  void check_prepared_native(double bound, std::size_t streams) {
    PreparedHeaderBatch<Width> batch;
    collect_prepared_native_checks(bound, streams, batch);
    const auto& inputs = batch.inputs;
    const auto& checks = batch.checks;
    const auto count = batch.count;
    if (!count) return;
    auto& scratch = batch_scratch;
    if (count * sizeof(Reduction) > scratch.bytes)
      throw std::logic_error("compqsim: native validation scratch exceeds batch allocation");
    auto* reduced = static_cast<Reduction*>(scratch.data);
    hipLaunchKernelGGL((validate_prepared_native<Width>), dim3(1, count),
                       dim3(shadow_debit_enabled() ? 64 : 1),
                       0, stream, inputs, native_values, reduced);
    checked(hipGetLastError(), "prepared native validation final launch");
    std::array<Reduction, Width> measured{};
    checked(hipMemcpyAsync(measured.data(), reduced, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read prepared native checks");
    checked(hipStreamSynchronize(stream), "finish prepared native checks");
    for (std::size_t i = 0; i < count; ++i)
      *checks[i] = unpack_prepared_check(measured[i]);
  }

  template<std::size_t Width>
  void measure_prepared_quality(const PreparedHeaderBatch<Width>* native_headers = nullptr) {
    const auto started = Clock::now();
    NativeQualityViews<Width> views;
    std::array<PreparedBlock*, Width> measured_blocks{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto index = block.packet_index;
      if (index < 0 || block.packet_check.invalid_header) continue;
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      views.blocks[count] = {block.input, reinterpret_cast<const float2*>(slot.decoded_plane(index))};
      measured_blocks[count++] = &block;
    }
    if (native_headers && native_headers->count != count)
      throw std::logic_error("compqsim: fused native header and AoS quality candidates differ");
    if (!count) return;

    // The prepared packet and true decoded data are separate allocations. A
    // dedicated scratch block holds all per-block partials and quality rows.
    auto& scratch = batch_scratch;
    const auto partial_count = count * blocks;
    const auto header_bytes = native_headers ? count * sizeof(Reduction) : 0;
    const auto required = partial_count * sizeof(Reduction) + 2 * count * sizeof(Reduction) +
        count * sizeof(QualityReduction) + header_bytes;
    if (required > scratch.bytes)
      throw std::logic_error("compqsim: native quality scratch exceeds batch allocation");
    static_assert(alignof(QualityReduction) >= alignof(Reduction));
    auto* partial = static_cast<Reduction*>(scratch.data);
    auto* rows = partial + partial_count;
    auto* quality = reinterpret_cast<QualityReduction*>(rows + count);
    auto* headers = reinterpret_cast<Reduction*>(quality + count);
    if (native_headers) {
      hipLaunchKernelGGL((validate_prepared_native<Width>), dim3(1, count), dim3(shadow_debit_enabled()?64:1),
                         0, stream, native_headers->inputs, native_values, headers);
      checked(hipGetLastError(), "fused prepared native header launch");
    }

    const dim3 per_block(blocks, count);
    if (workspace_layout == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL((moments_native_batch<Width, WorkspaceLayout::kSoA>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
      checked(hipGetLastError(), "native batch quality moments launch");
    } else {
      hipLaunchKernelGGL((moments_native_batch<Width, WorkspaceLayout::kAoS>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
      checked(hipGetLastError(), "native batch quality moments launch");
    }
    hipLaunchKernelGGL(reduce_batch_rows, dim3(count), dim3(kThreads), 0,
                       stream, partial, blocks, rows);
    checked(hipGetLastError(), "native batch quality moments reduction launch");
    std::array<Reduction, Width> moment_rows{};
    checked(hipMemcpyAsync(moment_rows.data(), rows, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read native batch quality moments");
    checked(hipStreamSynchronize(stream), "finish native batch quality moments");

    std::array<QualityReduction, Width> projected{};
    for (std::size_t i = 0; i < count; ++i) {
      projected[i].sums = moment_rows[i];
      const auto& sums = moment_rows[i];
      const bool valid = !sums.flags[0] && sums.value[0] > 0.0;
      projected[i].projection[0] = valid ? sums.value[2] / sums.value[0] : 0.0;
      projected[i].projection[1] = valid ? sums.value[3] / sums.value[0] : 0.0;
    }
    if constexpr (Width > 0) {
      checked(hipMemcpyAsync(quality, projected.data(), count * sizeof(QualityReduction),
                             hipMemcpyHostToDevice, stream), "upload native batch quality projections");
      checked(hipGetLastError(), "upload native batch quality projections launch");
    }
    if (workspace_layout == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL((residuals_native_batch<Width, WorkspaceLayout::kSoA>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
      checked(hipGetLastError(), "native batch quality residuals launch");
    } else {
      hipLaunchKernelGGL((residuals_native_batch<Width, WorkspaceLayout::kAoS>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
      checked(hipGetLastError(), "native batch quality residuals launch");
    }
    hipLaunchKernelGGL(reduce_batch_rows, dim3(count), dim3(kThreads), 0,
                       stream, partial, blocks, rows);
    checked(hipGetLastError(), "native batch quality residuals reduction launch");
    std::array<Reduction, Width> tail_rows{};
    checked(hipMemcpyAsync(tail_rows.data(), rows, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read native batch quality residuals");
    checked(hipStreamSynchronize(stream), "finish native batch quality residuals");
    if (native_headers) {
      std::array<Reduction, Width> measured_headers{};
      checked(hipMemcpyAsync(measured_headers.data(), headers, count * sizeof(Reduction),
                             hipMemcpyDeviceToHost, stream), "read budget preview headers");
      checked(hipStreamSynchronize(stream), "finish budget preview headers");
      for (std::size_t i = 0; i < count; ++i)
        *native_headers->checks[i] = unpack_prepared_check(measured_headers[i]);
      ++fused_check_windows;
      fused_check_packets += count;
    }
    const auto share_ms = elapsed_ms(started) / count;
    for (std::size_t i = 0; i < count; ++i) {
      auto& block = *measured_blocks[i];
      // Device-invalid headers are excluded from the original quality path.
      // Their separate sums here are never consumed by the window certificate.
      if (native_headers && block.packet_check.invalid_header) continue;
      QualityReduction measured = projected[i];
      measured.tail = tail_rows[i];
      block.quality = measured;
      block.quality_ready = true;
      block.quality_ms = share_ms;
    }
  }

struct RateEncodeOptions {
  RateEncodeOptions() {
    static constexpr bool enable = true;
    native_codec::detail::set_dither_grid_scope(enable);
  }
  ~RateEncodeOptions() {
    native_codec::detail::set_dither_grid_scope(false);
  }
};

  struct DirectInputStats {
    std::size_t inspected_slots = 0, direct_slots = 0, direct_packets = 0;
    std::uint64_t avoided_bytes = 0;
  } direct_input_stats;

  const float* prepare_pfpl_raw_input(NativeBatchSlot& slot) {
    static const bool direct_input_enabled = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_DIRECT_INPUT");
      return !value || value[0] == '1';
    }();
    if (direct_input_enabled && slot.count && slot.requirements.input_stride == n * sizeof(float2)) {
      ++direct_input_stats.inspected_slots;
      const auto first = reinterpret_cast<std::uintptr_t>(slot.sources[0]);
      bool contiguous = first && !(first & 7u);
      for (std::size_t i = 1; i < slot.count && contiguous; ++i) {
        const auto address = reinterpret_cast<std::uintptr_t>(slot.sources[i]);
        contiguous = address >= first && address - first == i * slot.requirements.input_stride;
      }
      if (contiguous) {
        ++direct_input_stats.direct_slots;
        direct_input_stats.direct_packets += slot.count;
        direct_input_stats.avoided_bytes += std::uint64_t(slot.count) * slot.requirements.input_stride;
        // Native PFPL reads the input into per-chunk LDS and writes only
        // its own scratch, packet and preview. The current bank stays
        // live through finish_compression, which precedes slot reuse.
        return slot.sources[0];
      }
    }
    for (std::size_t i = 0; i < slot.count; ++i) slot.gather(i);
    return static_cast<const float*>(slot.inputs.data);
  }

  std::size_t prepare_batch_impl(const std::vector<ConstComplexView>& inputs, double bound,
                                 void (*after_submit)(void*), void* user,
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
      if (density_scans) {
        prepared[i].scan = density_scans[i];
        prepared[i].has_scan = true;
      }
    }
    float eb = 0.0f;
    if (inputs.empty() || !normalize_bound(bound, eb)) return 0;
    if (!batch_width || multichunk)
      throw std::logic_error("compqsim: native preview geometry is not available");

    NativeBatchDrain drain{stream, batch_slots};
    for (auto& slot : batch_slots) slot->count = 0;
    const auto started = Clock::now();
    const auto scan_ms = with_batch_width(inputs.size(), [&](auto shape) {
      if (density_scans) return 0.;
      return scan_encode_batch<decltype(shape)::value>(inputs, batch_scratch);
    });
    const auto per_slot = blocks_per_slot(batch_width);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& block = prepared[i];
      auto& slot = *batch_slots[i / per_slot];
      const auto input = block.input;
      if (!block.scan.flags[0] && !block.scan.flags[1] &&
          (block.scan.flags[2] || block.scan.flags[3])) {
        if (workspace_layout == WorkspaceLayout::kSoA) {
          auto* destination = reinterpret_cast<float2*>(
              static_cast<unsigned char*>(slot.inputs.data) +
              slot.count * slot.requirements.input_stride);
          pack_interleaved(input, WorkspaceLayout::kSoA, n, destination, stream);
          block.packet_index = slot.append(reinterpret_cast<const float*>(destination));
        } else {
          block.packet_index = slot.append(reinterpret_cast<const float*>(input.aos));
        }
      }
    }

    checked(hipEventRecord(encode_ready.event, stream), "record native encode producer");
    const bool preview_geometry = native_values == 2 * std::size_t{1u << 16};
    std::size_t streams = 0;
    for (auto& slot : batch_slots) {
      if (!slot->count) continue;
      streams += slot->count;
      checked(hipStreamWaitEvent(slot->worker.handle, encode_ready.event, 0),
              "order native encode after producer");
      const auto* source = prepare_pfpl_raw_input(*slot);
      auto* reconstruction = preview_geometry
          ? static_cast<float*>(slot->decoded.data) : nullptr;
      const RateEncodeOptions options;
      slot->codec.submit_compression(source, slot->packets.data, slot->count, eb, reconstruction);
    }
    double encode_ms = std::max(0.0, elapsed_ms(started) - scan_ms);
    if (streams && after_submit) after_submit(user);
    double decode_ms = 0.0;
    for (std::size_t worker = 0; worker < batch_slots.size(); ++worker) {
      auto& slot = batch_slots[worker];
      if (!slot->count) continue;
      const auto finish = Clock::now();
      slot->codec.finish_compression(slot->lengths.data(), true);
      encode_ms += elapsed_ms(finish);
    }
    if (!preview_geometry) {
      // The compressed-preview path only has the full 2^16 geometry; smaller
      // blocks decode their compact packets explicitly for quality.
      for (auto& slot : batch_slots) {
        if (!slot->count) continue;
        for (std::size_t index = 0; index < slot->count; ++index) {
          if (!slot->lengths[index]) continue;
          const auto length = slot->lengths[index];
          slot->codec.submit_decompression(slot->packet(index), &length,
                                           slot->decoded_plane(index), 1, eb);
          slot->codec.finish_decompression();
        }
      }
    }
    if (streams) {
      with_batch_width(prepared_count, [&](auto shape) {
        constexpr auto Width = decltype(shape)::value;
        const auto validate = Clock::now();
        if (fuse_checks) {
          PreparedHeaderBatch<Width> headers;
          collect_prepared_native_checks(double(eb), streams, headers);
          decode_ms += elapsed_ms(validate);
          measure_prepared_quality<Width>(&headers);
        } else {
          check_prepared_native<Width>(double(eb), streams);
          decode_ms += elapsed_ms(validate);
          measure_prepared_quality<Width>();
        }
      });
      for (std::size_t i = 0; i < prepared_count; ++i) {
        auto& block = prepared[i];
        const auto count = block.packet_index >= 0;
        block.encode_ms = encode_ms * count / streams;
        block.decode_ms = decode_ms * count / streams;
      }
    }
    drain.complete = true;
    return streams;
  }



  std::size_t live_quote_screen_limit=0;
  bool live_quote_screen_skipped=false;
  struct RateNomination {
    float half=0.f;
    float safe=0.f;
    bool screened=false;
  };

  template<std::size_t Width>
  RateNomination nominate_rate_pitch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch) {
    using native_codec::detail::RateInputWindow;
    if (inputs.size() > RateInputWindow::capacity) return {};
    // The scan at unit pitch is only for current-window energy and support.
    // Actual integer-range guards use the eventual selected pitch.
    scan_encode_batch<Width>(inputs, scratch);
    long double energy = 0., support = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& s = prepared[i].scan;
      if (s.flags[0] || s.flags[1]) return {};
      energy += s.value[0];
      support += s.value[1];
    }
    if (!(energy > 0. && support > 0.)) return {};
    const auto mass_mode = rate_mass_mode();
    long double mass = energy;
    if (mass_mode != RateMassMode::kEnergy && window_budget.stage_amplitudes && window_budget.stage_energy > 0.) {
      const long double count = mass_mode == RateMassMode::kActive ? support : 2.L * n * inputs.size();
      mass = window_budget.stage_energy * count / (2.L * window_budget.stage_amplitudes);
    }
    const auto charge_direction=window_budget.affine_slope>0.L
        ? window_budget.affine_direction : window_budget.direction;
    unified_window_budget = compression::unified_window::allowance(charge_direction, energy, window_budget.credit);
    const double target = std::min(std::nextafter(1., 0.),
        double(window_budget.direction * mass / energy));
    offered_direction = target;
    const auto density = target * energy / support;
    const auto slope=window_budget.affine_slope>0.L ? window_budget.affine_slope : window_budget.direction;
    const auto ceiling = (unified_window_budget+slope*
        (window_budget.norm_lo-1.)*energy)/support;
    normalize_bound(double(std::sqrt(std::max(0.L,
        std::min(density * window_budget.norm_lo, ceiling)))), credit_safe_half);
    float seed = 0.f;
    if (!normalize_bound(double(std::sqrt(3.L * density)), seed)) return {};

    const auto screen_live_quote = [&](RateNomination plan) {
      if (!live_quote_screen_limit || !(plan.half>0.f)) return plan;
      RateInputWindow views{};
      for (std::size_t i = 0; i < inputs.size(); ++i)
        views.blocks[i] = reinterpret_cast<const float*>(inputs[i].aos);
      constexpr auto offset = RateInputWindow::capacity * sizeof(int);
      const auto records = 4 * inputs.size();
      if (scratch.bytes < offset + records * sizeof(unsigned))
        throw std::logic_error("compqsim: insufficient native rate probe scratch");
      auto* topology = static_cast<int*>(scratch.data);
      auto* sampled_bytes = reinterpret_cast<unsigned*>(static_cast<char*>(scratch.data) + offset);
      std::array<unsigned, 4 * Width> measured{};
      native_codec::detail::submit_rate_probe(views, static_cast<unsigned>(inputs.size()),
                                         plan.half, topology, sampled_bytes, stream);
      checked(hipMemcpyAsync(measured.data(), sampled_bytes, records * sizeof(unsigned),
                             hipMemcpyDeviceToHost, stream), "read rate probe bytes");
      checked(hipStreamSynchronize(stream), "finish native window rate probe");

      long double estimated=0., variance=0.;
      for (std::size_t i=0; i<inputs.size(); ++i) {
        long double sum=0., squares=0.;
        for (unsigned j=0; j<4; ++j) {
          const long double bytes=measured[4*i+j];
          sum+=bytes;
          squares+=bytes*bytes;
        }
        // Four stratified chunks sample 32 chunks. Keep the raw cap and
        // count only the common outer envelope in the estimated lower side.
        estimated+=std::min(8.L*sum,static_cast<long double>(n*sizeof(float2)));
        variance+=(4.L/3.L)*std::max(0.L,squares-sum*sum/4.L);
      }
      const auto lower=estimated+communication::kEnvelopePrefixSize*inputs.size()
          -16.L*std::sqrt(variance);
      plan.screened=lower>live_quote_screen_limit;
      return plan;
    };

    static constexpr bool shifted_grid_nomination = true;
    if (shifted_grid_nomination) {
      const long double q_lower = window_budget.norm_lo;
      const long double nominal_cap = target * energy * q_lower;
      const long double error_cap = std::min(nominal_cap, unified_window_budget);
      // Ideal continuous dither. For half-step h, sum(e_i^2) has mean
      // K*h^2/3 and variance 4*K*h^4/45. The nomination includes the
      // one-sided 5% second-moment allowance. The packet still has to pass
      // both actual quality checks, including the FP32 reconstruction.
      const long double second_moment = support/3.L + std::sqrt(19.L*4.L*support/45.L);
      float half = 0.f, safe = 0.f;
      normalize_bound(double(std::sqrt(nominal_cap/support)), safe);
      if (!(error_cap > 0.L) ||
          !normalize_bound(double(std::sqrt(error_cap/second_moment)), half)) return {};
      ++budget_counters.shifted_moments;
      // A structure challenger can still be screened at the nominated
      // pitch, using the ordinary rate estimate as a heuristic only.
      return screen_live_quote({half, safe});
    }
    float safe = 0.f;
    normalize_bound(double(std::sqrt(density * window_budget.norm_lo)), safe);
    return screen_live_quote({seed, safe});
  }

  bool certify_budget_window() {
    shadow_current_e=shadow_unknown;
    long double n_total = 0., q_total = 0., error = 0.;
    bool coded = false;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto input_energy = block.scan.value[0];
      if (!std::isfinite(input_energy) || block.scan.flags[0] || block.scan.flags[1]) return false;
      n_total += input_energy;
      if (multichunk) {
        if (!block.multichunk_native) {
          q_total += input_energy;
          continue;
        }
        if (!block.quality_ready ||
            std::uint64_t(block.multichunk_length) + compression::kInterleavedParamsBytes >=
                std::uint64_t(n) * 8)
          return false;
        const auto measured = unpack_quality(block.quality).moments;
        if (measured.nonfinite || !(measured.e >= 0. && measured.o >= 0.)) return false;
        coded = true;
        q_total += measured.o;
        error += measured.e;
        continue;
      }
      const auto index = block.packet_index;
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      if (index < 0 || slot.lengths[index] + compression::kInterleavedParamsBytes >= n * sizeof(float2)) {
        q_total += input_energy;
        continue;
      }
      if (!block.quality_ready || block.packet_check.invalid_header) return false;
      const auto measured = unpack_quality(block.quality).moments;
      if (measured.nonfinite || !(measured.e >= 0. && measured.o >= 0.)) return false;
      coded = true;
      q_total += measured.o;
      error += measured.e;
    }
    if (shadow_debit_enabled()) shadow_current_e=shadow_upper(error);
    if (!coded || !(n_total > 0. && q_total > 0.)) return false;
    if (!unified_allows(n_total,q_total,error)) return false;
    return compression::unified_window::stage_gain_requested() ||
        (error <= offered_direction * q_total &&
         q_total >= window_budget.norm_lo * n_total && q_total <= window_budget.norm_hi * n_total);
  }


  struct BudgetCounters {
    std::size_t windows = 0, nearest = 0, safe = 0, exact = 0, tries = 0;
    std::size_t rejected = 0, consumed = 0;
    double nomination_ms = 0.;
    std::size_t early_handoffs = 0, redundant_handoffs = 0;
    std::size_t shifted_moments = 0;

    std::size_t shadow_retry=0;
    std::size_t shadow_exact_after_draw=0,shadow_selected=0,shadow_observed=0,shadow_chunks=0;
    long double shadow_stage_raw2=0.L;
  } budget_counters;

  unsigned shadow_attempts=0;
  double shadow_first_e=shadow_unknown,shadow_current_e=shadow_unknown;
  std::size_t shadow_ordinal=0,shadow_native=0,shadow_observed=0,shadow_raw=0;
  std::size_t shadow_raw_blocks=0,shadow_zeros=0;
  long double shadow_window_raw2=0.L;

  void shadow_trace_proposal(float half) {
    for (std::size_t i=0;i<prepared_count;++i) {
      const auto& block=prepared[i];
      const auto& slot=*batch_slots[i / blocks_per_slot(batch_width)];
      const int packet=block.packet_index;
      const auto& check=block.packet_check;
      const bool prepared_packet=packet>=0;
      const bool measured=prepared_packet && block.quality_ready && !check.invalid_header;
      const bool native=measured && slot.lengths[packet]+compression::kInterleavedParamsBytes<n*sizeof(float2);
      const auto m=measured ? unpack_quality(block.quality).moments : compression::QualityMoments{};
      std::fprintf(stderr,"PROOF_DRAW stage=%zu trial=%u block=%llu ordinal=%zu try=%u slots=%zu "
          "half=%.17g slot_half=%.17g price=0 worker=%zu packet_index=%d observed=%d measured=%d native=%d "
          "n=%.17g q=%.17g e=%.17g bad=%llu raw_chunks=%u raw_diff_upper=%.17g\n",
          final_proof_stage,final_proof_attempt,static_cast<unsigned long long>(final_proof_id(block.input.aos)),
          shadow_ordinal,shadow_attempts,std::size_t(2*n),double(half),double(block.bound),
          i/blocks_per_slot(batch_width),packet,
          int(check.shadow_observed),int(measured),int(native),block.scan.value[0],m.o,m.e,
          static_cast<unsigned long long>(m.nonfinite),check.shadow_chunks,check.shadow_raw2);
    }
  }

  void shadow_prepared(bool exact) {
    if (!shadow_debit_enabled()) return;
    shadow_prepared_e=exact ? 0. : shadow_current_e;
    std::fprintf(stderr,"SHADOW_PREPARED ordinal=%zu attempts=%u repair_checked=0 repair_changed=0 "
        "first_e_upper=%.17g final_e_upper=%.17g exact=%d\n",shadow_ordinal,shadow_attempts,
        shadow_first_e,shadow_prepared_e,int(exact));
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
  std::size_t budget_density_reused = 0;

  RateNomination nominate_single_scan(const Reduction& scan) {
    if (scan.flags[0] || scan.flags[1]) return {};
    const long double energy = scan.value[0];
    const long double support = scan.value[1];
    if (!(energy > 0. && support > 0.)) return {};
    const auto mass_mode = rate_mass_mode();
    long double mass = energy;
    if (mass_mode != RateMassMode::kEnergy && window_budget.stage_amplitudes &&
        window_budget.stage_energy > 0.) {
      const long double count = mass_mode == RateMassMode::kActive ? support : 2.L * n;
      mass = window_budget.stage_energy * count / (2.L * window_budget.stage_amplitudes);
    }
    const auto charge_direction = window_budget.affine_slope > 0.L
        ? window_budget.affine_direction : window_budget.direction;
    unified_window_budget =
        compression::unified_window::allowance(charge_direction, energy, window_budget.credit);
    const double target = std::min(std::nextafter(1., 0.),
        double(window_budget.direction * mass / energy));
    offered_direction = target;
    const auto density = target * energy / support;
    const auto slope = window_budget.affine_slope > 0.L
        ? window_budget.affine_slope : window_budget.direction;
    const auto ceiling = (unified_window_budget + slope *
        (window_budget.norm_lo - 1.) * energy) / support;
    normalize_bound(double(std::sqrt(std::max(0.L,
        std::min(density * window_budget.norm_lo, ceiling)))), credit_safe_half);
    const long double nominal_cap = target * energy * window_budget.norm_lo;
    const long double error_cap = std::min(nominal_cap, unified_window_budget);
    const long double second_moment = support / 3.L + std::sqrt(19.L * 4.L * support / 45.L);
    float half = 0.f, safe = 0.f;
    normalize_bound(double(std::sqrt(nominal_cap / support)), safe);
    if (!(error_cap > 0.L) ||
        !normalize_bound(double(std::sqrt(error_cap / second_moment)), half))
      return {};
    return {half, safe, false};
  }

  // Packs one whole block as a directory + concatenated 2^16-amplitude native
  // streams. The runtime reaches this path with one input at a time because
  // multichunk blocks are not batched.
  std::size_t prepare_multichunk_batch(const std::vector<ConstComplexView>& inputs,
                                       const PlanarWindowBudget& budget,
                                       void (*after_submit)(void*), void* user) {
    if (inputs.size() != 1)
      throw std::logic_error("compqsim: multichunk preparation requires one input");
    if (current_prepared || next_prepared != prepared_count)
      throw std::logic_error("compqsim: unfinished budget-only window");
    window_budget = budget;
    ++budget_counters.windows;
    check_budget_output = false;
    budget_actual = {};
    prepared_count = 1;
    next_prepared = 0;
    prepared[0] = {};
    prepared[0].input = inputs[0];
    const auto scan = scan_exact_input(inputs[0]);
    prepared[0].scan = scan;
    prepared[0].has_scan = true;
    if (scan.flags[0] || scan.flags[1]) return 0;
    if (!scan.flags[2] && !scan.flags[3]) return 0;
    if (!(window_budget.direction > 0. && window_budget.direction < 1. &&
          window_budget.norm_lo > 0. && window_budget.norm_lo <= 1. &&
          window_budget.norm_hi >= 1. && std::isfinite(window_budget.norm_hi)))
      return 0;
    const auto plan = nominate_single_scan(scan);
    if (!(plan.half > 0.f)) return 0;
    const auto attempt = [&](float half) -> bool {
      prepared[0].multichunk_native = false;
      prepared[0].quality_ready = false;
      prepared[0].quality = {};
      float eb = 0.f;
      if (!normalize_bound(double(half), eb)) return false;
      ++budget_counters.tries;
      const std::uint64_t raw_bytes = std::uint64_t(n) * 8;
      const std::size_t header = compression::native_directory_bytes(
          static_cast<std::uint32_t>(n));
      std::vector<std::uint32_t> offsets(chunk_count);
      std::vector<std::size_t> lengths(chunk_count);
      std::vector<float> bounds(chunk_count, eb);
      double n_sum = 0., o_sum = 0., dre_sum = 0., dim_sum = 0., e_sum = 0.;
      unsigned long long nonfinite = 0;
      std::size_t offset = header;
      for (std::uint32_t c = 0; c < chunk_count; ++c) {
        const auto view = offset_view(inputs[0], std::size_t(c) * chunk_amplitudes);
        const float* source = nullptr;
        if (workspace_layout == WorkspaceLayout::kSoA) {
          pack_interleaved(view, WorkspaceLayout::kSoA, chunk_amplitudes,
                           reinterpret_cast<float2*>(chunk_buffer.data), stream);
          source = reinterpret_cast<const float*>(chunk_buffer.data);
        } else {
          source = reinterpret_cast<const float*>(
              inputs[0].aos + std::size_t(c) * chunk_amplitudes);
        }
        scalar->submit_compression(source, packets[0].data, 1, eb);
        std::size_t length = 0;
        scalar->finish_compression(&length, true);
        if (!length || length >= chunk_amplitudes * 8 || length > packets[0].bytes)
          return false;
        if (offset + length + compression::kInterleavedParamsBytes >= raw_bytes ||
            offset + length > generic_payload.bytes)
          return false;
        offsets[c] = static_cast<std::uint32_t>(offset);
        lengths[c] = length;
        checked(hipMemcpyAsync(static_cast<unsigned char*>(generic_payload.data) + offset,
                               packets[0].data, length, hipMemcpyDeviceToDevice, stream),
                "assemble multichunk native payload");
        scalar->submit_decompression(packets[0].data, &length,
                                     reinterpret_cast<float*>(chunk_decoded.data), 1, eb);
        scalar->finish_decompression();
        if (workspace_layout == WorkspaceLayout::kSoA)
          hipLaunchKernelGGL((chunk_moments<WorkspaceLayout::kSoA>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, partial());
        else
          hipLaunchKernelGGL((chunk_moments<WorkspaceLayout::kAoS>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, partial());
        checked(hipGetLastError(), "multichunk quality moments launch");
        const auto row = finish_reduction();
        if (!std::isfinite(row.value[0]) || !std::isfinite(row.value[1]) ||
            !std::isfinite(row.value[2]) || !std::isfinite(row.value[3]) ||
            !std::isfinite(row.value[4]))
          return false;
        n_sum += row.value[0]; o_sum += row.value[1];
        dre_sum += row.value[2]; dim_sum += row.value[3]; e_sum += row.value[4];
        nonfinite += row.flags[0];
        offset += length;
      }
      if (nonfinite || !(n_sum > 0.) || !(o_sum > 0.)) return false;
      const double projection_re = dre_sum / n_sum;
      const double projection_im = dim_sum / n_sum;
      QualityReduction qr{};
      qr.sums.value[0] = n_sum; qr.sums.value[1] = o_sum;
      qr.sums.value[2] = dre_sum; qr.sums.value[3] = dim_sum;
      qr.sums.value[4] = e_sum;
      qr.projection[0] = projection_re; qr.projection[1] = projection_im;
      double residual_sum = 0., overlap_re = 0., overlap_im = 0.;
      for (std::uint32_t c = 0; c < chunk_count; ++c) {
        const auto view = offset_view(inputs[0], std::size_t(c) * chunk_amplitudes);
        std::size_t length = lengths[c];
        checked(hipMemcpyAsync(packets[0].data,
                               static_cast<const unsigned char*>(generic_payload.data) + offsets[c],
                               length, hipMemcpyDeviceToDevice, stream),
                "reload multichunk quality packet");
        scalar->submit_decompression(packets[0].data, &length,
                                     reinterpret_cast<float*>(chunk_decoded.data), 1, bounds[c]);
        scalar->finish_decompression();
        if (workspace_layout == WorkspaceLayout::kSoA)
          hipLaunchKernelGGL((chunk_residuals<WorkspaceLayout::kSoA>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, qr, partial());
        else
          hipLaunchKernelGGL((chunk_residuals<WorkspaceLayout::kAoS>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, qr, partial());
        checked(hipGetLastError(), "multichunk quality residuals launch");
        const auto row = finish_reduction();
        if (!std::isfinite(row.value[0]) || !std::isfinite(row.value[1]) ||
            !std::isfinite(row.value[2]))
          return false;
        residual_sum += row.value[0];
        overlap_re += row.value[1];
        overlap_im += row.value[2];
      }
      qr.tail.value[0] = residual_sum;
      qr.tail.value[1] = overlap_re;
      qr.tail.value[2] = overlap_im;
      prepared[0].quality = qr;
      prepared[0].quality_ready = true;
      prepared[0].multichunk_native = true;
      prepared[0].multichunk_length = static_cast<std::uint32_t>(offset);
      prepared[0].multichunk_bound = eb;
      const auto measured = unpack_quality(qr).moments;
      if (measured.nonfinite || !(measured.n > 0. && measured.o > 0.) ||
          !(measured.e >= 0.))
        return false;
      if (!unified_allows(scan.value[0], measured.o, measured.e)) return false;
      // Publish the directory after the streams are complete.
      std::vector<unsigned char> directory(header, 0);
      const auto write_u32 = [&](std::size_t at, std::uint32_t value) {
        directory[at] = static_cast<unsigned char>(value & 0xff);
        directory[at + 1] = static_cast<unsigned char>((value >> 8) & 0xff);
        directory[at + 2] = static_cast<unsigned char>((value >> 16) & 0xff);
        directory[at + 3] = static_cast<unsigned char>((value >> 24) & 0xff);
      };
      write_u32(0, chunk_count);
      for (std::uint32_t c = 0; c < chunk_count; ++c) {
        const auto base = compression::kNativeChunkCountBytes +
            c * compression::kNativeChunkDirectoryEntryBytes;
        write_u32(base, offsets[c]);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &bounds[c], sizeof(bits));
        write_u32(base + 4, bits);
      }
      checked(hipMemcpyAsync(generic_payload.data, directory.data(), header,
                             hipMemcpyHostToDevice, stream), "upload multichunk directory");
      checked(hipStreamSynchronize(stream), "finish multichunk directory upload");
      check_budget_output = true;
      return true;
    };
    bool done = attempt(plan.half);
    if (!done && plan.safe > 0.f && plan.safe < plan.half)
      done = attempt(plan.safe);
    prepared[0].bound = done ? double(prepared[0].multichunk_bound) : 0.;
    if (!done) {
      prepared[0].multichunk_native = false;
      prepared[0].quality_ready = false;
      return 0;
    }
    if (after_submit) after_submit(user);
    return 1;
  }

  std::size_t prepare_budget_batch(const std::vector<ConstComplexView>& inputs,
                                   const PlanarWindowBudget& budget,
                                   void (*after_submit)(void*), void* user) {
    if (inputs.empty()) return 0;
    if (multichunk) return prepare_multichunk_batch(inputs, budget, after_submit, user);
    if (current_prepared || next_prepared != prepared_count)
      throw std::logic_error("compqsim: unfinished budget-only window");
    // Keep the same offer through nomination, retries and final writeback.
    window_budget = budget;
    ++budget_counters.windows;
    if (shadow_debit_enabled()) {
      shadow_ordinal=budget_counters.windows;
      shadow_attempts=0;
      shadow_native=shadow_observed=shadow_raw=shadow_raw_blocks=shadow_zeros=0;
      shadow_window_raw2=0.L;
      shadow_prepared_e=shadow_first_e=shadow_current_e=shadow_unknown;
    }
    check_budget_output = false;
    budget_actual = {};
    static const bool fast_pipeline = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_FAST_PIPELINE");
      return !value || value[0] == '1';
    }();
    // The callback runs synchronously at submit, restores this bank and
    // launches only independent gates in the other bank. It does not consume
    // the current packet, which may still be rejected by the certificate.
    BudgetHandoff handoff{after_submit, user, budget_counters};
    const auto early_submit = fast_pipeline && after_submit ? &BudgetHandoff::after_first_submit : nullptr;
    void* submit_user = early_submit ? static_cast<void*>(&handoff) : user;
    const auto exact = [&] {
      ++budget_counters.exact;
      if (shadow_debit_enabled() && shadow_attempts) ++budget_counters.shadow_exact_after_draw;
      shadow_prepared(true);
      next_prepared = prepared_count;
      // The existing prepared path preserves canonical Zero and Raw at a
      // disabled grid. It does not submit compression with a zero step.
      return prepare_batch_impl(inputs, 0., early_submit ? early_submit : after_submit,
                                submit_user);
    };
    if (!batch_width || multichunk || inputs.size() > batch_width ||
        !(window_budget.direction > 0. && window_budget.direction < 1. &&
          window_budget.norm_lo > 0. && window_budget.norm_lo <= 1. &&
          window_budget.norm_hi >= 1. && std::isfinite(window_budget.norm_hi)))
      return exact();
    credit_safe_half=0.f;
    const auto started = Clock::now();
    const auto plan = with_batch_width(inputs.size(), [&](auto shape) {
      return nominate_rate_pitch<decltype(shape)::value>(inputs, batch_scratch);
    });
    budget_counters.nomination_ms += elapsed_ms(started);
    if (plan.screened) {
      live_quote_screen_skipped=true;
      return 0;
    }
    if (!(plan.half > 0.f)) return exact();
    static const bool reuse_density = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_REUSE_DENSITY");
      return !value || value[0] == '1';
    }();
    std::array<Reduction, PlanarCodec::kNativeBatchBlocks> density_scans;
    if (reuse_density) {
      // Both paths use the same AoS density scan. It computes no
      // pitch-dependent range result and does not set per-block bounds.
      for (std::size_t i = 0; i < inputs.size(); ++i) density_scans[i] = prepared[i].scan;
    }
    std::size_t planes = 0;
    float last_half=0.f;
    const auto attempt = [&](float half, std::size_t& counter) -> bool {
      last_half=half;
      ++budget_counters.tries;
      if (shadow_debit_enabled() && ++shadow_attempts>1) ++budget_counters.shadow_retry;
      planes = prepare_batch_impl(inputs, half, early_submit, submit_user,
                                  reuse_density ? density_scans.data() : nullptr, fused_checks_enabled());
      budget_density_reused += reuse_density;
      if (shadow_debit_enabled()) shadow_trace_proposal(half);
      const bool valid = certify_budget_window();
      if (shadow_debit_enabled() && shadow_attempts==1) shadow_first_e=shadow_current_e;
      if (!valid) {
        ++budget_counters.rejected;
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
      if (credit_safe_half > 0.f && credit_safe_half < last_half &&
          attempt(credit_safe_half, budget_counters.safe)) return planes;
      return exact();
    };
    if (attempt(plan.half, budget_counters.nearest))
      return planes;
    if (plan.safe > 0.f && plan.safe < plan.half) {
      if (attempt(plan.safe, budget_counters.safe)) return planes;
    }
    return certified_fallback();
  }

  const NativeBatchSlot& prepared_slot() const {
    return *batch_slots[(next_prepared - 1) / blocks_per_slot(batch_width)];
  }

  Reduction scan_exact_input(ConstComplexView input) {
    const dim3 grid(blocks), threads(kThreads);
    if (workspace_layout == WorkspaceLayout::kSoA)
      hipLaunchKernelGGL((scan_components<WorkspaceLayout::kSoA>),
                         grid, threads, 0, stream, input, n, partial());
    else
      hipLaunchKernelGGL((scan_components<WorkspaceLayout::kAoS>),
                         grid, threads, 0, stream, input, n, partial());
    return finish_reduction();
  }

  void decompress_plane(unsigned p, std::size_t length, double eb, float* output) {
    if (!length || length > packets[p].bytes) throw std::invalid_argument("compqsim: native plane exceeds decode workspace");
    hipLaunchKernelGGL(validate_native_packet, dim3(1), dim3(1), 0, stream,
                       static_cast<const unsigned char*>(packets[p].data), length,
                       native_values, eb, reduced());
    checked(hipGetLastError(), "native packet validation launch");
    if (read_result().flags[0])
      throw std::invalid_argument("compqsim: invalid native plane header or extent");
    auto* aligned = reinterpret_cast<std::uintptr_t>(output) % 8 == 0 ? output : trial_plane(p);
    scalar->submit_decompression(packets[p].data, &length, aligned, 1, eb);
    scalar->finish_decompression();
    if (aligned != output)
      checked(hipMemcpyAsync(output, aligned, native_values * sizeof(float),
                             hipMemcpyDeviceToDevice, stream), "copy aligned native plane output");
  }
  PlanarEncodeResult finish_prepared(PreparedBlock& block) {
    const auto input = block.input;
    const bool valid_input = workspace_layout == WorkspaceLayout::kSoA
        ? input.real && input.imaginary : input.aos != nullptr;
    if (!valid_input)
      throw std::invalid_argument("compqsim: invalid prepared codec input");

    PlanarEncodeStats stats;
    auto started = Clock::now();
    const auto scan = block.has_scan ? block.scan : scan_exact_input(input);
    stats.validation_ms += elapsed_ms(started);
    if (scan.flags[2] == 0 && scan.flags[3] == 0) {
      // The scan has checked that every input component is bitwise +0.
      PlanarEncodeResult result;
      result.meta.codec = compression::kCodecZero;
      result.meta.amplitude_count = std::uint32_t(n);
      result.meta.params = compression::ZeroParams{};
      result.stats = stats;
      return result;
    }
    if (multichunk) {
      if (!block.multichunk_native) return raw(input, stats);
      PlanarEncodeResult result;
      result.meta.codec = codec;
      result.meta.amplitude_count = std::uint32_t(n);
      result.meta.payload_len = block.multichunk_length;
      result.meta.params = compression::InterleavedParams{double(block.multichunk_bound)};
      result.device_payload = generic_payload.data;
      result.quality = unpack_quality(block.quality);
      stats.native_compress_calls = 1;
      stats.native_streams = chunk_count;
      stats.prepared_quality = true;
      result.stats = stats;
      compression::validate_block_meta(result.meta);
      return result;
    }

    float eb = 0.0f;
    if (scan.flags[0] || scan.flags[1] || !normalize_bound(block.bound, eb))
      return raw(input, stats);
    const auto index = block.packet_index;
    if (index < 0 || block.packet_check.invalid_header) {
      ++preview_raw_fallbacks;
      return raw(input, stats);
    }

    ++validation_previews;
    const auto& slot = prepared_slot();
    const auto length = slot.lengths[index];
    if (!length || length > packets[0].bytes)
      throw std::runtime_error("compqsim: invalid native batch packet length");
    ++stats.native_compress_calls;
    const bool shorter = length + compression::kInterleavedParamsBytes < n * sizeof(float2);
    if (!block.quality_ready) {
      if (shorter)
        throw std::logic_error("compqsim: prepared native packet is missing its certified preview");
      return raw(input, stats);
    }
    started = Clock::now();
    stats.prepared_quality = true;
    const auto measured = unpack_quality(block.quality);
    stats.validation_ms += elapsed_ms(started);
    if (measured.moments.nonfinite) {
      stats.abs_rejected = true;
      return raw(input, stats);
    }
    if (!shorter) return raw(input, stats);

    PlanarEncodeResult result;
    result.meta.codec = codec;
    result.meta.amplitude_count = std::uint32_t(n);
    result.meta.payload_len = std::uint32_t(length);
    result.meta.params = compression::InterleavedParams{double(eb)};
    result.device_payload = slot.packet(index);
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
    stats.native_streams = 0;
    const auto started = Clock::now();
    result.quality = exact_quality(input);
    stats.validation_ms += elapsed_ms(started);
    result.stats = stats;
    return result;
  }
};
PlanarCodec::PlanarCodec(std::size_t n, hipStream_t stream, WorkspaceLayout workspace_layout,
                         const std::string& codec, std::size_t batch_width)
    : impl_(std::make_unique<Impl>(codec, n, stream, workspace_layout, batch_width)) {}
PlanarCodec::~PlanarCodec() {
  if (impl_->workspace_layout == WorkspaceLayout::kAoS && !impl_->multichunk) {
    std::fprintf(stderr, "PFPL_ENCODE_QUALITY previews=%zu physical=0 preview_raw_fallbacks=%zu\n",
                 impl_->validation_previews, impl_->preview_raw_fallbacks);
  }
}

void PlanarCodec::report_native_trial() noexcept {
  auto& reload=impl_->reload_measurements;
  if (reload.batches) {
    std::fprintf(stderr,"PFPL_BUDGET_FAST_RELOAD batches=%zu workers=%zu blocks=%zu\n",
                 reload.batches,reload.workers,reload.blocks);
    reload={};
  }
  const auto& budget = impl_->budget_counters;
  if (budget.windows)
    std::fprintf(stderr, "PFPL_BUDGET_ONLY windows=%zu nearest=%zu safe=%zu exact=%zu "
                         "tries=%zu rejected=%zu consumed=%zu nomination_ms=%.6f\n",
        budget.windows, budget.nearest, budget.safe, budget.exact,
        budget.tries, budget.rejected, budget.consumed, budget.nomination_ms);
  if (shadow_debit_enabled() && budget.windows) {
    std::fprintf(stderr,"SHADOW_SELECTION attempts=%zu retry_attempts=%zu rejected=%zu repair_checked=0 "
        "repair_changed=0 repair_accepted=0 exact_after_draw=%zu selected_native=%zu observed_native=%zu "
        "uncovered_native=%zu raw_chunks=%zu raw_scalars=%zu raw_delta2_upper=%.17g\n",budget.tries,
        budget.shadow_retry,budget.rejected,budget.shadow_exact_after_draw,budget.shadow_selected,budget.shadow_observed,
        budget.shadow_selected-budget.shadow_observed,budget.shadow_chunks,budget.shadow_chunks*4096,
        shadow_upper(budget.shadow_stage_raw2));
  }
  if (budget.early_handoffs)
    std::fprintf(stderr, "PFPL_BUDGET_PIPELINE early_handoffs=%zu redundant_handoffs=%zu\n",
                 budget.early_handoffs, budget.redundant_handoffs);
  if (impl_->budget_density_reused)
    std::fprintf(stderr,"PFPL_BUDGET_DENSITY_REUSE avoided_scans=%zu\n",impl_->budget_density_reused);
  impl_->budget_density_reused = 0;
  if (impl_->fused_check_windows)
    std::fprintf(stderr, "PFPL_BUDGET_FUSED_CHECKS windows=%zu packets=%zu\n",
                 impl_->fused_check_windows, impl_->fused_check_packets);
  impl_->fused_check_windows = impl_->fused_check_packets = 0;
  const auto& direct_input = impl_->direct_input_stats;
  if (direct_input.inspected_slots)
    std::fprintf(stderr,"PFPL_DIRECT_INPUT inspected_slots=%zu direct_slots=%zu "
                        "direct_packets=%zu avoided_d2d_bytes=%llu\n",
                 direct_input.inspected_slots, direct_input.direct_slots,
                 direct_input.direct_packets, static_cast<unsigned long long>(direct_input.avoided_bytes));
  impl_->direct_input_stats = {};
  if (budget.shifted_moments)
    std::fprintf(stderr,"COMPQSIM_DITHER_NOMINATION windows=%zu\n",budget.shifted_moments);
  impl_->budget_counters = {};


}

std::uint64_t PlanarCodec::estimate_device_bytes(std::size_t n, WorkspaceLayout workspace_layout,
                                               const std::string& codec, std::size_t batch_width) {
  validate_configuration(codec, n);
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  const auto chunk_amplitudes = std::min<std::size_t>(n, std::size_t{1u << 16});
  const auto native_values = 2 * chunk_amplitudes;
  const auto memory = native_memory(native_values);
  const auto batch = batch_memory(n, workspace_layout, batch_width).workspace_bytes;
  const auto scratch = batch_width && n <= (1u << 16)
      ? batch_scratch_bytes(partial_count(chunk_amplitudes)) : 0u;
  std::uint64_t bytes = std::uint64_t(chunk_amplitudes) * sizeof(float2) +
      memory.packet_bytes + reduction_bytes(partial_count(chunk_amplitudes)) +
      memory.workspace_bytes + batch + scratch;
  if (workspace_layout == WorkspaceLayout::kSoA)
    bytes += std::uint64_t(n) * sizeof(float2);
  if (n > (1u << 16)) {
    // Per-chunk AoS staging/decoded scratch and the whole-block payload buffer.
    bytes += std::uint64_t(native_values) * sizeof(float) * 2 +
             std::uint64_t(n) * sizeof(float2);
  }
  return bytes;
}
std::uint64_t PlanarCodec::estimate_host_bytes(std::size_t n, WorkspaceLayout workspace_layout,
                                             const std::string& codec, std::size_t batch_width) {
  validate_configuration(codec, n);
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  const auto chunk_amplitudes = std::min<std::size_t>(n, std::size_t{1u << 16});
  return native_memory(2 * chunk_amplitudes).host_workspace_bytes +
         batch_memory(n, workspace_layout, batch_width).host_workspace_bytes;
}
std::uint64_t PlanarCodec::workspace_bytes() const noexcept { return impl_->total_bytes; }
std::uint64_t PlanarCodec::host_workspace_bytes() const noexcept { return impl_->host_bytes; }
std::size_t PlanarCodec::prepare_budget_encode_batch(
    const std::vector<ConstComplexView>& inputs, const PlanarWindowBudget& budget,
    void (*after_submit)(void*), void* user) {
  impl_->require_device();
  return impl_->prepare_budget_batch(inputs, budget, after_submit, user);
}

std::size_t PlanarCodec::inspect_budget_packet_bytes(const std::vector<ConstComplexView>& inputs,
                                                     std::vector<std::size_t>& sizes) {
  auto& p=*impl_;
  if (inputs.empty() || inputs.size()!=p.prepared_count || p.current_prepared || p.next_prepared ||
      p.multichunk || !p.batch_width)
    throw std::logic_error("compqsim: invalid prepared native byte quote");
  if (!p.prepared[0].has_scan) {
    // The exact terminal path exits before its scan. Obtain actual Zero
    // flags without generating a new packet or interpreting empty flags.
    with_batch_width(inputs.size(), [&](auto shape) {
      p.scan_encode_batch<decltype(shape)::value>(inputs,p.batch_scratch);
    });
  }
  sizes.resize(inputs.size());
  std::size_t sum=0;
  using communication::kEnvelopePrefixSize;
  const auto raw=p.n*sizeof(float2);
  for (std::size_t i=0; i<inputs.size(); ++i) {
    const auto& block=p.prepared[i];
    if (!block.has_scan) throw std::logic_error("compqsim: missing native byte quote scan");
    std::size_t payload=0;
    if (block.scan.flags[2] || block.scan.flags[3]) {
      payload=raw;
      float eb=0.f;
      const int index=block.packet_index;
      if (index>=0 && !block.scan.flags[0] && !block.scan.flags[1] &&
          !block.packet_check.invalid_header &&
          normalize_bound(block.bound,eb) && geometry_supported(p.native_values)) {
        const auto& slot=*p.batch_slots[i/blocks_per_slot(p.batch_width)];
        const auto length=slot.lengths[index]+compression::kInterleavedParamsBytes;
        if (length<raw) {
          if (!block.quality_ready)
            throw std::logic_error("compqsim: native byte quote requires certified preview");
          if (!p.unpack_quality(block.quality).moments.nonfinite) payload=length;
        }
      }
    }
    sizes[i]=payload+kEnvelopePrefixSize;
    sum+=sizes[i];
  }
  return sum;
}

void PlanarCodec::configure_live_quote_screen(std::size_t real_bytes) {
  impl_->live_quote_screen_limit=real_bytes;
  impl_->live_quote_screen_skipped=false;
}

bool PlanarCodec::live_quote_screen_skipped() const {
  return impl_->live_quote_screen_skipped;
}

void PlanarCodec::discard_budget_packet() {
  auto& p=*impl_;
  if (p.current_prepared || p.next_prepared)
    throw std::logic_error("compqsim: cannot discard a partially consumed PFPL quote");
  p.next_prepared=p.prepared_count;
  p.check_budget_output=false;
  p.budget_actual={};
}

PlanarEncodeResult PlanarCodec::encode_prepared(std::size_t index,
    std::optional<compression::unified_window::Moments>* final_moments) {
  if (final_moments) final_moments->reset();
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
  p.require_device();
  auto result = p.finish_prepared(block);


  if (shadow_debit_enabled() && final_proof_use_stock) {
    final_proof_use_stock=false;
    const auto& y=result.quality.moments;
    std::fprintf(stderr,"PROOF_STOCK stage=%zu trial=%u block=%llu ordinal=%zu try=%u repaired=0 "
        "half=%.17g kind=%s n=%.17g q=%.17g e=%.17g\n",final_proof_stage,final_proof_attempt,
        static_cast<unsigned long long>(final_proof_id(block.input.aos)),p.shadow_ordinal,p.shadow_attempts,
        double(block.bound),
        result.meta.codec.c_str(),y.n,y.o,y.e);
  }
  if (shadow_debit_enabled() && p.shadow_ordinal) {
    if (result.meta.codec==compression::kCodecNative) {
      ++p.shadow_native;
      const auto& check=block.packet_check;
      const auto* params=std::get_if<compression::InterleavedParams>(&result.meta.params);
      if (p.shadow_attempts==1 && params && check.shadow_observed && check.shadow_half==double(block.bound)) {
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
          !p.unified_allows(actual.n,actual.q,actual.error) ||
          (!compression::unified_window::stage_gain_requested() &&
           !(actual.q >= p.window_budget.norm_lo * actual.n * (1. - roundoff) &&
             actual.q <= p.window_budget.norm_hi * actual.n * (1. + roundoff))))
        throw std::logic_error("compqsim: budget-only writeback disagrees with certified preview");
      ++p.budget_counters.consumed;
      p.check_budget_output = false;
      if (final_moments) *final_moments = actual;
    }
  }

  result.stats.prepared_scan = block.has_scan;
  result.stats.compress_ms += block.encode_ms;
  result.stats.validation_ms += block.decode_ms + block.quality_ms;
  if (p.workspace_layout == WorkspaceLayout::kAoS) result.stats.validation_ms += block.scan_ms;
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
    if (meta.codec != p.codec)
      throw std::invalid_argument("compqsim: packet codec differs from the selected profile");
    const auto* params = std::get_if<compression::InterleavedParams>(&meta.params);
    float effective = 0.0f;
    if (!params || !normalize_bound(params->error_bound, effective) ||
        double(effective) != params->error_bound)
      throw std::invalid_argument("compqsim: invalid interleaved decode metadata");
    const auto decode_chunk = [&](const void* source, std::size_t length, double bound,
                                  float* destination) {
      if (!length || length > p.packets[0].bytes)
        throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
      if (source != p.packets[0].data)
        checked(hipMemcpyAsync(p.packets[0].data, source, length,
                               hipMemcpyDeviceToDevice, p.stream), "align interleaved packet");
      p.decompress_plane(0, length, bound, destination);
    };
    if (!p.multichunk) {
      if (meta.payload_len > p.packets[0].bytes)
        throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
      if (p.workspace_layout == WorkspaceLayout::kSoA) {
        decode_chunk(packet, meta.payload_len, params->error_bound,
                     reinterpret_cast<float*>(p.concat.data));
        hipLaunchKernelGGL(unpack_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                           static_cast<const float2*>(p.concat.data), p.n, output);
        checked(hipGetLastError(), "unpack native block");
      } else {
        decode_chunk(packet, meta.payload_len, params->error_bound,
                     reinterpret_cast<float*>(output.aos));
      }
      checked(hipStreamSynchronize(p.stream), "finish decode");
      return;
    }
    const std::size_t header = compression::native_directory_bytes(meta.amplitude_count);
    if (meta.payload_len < header || meta.payload_len <= header)
      throw std::invalid_argument("compqsim: invalid native chunk directory");
    std::vector<unsigned char> directory(header);
    checked(hipMemcpyAsync(directory.data(), packet, header,
                           hipMemcpyDeviceToHost, p.stream), "read native chunk directory");
    checked(hipStreamSynchronize(p.stream), "finish native chunk directory read");
    const auto read_u32 = [&](std::size_t offset) {
      return std::uint32_t(directory[offset]) |
          (std::uint32_t(directory[offset + 1]) << 8) |
          (std::uint32_t(directory[offset + 2]) << 16) |
          (std::uint32_t(directory[offset + 3]) << 24);
    };
    if (read_u32(0) != p.chunk_count)
      throw std::invalid_argument("compqsim: native chunk count differs from geometry");
    std::vector<std::uint32_t> offsets(p.chunk_count);
    std::vector<float> bounds(p.chunk_count);
    float maximum = 0.0f;
    for (std::uint32_t c = 0; c < p.chunk_count; ++c) {
      const auto base = compression::kNativeChunkCountBytes + c * compression::kNativeChunkDirectoryEntryBytes;
      offsets[c] = read_u32(base);
      const std::uint32_t bits = read_u32(base + 4);
      float bound = 0.0f;
      std::memcpy(&bound, &bits, sizeof(bound));
      if (!(bound > 0.0f) || !std::isfinite(bound))
        throw std::invalid_argument("compqsim: invalid native chunk bound");
      bounds[c] = bound;
      maximum = std::max(maximum, bound);
    }
    if (double(maximum) != params->error_bound)
      throw std::invalid_argument("compqsim: native chunk bounds differ from block bound");
    const auto* base_pointer = static_cast<const unsigned char*>(packet);
    for (std::uint32_t c = 0; c < p.chunk_count; ++c) {
      const std::uint32_t offset = offsets[c];
      const std::uint32_t next = c + 1 < p.chunk_count ? offsets[c + 1]
                                                       : std::uint32_t(meta.payload_len);
      if (c == 0 && offset != header)
        throw std::invalid_argument("compqsim: native chunk offsets are not contiguous");
      if (next <= offset || next > meta.payload_len)
        throw std::invalid_argument("compqsim: native chunk extents are not increasing");
      const std::size_t length = std::size_t(next - offset);
      if (length > p.packets[0].bytes)
        throw std::invalid_argument("compqsim: native chunk exceeds decode capacity");
      const std::size_t chunk_start = std::size_t(c) * p.chunk_amplitudes;
      float* destination = nullptr;
      if (p.workspace_layout == WorkspaceLayout::kSoA) {
        destination = reinterpret_cast<float*>(p.trial[0].data);
      } else {
        destination = reinterpret_cast<float*>(output.aos + chunk_start);
      }
      decode_chunk(base_pointer + offset, length, bounds[c], destination);
      if (p.workspace_layout == WorkspaceLayout::kSoA) {
        const auto view = offset_view(output, chunk_start);
        hipLaunchKernelGGL(unpack_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                           static_cast<const float2*>(p.trial[0].data), p.chunk_amplitudes, view);
        checked(hipGetLastError(), "unpack native chunk");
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
  // The multichunk and SoA paths currently use the scalar decode route; the
  // batched AoS worker path below keeps its packed full-block geometry.
  if (p.multichunk || p.workspace_layout == WorkspaceLayout::kSoA) {
    for (const auto& item : items) decode(*item.meta, item.device_payload, item.output);
    return 0;
  }
  const auto decode_batch = [&](auto shape) {
    constexpr auto Width = decltype(shape)::value;
    if (p.current_prepared || p.next_prepared < p.prepared_count)
      throw std::logic_error("compqsim: native reload overlaps prepared encoding");
    std::array<NativeReloadBatch<Width>, kWorkerSlots> batches{};
    std::array<std::size_t, kWorkerSlots> counts{};

    static const bool fast_reload=[] {
      const auto* value=std::getenv("COMPQSIM_PFPL_BUDGET_FAST_RELOAD");
      return !value || value[0]=='1';
    }();
    const bool b16_aos=p.codec==compression::kCodecNative && p.n==(1u<<16) &&
                       p.workspace_layout==WorkspaceLayout::kAoS;
    const bool fast=b16_aos && fast_reload;
    NativeBatchDrain drain{p.stream, p.batch_slots};
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& item = items[i];
      const auto& meta = *item.meta;
      compression::validate_block_meta(meta);
      if (!item.output.aos || meta.amplitude_count != p.n ||
          (meta.payload_len && !item.device_payload))
        throw std::invalid_argument("compqsim: invalid native reload buffers or count");
      if (meta.codec != p.codec)
        throw std::invalid_argument("compqsim: native reload metadata does not match context");
      const auto slot_index = i / blocks_per_slot(width);
      auto& slot = *p.batch_slots[slot_index];
      auto add_native = [&](const unsigned char* packet, std::size_t length, double bound,
                            float* output, unsigned plane) {
        (void)plane;
        float effective = 0.0f;
        if (!length || length > p.packets[0].bytes || !normalize_bound(bound, effective) ||
            double(effective) != bound)
          throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
        auto& count = counts[slot_index];
        if (count >= Width || count >= slot.capacity)
          throw std::logic_error("compqsim: native reload slot exceeds descriptor capacity");
        const auto index = count++;
        batches[slot_index].planes[index] = {packet, output, length, bound};
      };
      const auto* packet = static_cast<const unsigned char*>(item.device_payload);
      const auto* params = std::get_if<compression::InterleavedParams>(&meta.params);
      if (!params) throw std::invalid_argument("compqsim: missing native interleaved parameters");
      add_native(packet, meta.payload_len, params->error_bound,
                 reinterpret_cast<float*>(item.output.aos), 0);
    }

    drain.complete = true;
    const auto result = reload_native_batches(batches, counts, p.batch_slots, p.stream,
        p.reload_ready.event, p.native_values, fast,
        [&](const NativeReloadPlane& plane) {
          checked(hipMemcpyAsync(p.packets[0].data, plane.packet, plane.bytes,
                                 hipMemcpyDeviceToDevice, p.stream), "align singleton native reload");
          p.decompress_plane(0, plane.bytes, plane.bound, plane.output);
        });
    if (fast && result.streams) {
      auto& metrics = p.reload_measurements;
      ++metrics.batches;
      metrics.workers += result.workers;
      metrics.blocks += result.streams;
    }
    return result.streams;
  };
  if (items.size() >= 2 && width) return with_batch_width(width, decode_batch);
  for (const auto& item : items) decode(*item.meta, item.device_payload, item.output);
  return 0;
}

}  // namespace compqsim::backend::hip
