// PlanarCodec 设备核函数边界与 Impl 准备/编码实现。
#include "backend/hip/codec/planar_codec_internal.hpp"
#include "backend/hip/codec/engine/batch_codec.hpp"

namespace compqsim::backend::hip {

namespace {
using native_codec::CheckedPreview;
#include "backend/hip/codec/planar_kernels.inc"
}  // namespace

void PreviewReadback::allocate(std::size_t count) {
  void* address = nullptr;
  checked(hipHostMalloc(&address, count * sizeof(native_codec::CheckedPreview), hipHostMallocMapped),
          "allocate native certificate readback");
  host = static_cast<native_codec::CheckedPreview*>(address);
  checked(hipHostGetDevicePointer(&address, host, 0), "map native certificate readback");
  device = static_cast<native_codec::CheckedPreview*>(address);
}

void launch_pack_planes(unsigned grid, unsigned threads, hipStream_t stream,
                        ConstComplexView input, std::size_t n, float2* output) {
  hipLaunchKernelGGL(pack_planes, dim3(grid), dim3(threads), 0, stream, input, n, output);
}

void launch_unpack_planes(unsigned grid, unsigned threads, hipStream_t stream,
                          const float2* input, std::size_t n, ComplexView output) {
  hipLaunchKernelGGL(unpack_planes, dim3(grid), dim3(threads), 0, stream, input, n, output);
}

std::uint64_t* PlanarCodec::Impl::dither_replay_position() noexcept {
  return dither_key_replay_ ? &dither_replay_position_ : nullptr;
}


bool PlanarCodec::Impl::unified_allows(long double n, long double q, long double error) const {
  namespace uw = compression::unified_window;
  return uw::guarded_proposal_accepts({n,q,error},window_budget.credit,
      window_budget.stage_gain_cap, nullptr, window_budget.bound);
}


template <WorkspaceLayout InputLayout>
BlockQuality PlanarCodec::Impl::exact_quality(ConstComplexView input) {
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

template <std::size_t Width>
double PlanarCodec::Impl::scan_encode_batch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch) {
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

template <std::size_t Width>
void PlanarCodec::Impl::measure_multichunk_moments_and_headers(std::size_t candidate_count,
                                            const NativePreparedInputs<Width>& header_inputs,
                                            const NativeQualityViews<Width>& views,
                                            std::array<Reduction, Width>& moment_rows,
                                            std::array<Reduction, Width>& header_rows) {
  auto& scratch = batch_scratch;
  const auto partial_count = candidate_count * blocks;
  const auto required = partial_count * sizeof(Reduction) +
      2 * candidate_count * sizeof(Reduction) +
      candidate_count * sizeof(QualityReduction) +
      candidate_count * sizeof(Reduction);
  if (required > scratch.bytes)
    throw std::logic_error("compqsim: multichunk quality scratch exceeds allocation");
  auto* partial = static_cast<Reduction*>(scratch.data);
  auto* rows = partial + partial_count;
  auto* quality = reinterpret_cast<QualityReduction*>(rows + candidate_count);
  auto* headers = reinterpret_cast<Reduction*>(quality + candidate_count);
  hipLaunchKernelGGL((validate_prepared_native<Width>), dim3(1, unsigned(candidate_count)),
                     dim3(1), 0, stream, header_inputs, native_values, headers);
  checked(hipGetLastError(), "multichunk prepared header launch");
  const dim3 per_stream(blocks, unsigned(candidate_count));
  if (workspace_layout == WorkspaceLayout::kSoA) {
    hipLaunchKernelGGL((moments_native_batch<Width, WorkspaceLayout::kSoA>),
                       per_stream, dim3(kThreads), 0, stream, views,
                       chunk_amplitudes, partial);
  } else {
    hipLaunchKernelGGL((moments_native_batch<Width, WorkspaceLayout::kAoS>),
                       per_stream, dim3(kThreads), 0, stream, views,
                       chunk_amplitudes, partial);
  }
  checked(hipGetLastError(), "multichunk stream moments launch");
  hipLaunchKernelGGL(reduce_batch_rows, dim3(unsigned(candidate_count)),
                     dim3(kThreads), 0, stream, partial, blocks, rows);
  checked(hipGetLastError(), "multichunk stream moments reduction launch");
  checked(hipMemcpyAsync(moment_rows.data(), rows,
                         candidate_count * sizeof(Reduction),
                         hipMemcpyDeviceToHost, stream), "read multichunk stream moments");
  checked(hipMemcpyAsync(header_rows.data(), headers,
                         candidate_count * sizeof(Reduction),
                         hipMemcpyDeviceToHost, stream), "read multichunk stream headers");
  checked(hipStreamSynchronize(stream), "finish multichunk stream moments");
}

template <std::size_t Width>
void PlanarCodec::Impl::measure_multichunk_residuals(std::size_t candidate_count,
                                  const NativeQualityViews<Width>& views,
                                  const std::array<QualityReduction, Width>& projected,
                                  std::array<Reduction, Width>& tail_rows) {
  auto& scratch = batch_scratch;
  const auto partial_count = candidate_count * blocks;
  const auto required = partial_count * sizeof(Reduction) +
      candidate_count * sizeof(Reduction) +
      candidate_count * sizeof(QualityReduction);
  if (required > scratch.bytes)
    throw std::logic_error("compqsim: multichunk residual scratch exceeds allocation");
  auto* partial = static_cast<Reduction*>(scratch.data);
  auto* rows = partial + partial_count;
  auto* quality = reinterpret_cast<QualityReduction*>(rows + candidate_count);
  checked(hipMemcpyAsync(quality, projected.data(),
                         candidate_count * sizeof(QualityReduction),
                         hipMemcpyHostToDevice, stream), "upload multichunk projections");
  const dim3 per_stream(blocks, unsigned(candidate_count));
  if (workspace_layout == WorkspaceLayout::kSoA) {
    hipLaunchKernelGGL((residuals_native_batch<Width, WorkspaceLayout::kSoA>),
                       per_stream, dim3(kThreads), 0, stream, views,
                       chunk_amplitudes, partial, quality);
  } else {
    hipLaunchKernelGGL((residuals_native_batch<Width, WorkspaceLayout::kAoS>),
                       per_stream, dim3(kThreads), 0, stream, views,
                       chunk_amplitudes, partial, quality);
  }
  checked(hipGetLastError(), "multichunk stream residuals launch");
  hipLaunchKernelGGL(reduce_batch_rows, dim3(unsigned(candidate_count)),
                     dim3(kThreads), 0, stream, partial, blocks, rows);
  checked(hipGetLastError(), "multichunk stream residuals reduction launch");
  checked(hipMemcpyAsync(tail_rows.data(), rows,
                         candidate_count * sizeof(Reduction),
                         hipMemcpyDeviceToHost, stream), "read multichunk stream residuals");
  checked(hipStreamSynchronize(stream), "finish multichunk stream residuals");
}

PlanarCodec::Impl::Impl(compression::Representation name, std::size_t count, hipStream_t producing_stream,
                        WorkspaceLayout working_layout, std::size_t width, bool dither_replay)
    : codec(name), n(count),
      chunk_amplitudes(std::min(count, std::size_t{1u << 16})),
      chunk_count(compression::native_chunk_count(static_cast<std::uint32_t>(count))),
      multichunk(chunk_count > 1), workspace_layout(working_layout),
      native_values(2 * chunk_amplitudes), batch_width(width), stream(producing_stream),
      blocks(partial_count(chunk_amplitudes)), dither_key_replay_(dither_replay) {
  const auto expected = PlanarCodec::estimate_device_bytes(n, workspace_layout, codec, width);
  checked(hipGetDevice(&device), "get device");
  trial.allocate(std::uint64_t(chunk_amplitudes) * sizeof(float2));
  if (workspace_layout == WorkspaceLayout::kSoA)
    concat.allocate(std::uint64_t(n) * sizeof(float2));
  reduction.allocate(reduction_bytes(blocks));
  const auto requirements = native_memory(native_values);
  const auto capacity = requirements.packet_bytes;
  host_bytes = requirements.host_workspace_bytes;
  packets.allocate(capacity);
  if (capacity) {
    scalar = std::make_unique<native_codec::BatchCodecF32>(native_values, 1, stream);
  }
  if (multichunk) {
    // Per-chunk AoS staging and decoded reconstruction scratch.
    chunk_buffer.allocate(std::uint64_t(native_values) * sizeof(float));
    chunk_decoded.allocate(std::uint64_t(native_values) * sizeof(float));
    // A whole-block persisted native payload is strictly smaller than Raw.
    generic_payload.allocate(std::uint64_t(n) * sizeof(float2));
  }
  total_bytes = trial.bytes + concat.bytes + reduction.bytes +
                packets.bytes +
                chunk_buffer.bytes + chunk_decoded.bytes + generic_payload.bytes +
                (scalar ? scalar->memory_requirements().workspace_bytes : 0);
  if (batch_width) {
    checked(hipEventCreateWithFlags(&reload_ready.event, hipEventDisableTiming),
            "allocate native batch producer fence");
    checked(hipEventCreateWithFlags(&encode_ready.event, hipEventDisableTiming),
            "allocate native encode producer fence");
    batch_scratch.allocate(batch_scratch_bytes(blocks, batch_width, multichunk));
    if (!multichunk) {
      preview.allocate(batch_width);
      host_bytes += batch_width * sizeof(CheckedPreview);
    }
    total_bytes += batch_scratch.bytes;
    for (auto& slot : batch_slots) {
      slot = std::make_unique<NativeBatchSlot>(native_values,
                                              blocks_per_slot(batch_streams_window(batch_width, chunk_count)));
      total_bytes += slot->device_bytes();
      host_bytes += slot->requirements.host_workspace_bytes;
    }
  }
  if (total_bytes != expected) throw std::runtime_error("compqsim: native workspace estimate mismatch");
}


PlanarCodec::Impl::~Impl() {
  // Context owners keep the construction device selected through destruction.
  static_cast<void>(hipStreamSynchronize(stream));
}


void PlanarCodec::Impl::require_device() const {
  int current = -1;
  checked(hipGetDevice(&current), "get current device");
  if (current != device) throw std::logic_error("compqsim: select planar context device");
}


Reduction PlanarCodec::Impl::read_result() {
  Reduction out{};
  checked(hipMemcpyAsync(&out, reduced(), sizeof(out), hipMemcpyDeviceToHost, stream),
          "read reduction");
  checked(hipStreamSynchronize(stream), "finish reduction");
  return out;
}


Reduction PlanarCodec::Impl::finish_reduction() {
  checked(hipGetLastError(), "partial reduction launch");
  hipLaunchKernelGGL(reduce_final, dim3(1), dim3(kThreads), 0, stream,
                     partial(), blocks, reduced());
  checked(hipGetLastError(), "final reduction launch");
  return read_result();
}


BlockQuality PlanarCodec::Impl::exact_quality(ConstComplexView input) {
  if (workspace_layout == WorkspaceLayout::kSoA)
    return exact_quality<WorkspaceLayout::kSoA>(input);
  return exact_quality<WorkspaceLayout::kAoS>(input);
}


const void* PlanarCodec::Impl::pack_raw(ConstComplexView input, std::size_t count) {
  if (!count || count > n) throw std::invalid_argument("compqsim: Raw pack extent exceeds codec block");
  if (workspace_layout == WorkspaceLayout::kAoS) {
    if (!input.aos) throw std::invalid_argument("compqsim: null AoS Raw pack input");
    return input.aos;
  }
  pack_interleaved(input, workspace_layout, count, static_cast<float2*>(concat.data), stream);
  return concat.data;
}


native_codec::BatchQuality PlanarCodec::Impl::quality_output(std::size_t base, std::size_t count) {
  if (blocks > native_codec::BatchQuality::kChunks || base + count > batch_width ||
      (base + count) * blocks * sizeof(Reduction) > batch_scratch.bytes)
    throw std::logic_error("compqsim: invalid native certificate geometry");
  return {static_cast<Reduction*>(batch_scratch.data) + base * blocks, preview.device + base};
}


void PlanarCodec::Impl::submit_certificate(const NativeBatchSlot& slot, std::size_t base, float bound,
                        hipStream_t queue) {
  WorkerInputs inputs;
  for (std::size_t i = 0; i < slot.count; ++i) {
    if (slot.lengths[i])
      inputs.original[i] = reinterpret_cast<const float2*>(slot.sources[i]);
  }
  const auto dst = quality_output(base, slot.count);
  hipLaunchKernelGGL(worker_moments, dim3(blocks, slot.count), dim3(kThreads), 0, queue,
                     inputs, reinterpret_cast<const float2*>(slot.decoded.data), n, dst.partials);
  checked(hipGetLastError(), "native preview moments");
  hipLaunchKernelGGL(certify_worker, dim3(1, slot.count), dim3(32), 0, queue,
                     dst.partials, blocks, dst.reports, slot.packet(0),
                     slot.requirements.packet_stride, bound, unsigned(n * sizeof(float2)));
  checked(hipGetLastError(), "native preview certificate");
}


void PlanarCodec::Impl::collect_certificates(std::size_t streams, bool fused) {
  const auto started = Clock::now();
  const auto width = blocks_per_slot(batch_width);
  std::size_t submitted = 0;
  for (std::size_t i = 0; i < prepared_count; ++i) {
    auto& block = prepared[i];
    const auto index = block.packet_index;
    if (index < 0) continue;
    auto& slot = *batch_slots[i / width];
    if (std::size_t(index) >= slot.count || slot.lengths[index] > slot.requirements.packet_stride)
      throw std::logic_error("compqsim: invalid prepared packet extent");
    ++submitted;
    const auto& report = preview.host[(i / width) * width + index];
    if (!slot.lengths[index] || report.extent != slot.lengths[index]) {
      block.packet_check.invalid_header = true;
      continue;
    }
    QualityReduction q{};
    q.sums = report.sums;
    block.quality_ready = true;
    const auto* m = q.sums.value;
    if (q.sums.flags[0] || !(m[0] > 0.)) {
      block.quality = unpack_quality(q);
      continue;
    }
    q.projection[0] = m[2] / m[0];
    q.projection[1] = m[3] / m[0];
    // With d=y-x and a=projection-1, reuse <x,d> to form ||d-a*x||^2.
    // When cancellation would dominate, measure the residual directly.
    const double a = q.projection[0] - 1., b = q.projection[1];
    const double error = m[4] - 2. * (a * m[5] + b * m[6]) + (a * a + b * b) * m[0];
    if (error >= .01 * m[4] && std::isfinite(error)) {
      q.tail.value[0] = error;
      q.tail.value[1] = m[5] - a * m[0];
      q.tail.value[2] = m[6] - b * m[0];
    } else {
      if (fused) {
        slot.codec.submit_decompression(slot.packet(index), &slot.lengths[index],
                                        slot.decoded_plane(index), 1, block.bound);
        slot.codec.finish_decompression();
      }
      const auto* decoded = reinterpret_cast<const float2*>(slot.decoded_plane(index));
      if (workspace_layout == WorkspaceLayout::kSoA)
        hipLaunchKernelGGL((chunk_residuals<WorkspaceLayout::kSoA>), dim3(blocks), dim3(kThreads),
                           0, stream, block.input, decoded, n, q, partial());
      else
        hipLaunchKernelGGL((chunk_residuals<WorkspaceLayout::kAoS>), dim3(blocks), dim3(kThreads),
                           0, stream, block.input, decoded, n, q, partial());
      q.tail = finish_reduction();
    }
    block.quality = unpack_quality(q);
  }
  if (submitted != streams)
    throw std::logic_error("compqsim: prepared validation stream count changed");
  const auto share = elapsed_ms(started) / streams;
  for (std::size_t i = 0; i < prepared_count; ++i)
    if (prepared[i].quality_ready) prepared[i].quality_ms = share;
}


const float* PlanarCodec::Impl::prepare_pfpl_raw_input(NativeBatchSlot& slot) {
  if (slot.count && slot.requirements.input_stride == chunk_amplitudes * sizeof(float2)) {
    const auto first = reinterpret_cast<std::uintptr_t>(slot.sources[0]);
    bool contiguous = first && !(first & 7u);
    for (std::size_t i = 1; i < slot.count && contiguous; ++i) {
      const auto address = reinterpret_cast<std::uintptr_t>(slot.sources[i]);
      contiguous = address >= first && address - first == i * slot.requirements.input_stride;
    }
    if (contiguous) {
      // Native PFPL reads the input into per-chunk LDS and writes only
      // its own scratch, packet and preview. The current bank stays
      // live through finish_compression, which precedes slot reuse.
      return slot.sources[0];
    }
  }
  for (std::size_t i = 0; i < slot.count; ++i) slot.gather(i);
  return static_cast<const float*>(slot.inputs.data);
}


std::size_t PlanarCodec::Impl::prepare_batch_impl(const std::vector<ConstComplexView>& inputs, double bound,
                               void (*after_submit)(void*), void* user,
                               const Reduction* density_scans,
                               const NativeInputStats* screened,
                               bool stagger_workers) {
  const auto width = batch_width ? batch_width : PlanarCodec::kScanBatchBlocks;
  if (current_prepared || next_prepared != prepared_count || inputs.size() > width)
    throw std::logic_error("compqsim: invalid native encode window");
  prepared_count = inputs.size();
  next_prepared = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    prepared[i] = {};
    prepared[i].input = inputs[i];
    prepared[i].bound = bound;
    if (!window_budget.submit_mask.empty()) {
      // Alignment with inputs was validated at the public entry point.
      prepared[i].external = !window_budget.submit_mask[i];
      if (prepared[i].external)
        prepared[i].external_moments = window_budget.external[i];
    }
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
  using native_codec::DitherRuns;
  static_assert(blocks_per_slot(PlanarCodec::kNativeBatchBlocks) <= 2 * DitherRuns::kPackets);
  std::array<DitherRuns, kWorkerSlots> support{};
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto& block = prepared[i];
    auto& slot = *batch_slots[i / per_slot];
    auto& runs = support[i / per_slot];
    const auto offset = i % per_slot;
    if (offset == DitherRuns::kPackets) runs.split = slot.count;
    // Externally provided slots still participated in the scan and in
    // nomination statistics above, but submit no packet to the workers.
    if (block.external) continue;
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
        if (screened) {
          const bool second = offset >= DitherRuns::kPackets;
          const auto index = block.packet_index - (second ? runs.split : 0);
          runs.flags[second] |= std::uint64_t(screened[i].support_flags >> 1) << (4 * index);
        }
      }
    }
  }

  checked(hipEventRecord(encode_ready.event, stream), "record native encode producer");
  const bool preview_geometry = native_preview_supported(native_values);
  std::size_t streams = 0;
  for (std::size_t worker = 0; worker < batch_slots.size(); ++worker) {
    auto& slot = batch_slots[worker];
    if (!slot->count) continue;
    streams += slot->count;
    checked(hipStreamWaitEvent(slot->worker.handle, encode_ready.event, 0),
            "order native encode after producer");
    const auto* source = prepare_pfpl_raw_input(*slot);
    const auto quality = preview_geometry ? quality_output(worker * per_slot, slot->count)
                                          : native_codec::BatchQuality{};
    slot->codec.submit_compression(source, slot->packets.data, slot->count, eb, nullptr,
                                   preview_geometry, support[worker], quality,
                                   dither_replay_position());
    if (stagger_workers && worker == 0 && batch_slots[1]->count)
      checked(hipEventRecord(encode_ready.event, slot->worker.handle),
              "stagger wide batch encoders");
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
    // Partial-chunk packets have no preview; decode their compact
    // packets explicitly for quality (the batched entry point above
    // handles every whole-chunk width).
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
    if (!preview_geometry) {
      const auto validate = Clock::now();
      for (std::size_t worker = 0; worker < batch_slots.size(); ++worker) {
        const auto& slot = *batch_slots[worker];
        if (slot.count) submit_certificate(slot, worker * per_slot, eb, stream);
      }
      checked(hipStreamSynchronize(stream), "finish decoded packet certificates");
      decode_ms += elapsed_ms(validate);
    }
    collect_certificates(streams, preview_geometry);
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


bool PlanarCodec::Impl::valid_window_budget() const noexcept {
  return window_budget.direction > 0. && window_budget.direction < 1. &&
         window_budget.norm_lo > 0. && window_budget.norm_lo <= 1. &&
         window_budget.norm_hi >= 1. && std::isfinite(window_budget.norm_hi);
}


void PlanarCodec::Impl::upload_multichunk_directory(const std::vector<std::uint32_t>& offsets, float bound,
                                 std::size_t header_bytes, const char* upload_label,
                                 const char* sync_label) {
  std::vector<unsigned char> directory(header_bytes, 0);
  const auto write_u32 = [&](std::size_t at, std::uint32_t value) {
    directory[at] = static_cast<unsigned char>(value & 0xff);
    directory[at + 1] = static_cast<unsigned char>((value >> 8) & 0xff);
    directory[at + 2] = static_cast<unsigned char>((value >> 16) & 0xff);
    directory[at + 3] = static_cast<unsigned char>((value >> 24) & 0xff);
  };
  write_u32(0, chunk_count);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &bound, sizeof(bits));
  for (std::uint32_t c = 0; c < chunk_count; ++c) {
    const auto base = compression::kNativeChunkCountBytes +
        c * compression::kNativeChunkDirectoryEntryBytes;
    write_u32(base, offsets[c]);
    write_u32(base + 4, bits);
  }
  checked(hipMemcpyAsync(generic_payload.data, directory.data(), header_bytes,
                         hipMemcpyHostToDevice, stream), upload_label);
  checked(hipStreamSynchronize(stream), sync_label);
}


void PlanarCodec::Impl::append_multichunk_stream(StreamEntry& entry) {
  auto& slot = *batch_slots[entry.slot];
  if (workspace_layout == WorkspaceLayout::kSoA) {
    auto* destination = reinterpret_cast<float2*>(
        static_cast<unsigned char*>(slot.inputs.data) +
        slot.count * slot.requirements.input_stride);
    pack_interleaved(entry.input, WorkspaceLayout::kSoA, chunk_amplitudes,
                     destination, stream);
    entry.packet_index = slot.append(reinterpret_cast<const float*>(destination));
  } else {
    entry.packet_index =
        slot.append(reinterpret_cast<const float*>(entry.input.aos));
  }
}


std::size_t PlanarCodec::Impl::submit_and_finish_multichunk_slots(float eb, bool preview_geometry,
                                               void (*early_submit)(void*),
                                               void* submit_user) {
  checked(hipEventRecord(encode_ready.event, stream), "record native encode producer");
  std::size_t submitted = 0;
  for (auto& slot : batch_slots) {
    if (!slot->count) continue;
    submitted += slot->count;
    checked(hipStreamWaitEvent(slot->worker.handle, encode_ready.event, 0),
            "order native encode after producer");
    const auto* source = prepare_pfpl_raw_input(*slot);
    auto* reconstruction =
        preview_geometry ? static_cast<float*>(slot->decoded.data) : nullptr;
    slot->codec.submit_compression(source, slot->packets.data, slot->count, eb,
                                   reconstruction, true, {}, {}, dither_replay_position());
  }
  if (submitted && early_submit) early_submit(submit_user);
  for (auto& slot : batch_slots) {
    if (!slot->count) continue;
    slot->codec.finish_compression(slot->lengths.data(), true);
  }
  return submitted;
}


std::size_t PlanarCodec::Impl::prepare_multichunk_batch(const std::vector<ConstComplexView>& inputs,
                                     const PlanarWindowBudget& budget,
                                     void (*after_submit)(void*), void* user) {
  if (inputs.size() != 1)
    throw std::logic_error("compqsim: multichunk preparation requires one input");
  if (current_prepared || next_prepared != prepared_count)
    throw std::logic_error("compqsim: unfinished budget-only window");
  window_budget = budget;
  check_budget_output = false;
  budget_actual = {};
  prepared_count = 1;
  next_prepared = 0;
  prepared[0] = {};
  prepared[0].input = inputs[0];
  if (!window_budget.submit_mask.empty() && !window_budget.submit_mask[0]) {
    prepared[0].external = true;
    prepared[0].external_moments = window_budget.external[0];
    return 0;
  }
  const auto scan = scan_exact_input(inputs[0]);
  prepared[0].scan = scan;
  prepared[0].has_scan = true;
  if (scan.flags[0] || scan.flags[1]) return 0;
  if (!scan.flags[2] && !scan.flags[3]) return 0;
  if (!valid_window_budget())
    return 0;
  const auto plan = nominate_single_scan(scan);
  if (!(plan.half > 0.f)) return 0;
  const auto attempt = [&](float half) -> bool {
    prepared[0].multichunk_native = false;
    prepared[0].quality_ready = false;
    prepared[0].quality = {};
    float eb = 0.f;
    if (!normalize_bound(double(half), eb)) return false;
    const std::uint64_t raw_bytes = std::uint64_t(n) * 8;
    const std::size_t header = compression::native_directory_bytes(
        static_cast<std::uint32_t>(n));
    std::vector<std::uint32_t> offsets(chunk_count);
    std::vector<std::size_t> lengths(chunk_count);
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
      scalar->submit_compression(source, packets.data, 1, eb);
      std::size_t length = 0;
      scalar->finish_compression(&length, true);
      if (!length || length >= chunk_amplitudes * 8 || length > packets.bytes)
        return false;
      if (offset + length + compression::kInterleavedParamsBytes >= raw_bytes ||
          offset + length > generic_payload.bytes)
        return false;
      offsets[c] = static_cast<std::uint32_t>(offset);
      lengths[c] = length;
      checked(hipMemcpyAsync(static_cast<unsigned char*>(generic_payload.data) + offset,
                             packets.data, length, hipMemcpyDeviceToDevice, stream),
              "assemble multichunk native payload");
      scalar->submit_decompression(packets.data, &length,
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
      checked(hipMemcpyAsync(packets.data,
                             static_cast<const unsigned char*>(generic_payload.data) + offsets[c],
                             length, hipMemcpyDeviceToDevice, stream),
              "reload multichunk quality packet");
      scalar->submit_decompression(packets.data, &length,
                                   reinterpret_cast<float*>(chunk_decoded.data), 1, eb);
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
    prepared[0].quality = unpack_quality(qr);
    prepared[0].quality_ready = true;
    prepared[0].multichunk_native = true;
    prepared[0].multichunk_length = static_cast<std::uint32_t>(offset);
    prepared[0].multichunk_bound = eb;
    const auto& measured = prepared[0].quality.moments;
    if (measured.nonfinite || !(measured.n > 0. && measured.o > 0.) ||
        !(measured.e >= 0.))
      return false;
    if (!unified_allows(scan.value[0], measured.o, measured.e)) return false;
    upload_multichunk_directory(offsets, eb, header, "upload multichunk directory", "finish multichunk directory upload");
    check_budget_output = true;
    return true;
  };
  const bool done = try_rate_pitch_schedule(plan, attempt);
  prepared[0].bound = done ? double(prepared[0].multichunk_bound) : 0.;
  if (!done) {
    prepared[0].multichunk_native = false;
    prepared[0].quality_ready = false;
    return 0;
  }
  if (after_submit) after_submit(user);
  return 1;
}


std::size_t PlanarCodec::Impl::prepare_multichunk_batched(const std::vector<ConstComplexView>& inputs,
                                       const PlanarWindowBudget& budget,
                                       void (*after_submit)(void*), void* user) {
  if (current_prepared || next_prepared != prepared_count)
    throw std::logic_error("compqsim: unfinished budget-only window");
  if (inputs.size() > batch_width)
    throw std::logic_error("compqsim: multichunk batch exceeds batch width");
  window_budget = budget;
  check_budget_output = false;
  budget_actual = {};
  prepared_count = inputs.size();
  next_prepared = 0;
  stream_count_ = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    prepared[i] = {};
    prepared[i].input = inputs[i];
    if (!window_budget.submit_mask.empty()) {
      // Alignment with inputs was validated at the public entry point.
      prepared[i].external = !window_budget.submit_mask[i];
      if (prepared[i].external)
        prepared[i].external_moments = window_budget.external[i];
    }
  }
  const auto reset_raw = [&] {
    for (std::size_t i = 0; i < prepared_count; ++i) {
      prepared[i].multichunk_native = false;
      prepared[i].quality_ready = false;
      prepared[i].bound = 0.;
    }
    stream_count_ = 0;
  };
  if (!valid_window_budget()) {
    with_batch_width(inputs.size(), [&](auto shape) {
      scan_encode_batch<decltype(shape)::value>(inputs, batch_scratch);
    });
    reset_raw();
    return 0;
  }
  credit_safe_half = 0.f;
  const auto plan = with_batch_width(inputs.size(), [&](auto shape) {
    return nominate_rate_pitch<decltype(shape)::value>(inputs, batch_scratch);
  });
  if (!(plan.half > 0.f)) {
    reset_raw();
    return 0;
  }
  BudgetHandoff handoff{after_submit, user};
  const auto early_submit = after_submit ? &BudgetHandoff::after_first_submit : nullptr;
  void* submit_user = early_submit ? static_cast<void*>(&handoff) : user;
  std::size_t submitted_streams = 0;
  const auto attempt = [&](float half) -> bool {
    reset_raw();
    float eb = 0.f;
    if (!normalize_bound(double(half), eb)) return false;
    NativeBatchDrain drain{stream, batch_slots};
    for (auto& slot : batch_slots) slot->count = 0;
    const auto per_slot = blocks_per_slot(batch_streams_window(batch_width, chunk_count));
    for (std::size_t li = 0; li < inputs.size(); ++li) {
      // Externally provided logical blocks map to no substreams at all;
      // their preview moments enter certification via certify (external
      // branch), exactly like the single-stream path.
      if (prepared[li].external) continue;
      const auto& scan = prepared[li].scan;
      if (scan.flags[0] || scan.flags[1]) continue;
      if (!scan.flags[2] && !scan.flags[3]) continue;
      for (std::uint32_t c = 0; c < chunk_count; ++c) {
        StreamEntry entry;
        entry.logical = li;
        entry.chunk = c;
        entry.input = offset_view(inputs[li], std::size_t(c) * chunk_amplitudes);
        entry.slot = stream_count_ / per_slot;
        append_multichunk_stream(entry);
        if (stream_count_ >= streams_.size())
          throw std::logic_error("compqsim: multichunk batch exceeds stream window");
        streams_[stream_count_++] = entry;
      }
    }
    if (!stream_count_) return false;
    submitted_streams = submit_and_finish_multichunk_slots(
        eb, native_preview_supported(native_values), early_submit, submit_user);
    for (std::size_t si = 0; si < stream_count_; ++si) {
      auto& entry = streams_[si];
      const auto& slot = *batch_slots[entry.slot];
      entry.length = entry.packet_index >= 0
          ? slot.lengths[static_cast<std::size_t>(entry.packet_index)] : 0;
    }
    // Per-stream header validation and quality, aggregated per logical.
    std::array<std::size_t, PlanarCodec::kNativeBatchBlocks> candidates{};
    std::size_t candidate_count = 0;
    std::array<bool, PlanarCodec::kNativeBatchBlocks> logical_bad{};
    for (std::size_t si = 0; si < stream_count_; ++si) {
      auto& entry = streams_[si];
      if (entry.packet_index < 0 || !entry.length ||
          entry.length >= chunk_amplitudes * sizeof(float2)) {
        entry.packet_invalid = true;
        logical_bad[entry.logical] = true;
        continue;
      }
      candidates[candidate_count++] = si;
    }
    if (!candidate_count) return false;
    std::array<Reduction, PlanarCodec::kNativeBatchBlocks> agg_sums{};
    std::array<Reduction, PlanarCodec::kNativeBatchBlocks> agg_tails{};
    std::array<double, PlanarCodec::kNativeBatchBlocks> proj_re{};
    std::array<double, PlanarCodec::kNativeBatchBlocks> proj_im{};
    with_batch_width(candidate_count, [&](auto shape) {
      constexpr auto Width = decltype(shape)::value;
      NativePreparedInputs<Width> header_inputs{};
      NativeQualityViews<Width> views{};
      for (std::size_t ci = 0; ci < candidate_count; ++ci) {
        auto& entry = streams_[candidates[ci]];
        const auto& slot = *batch_slots[entry.slot];
        header_inputs.packets[ci] = {slot.packet(static_cast<std::size_t>(entry.packet_index)),
                                     entry.length, double(eb)};
        views.blocks[ci] = {entry.input,
            reinterpret_cast<const float2*>(slot.decoded_plane(
                static_cast<std::size_t>(entry.packet_index)))};
      }
      std::array<Reduction, Width> moment_rows{};
      std::array<Reduction, Width> header_rows{};
      measure_multichunk_moments_and_headers<Width>(candidate_count, header_inputs, views,
                                                    moment_rows, header_rows);
      std::array<QualityReduction, Width> projected{};
      for (std::size_t ci = 0; ci < candidate_count; ++ci) {
        auto& entry = streams_[candidates[ci]];
        entry.packet_invalid = unpack_prepared_check(header_rows[ci]).invalid_header;
        if (entry.packet_invalid) {
          logical_bad[entry.logical] = true;
          continue;
        }
        for (unsigned j = 0; j < 5; ++j)
          agg_sums[entry.logical].value[j] += moment_rows[ci].value[j];
        for (unsigned j = 0; j < 4; ++j)
          agg_sums[entry.logical].flags[j] += moment_rows[ci].flags[j];
        projected[ci].sums = moment_rows[ci];
      }
      for (std::size_t li = 0; li < prepared_count; ++li) {
        const auto& sums = agg_sums[li];
        const bool valid = !sums.flags[0] && sums.value[0] > 0.0;
        proj_re[li] = valid ? sums.value[2] / sums.value[0] : 0.0;
        proj_im[li] = valid ? sums.value[3] / sums.value[0] : 0.0;
      }
      for (std::size_t ci = 0; ci < candidate_count; ++ci) {
        const auto& entry = streams_[candidates[ci]];
        projected[ci].projection[0] = proj_re[entry.logical];
        projected[ci].projection[1] = proj_im[entry.logical];
      }
      std::array<Reduction, Width> tail_rows{};
      measure_multichunk_residuals<Width>(candidate_count, views, projected, tail_rows);
      for (std::size_t ci = 0; ci < candidate_count; ++ci) {
        const auto& entry = streams_[candidates[ci]];
        if (!entry.packet_invalid) {
          for (unsigned j = 0; j < 5; ++j)
            agg_tails[entry.logical].value[j] += tail_rows[ci].value[j];
          for (unsigned j = 0; j < 4; ++j)
            agg_tails[entry.logical].flags[j] += tail_rows[ci].flags[j];
        }
      }
    });
    const std::size_t header_bytes =
        compression::native_directory_bytes(static_cast<std::uint32_t>(n));
    const std::uint64_t raw_bytes = std::uint64_t(n) * 8;
    for (std::size_t li = 0; li < prepared_count; ++li) {
      auto& block = prepared[li];
      if (logical_bad[li]) continue;
      std::uint64_t total = header_bytes;
      bool ok = true;
      std::size_t seen = 0;
      for (std::size_t si = 0; si < stream_count_; ++si) {
        const auto& entry = streams_[si];
        if (entry.logical != li) continue;
        ++seen;
        if (!entry.length || entry.length >= chunk_amplitudes * sizeof(float2)) ok = false;
        total += entry.length;
      }
      if (!ok || seen != chunk_count || total + compression::kInterleavedParamsBytes >= raw_bytes)
        continue;
      QualityReduction qr{};
      qr.sums = agg_sums[li];
      qr.projection[0] = proj_re[li];
      qr.projection[1] = proj_im[li];
      qr.tail = agg_tails[li];
      block.quality = unpack_quality(qr);
      block.quality_ready = true;
      block.multichunk_native = true;
      block.multichunk_length = static_cast<std::uint32_t>(total);
      block.multichunk_bound = eb;
      block.bound = double(eb);
    }
    if (!certify_budget_window()) {
      check_budget_output = false;
      return false;
    }
    check_budget_output = true;
    drain.complete = true;
    return true;
  };
  if (try_rate_pitch_schedule(plan, attempt)) return submitted_streams;
  reset_raw();
  check_budget_output = false;
  return 0;
}


std::size_t PlanarCodec::Impl::prepare_multichunk_single_split(const std::vector<ConstComplexView>& inputs,
                                            const PlanarWindowBudget& budget,
                                            void (*after_submit)(void*), void* user) {
  if (inputs.size() != 1)
    throw std::logic_error("compqsim: split multichunk preparation requires one input");
  if (batch_width != 1)
    throw std::logic_error("compqsim: split multichunk preparation requires batch width one");
  if (current_prepared || next_prepared != prepared_count)
    throw std::logic_error("compqsim: unfinished budget-only window");
  window_budget = budget;
  check_budget_output = false;
  budget_actual = {};
  prepared_count = 1;
  next_prepared = 0;
  stream_count_ = 0;
  prepared[0] = {};
  prepared[0].input = inputs[0];
  if (!window_budget.submit_mask.empty() && !window_budget.submit_mask[0]) {
    prepared[0].external = true;
    prepared[0].external_moments = window_budget.external[0];
    return 0;
  }
  const auto reset_raw = [&] {
    prepared[0].multichunk_native = false;
    prepared[0].multichunk_assembled = false;
    prepared[0].quality_ready = false;
    prepared[0].bound = 0.;
    stream_count_ = 0;
  };
  if (!valid_window_budget()) {
    with_batch_width(inputs.size(), [&](auto shape) {
      scan_encode_batch<decltype(shape)::value>(inputs, batch_scratch);
    });
    reset_raw();
    return 0;
  }
  credit_safe_half = 0.f;
  const auto plan = with_batch_width(inputs.size(), [&](auto shape) {
    return nominate_rate_pitch<decltype(shape)::value>(inputs, batch_scratch);
  });
  if (!(plan.half > 0.f)) {
    reset_raw();
    return 0;
  }
  BudgetHandoff handoff{after_submit, user};
  const auto early_submit = after_submit ? &BudgetHandoff::after_first_submit : nullptr;
  void* submit_user = early_submit ? static_cast<void*>(&handoff) : user;
  std::size_t submitted_streams = 0;
  const auto window_streams = batch_streams_window(batch_width, chunk_count);
  const auto per_slot = blocks_per_slot(window_streams);
  const std::size_t header_bytes =
      compression::native_directory_bytes(static_cast<std::uint32_t>(n));
  const std::uint64_t raw_bytes = std::uint64_t(n) * 8;
  const auto attempt = [&](float half) -> bool {
    reset_raw();
    float eb = 0.f;
    if (!normalize_bound(double(half), eb)) return false;
    if (native_values != 2 * std::size_t{1u << 16}) return false;
    NativeBatchDrain drain{stream, batch_slots};
    std::vector<std::uint32_t> offsets(chunk_count);
    std::vector<std::size_t> lengths(chunk_count, 0);
    std::vector<Reduction> moments(chunk_count, Reduction{});
    Reduction agg_sums{};
    Reduction agg_tails{};
    submitted_streams = 0;
    std::size_t offset_running = header_bytes;
    bool first_submit = true;
    // Pass 1: compress window by window, assemble packets, aggregate
    // per-stream moments into whole-block sums.
    for (std::uint32_t begin = 0; begin < chunk_count; begin += window_streams) {
      const std::uint32_t end =
          std::min(chunk_count, begin + static_cast<std::uint32_t>(window_streams));
      for (auto& slot : batch_slots) slot->count = 0;
      stream_count_ = 0;
      for (std::uint32_t c = begin; c < end; ++c) {
        StreamEntry entry;
        entry.logical = 0;
        entry.chunk = c;
        entry.input = offset_view(inputs[0], std::size_t(c) * chunk_amplitudes);
        entry.slot = (c - begin) / per_slot;
        append_multichunk_stream(entry);
        streams_[stream_count_++] = entry;
      }
      submitted_streams += submit_and_finish_multichunk_slots(
          eb, true, first_submit ? early_submit : nullptr, submit_user);
      first_submit = false;
      bool logical_bad = false;
      for (std::size_t si = 0; si < stream_count_; ++si) {
        auto& entry = streams_[si];
        const auto& slot = *batch_slots[entry.slot];
        entry.length = entry.packet_index >= 0
            ? slot.lengths[static_cast<std::size_t>(entry.packet_index)] : 0;
        lengths[entry.chunk] = entry.length;
        if (entry.packet_index < 0 || !entry.length ||
            entry.length >= chunk_amplitudes * sizeof(float2) ||
            offset_running + entry.length > generic_payload.bytes) {
          logical_bad = true;
          continue;
        }
        offsets[entry.chunk] = static_cast<std::uint32_t>(offset_running);
        checked(hipMemcpyAsync(static_cast<unsigned char*>(generic_payload.data) + offset_running,
                               slot.packet(static_cast<std::size_t>(entry.packet_index)),
                               entry.length, hipMemcpyDeviceToDevice, stream),
                "assemble split multichunk payload");
        offset_running += entry.length;
      }
      if (logical_bad) return false;
      const std::size_t candidate_count = stream_count_;
      bool bad_header = false;
      with_batch_width(candidate_count, [&](auto shape) {
        constexpr auto Width = decltype(shape)::value;
        NativePreparedInputs<Width> header_inputs{};
        NativeQualityViews<Width> views{};
        for (std::size_t ci = 0; ci < candidate_count; ++ci) {
          auto& entry = streams_[ci];
          const auto& slot = *batch_slots[entry.slot];
          header_inputs.packets[ci] = {slot.packet(static_cast<std::size_t>(entry.packet_index)),
                                       entry.length, double(eb)};
          views.blocks[ci] = {entry.input,
              reinterpret_cast<const float2*>(slot.decoded_plane(
                  static_cast<std::size_t>(entry.packet_index)))};
        }
        std::array<Reduction, Width> moment_rows{};
        std::array<Reduction, Width> header_rows{};
        measure_multichunk_moments_and_headers<Width>(candidate_count, header_inputs, views,
                                                      moment_rows, header_rows);
        for (std::size_t ci = 0; ci < candidate_count; ++ci) {
          auto& entry = streams_[ci];
          entry.packet_invalid = unpack_prepared_check(header_rows[ci]).invalid_header;
          if (entry.packet_invalid) {
            bad_header = true;
            continue;
          }
          moments[entry.chunk] = moment_rows[ci];
          for (unsigned j = 0; j < 5; ++j)
            agg_sums.value[j] += moment_rows[ci].value[j];
          for (unsigned j = 0; j < 4; ++j)
            agg_sums.flags[j] += moment_rows[ci].flags[j];
        }
      });
      if (bad_header) return false;
    }
    if (submitted_streams != chunk_count) return false;
    const std::size_t total_length = offset_running;
    if (total_length + compression::kInterleavedParamsBytes >= raw_bytes) return false;
    const bool valid_agg = !agg_sums.flags[0] && agg_sums.value[0] > 0.0;
    if (!valid_agg) return false;
    const double proj_re = agg_sums.value[2] / agg_sums.value[0];
    const double proj_im = agg_sums.value[3] / agg_sums.value[0];
    // Pass 2: decompress the assembled packets window by window and
    // measure residuals against the whole-block projection.
    for (std::uint32_t begin = 0; begin < chunk_count; begin += window_streams) {
      const std::uint32_t end =
          std::min(chunk_count, begin + static_cast<std::uint32_t>(window_streams));
      std::array<std::size_t, kWorkerSlots> counts{};
      for (std::uint32_t c = begin; c < end; ++c) {
        const auto slot_index = (c - begin) / per_slot;
        const auto plane = (c - begin) % per_slot;
        auto& slot = *batch_slots[slot_index];
        checked(hipMemcpyAsync(slot.packet(plane),
                               static_cast<const unsigned char*>(generic_payload.data) + offsets[c],
                               lengths[c], hipMemcpyDeviceToDevice, stream),
                "gather split packet for residuals");
        slot.lengths[plane] = lengths[c];
        ++counts[slot_index];
      }
      checked(hipEventRecord(encode_ready.event, stream), "record split residual producer");
      for (std::size_t worker = 0; worker < batch_slots.size(); ++worker) {
        if (!counts[worker]) continue;
        auto& slot = *batch_slots[worker];
        checked(hipStreamWaitEvent(slot.worker.handle, encode_ready.event, 0),
                "order split residuals after producer");
        slot.codec.submit_decompression(slot.packets.data, slot.lengths.data(),
                                        static_cast<float*>(slot.decoded.data), counts[worker]);
      }
      for (std::size_t worker = 0; worker < batch_slots.size(); ++worker) {
        if (!counts[worker]) continue;
        batch_slots[worker]->codec.finish_decompression();
      }
      const std::size_t candidate_count = end - begin;
      with_batch_width(candidate_count, [&](auto shape) {
        constexpr auto Width = decltype(shape)::value;
        NativeQualityViews<Width> views{};
        std::array<QualityReduction, Width> projected{};
        for (std::size_t ci = 0; ci < candidate_count; ++ci) {
          const std::uint32_t c = begin + static_cast<std::uint32_t>(ci);
          const auto slot_index = (c - begin) / per_slot;
          const auto plane = (c - begin) % per_slot;
          const auto& slot = *batch_slots[slot_index];
          views.blocks[ci] = {offset_view(inputs[0], std::size_t(c) * chunk_amplitudes),
              reinterpret_cast<const float2*>(slot.decoded_plane(plane))};
          projected[ci].sums = moments[c];
          projected[ci].projection[0] = proj_re;
          projected[ci].projection[1] = proj_im;
        }
        std::array<Reduction, Width> tail_rows{};
        measure_multichunk_residuals<Width>(candidate_count, views, projected, tail_rows);
        for (std::size_t ci = 0; ci < candidate_count; ++ci) {
          for (unsigned j = 0; j < 5; ++j)
            agg_tails.value[j] += tail_rows[ci].value[j];
          for (unsigned j = 0; j < 4; ++j)
            agg_tails.flags[j] += tail_rows[ci].flags[j];
        }
      });
    }
    QualityReduction qr{};
    qr.sums = agg_sums;
    qr.projection[0] = proj_re;
    qr.projection[1] = proj_im;
    qr.tail = agg_tails;
    prepared[0].quality = unpack_quality(qr);
    prepared[0].quality_ready = true;
    prepared[0].multichunk_native = true;
    prepared[0].multichunk_assembled = true;
    prepared[0].multichunk_length = static_cast<std::uint32_t>(total_length);
    prepared[0].multichunk_bound = eb;
    prepared[0].bound = double(eb);
    if (!certify_budget_window()) {
      check_budget_output = false;
      return false;
    }
    upload_multichunk_directory(offsets, eb, header_bytes, "upload split multichunk directory", "finish split multichunk directory upload");
    stream_count_ = 0;
    check_budget_output = true;
    drain.complete = true;
    return true;
  };
  if (try_rate_pitch_schedule(plan, attempt)) return submitted_streams;
  reset_raw();
  check_budget_output = false;
  return 0;
}


std::size_t PlanarCodec::Impl::prepare_budget_batch(const std::vector<ConstComplexView>& inputs,
                                 const PlanarWindowBudget& budget,
                                 void (*after_submit)(void*), void* user,
                                 const NativeInputStats* screened,
                                 bool stagger_workers) {
  if (inputs.empty()) return 0;
  if (multichunk) {
    // Batched subpacket submission whenever a batch width is configured;
    // the serial single-block path remains the width-0 fallback. A block
    // wider than one stream window (width one, chunk_count > 32) goes
    // through consecutive windows with whole-block quality aggregation.
    if (batch_width >= 1 && chunk_count > PlanarCodec::kNativeBatchBlocks)
      return prepare_multichunk_single_split(inputs, budget, after_submit, user);
    if (batch_width >= 1) return prepare_multichunk_batched(inputs, budget, after_submit, user);
    return prepare_multichunk_batch(inputs, budget, after_submit, user);
  }
  if (current_prepared || next_prepared != prepared_count)
    throw std::logic_error("compqsim: unfinished budget-only window");
  // Keep the same offer through nomination, retries and final writeback.
  window_budget = budget;
  check_budget_output = false;
  budget_actual = {};
  // The callback runs synchronously at submit, restores this bank and
  // launches only independent gates in the other bank. It does not consume
  // the current packet, which may still be rejected by the certificate.
  BudgetHandoff handoff{after_submit, user};
  const auto early_submit = after_submit ? &BudgetHandoff::after_first_submit : nullptr;
  void* submit_user = early_submit ? static_cast<void*>(&handoff) : user;
  const auto exact = [&] {
    next_prepared = prepared_count;
    // The existing prepared path preserves canonical Zero and Raw at a
    // disabled grid. It does not submit compression with a zero step.
    return prepare_batch_impl(inputs, 0., early_submit, submit_user);
  };
  if (!batch_width || inputs.size() > batch_width || !valid_window_budget())
    return exact();
  credit_safe_half=0.f;
  const auto plan = with_batch_width(inputs.size(), [&](auto shape) {
    return nominate_rate_pitch<decltype(shape)::value>(inputs, batch_scratch, screened);
  });
  if (!(plan.half > 0.f)) return exact();
  std::array<Reduction, PlanarCodec::kNativeBatchBlocks> density_scans;
  // Both paths use the same AoS density scan. It computes no
  // pitch-dependent range result and does not set per-block bounds.
  for (std::size_t i = 0; i < inputs.size(); ++i) density_scans[i] = prepared[i].scan;
  std::size_t planes = 0;
  const auto attempt = [&](float half) -> bool {
    planes = prepare_batch_impl(inputs, half, early_submit, submit_user,
                                density_scans.data(), screened, stagger_workers);
    const bool valid = certify_budget_window();
    if (!valid) {
      next_prepared = prepared_count;
      return false;
    }
    check_budget_output = true;
    // after_submit already ran synchronously at first submit (early_submit).
    return true;
  };
  return try_rate_pitch_schedule(plan, attempt) ? planes : exact();
}


const NativeBatchSlot& PlanarCodec::Impl::prepared_slot(std::size_t index) const {
  return *batch_slots[index / blocks_per_slot(batch_width)];
}


const NativeBatchSlot& PlanarCodec::Impl::prepared_slot() const {
  return prepared_slot(next_prepared - 1);
}


Reduction PlanarCodec::Impl::scan_exact_input(ConstComplexView input) {
  const dim3 grid(blocks), threads(kThreads);
  if (workspace_layout == WorkspaceLayout::kSoA)
    hipLaunchKernelGGL((scan_components<WorkspaceLayout::kSoA>),
                       grid, threads, 0, stream, input, n, partial());
  else
    hipLaunchKernelGGL((scan_components<WorkspaceLayout::kAoS>),
                       grid, threads, 0, stream, input, n, partial());
  return finish_reduction();
}


void PlanarCodec::Impl::decompress_plane(std::size_t length, double eb, float* output) {
  if (!length || length > packets.bytes) throw std::invalid_argument("compqsim: native plane exceeds decode workspace");
  hipLaunchKernelGGL(validate_native_packet, dim3(1), dim3(1), 0, stream,
                     static_cast<const unsigned char*>(packets.data), length,
                     native_values, eb, reduced());
  checked(hipGetLastError(), "native packet validation launch");
  if (read_result().flags[0])
    throw std::invalid_argument("compqsim: invalid native plane header or extent");
  auto* aligned = reinterpret_cast<std::uintptr_t>(output) % 8 == 0 ? output : trial_plane();
  scalar->submit_decompression(packets.data, &length, aligned, 1, eb);
  scalar->finish_decompression();
  if (aligned != output)
    checked(hipMemcpyAsync(output, aligned, native_values * sizeof(float),
                           hipMemcpyDeviceToDevice, stream), "copy aligned native plane output");
}


PlanarCodec::Impl::PreparedOutcome PlanarCodec::Impl::resolve_outcome(PreparedBlock& block, std::size_t index,
                                bool with_moments, const Reduction& scan) {
  PreparedOutcome out;
  const auto finish_outcome = [&] {
    out.wire_bytes = compression::envelope_header_size(out.meta) + out.meta.payload_len;
    return out;
  };
  const auto raw_outcome = [&] {
    out.meta = compression::BlockMeta{};
    out.meta.amplitude_count = std::uint32_t(n);
    out.meta.payload_len = std::uint32_t(n * sizeof(float2));
    if (with_moments) {
      if (!block.exact_quality_cache)
        block.exact_quality_cache = exact_quality(block.input);
      out.quality = *block.exact_quality_cache;
    }
    return finish_outcome();
  };
  if (scan.flags[2] == 0 && scan.flags[3] == 0) {
    out.kind = PreparedOutcome::Kind::kZero;
    out.meta.representation = compqsim::compression::Representation::kZero;
    out.meta.amplitude_count = std::uint32_t(n);
    out.meta.params = compression::ZeroParams{};
    if (with_moments) out.quality = compression::BlockQuality{};
    return finish_outcome();
  }
  if (multichunk) {
    if (!block.multichunk_native) return raw_outcome();
    out.kind = PreparedOutcome::Kind::kMultichunkNative;
    out.meta.representation = codec;
    out.meta.amplitude_count = std::uint32_t(n);
    out.meta.payload_len = block.multichunk_length;
    out.meta.params = compression::InterleavedParams{double(block.multichunk_bound)};
    if (with_moments) out.quality = block.quality;
    return finish_outcome();
  }
  float eb = 0.0f;
  if (scan.flags[0] || scan.flags[1] || !normalize_bound(block.bound, eb))
    return raw_outcome();
  const auto packet_index = block.packet_index;
  if (packet_index < 0 || block.packet_check.invalid_header || !batch_width)
    return raw_outcome();
  const auto& slot = prepared_slot(index);
  const auto length = slot.lengths[std::size_t(packet_index)];
  if (!length || length > packets.bytes)
    throw std::runtime_error("compqsim: invalid native batch packet length");
  out.native_attempted = true;
  const bool shorter = length + compression::kInterleavedParamsBytes < n * sizeof(float2);
  if (!block.quality_ready) {
    if (shorter)
      throw std::logic_error("compqsim: prepared native packet is missing its certified preview");
    return raw_outcome();
  }
  const auto& measured = block.quality;
  out.quality_checked = true;
  if (measured.moments.nonfinite) {
    out.abs_rejected = true;
    return raw_outcome();
  }
  if (!shorter) return raw_outcome();
  out.kind = PreparedOutcome::Kind::kNative;
  out.packet_index = packet_index;
  out.meta.representation = codec;
  out.meta.amplitude_count = std::uint32_t(n);
  out.meta.payload_len = std::uint32_t(length);
  out.meta.params = compression::InterleavedParams{double(eb)};
  if (with_moments) out.quality = measured;
  return finish_outcome();
}


PlanarCodec::Impl::PreparedOutcome PlanarCodec::Impl::prepared_outcome(std::size_t index, bool with_moments) {
  auto& block = prepared[index];
  if (block.external)
    throw std::logic_error("compqsim: externally provided slot has no generic outcome");
  if (!block.has_scan)
    throw std::logic_error("compqsim: prepared outcome requires a completed scan");
  return resolve_outcome(block, index, with_moments, block.scan);
}


PlanarEncodeResult PlanarCodec::Impl::raw_cached(ConstComplexView input, PlanarEncodeStats stats,
                              PreparedBlock& block) {
  if (!block.exact_quality_cache) return raw(input, stats);
  PlanarEncodeResult result;
  result.meta.amplitude_count = std::uint32_t(n);
  result.meta.payload_len = std::uint32_t(n * sizeof(float2));
  result.device_payload = pack_raw(input, n);
  stats.raw_fallback = true;
  stats.native_streams = 0;
  result.quality = *block.exact_quality_cache;
  result.stats = stats;
  return result;
}


void PlanarCodec::Impl::budget_advance(const compression::unified_window::Moments& step,
                    std::optional<compression::unified_window::Moments>* final_moments) {
  if (!check_budget_output) return;
  auto& actual = budget_actual;
  actual.n += step.n;
  actual.q += step.q;
  actual.error += step.error;
  actual.valid = actual.valid && step.valid;
  if (next_prepared == prepared_count) {
    const bool all_zero = actual.n == 0.L && actual.q == 0.L && actual.error == 0.L;
    if (!all_zero && (!(actual.n > 0.L && actual.q > 0.L) ||
        !unified_allows(actual.n,actual.q,actual.error)))
      throw std::logic_error("compqsim: budget-only writeback disagrees with certified preview");
    check_budget_output = false;
    if (final_moments) *final_moments = actual;
  }
}


void PlanarCodec::Impl::skip_prepared(std::size_t index) {
  if (current_prepared || index != next_prepared || index >= prepared_count)
    throw std::logic_error("compqsim: invalid prepared skip order");
  check_budget_output = false;
  ++next_prepared;
}


PlanarEncodeResult PlanarCodec::Impl::finish_prepared(PreparedBlock& block) {
  const auto input = block.input;
  const bool valid_input = workspace_layout == WorkspaceLayout::kSoA
      ? input.real && input.imaginary : input.aos != nullptr;
  if (!valid_input)
    throw std::invalid_argument("compqsim: invalid prepared codec input");

  PlanarEncodeStats stats;
  auto started = Clock::now();
  const auto scan = block.has_scan ? block.scan : scan_exact_input(input);
  stats.validation_ms += elapsed_ms(started);
  // Single derivation shared with the quote path; below only payload
  // materialization and stats happen. The scan fallback above preserves
  // finish's scan-on-demand tolerance (the quote path refuses instead).
  const auto outcome = resolve_outcome(block, next_prepared - 1, false, scan);
  if (outcome.native_attempted) ++stats.native_compress_calls;
  if (outcome.quality_checked) stats.prepared_quality = true;
  if (outcome.abs_rejected) stats.abs_rejected = true;
  if (outcome.kind == PreparedOutcome::Kind::kZero) {
    // The scan has checked that every input component is bitwise +0.
    PlanarEncodeResult result;
    result.meta = outcome.meta;
    result.stats = stats;
    return result;
  }
  if (outcome.kind == PreparedOutcome::Kind::kRaw) {
    return raw_cached(input, stats, block);
  }
  if (outcome.kind == PreparedOutcome::Kind::kMultichunkNative) {
    // Batched windows assembled their subpacket streams in the batch
    // slots; concatenate them behind the chunk directory in the shared
    // payload buffer now (the caller persists before the next block).
    // The serial single-block path assembled during preparation and has
    // no stream entries.
    const auto logical = next_prepared - 1;
    bool batched = false;
    if (!block.multichunk_assembled) {
      for (std::size_t si = 0; si < stream_count_; ++si)
        batched |= streams_[si].logical == logical;
    }
    if (batched) {
      const std::size_t header =
          compression::native_directory_bytes(static_cast<std::uint32_t>(n));
      std::vector<std::uint32_t> offsets(chunk_count);
      std::size_t offset = header;
      for (std::size_t si = 0; si < stream_count_; ++si) {
        const auto& entry = streams_[si];
        if (entry.logical != logical) continue;
        const auto& slot = *batch_slots[entry.slot];
        if (entry.packet_index < 0 || entry.length > slot.requirements.packet_stride ||
            offset + entry.length > generic_payload.bytes)
          throw std::runtime_error("compqsim: invalid batched multichunk stream extent");
        offsets[entry.chunk] = static_cast<std::uint32_t>(offset);
        checked(hipMemcpyAsync(static_cast<unsigned char*>(generic_payload.data) + offset,
                               slot.packet(static_cast<std::size_t>(entry.packet_index)),
                               entry.length, hipMemcpyDeviceToDevice, stream),
                "assemble batched multichunk payload");
        offset += entry.length;
      }
      if (offset != block.multichunk_length)
        throw std::logic_error("compqsim: batched multichunk length disagrees with certification");
      upload_multichunk_directory(offsets, block.multichunk_bound, header, "upload batched multichunk directory", "finish batched multichunk assembly");
    }
    PlanarEncodeResult result;
    result.meta = outcome.meta;
    result.device_payload = generic_payload.data;
    result.quality = block.quality;
    stats.native_compress_calls = 1;
    stats.native_streams = chunk_count;
    stats.prepared_quality = true;
    result.stats = stats;
    compression::validate_block_meta(result.meta);
    return result;
  }

  // Only the certified native packet reaches here; its meta, packet
  // index and stats flags were all decided by resolve_outcome above.
  PlanarEncodeResult result;
  result.meta = outcome.meta;
  result.device_payload = prepared_slot().packet(outcome.packet_index);
  result.quality = block.quality;
  stats.native_streams = 1;
  result.stats = stats;
  compression::validate_block_meta(result.meta);
  return result;
}


PlanarEncodeResult PlanarCodec::Impl::raw(ConstComplexView input, PlanarEncodeStats stats, bool fallback) {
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



NominationTerms PlanarCodec::Impl::nomination_terms(long double energy, long double support,
                                                    long double count) {
  return compute_nomination_terms(window_budget, energy, support, count, unified_window_budget);
}

bool PlanarCodec::Impl::certify_budget_window() {
  long double n_total = 0., q_total = 0., error = 0.;
  bool coded = false;
  for (std::size_t i = 0; i < prepared_count; ++i) {
    auto& block = prepared[i];
    const auto input_energy = block.scan.value[0];
    if (!std::isfinite(input_energy) || block.scan.flags[0] || block.scan.flags[1]) return false;
    n_total += input_energy;
    if (block.external) {
      if (!block.external_moments.valid) return false;
      n_total += block.external_moments.n - input_energy;
      q_total += block.external_moments.q;
      error += block.external_moments.error;
      continue;
    }
    if (multichunk) {
      if (!block.multichunk_native) {
        q_total += input_energy;
        continue;
      }
      if (!block.quality_ready ||
          std::uint64_t(block.multichunk_length) + compression::kInterleavedParamsBytes >=
              std::uint64_t(n) * 8)
        return false;
      const auto& measured = block.quality.moments;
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
    const auto& measured = block.quality.moments;
    if (measured.nonfinite || !(measured.e >= 0. && measured.o >= 0.)) return false;
    coded = true;
    q_total += measured.o;
    error += measured.e;
  }
  if (!coded || !(n_total > 0. && q_total > 0.)) return false;
  return unified_allows(n_total, q_total, error);
}

RateNomination PlanarCodec::Impl::nominate_single_scan(const Reduction& scan) {
  return compute_single_scan_nomination(window_budget, n, scan.value[0], scan.value[1],
                                        scan.flags[0] || scan.flags[1],
                                        unified_window_budget, credit_safe_half);
}

}  // namespace compqsim::backend::hip
