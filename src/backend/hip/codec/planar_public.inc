// PlanarCodec 公共 API 定义(构造、估算、预算批、编码/解码入口)。
// 由 planar_codec.hip 按序包含,不可独立包含。
PlanarCodec::PlanarCodec(std::size_t n, hipStream_t stream, WorkspaceLayout workspace_layout,
                         compression::Representation codec, std::size_t batch_width,
                         bool dither_replay)
    : impl_(std::make_unique<Impl>(codec, n, stream, workspace_layout, batch_width, dither_replay)) {}
PlanarCodec::~PlanarCodec() = default;

std::uint64_t PlanarCodec::estimate_device_bytes(std::size_t n, WorkspaceLayout workspace_layout,
                                               compression::Representation codec, std::size_t batch_width) {
  validate_configuration(codec, n);
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  const auto chunk_amplitudes = std::min<std::size_t>(n, std::size_t{1u << 16});
  const auto native_values = 2 * chunk_amplitudes;
  const auto memory = native_memory(native_values);
  const auto batch = batch_memory(n, batch_width).workspace_bytes;
  const auto scratch = batch_width
      ? batch_scratch_bytes(partial_count(chunk_amplitudes), batch_width, n > (1u << 16)) : 0u;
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
                                             compression::Representation codec, std::size_t batch_width) {
  validate_configuration(codec, n);
  if (workspace_layout != WorkspaceLayout::kAoS && workspace_layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unsupported codec workspace layout");
  const auto chunk_amplitudes = std::min<std::size_t>(n, std::size_t{1u << 16});
  const auto preview_host = (batch_width && n <= (1u << 16))
      ? batch_width * sizeof(CheckedPreview) : 0u;
  return native_memory(2 * chunk_amplitudes).host_workspace_bytes +
         batch_memory(n, batch_width).host_workspace_bytes + preview_host;
}
std::uint64_t PlanarCodec::workspace_bytes() const noexcept { return impl_->total_bytes; }
std::uint64_t PlanarCodec::host_workspace_bytes() const noexcept { return impl_->host_bytes; }

void PlanarCodec::pace_refill(hipStream_t consumer) {
  auto& p = *impl_;
  if (!p.encode_ready.event) return;
  for (const auto& slot : p.batch_slots) {
    if (!slot->count) continue;
    checked(hipEventRecord(p.encode_ready.event, slot->worker.handle), "record native batch");
    checked(hipStreamWaitEvent(consumer, p.encode_ready.event, 0), "pace sparse refill");
  }
}

void PlanarCodec::prime_batch_workers() {
  auto& p = *impl_;
  if (!p.encode_ready.event) return;
  p.require_device();
  checked(hipEventRecord(p.encode_ready.event, p.stream), "prime native producer fence");
  for (const auto& slot : p.batch_slots)
    checked(hipStreamWaitEvent(slot->worker.handle, p.encode_ready.event, 0),
            "prime native encode queue");
}

std::size_t PlanarCodec::prepare_budget_encode_batch(
    const std::vector<ConstComplexView>& inputs, const PlanarWindowBudget& budget,
    void (*after_submit)(void*), void* user, const NativeInputStats* screened,
    bool stagger_workers) {
  impl_->require_device();
  // Closed contract: a masked submission must align exactly with the
  // inputs; every non-submitted slot needs its external preview moments.
  // Missing entries are a programming error, never a zero-moment default.
  if (!budget.submit_mask.empty() || !budget.external.empty()) {
    if (budget.submit_mask.size() != inputs.size() ||
        budget.external.size() != inputs.size())
      throw std::invalid_argument(
          "compqsim: masked submission requires aligned mask and external moments");
  }
  return impl_->prepare_budget_batch(inputs, budget, after_submit, user, screened, stagger_workers);
}

std::size_t PlanarCodec::inspect_budget_packet_bytes(const std::vector<ConstComplexView>& inputs,
                                                     std::vector<std::size_t>& sizes) {
  auto& p=*impl_;
  if (inputs.empty() || inputs.size()!=p.prepared_count || p.current_prepared || p.next_prepared ||
      !p.batch_width)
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
  for (std::size_t i=0; i<inputs.size(); ++i) {
    // Externally provided slots submit no Generic packet (size 0 here);
    // their bytes belong to the providing backend's facts.
    if (p.prepared[i].external) { sizes[i]=0; continue; }
    if (!p.prepared[i].has_scan) throw std::logic_error("compqsim: missing native byte quote scan");
    // Sizes come from the same outcome writeback will produce, so the
    // quote can never disagree with the committed packet.
    sizes[i]=p.prepared_outcome(i,false).wire_bytes;
    sum+=sizes[i];
  }
  return sum;
}

std::optional<PlanarCodec::PreparedOutcome> PlanarCodec::prepared_outcome(
    std::size_t index, bool with_moments) {
  auto& p=*impl_;
  if (p.current_prepared || index>=p.prepared_count || !p.prepared[index].has_scan ||
      p.prepared[index].external)
    return std::nullopt;
  const auto outcome=p.prepared_outcome(index, with_moments);
  return PreparedOutcome{outcome.meta, outcome.wire_bytes, outcome.quality};
}

void PlanarCodec::skip_prepared(std::size_t index) {
  auto& p=*impl_;
  p.require_device();
  p.skip_prepared(index);
}

void PlanarCodec::discard_budget_packet() {
  auto& p=*impl_;
  // Discarding an already-consumed (or already-discarded) quote is a
  // no-op: a discarded stock quote may retire the prepared state before
  // the structure-wins path runs. Only a partially consumed quote is an
  // error.
  if (p.current_prepared || (p.next_prepared && p.next_prepared < p.prepared_count))
    throw std::logic_error("compqsim: cannot discard a partially consumed PFPL quote");
  p.next_prepared=p.prepared_count;
  p.check_budget_output=false;
  p.budget_actual={};
}

void PlanarCodec::reset_for_run() {
  auto& p = *impl_;
  p.current_prepared = nullptr;
  p.next_prepared = 0;
  p.prepared_count = 0;
  p.check_budget_output = false;
  p.budget_actual = {};
}

PlanarEncodeResult PlanarCodec::encode_prepared(std::size_t index,
    std::optional<compression::unified_window::Moments>* final_moments) {
  if (final_moments) final_moments->reset();
  auto& p = *impl_;
  if (p.current_prepared || index != p.next_prepared || index >= p.prepared_count)
    throw std::logic_error("compqsim: invalid prepared block order");
  auto& block = p.prepared[index];
  if (block.external)
    throw std::logic_error("compqsim: externally provided slot must be skipped, not encoded");
  ++p.next_prepared;
  p.current_prepared = &block;
  struct ResetPrepared {
    PreparedBlock*& pointer;
    ~ResetPrepared() { pointer = nullptr; }
  } reset{p.current_prepared};
  if (index == 0) p.require_device();
  auto result = p.finish_prepared(block);

  {
    compression::unified_window::Moments step;
    step.add(result.quality.moments);
    p.budget_advance(step, final_moments);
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
  if (meta.representation == compqsim::compression::Representation::kRaw) {
    if (p.workspace_layout == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL(unpack_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                         static_cast<const float2*>(packet), p.n, output);
      checked(hipGetLastError(), "unpack Raw block");
    } else if (output.aos != packet)
      checked(hipMemcpyAsync(output.aos, packet, p.n * sizeof(float2), hipMemcpyDeviceToDevice,
                            p.stream), "decode Raw block");
  } else if (meta.representation == compqsim::compression::Representation::kZero) {
    if (p.workspace_layout == WorkspaceLayout::kSoA) {
      checked(hipMemsetAsync(output.real, 0, p.n * sizeof(float), p.stream), "decode zero real plane");
      checked(hipMemsetAsync(output.imaginary, 0, p.n * sizeof(float), p.stream), "decode zero imaginary plane");
    } else checked(hipMemsetAsync(output.aos, 0, p.n * sizeof(float2), p.stream), "decode zero block");
  } else {
    if (meta.representation != p.codec)
      throw std::invalid_argument("compqsim: packet codec differs from the selected profile");
    const auto* params = std::get_if<compression::InterleavedParams>(&meta.params);
    float effective = 0.0f;
    if (!params || !normalize_bound(params->error_bound, effective) ||
        double(effective) != params->error_bound)
      throw std::invalid_argument("compqsim: invalid interleaved decode metadata");
    const auto decode_chunk = [&](const void* source, std::size_t length, double bound,
                                  float* destination) {
      if (!length || length > p.packets.bytes)
        throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
      if (source != p.packets.data)
        checked(hipMemcpyAsync(p.packets.data, source, length,
                               hipMemcpyDeviceToDevice, p.stream), "align interleaved packet");
      p.decompress_plane(length, bound, destination);
    };
    if (!p.multichunk) {
      if (meta.payload_len > p.packets.bytes)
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
    if (meta.payload_len <= header)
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
      if (length > p.packets.bytes)
        throw std::invalid_argument("compqsim: native chunk exceeds decode capacity");
      const std::size_t chunk_start = std::size_t(c) * p.chunk_amplitudes;
      float* destination = nullptr;
      if (p.workspace_layout == WorkspaceLayout::kSoA) {
        destination = reinterpret_cast<float*>(p.trial.data);
      } else {
        destination = reinterpret_cast<float*>(output.aos + chunk_start);
      }
      decode_chunk(base_pointer + offset, length, bounds[c], destination);
      if (p.workspace_layout == WorkspaceLayout::kSoA) {
        const auto view = offset_view(output, chunk_start);
        hipLaunchKernelGGL(unpack_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                           static_cast<const float2*>(p.trial.data), p.chunk_amplitudes, view);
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
  // Batched reload covers every geometry: multichunk blocks expand to
  // their 2^16 subpacket streams behind the directory, and SoA outputs
  // decode into per-plane AoS scratch in the slot input buffers before
  // one unpack pass per stream. The fast (unguarded) parser path remains
  // reserved for the historical full-block AoS geometry.
  const auto decode_batch = [&](auto shape) {
    constexpr auto Width = decltype(shape)::value;
    if (p.current_prepared || p.next_prepared < p.prepared_count)
      throw std::logic_error("compqsim: native reload overlaps prepared encoding");
    struct StreamSrc {
      const unsigned char* packet = nullptr;
      std::size_t length = 0;
      double bound = 0;
      std::size_t item = 0;
      std::uint32_t chunk = 0;
    };
    struct StreamDest {
      std::size_t item = 0;
      std::uint32_t chunk = 0;
      std::size_t slot = 0;
      std::size_t plane = 0;
    };
    std::vector<StreamSrc> streams;
    const bool soa = p.workspace_layout == WorkspaceLayout::kSoA;
    const bool b16_aos = !p.multichunk && !soa &&
                         p.codec == compqsim::compression::Representation::kQuantized && p.n == (1u << 16);
    const bool fast = b16_aos;
    // One window holds at most kNativeBatchBlocks streams. A single block
    // wider than that (chunk_count > 32) is decoded window by window;
    // the slot buffers are reused only after each window is scattered.
    const auto window_streams = batch_streams_window(width, p.chunk_count);
    const auto per_slot = blocks_per_slot(window_streams);
    NativeBatchDrain drain{p.stream, p.batch_slots};
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& item = items[i];
      const auto& meta = *item.meta;
      compression::validate_block_meta(meta);
      const bool valid_output = soa ? (item.output.real && item.output.imaginary)
                                    : item.output.aos != nullptr;
      if (!valid_output || meta.amplitude_count != p.n ||
          (meta.payload_len && !item.device_payload))
        throw std::invalid_argument("compqsim: invalid native reload buffers or count");
      if (meta.representation != p.codec)
        throw std::invalid_argument("compqsim: native reload metadata does not match context");
      const auto* params = std::get_if<compression::InterleavedParams>(&meta.params);
      if (!params) throw std::invalid_argument("compqsim: missing native interleaved parameters");
      const auto* packet = static_cast<const unsigned char*>(item.device_payload);
      const auto add_stream = [&](const unsigned char* stream_packet, std::size_t length,
                                  double bound, std::uint32_t chunk) {
        float effective = 0.0f;
        if (!length || length > p.packets.bytes || !normalize_bound(bound, effective) ||
            double(effective) != bound)
          throw std::invalid_argument("compqsim: native payload exceeds decode capacity");
        streams.push_back({stream_packet, length, bound, i, chunk});
      };
      if (!p.multichunk) {
        add_stream(packet, meta.payload_len, params->error_bound, 0);
        continue;
      }
      const std::size_t header = compression::native_directory_bytes(meta.amplitude_count);
      if (meta.payload_len <= header)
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
        const auto base = compression::kNativeChunkCountBytes +
            c * compression::kNativeChunkDirectoryEntryBytes;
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
      for (std::uint32_t c = 0; c < p.chunk_count; ++c) {
        const std::uint32_t offset = offsets[c];
        const std::uint32_t next = c + 1 < p.chunk_count ? offsets[c + 1]
                                                         : std::uint32_t(meta.payload_len);
        if (c == 0 && offset != header)
          throw std::invalid_argument("compqsim: native chunk offsets are not contiguous");
        if (next <= offset || next > meta.payload_len)
          throw std::invalid_argument("compqsim: native chunk extents are not increasing");
        add_stream(packet + offset, std::size_t(next - offset), double(bounds[c]), c);
      }
    }
    if (streams.empty()) return std::size_t{0};
    // Several windows: a bad packet in a later window must leave every
    // output untouched (the single-window guard inside
    // reload_native_batches keeps the same property within one window).
    // Trial-decode every window into slot scratch before the publishing
    // pass: headers and payloads are checked by the batched workers with
    // one readback per window, where a header-only precheck (let alone a
    // per-stream sync launch, 4096 subpackets at b=28) would miss payload
    // corruption in later windows after earlier ones already published.
    const auto run_windows = [&](bool publish) {
      std::size_t total_streams = 0;
      for (std::size_t begin = 0; begin < streams.size(); begin += window_streams) {
        const std::size_t end = std::min(streams.size(), begin + window_streams);
        std::array<NativeReloadBatch<Width>, kWorkerSlots> batches{};
        std::array<std::size_t, kWorkerSlots> counts{};
        std::array<StreamDest, PlanarCodec::kNativeBatchBlocks> dests{};
        std::size_t dest_count = 0;
        for (std::size_t index = begin; index < end; ++index) {
          const auto& src = streams[index];
          const auto slot_index = (index - begin) / per_slot;
          if (slot_index >= kWorkerSlots)
            throw std::logic_error("compqsim: native reload slot exceeds descriptor capacity");
          auto& slot = *p.batch_slots[slot_index];
          auto& count = counts[slot_index];
          if (count >= Width || count >= slot.capacity)
            throw std::logic_error("compqsim: native reload slot exceeds descriptor capacity");
          const auto plane = count++;
          const auto& item = items[src.item];
          float* output = nullptr;
          if (soa) {
            output = static_cast<float*>(slot.inputs.data) + plane * p.native_values;
          } else if (!publish) {
            // Trial pass: batched slots scatter onto their own decoded
            // plane and singleton slots decode there directly; the caller
            // discards the scratch contents.
            output = slot.decoded_plane(plane);
          } else if (p.multichunk) {
            output = reinterpret_cast<float*>(
                item.output.aos + std::size_t(src.chunk) * p.chunk_amplitudes);
          } else {
            output = reinterpret_cast<float*>(item.output.aos);
          }
          batches[slot_index].planes[plane] = {src.packet, output, src.length, src.bound};
          dests[dest_count++] = {src.item, src.chunk, slot_index, plane};
        }
        const auto result = reload_native_batches(batches, counts, p.batch_slots, p.stream,
            p.reload_ready.event, p.native_values, fast,
            [&](const NativeReloadPlane& plane) {
              checked(hipMemcpyAsync(p.packets.data, plane.packet, plane.bytes,
                                     hipMemcpyDeviceToDevice, p.stream), "align singleton native reload");
              p.decompress_plane(plane.bytes, plane.bound, plane.output);
            },
            publish);
        total_streams += result.streams;
        if (soa && publish) {
          for (std::size_t di = 0; di < dest_count; ++di) {
            const auto& dest = dests[di];
            const auto& slot = *p.batch_slots[dest.slot];
            const auto* decoded = reinterpret_cast<const float2*>(
                static_cast<const float*>(slot.inputs.data) + dest.plane * p.native_values);
            const auto view = offset_view(items[dest.item].output,
                                          std::size_t(dest.chunk) * p.chunk_amplitudes);
            hipLaunchKernelGGL(unpack_planes, dim3(p.blocks), dim3(kThreads), 0, p.stream,
                               decoded, p.chunk_amplitudes, view);
            checked(hipGetLastError(), "unpack batched native reload");
          }
        }
      }
      return total_streams;
    };
    if (streams.size() > window_streams) (void)run_windows(false);
    const std::size_t total_streams = run_windows(true);
    drain.complete = true;
    return total_streams;
  };
  if ((items.size() >= 2 || p.multichunk) && width)
    return with_batch_width(batch_streams_window(width, p.chunk_count), decode_batch);
  for (const auto& item : items) decode(*item.meta, item.device_payload, item.output);
  return 0;
}

