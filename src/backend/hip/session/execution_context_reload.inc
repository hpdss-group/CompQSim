// Upload, validation and reload paths inside HipExecutionContext.
  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null block payload");
    compression::validate_host_block_payload(meta, payload, len);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    staging_->upload_async(payload, len, upload_destination(rank, meta));
    // Device Raw queries intentionally upload then read without decode_block.
    decode_soa_raw_upload(rank, meta);
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += ms_since(t0);
    }
  }

  void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                           const void* payload, std::uint64_t len) override {
    // Internal device payloads are emitted by our guarded native encoder;
    // external host/wire payloads are structurally checked before upload.
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null device block payload");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    hip_check(hipMemcpyAsync(upload_destination(rank, meta), payload, len,
                             hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D upload)");
    decode_soa_raw_upload(rank, meta);
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += ms_since(t0);
    }
  }

  void set_valid_range(std::uint64_t amplitudes) override {
    if (amplitudes > ws_amplitudes_) {
      throw std::invalid_argument("compqsim: valid workspace range exceeds capacity");
    }
    ws_valid_amplitudes_ = amplitudes == 0 ? ws_amplitudes_ : amplitudes;
  }

  void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) override {
    validate_meta(meta);
    const auto output = slot_view(rank);
    if (meta.codec == compression::kCodecRaw) return;
    ensure_device_window();
    if (meta.codec == compression::kCodecZero) {
      clear_zero_slots(output, 1, stream_);
      return;
    }
    ensure_payload_codec(meta);
    const auto start = std::chrono::steady_clock::now();
    if (compression::is_structure_codec(meta.codec)) {
      const backend::hip::NativeDecodeItem item{&meta,codecs_.encoded_io(),output};
      structure_codec_->decode(&item,1);
    } else {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), output);
    }
    stats_.codec_decode_ms += milliseconds_since(start);
  }

  std::size_t reload_group_native(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (remaining && blocks[0]->meta.codec == compression::kCodecZero) {
      if (refill_.issued) return reload_group_native_bucketed(first_rank, blocks, remaining);
      return reload_zero_run(first_rank, blocks, remaining);
    }
    if (batch_width_ < 2 || codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;
    const auto limit = std::min(remaining, batch_width_);
    if (!limit) return 0;
    std::size_t count = 0;
    const bool structure = structure_codec_ && remaining &&
        compression::is_structure_codec(blocks[0]->meta.codec);
    const auto& packet_codec = structure ? blocks[0]->meta.codec : options_.codec;
    while (count < limit && blocks[count]->meta.codec == packet_codec) ++count;
    if (count < 2) return 0;
    return reload_native_blocks(first_rank, blocks, count, nullptr);
  }

  std::size_t reload_native_blocks(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t count, const std::uint64_t* ranks) {
    const bool structure = structure_codec_ &&
        compression::is_structure_codec(blocks[0]->meta.codec);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    ensure_native_codec();
    auto& manager = memory::MemoryManager::instance();
    if (!structure && layout_b_ == 16 && workspace_layout_ == WorkspaceLayout::kAoS) {
      if (auto ready = reload_resident(first_rank, blocks, count, ranks, true)) return ready;
    }
    native_reload_items_.clear();
    native_reload_items_.reserve(count);
    for (std::size_t offset = 0; offset < count; ++offset) {
      const auto rank = ranks ? ranks[offset] : first_rank + offset;
      const auto& block = *blocks[offset];
      const auto& meta = block.meta;
      const auto length = meta.payload_len;
      validate_upload(rank, meta, length);
      const void* payload = nullptr;
      if (block.payload.tier == MemoryTier::kDevice) {
        payload = manager.device_read(block.payload);
        if (!payload) throw std::invalid_argument("compqsim: null device block payload");
      } else {
        const auto* source = memory::block_payload_read(block);
        if (!source) throw std::invalid_argument("compqsim: null block payload");
        compression::validate_host_block_payload(meta, source, length);
        auto* destination = static_cast<std::byte*>(codecs_.encoded_io()) + offset * raw_block_bytes_;
        staging_->upload_async(source, length, destination);
        payload = destination;
      }
      native_reload_items_.push_back({&meta, payload, slot_view(rank)});
      if constexpr (kProfiling) stats_.bytes_h2d += length;
    }
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
    const auto started = std::chrono::steady_clock::now();
    std::size_t streams = 0;
    if (structure) {
      structure_codec_->decode(native_reload_items_.data(),native_reload_items_.size());
      streams = native_reload_items_.size();
    } else {
      streams = codecs_.codec()->decode_native_batch(native_reload_items_);
    }
    stats_.native_batched_reload_streams += streams;
    record_batch_width(count, streams);
    stats_.codec_decode_ms += milliseconds_since(started);
    return count;
  }


  void clear_zero_slots(backend::hip::ComplexView output, std::size_t count, hipStream_t queue) {
    // A group can exceed 4 GiB. Keep individual fills within a signed 32-bit byte count.
    const auto clear = [&](void* base, std::uint64_t bytes) {
      constexpr std::uint64_t chunk = 1ull << 30;
      for (std::uint64_t off = 0; off < bytes; off += chunk)
        hip_check(hipMemsetAsync(static_cast<std::byte*>(base) + off, 0,
                                 std::min(bytes - off, chunk), queue), "clear zero slots");
    };
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      clear(output.real, count * block_amplitudes_ * sizeof(float));
      clear(output.imaginary, count * block_amplitudes_ * sizeof(float));
    } else {
      clear(output.aos, count * raw_block_bytes_);
    }
  }

  void validate_zero(std::uint64_t rank, const compression::CompressedBlock& block) const {
    validate_upload(rank, block.meta, 0);
    if (!block.payload.null())
      throw std::invalid_argument("compqsim: zero block has a payload");
  }

  std::size_t reload_zero_run(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) {
    std::size_t count = 0;
    while (count < remaining && blocks[count]->meta.codec == compression::kCodecZero) {
      validate_zero(first_rank + count, *blocks[count]);
      ++count;
    }
    const auto valid = ws_valid_amplitudes_ / block_amplitudes_;
    if (first_rank >= valid || count > valid - first_rank)
      throw std::invalid_argument("compqsim: zero run exceeds active workspace");
    ensure_device_window();
    clear_zero_slots(slot_view(first_rank), count, stream_);
    return count;
  }

  bool can_refill_group(std::uint64_t blocks) const override {
    return !pace_encode_ && !norm_audit_ && !refill_.issued && structure_codec_ &&
           blocks == ws_valid_amplitudes_ / block_amplitudes_ && banks_->second_available() &&
           blocks > batch_width_ && batch_width_ >= 2 &&
           options_.codec == compression::kCodecNative && layout_b_ == 16 &&
           workspace_layout_ == WorkspaceLayout::kAoS &&
           codecs_.capacity() >= batch_width_ * raw_block_bytes_;
  }

  void offer_refill(std::vector<const compression::CompressedBlock*> inputs) override {
    if (!can_refill_group(inputs.size()) || !refill_.inputs.empty() ||
        std::find(inputs.begin(), inputs.end(), nullptr) != inputs.end())
      throw std::logic_error("compqsim: invalid resident refill offer");
    const auto prior = refill_.inputs.capacity();
    refill_.inputs = std::move(inputs);
    if (refill_.inputs.capacity() != prior) report_ledger();
  }

  // The other bank must already own the gate queue. The producer event
  // fences all reads of retired slots, including raw copies and host spills.
  void refill_released(std::size_t released) {
    const auto n = refill_.inputs.size();
    if (released <= refill_.issued || !n || !banks_->any_gate_pending() || resident_pending_)
      return;
    if (released > n || copy_count_ || !result_consumed_ || encode_window_.pending() ||
        (refill_.issued && resident_bank_ != banks_->current_bank()))
      throw std::logic_error("compqsim: invalid workspace refill boundary");
    if (!reload_resident(0, refill_.inputs.data(), n, nullptr, false, released)) {
      if (refill_.issued) throw std::logic_error("compqsim: interrupted workspace refill");
      refill_.inputs.clear();
    }
  }

  std::size_t reload_resident(std::uint64_t first_rank,
                              const compression::CompressedBlock* const* blocks,
                              std::size_t available, const std::uint64_t* ranks = nullptr,
                              bool require_all = false, std::size_t released = 0) {
    namespace native = backend::hip::native_codec::detail;
    if (available < 2 || codecs_.capacity() <= sizeof(native::ResidentScratch) ||
        raw_block_bytes_ != native::resident_bytes)
      return 0;
    const auto limit =
        std::min(available, (codecs_.capacity() - sizeof(native::ResidentScratch)) / sizeof(int));
    auto& manager = memory::MemoryManager::instance();
    // Validate the complete immutable group before lending its first slot.
    const auto begin = released ? refill_.issued : 0;
    std::size_t count = begin ? available : 0;
    bool clear_status = false;
    for (; count < limit; ++count) {
      const auto& block = *blocks[count];
      const auto& meta = block.meta;
      if (released && meta.codec == compression::kCodecZero) {
        validate_zero(first_rank + count, block);
        clear_status = true;
        continue;
      }
      if (block.payload.tier != MemoryTier::kDevice) break;
      if (meta.codec != compression::kCodecNative) {
        if (!structure_codec_ || !compression::is_real_projection_codec(meta.codec)) break;
        clear_status = true;
      }
      validate_upload(ranks ? ranks[count] : first_rank + count, meta, meta.payload_len);
      if (meta.payload_len > block.payload.capacity)
        throw std::invalid_argument("compqsim: resident packet exceeds its lease");
      const auto* data = manager.device_read(block.payload);
      if (!data || reinterpret_cast<std::uintptr_t>(data) % 8) break;
    }
    if (count < 2 || (count < available && (require_all || count < batch_width_))) return 0;
    if (resident_status_.size() < count) {
      if (!host_capacity_fits(count * sizeof(int))) return 0;
      resident_status_ = std::vector<int>(count);
      report_ledger();
    }
    ensure_device_window();
    auto* scratch = static_cast<native::ResidentScratch*>(codecs_.encoded_io());
    auto* reported = reinterpret_cast<int*>(scratch + 1);
    // Only complete, consecutive, double-buffered groups can defer status
    // validation. Partial groups need the shared upload scratch immediately.
    if (resident_pending_) throw std::logic_error("compqsim: multiple resident groups in flight");
    const bool complete = !require_all && banks_->second_available() && !first_rank &&
                          count == available && count == ws_valid_amplitudes_ / block_amplitudes_;
    if (released && !complete) return 0;
    if (complete) banks_->enter_reload();
    const auto queue = complete ? banks_->reload_stream() : stream_;
    const auto started = std::chrono::steady_clock::now();
    // Outputs have disjoint ranks. Batch each format independently so alternating
    // codecs don't cause one launch per block. Each Real batch atomically reports
    // errors into the first word of its range; status is checked before gates.
    // A certificate can cover two workers. A resident kernel still consumes
    // at most one worker's descriptors and reuses its scratch in queue order.
    const auto launch_width = std::min(batch_width_, native::batch_max_packets);
    native::ResidentBatch batch;
    backend::hip::NativeDecodeItem real[native::batch_max_packets];
    unsigned n = 0, r = 0;
    auto submit = [&] {
      native::submit_resident(batch,n,reinterpret_cast<float*>(slot_view(0).aos),scratch,reported,queue);
      record_batch_width(n,n);
      reported += n;
      n = 0;
    };
    auto submit_real = [&] {
      structure_codec_->enqueue_real(real,r,reinterpret_cast<unsigned*>(reported),queue);
      record_batch_width(r,r);
      reported += r;
      r = 0;
    };
    // Reports are packed at the start of each slice. Zero runs have no
    // report and Real batches share a status. Clear the whole group once
    // so gaps read as success without erasing an earlier slice's error.
    if (clear_status)
      hip_check(hipMemsetAsync(reported,0,count*sizeof(int),queue),"clear resident status");
    reported += begin;
    const auto end = released ? released : count;
    std::size_t zeros = 0;
    for (std::size_t i = begin; i < end; ++i) {
      const auto& block = *blocks[i];
      if (block.meta.codec == compression::kCodecZero) {
        const auto start = i;
        while (i + 1 < end && blocks[i + 1]->meta.codec == compression::kCodecZero) ++i;
        const auto length = i - start + 1;
        // A large fill competes with the active encoders. Queue it in the
        // host certification gap. The last slice has no concurrent encode.
        if (end < count && length > (end - begin) / 2)
          codecs_.codec()->pace_refill(queue);
        clear_zero_slots(slot_view(start), length, queue);
        zeros += length;
        continue;
      }
      const auto* data = static_cast<const unsigned char*>(manager.device_read(block.payload));
      const auto slot = ranks ? ranks[i] : first_rank + i;
      if (block.meta.codec != compression::kCodecNative) {
        real[r++] = {&block.meta,data,slot_view(slot)};
        if (r == launch_width) submit_real();
      } else {
        batch.packets.data[n] = data;
        batch.packets.ranks[n] = slot;
        batch.sizes[n] = int(block.meta.payload_len);
        batch.bounds.values[n] =
            float(std::get<compression::InterleavedParams>(block.meta.params).error_bound);
        if (++n == launch_width) submit();
      }
    }
    if (n) submit();
    if (r) submit_real();
    stats_.native_batched_reload_streams += end - begin - zeros;
    if (complete) {
      if (released) refill_.issued = end;
      if (end == count) {
        resident_refilled_ = released != 0;
        if (resident_refilled_) banks_->mark_refill();
        resident_pending_ = count;
      }
      resident_bank_ = banks_->current_bank();
    } else {
      consume_resident(count, queue);
    }
    stats_.codec_decode_ms += milliseconds_since(started);
    return count;
  }

  void consume_resident(std::size_t count, hipStream_t queue) {
    using Scratch = backend::hip::native_codec::detail::ResidentScratch;
    auto* reported = static_cast<Scratch*>(codecs_.encoded_io()) + 1;
    auto& status = resident_status_;
    hip_check(
        hipMemcpyAsync(status.data(), reported, count * sizeof(int), hipMemcpyDeviceToHost, queue),
        "read group status");
    hip_check(hipStreamSynchronize(queue), "check resident group");
    for (std::size_t i = 0; i < count; ++i)
      if (status[i]) throw std::invalid_argument("compqsim: invalid resident native packet");
  }

  void finish_resident() {
    if (!resident_pending_) return;
    if (banks_->current_bank() != resident_bank_)
      throw std::logic_error("compqsim: wrong resident bank");
    const auto started = std::chrono::steady_clock::now();
    consume_resident(std::exchange(resident_pending_, 0), banks_->reload_stream());
    stats_.codec_decode_ms += milliseconds_since(started);
  }

  std::size_t reload_group_native_bucketed(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (!structure_codec_ || options_.codec != compression::kCodecNative || layout_b_ != 16 ||
        workspace_layout_ != WorkspaceLayout::kAoS || batch_width_ < 2 ||
        codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;

    if (refill_.issued) {
      if (first_rank || banks_->current_bank() != resident_bank_ ||
          remaining != refill_.inputs.size() || remaining != refill_.issued ||
          remaining != resident_pending_ ||
          !std::equal(refill_.inputs.begin(), refill_.inputs.end(), blocks))
        throw std::logic_error("compqsim: resident refill differs from the admitted inputs");
      refill_.issued = 0;
      refill_.inputs.clear();
      return remaining;  // begin_overlap_gates still checks every status.
    }
    if (auto ready = reload_resident(first_rank, blocks, remaining)) return ready;
    constexpr auto batch = backend::hip::PlanarCodec::kNativeBatchBlocks;
    // Look farther only for interleaved packets. Keep the search local to
    // one group and store slot offsets, never an extra copy of its payload.
    constexpr std::size_t lookahead_batches = 16;
    constexpr auto width = lookahead_batches * batch;
    enum Kind : unsigned { scalar, generic, real, pattern, kinds };
    const auto classify = [&](const compression::BlockMeta& meta) -> Kind {
      if (meta.codec == compression::kCodecNative) return generic;
      if (compression::is_real_projection_codec(meta.codec)) return real;
      if (meta.codec == compression::kCodecTemplate) return pattern;
      return scalar;
    };
    const auto capacity = [&](Kind kind) { return kind == generic ? batch_width_ : structure_capacity_; };
    std::array<std::array<std::uint16_t, width>, kinds> offsets;
    std::array<std::size_t, kinds> sizes{};
    std::size_t count = 0, contiguous_dispatches = 0, run = 0;
    Kind previous = scalar;
    const auto limit = std::min(remaining, lookahead_batches * batch_width_);
    for (; count < limit; ++count) {
      const auto* block = blocks[count];
      const auto& meta = block->meta;
      // Aliases are resolved by GroupOperation against the source state.
      if (meta.codec == compression::kCodecOrbitAlias) break;
      const auto kind = classify(meta);
      if (kind != scalar && (kind != previous ||
          (count && meta.codec != blocks[count - 1]->meta.codec) || run == capacity(kind))) {
        ++contiguous_dispatches;
        run = 0;
      }
      previous = kind;
      ++run;
      if (kind != scalar && count + 1 == run && run == capacity(kind))
        return reload_native_blocks(first_rank, blocks, run, nullptr);
      offsets[kind][sizes[kind]++] = static_cast<std::uint16_t>(count);
    }

    std::size_t bucket_dispatches = 0;
    for (auto kind : {generic, real, pattern})
      bucket_dispatches += (sizes[kind] + capacity(kind) - 1) / capacity(kind);
    if (bucket_dispatches >= contiguous_dispatches) return 0;

    std::array<const compression::CompressedBlock*, batch> packets;
    std::array<std::uint64_t, batch> ranks;
    for (auto kind : {generic, real, pattern}) {
      for (std::size_t off = 0; off < sizes[kind]; off += capacity(kind)) {
        const auto size = std::min(capacity(kind), sizes[kind] - off);
        for (std::size_t i = 0; i < size; ++i) {
          const auto offset = offsets[kind][off + i];
          packets[i] = blocks[offset];
          ranks[i] = first_rank + offset;
        }
        if (size == 1) submit_block_reload(*this, ranks[0], *packets[0]);
        else reload_native_blocks(0, packets.data(), size, ranks.data());
      }
    }
    for (std::size_t i = 0; i < sizes[scalar];) {
      const auto offset = offsets[scalar][i];
      const auto rank = first_rank + offset;
      const auto& block = *blocks[offset];
      if (block.meta.codec == compression::kCodecZero) {
        // Adjacent bucket entries can be separated by a decoded nonzero slot.
        i += reload_zero_run(rank, blocks + offset, count - offset);
      } else {
        submit_block_reload(*this, rank, block);
        ++i;
      }
    }
    return count;
  }
