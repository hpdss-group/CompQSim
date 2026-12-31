// ExecutionContext 的 HIP 实现:工作集、流与编解码缓冲的唯一资源所有者。
//
// 资源:设备置位 + 生产流 + 工作集缓冲(计划最大位宽一次分配)
// + 预算允许时的第二工作集与独立门流。
// + 有界双缓冲 pinned staging(H2D/D2H 各 2 槽,事件保护复用)。
// Raw 载荷保持 AoS 字节序;SoA 工作态仅在上传/持久化边界转换。
// 有损包按块元数据分派，通用压缩使用编码时的重建预览与质量统计。
//
// 设备预算 = 工作集 + 编码 IO 设备缓冲 + Codec 设备临时;
// 私有分配先计入全局占用准入;同时核对实际空闲与保留余量。
// 保留余量 = max(64 MiB, 总显存 5%);超限抛 std::invalid_argument 并列明细。
#include "backend/hip/session/execution_context_internal.hpp"
#include "backend/hip/packet_copy.hpp"
#include "backend/hip/codec/engine/batch_backend.hpp"

namespace compqsim {
namespace hip_session_detail {

DeviceAdmission device_admission(const Options& options) {
  auto& pool = memory::MemoryManager::instance();
  const auto occupied = pool.device_occupied_bytes(options.device_id);
  const auto idle = pool.reclaimable_bytes(options.device_id);
  const auto budget = options.device_memory_budget_mb
      ? std::uint64_t(options.device_memory_budget_mb) << 20
      : std::numeric_limits<std::uint64_t>::max();
  std::size_t free = 0, total = 0;
  hip_check(hipMemGetInfo(&free, &total), "query workspace capacity");
  const auto ws_idle = WorkspaceBankPool::instance().cached_bytes(options.device_id);
  const auto ctx_idle = ContextResourcePool::instance().cached_bytes(options.device_id);
  const memory::DeviceUsage retained{occupied - idle, budget};
  return {occupied, budget, idle,
          std::min(retained.room_bytes(), memory::physical_room(free + idle + ws_idle + ctx_idle, total))};
}


template <WorkspaceLayout Layout>
__global__ void audit_energy_kernel(backend::hip::ConstComplexView input,
                                    std::uint64_t count, double* out) {
  __shared__ double shared[kAuditThreads];
  double local = 0.0;
  const std::uint64_t step =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const auto v = backend::hip::load<Layout>(input, i);
    local += double(v.x) * v.x + double(v.y) * v.y;
  }
  shared[threadIdx.x] = local;
  __syncthreads();
  for (unsigned stride = kAuditThreads / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
    __syncthreads();
  }
  if (!threadIdx.x) out[blockIdx.x] = shared[0];
}


HipExecutionContext::HipExecutionContext(const Options& options, const ExecutionPlan& plan,
                    const std::vector<StageProductPrior>& stage_priors,
                    const RuntimeSwitches& runtime_switches,
                    std::size_t rank_count)
    : options_(options), workspace_layout_(workspace_layout_for_options(options)) {
  options_.validate();
  dither_key_replay_ = runtime_switches.dither_key_replay;
  // 退役开关的唯一校验点是 simulate 启动时的 describe(单一 env 捕获);
  // 本构造不再重读 env。
  for (auto& counter : gate_plan_hits_) counter.store(0, std::memory_order_relaxed);
  const auto geometry = context_geometry(plan);
  layout_b_ = geometry.block_qubits;
  block_amplitudes_ = geometry.block_amplitudes;
  raw_block_bytes_ = block_amplitudes_ * sizeof(float2);
  ws_qubits_ = geometry.ws_qubits;
  narrow_begin_ = geometry.workspace.narrow_begin;
  ws_amplitudes_ = geometry.ws_amplitudes;
  ws_valid_amplitudes_ = ws_amplitudes_;
  ws_bytes_ = ws_amplitudes_ * sizeof(float2);
  ledger_key_ = "exec:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));

  try {
    hip_check(hipInit(0), "hipInit");
    int count = 0;
    hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    if (options_.device_id < 0 || options_.device_id >= count) {
      throw std::invalid_argument("compqsim: execution device is out of range");
    }
    hip_check(hipSetDevice(options_.device_id), "hipSetDevice");
    device_selected_ = true;
    auto& manager = memory::MemoryManager::instance();
    if (manager.device_allocator(options_.device_id) == nullptr) {
      manager.attach_device_allocator(options_.device_id,
                                       memory::create_device_allocator(options_.device_id));
    }
    // 审计缓冲按估算口径在构造期分配(与 profile 的 diagnostic 字节同源
    // 纯读);执行开关由单次模拟配置在 begin_compression_stage 透传覆盖。
    // 审计结果只由 Native 阶段提交(CompressionTrialStats)消费:Raw 阶段
    // 不进入 begin_compression_stage/commit_stage,开启开关也不得增加门组
    // 同步与诊断缓冲。codec 在单次运行内固定,构造期即可判定。
    norm_audit_ = runtime_switches.norm_audit &&
                  options_.codec == "native";
    const bool lossy = (options_.codec == "native");
    const auto admission = device_admission(options_);
    const auto [profile, width, second_bank] = select_context_allocation(
        options_, plan, geometry, norm_audit_, rank_count,
        [&](std::uint64_t total) { return admission.fits(total); },
        [&](std::uint64_t total) { return host_capacity_fits(total); });
    batch_width_ = width;
    structure_capacity_ = profile.structure_capacity;
    stats_.native_batch_capacity_blocks = batch_width_;
    const auto resident_bytes = profile.device_bytes(second_bank);
    const auto staging_bytes = context_planning::staging_slot_bytes(raw_block_bytes_);
    const auto rep = lossy ? compression::representation_for_options_codec(options_.codec)
                           : compression::Representation::kRaw;
    pool_key_ = ContextResourceKey{
        options_.device_id, workspace_layout_, ws_bytes_, second_bank, lossy, rep,
        block_amplitudes_, batch_width_, dither_key_replay_,
        lossy ? profile.io_bytes : 0, structure_capacity_, staging_bytes,
        profile.alias_reload_bytes, norm_audit_};
    prior_accounting_bytes_ = profile.prior_host_bytes;
    // A cache hit transfers ownership of already-allocated resources without
    // new physical allocations, but it must still realize any idle pool
    // reclamation that device_admission / host_capacity_fits relied on so
    // the post-transfer occupancy stays within the active budgets.
    bool cache_hit = ContextResourcePool::instance().matches(options_.device_id, pool_key_);
    if (cache_hit) {
      auto hit_admission = admission;
      if (resident_bytes && hit_admission.fits(resident_bytes) &&
          hit_admission.room - resident_bytes < hit_admission.reclaimable) {
        const auto need = hit_admission.reclaimable - (hit_admission.room - resident_bytes);
        manager.reclaim_device_idle(options_.device_id, need);
        hit_admission = device_admission(options_);
      }
      if (!hit_admission.fits(resident_bytes) ||
          (resident_bytes && hit_admission.room - resident_bytes < hit_admission.reclaimable)) {
        WorkspaceBankPool::instance().evict_idle(options_.device_id);
        manager.invalidate_device_free_cache(options_.device_id);
        hit_admission = device_admission(options_);
      }
      cache_hit = hit_admission.fits(resident_bytes) &&
                  (!resident_bytes ||
                   hit_admission.room - resident_bytes >= hit_admission.reclaimable);
      if (cache_hit && options_.host_memory_budget_mb != 0 &&
          !host_capacity_fits(profile.host_bytes())) {
        const auto budget = options_.host_memory_budget_mb << 20;
        const auto occupied = manager.host_usage().occupied_bytes();
        const auto deficit = occupied > budget ? (occupied - budget) + profile.host_bytes()
                                               : profile.host_bytes() - (budget - occupied);
        manager.reclaim_host_idle(deficit);
        cache_hit = host_capacity_fits(profile.host_bytes());
      }
    }
    if (!cache_hit) {
      require_device_capacity(resident_bytes, admission);
      require_host_capacity(profile.host_bytes());
    }
    // Reserve the complete footprint before creating any private buffers.
    publish_ledger(resident_bytes, profile.host_bytes());
    if (auto cached = ContextResourcePool::instance().acquire(pool_key_)) {
      stream_ = cached->stream;
      cached->stream = nullptr;
      banks_ = std::move(cached->banks);
      codecs_ = std::move(cached->codecs);
      structure_codec_ = std::move(cached->structure_codec);
      staging_ = std::move(cached->staging);
      orbit_reload_items_ = std::move(cached->orbit_reload_items);
      audit_result_ = std::move(cached->audit_result);
      resident_status_ = std::move(cached->resident_status);
      resident_status_.clear();
      banks_->reset_for_run(second_bank);
      if (lossy) {
        codecs_.codec()->reset_for_run();
        verify_codec_allocation(profile.codec_device_bytes, profile.codec_host_bytes);
        prime_workers_ = width && geometry.workspace.max_groups == 1;
      }
      if (structure_codec_) structure_codec_->reset_for_run(stage_priors);
    } else {
      ContextResourcePool::instance().evict(options_.device_id);
      if (norm_audit_) audit_result_.allocate(kAuditMaxBlocks * sizeof(double));
      hip_check(hipStreamCreateWithFlags(&stream_, second_bank ? hipStreamNonBlocking : hipStreamDefault),
                "create producer stream");
      banks_ = std::make_unique<WorkspaceBanks>(stream_, ws_bytes_, second_bank);
      if (lossy) {
        codecs_.ensure_encoded_io(profile.io_bytes);
        codecs_.install(std::make_unique<backend::hip::PlanarCodec>(
                            block_amplitudes_, stream_, workspace_layout_, rep,
                            batch_width_, dither_key_replay_));
        verify_codec_allocation(profile.codec_device_bytes, profile.codec_host_bytes);
        // A single full-width group can hide lazy queue setup behind its gates.
        prime_workers_ = width && geometry.workspace.max_groups == 1;
      }
      if (structure_capacity_)
        structure_codec_ = std::make_unique<backend::hip::NativeStructureCodec>(
            structure_capacity_, stream_, stage_priors, runtime_switches.dither_key_replay,
            static_cast<unsigned>(block_amplitudes_), workspace_layout_,
            workspace_layout_ == WorkspaceLayout::kAoS);
      staging_ = std::make_unique<PinnedStaging>(staging_bytes, stream_);
      if (profile.alias_reload_bytes) orbit_reload_items_.allocate(profile.alias_reload_bytes);
    }
    orbit_alias_trial_.reserve(profile.alias_slots, profile.alias_blocks,
                               static_cast<std::size_t>(block_amplitudes_),
                               workspace_layout_);
    pool_eligible_ = true;
    if (profile.device_bytes(second_bank) != device_bytes() ||
        profile.host_bytes() != host_bytes())
      throw std::runtime_error("compqsim: context memory estimate does not match allocation");
    if constexpr (kProfiling) {
      hip_check(hipEventCreate(&device_start_), "hipEventCreate(device start)");
      hip_check(hipEventCreate(&device_end_), "hipEventCreate(device end)");
    }
  } catch (...) {
    release_resources();
    throw;
  }
}


bool HipExecutionContext::stage_pipeline_enabled() const noexcept {
  return banks_->second_available();
}


void HipExecutionContext::select_group_workspace(unsigned bank) {
  if (bank > (banks_->second_available() ? 1u : 0u))
    throw std::invalid_argument("compqsim: group workspace is unavailable");
  if (bank == banks_->current_bank()) return;
  if (banks_->gate_submission_active() || (result_token_ != 0 && !result_consumed_))
    throw std::logic_error("compqsim: cannot switch an active group workspace");
  banks_->select(bank);
}


bool HipExecutionContext::successor_ready() const {
  if (!resident_pending_) return true;
  if (resident_refilled_) return banks_->refill_ready(resident_bank_);
  const auto status = hipStreamQuery(banks_->reload_stream());
  if (status == hipErrorNotReady) return false;
  hip_check(status, "query resident input completion");
  return true;
}


void HipExecutionContext::begin_overlap_gates() {
  const bool checked = resident_pending_ != 0;
  finish_resident();
  if (!banks_->second_available()) return;
  ensure_device_window();
  banks_->begin_gates(checked);
}


void HipExecutionContext::end_overlap_gates() {
  banks_->end_gates();
  if (prime_workers_ && quality_state_.collecting() && !quality_state_.exact()) {
    codecs_.codec()->prime_batch_workers();
    prime_workers_ = false;
  }
}


void HipExecutionContext::prefetch_screen() {
  if (!batch_width_ || !structure_codec_ || !quality_state_.collecting() || quality_state_.exact())
    return;
  // If gates outlasted the previous encode, leave room for the next
  // reload/gate stream during the handoff. Always keep the producer fence.
  pace_encode_ = batch_width_ > backend::hip::PlanarCodec::kBaseBatchBlocks &&
                 banks_->gates_in_flight();
  wait_overlap_gates();
  if (workspace_layout_ == WorkspaceLayout::kAoS)
    structure_codec_->prefetch_screen(workspace_view().aos, quality_state_.blocks_per_group());
}


void HipExecutionContext::wait_overlap_gates() {
  banks_->wait_gates();
}


void HipExecutionContext::upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                  const std::byte* payload, std::uint64_t len) {
  validate_upload(rank, meta, len);
  if (len == 0) return;
  if (payload == nullptr) throw std::invalid_argument("compqsim: null block payload");
  compression::validate_host_block_payload(meta, payload, len);
  [[maybe_unused]] const auto t0 = profile_now();
  ensure_device_window();
  drain_resident_scratch();
  staging_->upload_async(payload, len, upload_destination(rank, meta));
  // Device Raw queries intentionally upload then read without decode_block.
  decode_soa_raw_upload(rank, meta);
  if constexpr (kProfiling) {
    stats_.bytes_h2d += len;
    host_submit_ms_ += ms_since(t0);
  }
}


void HipExecutionContext::upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                         const void* payload, std::uint64_t len) {
  // Internal device payloads are emitted by our guarded native encoder;
  // external host/wire payloads are structurally checked before upload.
  validate_upload(rank, meta, len);
  if (len == 0) return;
  if (payload == nullptr) throw std::invalid_argument("compqsim: null device block payload");
  [[maybe_unused]] const auto t0 = profile_now();
  ensure_device_window();
  drain_resident_scratch();
  hip_check(hipMemcpyAsync(upload_destination(rank, meta), payload, len,
                           hipMemcpyDeviceToDevice, stream_),
            "hipMemcpyAsync(D2D upload)");
  decode_soa_raw_upload(rank, meta);
  if constexpr (kProfiling) {
    stats_.bytes_h2d += len;
    host_submit_ms_ += ms_since(t0);
  }
}


void HipExecutionContext::set_valid_range(std::uint64_t amplitudes) {
  if (amplitudes > ws_amplitudes_) {
    throw std::invalid_argument("compqsim: valid workspace range exceeds capacity");
  }
  ws_valid_amplitudes_ = amplitudes == 0 ? ws_amplitudes_ : amplitudes;
}


void HipExecutionContext::decode_block(std::uint64_t rank, const compression::BlockMeta& meta) {
  validate_meta(meta);
  const auto output = slot_view(rank);
  if (meta.representation == compqsim::compression::Representation::kRaw) return;
  ensure_device_window();
  if (meta.representation == compqsim::compression::Representation::kZero) {
    clear_zero_slots(output, 1, stream_);
    return;
  }
  ensure_payload_codec(meta);
  const auto start = std::chrono::steady_clock::now();
  if (compression::is_native_structure_path(meta.representation)) {
    const backend::hip::NativeDecodeItem item{&meta,codecs_.encoded_io(),output};
    structure_codec_->decode(&item,1);
  } else {
    codecs_.codec()->decode(meta, codecs_.encoded_io(), output);
  }
  stats_.codec_decode_ms += milliseconds_since(start);
}


void HipExecutionContext::clear_zero_slots(backend::hip::ComplexView output, std::size_t count, hipStream_t queue) {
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


void HipExecutionContext::validate_zero(std::uint64_t rank, const compression::CompressedBlock& block) const {
  validate_upload(rank, block.meta, 0);
  if (!block.payload.null())
    throw std::invalid_argument("compqsim: zero block has a payload");
}


std::size_t HipExecutionContext::reload_zero_run(std::uint64_t first_rank,
    const compression::CompressedBlock* const* blocks, std::size_t remaining) {
  std::size_t count = 0;
  while (count < remaining &&
         blocks[count]->meta.representation == compression::Representation::kZero) {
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


std::size_t HipExecutionContext::reload_group_native(std::uint64_t first_rank,
    const compression::CompressedBlock* const* blocks, std::size_t remaining) {
  if (remaining && blocks[0]->meta.representation == compression::Representation::kZero) {
    if (refill_.issued) return reload_group_native_bucketed(first_rank, blocks, remaining);
    return reload_zero_run(first_rank, blocks, remaining);
  }
  if (!batch_width_ || codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;
  const auto limit = std::min(remaining, batch_width_);
  if (!limit) return 0;
  std::size_t count = 0;
  const bool structure = structure_codec_ &&
      compression::is_native_structure_path(blocks[0]->meta.representation);
  const auto packet_codec = structure ? blocks[0]->meta.representation
      : compression::representation_for_options_codec(options_.codec);
  // Template packets (exact structural and lossy product) share one
  // decoder and one batch; Real packets batch only with Real.
  const bool template_run =
      compression::is_template_representation(blocks[0]->meta.representation);
  const bool real_run = compression::is_real_representation(blocks[0]->meta.representation);
  while (count < limit &&
         ((template_run &&
           compression::is_template_representation(blocks[count]->meta.representation)) ||
          (real_run && compression::is_real_representation(blocks[count]->meta.representation)) ||
          (!template_run && !real_run &&
           blocks[count]->meta.representation == packet_codec)))
    ++count;
  if (!count) return 0;
  // Batch by subpacket count, not logical blocks: one wide generic block
  // (chunk_count >= 2, e.g. the single b=21 block at width 1) already
  // fills a batched reload, while structure packets are one stream each.
  const std::size_t streams_per_block = structure
      ? 1
      : compression::native_chunk_count(static_cast<std::uint32_t>(block_amplitudes_));
  if (count * streams_per_block < 2) return 0;
  return reload_native_blocks(first_rank, blocks, count, nullptr);
}


std::size_t HipExecutionContext::reload_native_blocks(std::uint64_t first_rank,
    const compression::CompressedBlock* const* blocks, std::size_t count, const std::uint64_t* ranks) {
  const bool structure = structure_codec_ &&
      compression::is_native_structure_path(blocks[0]->meta.representation);
  [[maybe_unused]] const auto t0 = profile_now();
  ensure_device_window();
  ensure_native_codec();
  if (!structure && layout_b_ <= 16 && workspace_layout_ == WorkspaceLayout::kAoS) {
    if (auto ready = reload_resident(first_rank, blocks, count, ranks, true)) return ready;
  }
  drain_resident_scratch();
  std::vector<std::pair<const compression::CompressedBlock*,
                        backend::hip::ComplexView>> items;
  items.reserve(count);
  for (std::size_t offset = 0; offset < count; ++offset) {
    const auto rank = ranks ? ranks[offset] : first_rank + offset;
    const auto& block = *blocks[offset];
    validate_upload(rank, block.meta, block.meta.payload_len);
    items.emplace_back(&block, slot_view(rank));
    if constexpr (kProfiling) stats_.bytes_h2d += block.meta.payload_len;
  }
  if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
  const auto started = std::chrono::steady_clock::now();
  std::size_t streams = 0;
  decode_batch_to_views(items, &streams);
  stats_.native_batched_reload_streams += streams;
  record_batch_width(count, streams);
  stats_.codec_decode_ms += milliseconds_since(started);
  return count;
}


void HipExecutionContext::decode_batch_to_views(
    const std::vector<std::pair<const compression::CompressedBlock*,
                                backend::hip::ComplexView>>& items,
    std::size_t* streams_out) {
  drain_resident_scratch();
  struct Pending {
    const compression::CompressedBlock* block;
    backend::hip::ComplexView view;
  };
  std::vector<Pending> template_items;
  std::vector<Pending> real_items;
  std::vector<Pending> planar_items;
  std::vector<Pending> raw_items;
  for (const auto& [block, view] : items) {
    if (!block) throw std::invalid_argument("compqsim: decode-to-view missing block");
    validate_meta(block->meta);
    const auto rep = block->meta.representation;
    if (rep == compression::Representation::kZero) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        hip_check(hipMemsetAsync(view.real, 0, block_amplitudes_ * sizeof(float), stream_),
                  "decode-to-view zero real");
        hip_check(hipMemsetAsync(view.imaginary, 0, block_amplitudes_ * sizeof(float), stream_),
                  "decode-to-view zero imaginary");
      } else {
        hip_check(hipMemsetAsync(view.aos, 0, raw_block_bytes_, stream_),
                  "decode-to-view zero");
      }
      continue;
    }
    if (rep == compression::Representation::kAlias)
      throw std::invalid_argument("compqsim: alias packet is not a valid decode owner");
    if (rep == compression::Representation::kRaw) {
      raw_items.push_back({block, view});
      continue;
    }
    ensure_payload_codec(block->meta);
    // Real and template packets go through different decoders; they
    // must never share a batch dispatched on its first item.
    if (compression::is_real_representation(rep)) {
      real_items.push_back({block, view});
    } else if (compression::is_template_representation(rep)) {
      template_items.push_back({block, view});
    } else {
      planar_items.push_back({block, view});
    }
  }
  const auto io_blocks = static_cast<std::size_t>(std::max<std::uint64_t>(
      1, codecs_.capacity() / std::max<std::uint64_t>(raw_block_bytes_, 1)));
  const auto stage_into = [&](const compression::CompressedBlock& block,
                              std::byte* destination) -> const void* {
    if (block.payload.tier == MemoryTier::kDevice) {
      const void* payload =
          memory::MemoryManager::instance().device_read(block.payload);
      if (!payload) throw std::invalid_argument("compqsim: null device block payload");
      return payload;
    }
    const auto* source = memory::block_payload_read(block);
    if (!source) throw std::invalid_argument("compqsim: null block payload");
    compression::validate_host_block_payload(block.meta, source, block.meta.payload_len);
    staging_->upload_async(source, block.meta.payload_len, destination);
    return destination;
  };
  const auto decode_bucket = [&](std::vector<Pending>& bucket, std::size_t max_items,
                                 bool structure) {
    std::vector<backend::hip::NativeDecodeItem> staged;
    std::size_t begin = 0;
    while (begin < bucket.size()) {
      const auto count = std::min({bucket.size() - begin, max_items, io_blocks});
      staged.clear();
      staged.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        const auto& pending = bucket[begin + i];
        auto* destination = static_cast<std::byte*>(codecs_.encoded_io()) +
                            i * raw_block_bytes_;
        staged.push_back({&pending.block->meta,
                          stage_into(*pending.block, destination), pending.view});
      }
      if (structure) {
        structure_codec_->decode(staged.data(), staged.size());
        if (streams_out) *streams_out += staged.size();
      } else {
        const auto streams = codecs_.codec()->decode_native_batch(staged);
        if (streams_out) *streams_out += streams;
      }
      begin += count;
    }
  };
  for (auto* bucket : {&template_items, &real_items}) {
    if (bucket->empty()) continue;
    if (!structure_codec_)
      throw std::invalid_argument("compqsim: native structure reload needs its runtime");
    decode_bucket(*bucket,
                  structure_capacity_ ? structure_capacity_ : io_blocks, true);
  }
  if (!planar_items.empty()) {
    ensure_native_codec();
    decode_bucket(planar_items, batch_width_ ? batch_width_ : io_blocks, false);
  }
  if (!raw_items.empty()) {
    ensure_native_codec();
    // Raw 无批量路径(标量解码含 SoA 解交织),逐个同步解码;有损阶段的
    // Raw 回退块占比低,逐个成本可接受。
    for (const auto& pending : raw_items) {
      auto* destination = static_cast<std::byte*>(codecs_.encoded_io());
      const void* payload = stage_into(*pending.block, destination);
      codecs_.codec()->decode(pending.block->meta, payload, pending.view);
      if (streams_out) *streams_out += 1;
    }
  }
}


bool HipExecutionContext::can_batch_structures() const {
  return structure_codec_ && options_.codec == "native" &&
         backend::hip::structure_geometry_supported(block_amplitudes_) &&
         batch_width_ >= 2 &&
         codecs_.capacity() >= batch_width_ * raw_block_bytes_;
}


bool HipExecutionContext::can_refill_group(std::uint64_t blocks) const {
  return !pace_encode_ && !norm_audit_ && !refill_.issued &&
         layout_b_ <= 16 && workspace_layout_ == WorkspaceLayout::kAoS &&
         can_batch_structures() && banks_->second_available() &&
         blocks > batch_width_ && blocks == ws_valid_amplitudes_ / block_amplitudes_;
}


void HipExecutionContext::offer_refill(std::vector<const compression::CompressedBlock*> inputs) {
  if (!can_refill_group(inputs.size()) || !refill_.inputs.empty() ||
      std::find(inputs.begin(), inputs.end(), nullptr) != inputs.end())
    throw std::logic_error("compqsim: invalid resident refill offer");
  const auto prior = refill_.inputs.capacity();
  refill_.inputs = std::move(inputs);
  if (refill_.inputs.capacity() != prior) report_ledger();
}


void HipExecutionContext::refill_released(std::size_t released) {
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


std::size_t HipExecutionContext::reload_resident(std::uint64_t first_rank,
                            const compression::CompressedBlock* const* blocks,
                            std::size_t available, const std::uint64_t* ranks,
                            bool require_all, std::size_t released) {
  namespace native = backend::hip::native_codec::detail;
  if (available < 2 || layout_b_ > 16 || workspace_layout_ != WorkspaceLayout::kAoS ||
      codecs_.capacity() <= sizeof(native::ResidentScratch) ||
      raw_block_bytes_ == 0 || raw_block_bytes_ > native::resident_max_bytes)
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
    if (released && meta.representation == compression::Representation::kZero) {
      validate_zero(first_rank + count, block);
      clear_status = true;
      continue;
    }
    if (block.payload.tier != MemoryTier::kDevice) break;
    if (meta.representation != compression::Representation::kQuantized) {
      if (!structure_codec_ || !compression::is_native_structure_path(meta.representation)) break;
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
    resident_status_.ensure(count);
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
  const auto launch_width = std::min(batch_width_, native::batch_max_packets);
  native::ResidentBatch batch;
  backend::hip::NativeDecodeItem real[native::batch_max_packets];
  backend::hip::NativeDecodeItem tmpl[native::batch_max_packets];
  unsigned n = 0, r = 0, t = 0;
  auto submit = [&] {
    native::submit_resident(batch, n, static_cast<int>(raw_block_bytes_),
                            reinterpret_cast<float*>(slot_view(0).aos), scratch, reported, queue);
    record_batch_width(n, n);
    reported += n;
    n = 0;
  };
  auto submit_real = [&] {
    structure_codec_->enqueue_real(real, r, reinterpret_cast<unsigned*>(reported), queue);
    record_batch_width(r, r);
    reported += r;
    r = 0;
  };
  auto submit_template = [&] {
    structure_codec_->enqueue_template(tmpl, t, reinterpret_cast<unsigned*>(reported), queue);
    record_batch_width(t, t);
    reported += t;
    t = 0;
  };
  if (clear_status)
    hip_check(hipMemsetAsync(reported + begin, 0, (count - begin) * sizeof(int), queue),
              "clear resident status");
  reported += begin;
  const auto end = released ? released : count;
  std::size_t zeros = 0;
  for (std::size_t i = begin; i < end; ++i) {
    const auto& block = *blocks[i];
    if (block.meta.representation == compression::Representation::kZero) {
      const auto start = i;
      while (i + 1 < end && blocks[i + 1]->meta.representation == compression::Representation::kZero) ++i;
      const auto length = i - start + 1;
      if (end < count && length > (end - begin) / 2)
        codecs_.codec()->pace_refill(queue);
      clear_zero_slots(slot_view(start), length, queue);
      zeros += length;
      continue;
    }
    const auto* data = static_cast<const unsigned char*>(manager.device_read(block.payload));
    const auto slot = ranks ? ranks[i] : first_rank + i;
    if (compression::is_real_representation(block.meta.representation)) {
      real[r++] = {&block.meta, data, slot_view(slot)};
      if (r == launch_width) submit_real();
    } else if (compression::is_template_representation(block.meta.representation)) {
      tmpl[t++] = {&block.meta, data, slot_view(slot)};
      if (t == launch_width) submit_template();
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
  if (t) submit_template();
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


void HipExecutionContext::consume_resident(std::size_t count, hipStream_t queue) {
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


void HipExecutionContext::drain_resident_scratch() {
  if (!resident_pending_) return;
  const auto started = std::chrono::steady_clock::now();
  consume_resident(std::exchange(resident_pending_, 0), banks_->reload_stream());
  refill_.issued = 0;
  refill_.inputs.clear();
  stats_.codec_decode_ms += milliseconds_since(started);
}


void HipExecutionContext::finish_resident() {
  if (!resident_pending_) return;
  if (banks_->current_bank() != resident_bank_)
    throw std::logic_error("compqsim: wrong resident bank");
  const auto started = std::chrono::steady_clock::now();
  consume_resident(std::exchange(resident_pending_, 0), banks_->reload_stream());
  stats_.codec_decode_ms += milliseconds_since(started);
}


std::size_t HipExecutionContext::reload_group_native_bucketed(std::uint64_t first_rank,
    const compression::CompressedBlock* const* blocks, std::size_t remaining) {
  if (!can_batch_structures()) return 0;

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

  constexpr std::size_t width = 2 * backend::hip::PlanarCodec::kNativeBatchBlocks;
  enum Kind : unsigned { scalar, pfpl, real, pattern, kinds };
  const auto classify = [&](const compression::BlockMeta& meta) -> Kind {
    if (meta.representation == compqsim::compression::Representation::kQuantized) return pfpl;
    if (compression::is_real_representation(meta.representation)) return real;
    if (compression::is_template_representation(meta.representation)) return pattern;
    return scalar;
  };
  const auto capacity = [&](Kind kind) { return kind == pfpl ? batch_width_ : structure_capacity_; };
  std::array<std::array<const compression::CompressedBlock*, width>, kinds> buckets;
  std::array<std::array<std::uint64_t, width>, kinds> ranks;
  std::array<std::size_t, kinds> sizes{};
  std::size_t count = 0, contiguous_dispatches = 0, run = 0;
  Kind previous = scalar;
  for (; count < std::min(width, remaining); ++count) {
    const auto* block = blocks[count];
    const auto& meta = block->meta;
    // Aliases are resolved by GroupOperation against the source state.
    if (meta.representation == compqsim::compression::Representation::kAlias) break;
    const auto kind = classify(meta);
    if (kind != scalar && (kind != previous ||
        (count && meta.representation != blocks[count - 1]->meta.representation) || run == capacity(kind))) {
      ++contiguous_dispatches;
      run = 0;
    }
    previous = kind;
    ++run;
    const auto index = sizes[kind]++;
    buckets[kind][index] = block;
    ranks[kind][index] = first_rank + count;
  }

  std::size_t bucket_dispatches = 0;
  for (auto kind : {pfpl, real, pattern})
    bucket_dispatches += (sizes[kind] + capacity(kind) - 1) / capacity(kind);
  if (bucket_dispatches >= contiguous_dispatches) return 0;

  for (auto kind : {pfpl, real, pattern}) {
    for (std::size_t off = 0; off < sizes[kind]; off += capacity(kind)) {
      const auto size = std::min(capacity(kind), sizes[kind] - off);
      if (size == 1) submit_block_reload(*this, ranks[kind][off], *buckets[kind][off]);
      else reload_native_blocks(0, buckets[kind].data() + off, size, ranks[kind].data() + off);
    }
  }
  for (std::size_t i = 0; i < sizes[scalar]; ++i)
    submit_block_reload(*this, ranks[scalar][i], *buckets[scalar][i]);
  return count;
}


void HipExecutionContext::apply_gates_ws(const PreparedGate* gates, std::size_t count,
                    std::uint32_t ws_qubits) {
  if (ws_qubits > ws_qubits_) throw std::invalid_argument("compqsim: gate workspace exceeds capacity");
  [[maybe_unused]] const auto t0 = profile_now();
  ensure_device_window();
  backend::hip::apply_gates(workspace_view(), std::uint64_t{1} << ws_qubits,
                            gates, count, banks_->submission_stream(), workspace_layout_,
                            &gate_plan_hits_);
  if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
}


void HipExecutionContext::scale_working_set(std::complex<double> factor) {
  [[maybe_unused]] const auto t0 = profile_now();
  ensure_device_window();
  backend::hip::scale_state(workspace_view(), ws_valid_amplitudes_, factor,
                            banks_->submission_stream(), workspace_layout_);
  if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
}


void HipExecutionContext::synchronize() {
  flush_packet_copies();
  {
    auto& gh = stats_.gate_plan_hits;
    gh.phase += gate_plan_hits_[backend::hip::kHitPhase].exchange(0, std::memory_order_relaxed);
    gh.permutation += gate_plan_hits_[backend::hip::kHitPermutation].exchange(0, std::memory_order_relaxed);
    gh.counted += gate_plan_hits_[backend::hip::kHitCounted].exchange(0, std::memory_order_relaxed);
    gh.axial += gate_plan_hits_[backend::hip::kHitAxial].exchange(0, std::memory_order_relaxed);
    gh.plain += gate_plan_hits_[backend::hip::kHitPlain].exchange(0, std::memory_order_relaxed);
    gh.mapped += gate_plan_hits_[backend::hip::kHitMapped].exchange(0, std::memory_order_relaxed);
    gh.duo += gate_plan_hits_[backend::hip::kHitDuo].exchange(0, std::memory_order_relaxed);
    gh.perm_mix += gate_plan_hits_[backend::hip::kHitPermMix].exchange(0, std::memory_order_relaxed);
    gh.single += gate_plan_hits_[backend::hip::kHitSingle].exchange(0, std::memory_order_relaxed);
  }
  if constexpr (kProfiling) {
    if (device_window_open_)
      hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
  }
  hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
  if (staging_) static_cast<void>(staging_->poll_all_downloads());
  if constexpr (kProfiling) {
    if (device_window_open_) {
      float elapsed = 0.0f;
      hip_check(hipEventElapsedTime(&elapsed, device_start_, device_end_), "hipEventElapsedTime");
      stats_.device_ms += double(elapsed);
      device_window_open_ = false;
    }
    stats_.host_submit_ms = host_submit_ms_;
  }
}


void HipExecutionContext::audit_begin_gate_group() {
  if (!norm_audit_ || audit_gate_pending_) return;
  audit_gate_before_ = audit_energy(ws_valid_amplitudes_, banks_->submission_stream());
  audit_gate_pending_ = true;
}


void HipExecutionContext::audit_end_gate_group() {
  if (!norm_audit_ || !audit_gate_pending_) return;
  const double after = audit_energy(ws_valid_amplitudes_, stream_);
  audit_gate_pending_ = false;
  if (std::isfinite(audit_gate_before_) && audit_gate_before_ >= 0.0)
    audit_stage_gate_before_energy_ += audit_gate_before_;
  if (std::isfinite(after) && after >= 0.0)
    audit_stage_gate_after_energy_ += after;
}


void HipExecutionContext::audit_take_gate_energies(double& before, double& after) {
  before = audit_stage_gate_before_energy_;
  after = audit_stage_gate_after_energy_;
  audit_stage_gate_before_energy_ = 0.0;
  audit_stage_gate_after_energy_ = 0.0;
}


void HipExecutionContext::finish_persist() {
  // The last slot can also be Zero, Raw or spilled to host. Enqueue all
  // preceding device writes before this window's scratch can be reused.
  if (!encode_window_.pending() || copy_count_ == std::size(packet_copies_.items))
    flush_packet_copies();
  result_consumed_ = true;
  // The last slice has no following submission to trigger its handoff.
  if (!refill_.inputs.empty() && !encode_window_.pending() &&
      encode_window_.first_rank + encode_window_.next == refill_.inputs.size())
    refill_released(refill_.inputs.size());
}


void HipExecutionContext::flush_packet_copies() {
  if (!copy_count_) return;
  [[maybe_unused]] const auto t0 = profile_now();
  hip_check(backend::hip::enqueue_packet_copies(packet_copies_, copy_count_, stream_),
            "batch packet persist");
  copy_count_ = 0;
  if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
}


std::uint64_t HipExecutionContext::checked_sum(std::uint64_t a, std::uint64_t b) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) {
    throw std::overflow_error("compqsim: context memory size overflows");
  }
  return a + b;
}


double HipExecutionContext::milliseconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}


void HipExecutionContext::require_device_capacity(std::uint64_t required, DeviceAdmission capacity) const {
  if (required && capacity.fits(required) && capacity.room - required < capacity.reclaimable) {
    const auto need = capacity.reclaimable - (capacity.room - required);
    memory::MemoryManager::instance().reclaim_device_idle(options_.device_id, need);
    capacity = device_admission(options_);
  }
  if (!capacity.fits(required)) {
    ContextResourcePool::instance().evict(options_.device_id);
    WorkspaceBankPool::instance().evict_idle(options_.device_id);
    memory::MemoryManager::instance().invalidate_device_free_cache(options_.device_id);
    capacity = device_admission(options_);
  }
  if (!capacity.fits(required) || (required && capacity.room - required < capacity.reclaimable))
    throw std::invalid_argument("compqsim: device memory budget exceeded before context allocation: occupied " +
                                std::to_string(capacity.occupied) + ", additional " + std::to_string(required) +
                                ", budget " + std::to_string(capacity.budget));
}


void HipExecutionContext::require_device_capacity(std::uint64_t required) const {
  require_device_capacity(required, device_admission(options_));
}


bool HipExecutionContext::host_capacity_fits(std::uint64_t additional) const {
  if (options_.host_memory_budget_mb == 0) return true;
  auto& manager = memory::MemoryManager::instance();
  // Cached context host bytes are not part of current occupied usage on a
  // miss (that cache is evicted before allocation) and are not additional
  // on a hit (ownership transfers). The active ledger, published by this
  // context, is the single source of truth.
  const auto occupied = manager.host_usage().occupied_bytes();
  const auto budget = options_.host_memory_budget_mb << 20;
  return occupied <= budget && additional <= budget - occupied;
}


void HipExecutionContext::require_host_capacity(std::uint64_t additional) const {
  if (host_capacity_fits(additional)) return;
  auto& manager = memory::MemoryManager::instance();
  const auto budget = options_.host_memory_budget_mb << 20;
  const auto occupied = manager.host_usage().occupied_bytes();
  const auto deficit = occupied > budget ? (occupied - budget) + additional
                                         : additional - (budget - occupied);
  manager.reclaim_host_idle(deficit);
  if (host_capacity_fits(additional)) return;
  ContextResourcePool::instance().evict(options_.device_id);
  WorkspaceBankPool::instance().evict_idle(options_.device_id);
  memory::MemoryManager::instance().invalidate_device_free_cache(options_.device_id);
  if (!host_capacity_fits(additional))
    throw std::invalid_argument("compqsim: host memory budget exceeded before context allocation");
}


void HipExecutionContext::record_batch_width(std::size_t blocks, std::size_t streams) {
  if (streams)
    stats_.native_max_submitted_batch_blocks =
        std::max<std::uint64_t>(stats_.native_max_submitted_batch_blocks, blocks);
}


void HipExecutionContext::verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const {
  if (codecs_.codec()->workspace_bytes() != device_estimate ||
      codecs_.codec()->host_workspace_bytes() != host_estimate) {
    throw std::runtime_error("compqsim: native codec allocation exceeded its reserved estimate");
  }
}


void HipExecutionContext::ensure_payload_codec(const compression::BlockMeta& meta) {
  if (!compression::is_compressed_representation(meta))
    throw std::invalid_argument("compqsim: packet layout differs from the selected profile");
  if (compression::is_native_structure_path(meta.representation)) {
    if (!structure_codec_) throw std::invalid_argument("compqsim: native structure reload needs its runtime");
    return;
  }
  ensure_native_codec();
}


void HipExecutionContext::ensure_native_codec() {
  if (codecs_.has_codec()) return;
  hip_check(hipStreamSynchronize(stream_), "drain before native codec initialization");
  const auto input_bytes =
      codecs_.capacity() < raw_block_bytes_ ? raw_block_bytes_ - codecs_.capacity() : 0;
  const auto estimate = backend::hip::PlanarCodec::estimate_device_bytes(
      block_amplitudes_, workspace_layout_, compqsim::compression::Representation::kQuantized, batch_width_);
  const auto host_estimate = backend::hip::PlanarCodec::estimate_host_bytes(
      block_amplitudes_, workspace_layout_, compqsim::compression::Representation::kQuantized, batch_width_);
  require_device_capacity(checked_sum(estimate, input_bytes));
  require_host_capacity(host_estimate);
  publish_ledger(checked_sum(device_bytes(), checked_sum(estimate, input_bytes)),
                 checked_sum(host_bytes(), host_estimate));
  try {
    codecs_.ensure_encoded_io(raw_block_bytes_);
    auto codec_object = std::make_unique<backend::hip::PlanarCodec>(
        block_amplitudes_, stream_, workspace_layout_, compqsim::compression::Representation::kQuantized, batch_width_,
        dither_key_replay_);
    codecs_.install(std::move(codec_object));
    verify_codec_allocation(estimate, host_estimate);
  } catch (...) {
    codecs_.release();
    report_ledger();
    throw;
  }
  report_ledger();
}


void HipExecutionContext::validate_meta(const compression::BlockMeta& meta) const {
  compression::validate_block_meta(meta);
  if (meta.amplitude_count != block_amplitudes_ || meta.payload_len > raw_block_bytes_) {
    throw std::invalid_argument("compqsim: block metadata differs from context geometry");
  }
}


void* HipExecutionContext::upload_destination(std::uint64_t rank, const compression::BlockMeta& meta) {
  if (meta.representation != compqsim::compression::Representation::kRaw) {
    ensure_payload_codec(meta);
    return codecs_.encoded_io();
  }
  return workspace_layout_ == WorkspaceLayout::kSoA ? codecs_.encoded_io() : slot_ptr(rank);
}


void HipExecutionContext::decode_soa_raw_upload(std::uint64_t rank, const compression::BlockMeta& meta) {
  if (workspace_layout_ == WorkspaceLayout::kSoA && meta.representation == compqsim::compression::Representation::kRaw) {
    codecs_.codec()->decode(meta, codecs_.encoded_io(), slot_view(rank));
  }
}


void HipExecutionContext::read_workspace_transfer(std::uint64_t first_amplitude, std::byte* output,
                             std::uint64_t bytes) {
  [[maybe_unused]] const auto t0 = profile_now();
  // Staging holds one block in either layout. Stream the requested AoS
  // range through it, including an optional partial final amplitude.
  for (std::uint64_t offset = 0; offset < bytes;) {
    const auto length = std::min(raw_block_bytes_, bytes - offset);
    const auto input = backend::hip::as_const(backend::hip::offset_view(
        workspace_view(), first_amplitude + offset / sizeof(float2)));
    const void* source = input.aos;
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      const auto amplitudes = (length + sizeof(float2) - 1) / sizeof(float2);
      backend::hip::pack_interleaved(input, workspace_layout_, amplitudes,
          static_cast<float2*>(codecs_.encoded_io()), stream_);
      source = codecs_.encoded_io();
    }
    staging_->download_wait(output + offset, length, source);
    offset += length;
  }
  if constexpr (kProfiling) {
    stats_.bytes_d2h += bytes;
    host_submit_ms_ += ms_since(t0);
  }
}


void HipExecutionContext::validate_upload(std::uint64_t rank, const compression::BlockMeta& meta, std::uint64_t len) const {
  validate_meta(meta);
  validate_slot(rank);
  if (len != meta.payload_len) throw std::invalid_argument("compqsim: upload payload length mismatch");
}


void HipExecutionContext::validate_persist(const EncodedResult& result, const void* destination,
                      std::uint64_t capacity) const {
  if (result.token == 0 || result.token != result_token_ || result_consumed_) {
    throw std::invalid_argument("compqsim: persist: encoded result is stale or already consumed");
  }
  validate_meta(result.meta);
  if (result.meta.payload_len > capacity ||
      (result.meta.payload_len != 0 && destination == nullptr)) {
    throw std::invalid_argument("compqsim: persist capacity or payload length is invalid");
  }
}


const void* HipExecutionContext::result_source(const EncodedResult& result) const {
  return result.from_encoded_io ? planar_source_ : slot_ptr(result.ws_rank);
}


std::uint64_t HipExecutionContext::issue_result_token() {
  result_consumed_ = false;
  planar_source_ = nullptr;
  return ++result_token_;
}


std::uint64_t HipExecutionContext::device_bytes() const {
  return (banks_ ? banks_->allocated_bytes() : 0) + codecs_.capacity() +
         orbit_alias_trial_.device_bytes() + orbit_reload_items_.bytes + audit_result_.bytes +
         (codecs_.has_codec() ? codecs_.codec()->workspace_bytes() : 0) +
         (structure_codec_ ? backend::hip::NativeStructureCodec::device_bytes(
                               structure_capacity_, static_cast<unsigned>(block_amplitudes_),
                               workspace_layout_ == WorkspaceLayout::kAoS) : 0);
}


std::uint64_t HipExecutionContext::host_bytes() const {
  return (staging_ ? 4 * staging_->slot_bytes() : 0) +
         (codecs_.has_codec() ? codecs_.codec()->host_workspace_bytes() : 0) +
         std::uint64_t(resident_status_.capacity()) * sizeof(int) +
         refill_.inputs.capacity() * sizeof(const compression::CompressedBlock*) +
         quality_state_.host_bytes() + orbit_alias_trial_.host_bytes() + prior_accounting_bytes_ +
         (structure_codec_ ? backend::hip::NativeStructureCodec::host_bytes(
                               structure_capacity_, static_cast<unsigned>(block_amplitudes_)) : 0);
}


void HipExecutionContext::publish_ledger(std::uint64_t device, std::uint64_t host) {
  auto& manager = memory::MemoryManager::instance();
  if (device != ledger_device_bytes_) {
    manager.note_external_device_usage(options_.device_id, ledger_key_, device);
    ledger_device_bytes_ = device;
  }
  // Keep the unfulfilled part of the quality reservation occupied for the
  // whole stage: allocations made by other containers see
  // actual quality bytes + remaining reservation, which together equal the
  // bound reserved at begin_stage. The pair update converts reservation to
  // actual allocation atomically, so peaks never see a transient overlap.
  // Cleared when the stage is taken (the caller leases the taken records
  // immediately) or when the context is released.
  const bool releasing = device == 0 && host == 0;
  const std::uint64_t bound = quality_state_.reserved_bytes();
  const std::uint64_t actual = quality_state_.host_bytes();
  const std::uint64_t remaining =
      (!releasing && quality_state_.collecting() && bound > actual) ? bound - actual : 0;
  if (host != ledger_host_bytes_ || remaining != quality_reservation_bytes_) {
    manager.update_host_charge(ledger_key_, host, remaining);
    ledger_host_bytes_ = host;
    quality_reservation_bytes_ = remaining;
  }
}


void HipExecutionContext::report_ledger() {
  publish_ledger(device_bytes(), host_bytes());
}


double HipExecutionContext::audit_energy(std::uint64_t amplitudes, hipStream_t stream) {
  if (!norm_audit_ || !amplitudes || !audit_result_.data) return 0.0;
  if (amplitudes > ws_amplitudes_) amplitudes = ws_amplitudes_;
  const std::uint64_t needed_blocks =
      (amplitudes + kAuditThreads - 1) / kAuditThreads;
  const unsigned grid = static_cast<unsigned>(
      std::min<std::uint64_t>(kAuditMaxBlocks, std::max<std::uint64_t>(1, needed_blocks)));
  auto* out = static_cast<double*>(audit_result_.data);
  if (workspace_layout_ == WorkspaceLayout::kSoA)
    hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kSoA>), dim3(grid),
                       dim3(kAuditThreads), 0, stream,
                       backend::hip::as_const(workspace_view()), amplitudes, out);
  else
    hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kAoS>), dim3(grid),
                       dim3(kAuditThreads), 0, stream,
                       backend::hip::as_const(workspace_view()), amplitudes, out);
  hip_check(hipGetLastError(), "audit energy launch");
  double partials[kAuditMaxBlocks] = {};
  hip_check(hipMemcpyAsync(partials, out, grid * sizeof(double), hipMemcpyDeviceToHost, stream),
            "audit energy readback");
  hip_check(hipStreamSynchronize(stream), "audit energy synchronize");
  double value = 0.0;
  for (unsigned i = 0; i < grid; ++i) value += partials[i];
  return value;
}


void HipExecutionContext::validate_slot(std::uint64_t rank) const {
  if (rank >= ws_amplitudes_ / block_amplitudes_) {
    throw std::invalid_argument("compqsim: workspace slot rank is out of range");
  }
}


backend::hip::ComplexView HipExecutionContext::workspace_view() const {
  void* workspace = banks_->current();
  if (workspace_layout_ == WorkspaceLayout::kAoS)
    return {static_cast<float2*>(workspace), nullptr, nullptr};
  auto* real = static_cast<float*>(workspace);
  // The plane stride is allocated capacity, never the stage's valid extent.
  return {nullptr, real, real + ws_amplitudes_};
}


backend::hip::ComplexView HipExecutionContext::slot_view(std::uint64_t rank) const {
  validate_slot(rank);
  return backend::hip::offset_view(workspace_view(), rank * block_amplitudes_);
}


void* HipExecutionContext::slot_ptr(std::uint64_t rank) const {
  if (workspace_layout_ != WorkspaceLayout::kAoS)
    throw std::logic_error("compqsim: contiguous slot pointer requested for SoA workspace");
  return slot_view(rank).aos;
}


void HipExecutionContext::require_consumed() const {
  if (result_token_ != 0 && !result_consumed_) {
    throw std::logic_error("compqsim: consume the encoded result before reusing its source");
  }
}


void HipExecutionContext::ensure_device_window() {
  require_consumed();
  hip_check(hipSetDevice(options_.device_id), "hipSetDevice(context)");
  if constexpr (kProfiling) {
    if (!device_window_open_) {
      hip_check(hipEventRecord(device_start_, stream_), "hipEventRecord(device start)");
      device_window_open_ = true;
    }
  }
}


void HipExecutionContext::release_resources() noexcept {
  if (device_selected_) static_cast<void>(hipSetDevice(options_.device_id));
  if (stream_) static_cast<void>(hipStreamSynchronize(stream_));
  if (banks_ && banks_->second_available())
    static_cast<void>(hipStreamSynchronize(banks_->reload_stream()));
  orbit_alias_trial_.release();
  if (device_start_) {
    static_cast<void>(hipEventDestroy(device_start_));
    device_start_ = nullptr;
  }
  if (device_end_) {
    static_cast<void>(hipEventDestroy(device_end_));
    device_end_ = nullptr;
  }
  if (pool_eligible_ && stream_ && banks_ && staging_) {
    CachedContextResources res;
    res.key = pool_key_;
    res.device_bytes = device_bytes();
    res.host_bytes = (staging_ ? 4 * staging_->slot_bytes() : 0) +
                     (codecs_.has_codec() ? codecs_.codec()->host_workspace_bytes() : 0) +
                     std::uint64_t(resident_status_.capacity()) * sizeof(int) +
                     prior_accounting_bytes_ +
                     (structure_codec_ ? backend::hip::NativeStructureCodec::host_bytes(
                                             structure_capacity_, static_cast<unsigned>(block_amplitudes_))
                                       : 0);
    res.stream = stream_;
    stream_ = nullptr;
    res.banks = std::move(banks_);
    res.codecs = std::move(codecs_);
    res.structure_codec = std::move(structure_codec_);
    res.staging = std::move(staging_);
    res.orbit_reload_items = std::move(orbit_reload_items_);
    res.audit_result = std::move(audit_result_);
    res.resident_status = std::move(resident_status_);
    res.resident_status.clear();
    ContextResourcePool::instance().release(std::move(res));
  } else {
    staging_.reset();
    audit_result_.reset();
    orbit_reload_items_.reset();
    structure_codec_.reset();
    codecs_.release();
    banks_.reset();
    resident_status_.reset();
    if (stream_) {
      static_cast<void>(hipStreamDestroy(stream_));
      stream_ = nullptr;
    }
  }
  pool_eligible_ = false;
  if (device_selected_) publish_ledger(0, 0);
}


std::optional<stage_fidelity::CertifiedStageLimits> HipExecutionContext::certified_stage_limits() const {
  return budget_ledger_.certify_balance();
}


void HipExecutionContext::unified_settle(std::uint64_t first_slot, std::size_t count,
    const std::optional<compression::unified_window::Moments>& final_moments) {
  const auto moments = final_moments ? *final_moments
                                     : quality_state_.bound_moments(first_slot, count);
  if (!budget_ledger_.settle(moments))
    throw std::logic_error("unified window writeback exceeded its allowance");
}


}  // namespace hip_session_detail

using hip_session_detail::HipExecutionContext;
using hip_session_detail::device_admission;

NativePlanLimits native_plan_limits(const Options& options, bool norm_audit) {
  hip_check(hipSetDevice(options.device_id), "select device for group planning");
  const auto room = device_admission(options).room;
  const std::uint32_t b = options.block_qubits ? options.block_qubits : 16;
  const auto fixed_bytes = [&](unsigned width) {
    ExecutionPlan block;
    block.layout = StateLayout(width, width);
    const auto chunks = std::uint64_t{1} << (width > 16 ? width - 16 : 0);
    const auto batch = std::max<std::size_t>(1, backend::hip::PlanarCodec::kBaseBatchBlocks / chunks);
    const auto profile = context_planning::estimate_context_profile(
        options, block, batch, norm_audit);
    return profile.device_bytes(false) - profile.workspace_bytes;
  };
  const auto fixed = fixed_bytes(b);
  // The per-slot metadata and reload item do not include amplitude storage.
  NativePlanLimits limits{room > fixed ? room - fixed : 0,
                          backend::hip::orbit_alias::Trial::estimate_device_bytes(
                              1, 0, std::size_t{1} << b),
                          sizeof(backend::hip::orbit_reload::BatchItem),
                          0};
  if (!options.block_qubits && !options.group_qubits) {
    const auto wide = fixed_bytes(NativePlanLimits::kWideBlock);
    if (wide > fixed) limits.wide_surcharge = wide - fixed;
  }
  return limits;
}


std::unique_ptr<ExecutionContext> create_execution_context(
    const Options& options, const ExecutionPlan& plan,
    const std::vector<StageProductPrior>& stage_priors,
    const RuntimeSwitches& runtime_switches, std::size_t rank_count) {
  return std::make_unique<HipExecutionContext>(
      options, plan, stage_priors, runtime_switches, rank_count);
}

std::unique_ptr<QueryContext> create_query_context(const Options& options,
                                                      const StateLayout& layout) {
  ExecutionPlan plan;
  plan.layout = layout;
  return std::make_unique<HipExecutionContext>(
      options, plan, std::vector<StageProductPrior>{},
      RuntimeSwitches{});
}


}  // namespace compqsim
