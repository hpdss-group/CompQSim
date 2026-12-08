#include "compression/unified_window_budget.hpp"
// ExecutionContext 的 HIP 实现:工作集、流与编解码缓冲的唯一资源所有者。
//
// 资源:设备置位 + 生产流 + 工作集缓冲(计划最大位宽一次分配)
// + 预算允许时的第二工作集与独立门流。
// + 有界双缓冲 pinned staging(H2D/D2H 各 2 槽,事件保护复用)。
// Raw 载荷保持 AoS 字节序;SoA 工作态仅在上传/持久化边界转换。
// 有损块经 PlanarCodec 分平面编码、真解码验收,按块元数据分派。
//
// 设备预算 = 工作集 + 编码 IO 设备缓冲 + Codec 设备临时;
// 私有分配先计入全局占用准入;同时核对实际空闲与保留余量。
// 保留余量 = max(64 MiB, 总显存 5%);超限抛 std::invalid_argument 并列明细。
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/hip/executor.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/workspace_layout.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#include "backend/hip/planar_codec.hpp"
#include "backend/hip/native_orbit_alias.hpp"

extern "C" double compqsim_shadow_prepared_budget_e_upper();

extern "C" void compqsim_final_proof_begin(std::size_t stage, unsigned attempt);
extern "C" void compqsim_final_proof_clear_inputs();
extern "C" void compqsim_final_proof_input(const void* pointer, std::uint64_t id);
extern "C" void compqsim_final_proof_use_stock();

#include "backend/hip/planar_device_buffer.hpp"
#include "backend/hip/native_lowrank_codec.hpp"
#include "communication/wire_format.hpp"
#include "backend/hip/native_pair_codec.hpp"
#include "backend/hip/hip_error.hpp"
#include "backend/hip/pinned_staging.hpp"
#include "backend/hip/workspace_banks.hpp"
#include "backend/hip/codec_session.hpp"

namespace compqsim {
namespace {

constexpr unsigned kStagingThreads = 256;

// 整工作集一致标量乘(组间相对相位;D4 条件模板使用)。
template <WorkspaceLayout Layout>
__global__ void scale_working_set_kernel(backend::hip::ComplexView amps, std::uint64_t dim, float2 f) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint32_t>(blockDim.x);
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    const float2 v = backend::hip::load<Layout>(amps, i);
    backend::hip::store<Layout>(amps, i,
        make_float2(v.x * f.x - v.y * f.y, v.x * f.y + v.y * f.x));
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

class HipExecutionContext : public ExecutionContext {
 public:
  HipExecutionContext(const Options& options, const ExecutionPlan& plan)
      : options_(options), workspace_layout_(workspace_layout_for_options(options)) {
    options_.validate();
    const char* pipeline = std::getenv("COMPQSIM_S3_PIPELINE");
    if (pipeline && std::strcmp(pipeline, "0") != 0 && std::strcmp(pipeline, "1") != 0)
      throw std::invalid_argument("compqsim: COMPQSIM_S3_PIPELINE must be 0 or 1");
    const bool allow_pipeline = !pipeline || pipeline[0] == '1';
    for (const char* retired : {"COMPQSIM_S3_MPI_READY_RETRY", "COMPQSIM_S3_GATE_BEFORE_ADMIT",
                                "COMPQSIM_S3_RECEIVE_READY", "COMPQSIM_MPI_READY_TRACE"}) {
      if (std::getenv(retired))
        throw std::invalid_argument(std::string("compqsim: retired experiment option: ") + retired);
    }
    layout_b_ = plan.layout.block_qubits;
    if (layout_b_ >= 29) {
      throw std::invalid_argument("compqsim: FP32 Raw block exceeds the u32 payload limit");
    }
    block_amplitudes_ = std::uint64_t{1} << layout_b_;
    raw_block_bytes_ = block_amplitudes_ * sizeof(float2);
    ws_qubits_ = layout_b_;
    for (const Stage& stage : plan.stages) {
      ws_qubits_ = std::max(ws_qubits_, layout_b_ + static_cast<std::uint32_t>(stage.inner.size()));
    }
    if (ws_qubits_ >= 61) {
      throw std::invalid_argument("compqsim: workspace byte size overflows");
    }
    ws_amplitudes_ = std::uint64_t{1} << ws_qubits_;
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
      if (!manager.has_device_allocator(options_.device_id)) {
        manager.attach_device_allocator(options_.device_id,
                                         memory::create_device_allocator(options_.device_id));
      }
      const bool lossy = compression::is_lossy_codec(options_.codec);
      const auto admission = device_admission();
      if (lossy) batch_width_ = select_batch_width(admission);
      const auto* pair = std::getenv("COMPQSIM_PAIR_DIRECTION");
      if (pair && std::strcmp(pair,"1") == 0) {
        if (options_.codec != compression::kCodecPFPLRaw || workspace_layout_ != WorkspaceLayout::kAoS ||
            layout_b_ != 16 || options_.fidelity_strategy != FidelityStrategy::kRss)
          throw std::invalid_argument("compqsim: pair requires PFPLRaw RSS-AOS b16");
        pair_capacity_ = std::min<std::size_t>(32,std::max<std::size_t>(1,batch_width_));
      }
      const auto pair_bytes = backend::hip::NativePairCodec::device_bytes(pair_capacity_);
      const auto pair_host = backend::hip::NativePairCodec::host_bytes(pair_capacity_);
      stats_.native_batch_capacity_blocks = batch_width_;
      const std::uint64_t codec_estimate = lossy
          ? backend::hip::PlanarCodec::estimate_device_bytes(
              block_amplitudes_, workspace_layout_, options_.codec, batch_width_) : 0;
      const std::uint64_t io_estimate = lossy ? raw_block_bytes_ * std::max<std::size_t>(1, batch_width_) : 0;
      const std::uint64_t device_estimate = checked_sum(checked_sum(ws_bytes_, io_estimate),
          checked_sum(codec_estimate,pair_capacity_ ? pair_bytes : 0));
      // Preserve native batch width; allocate a second bank only if it fits.
      const bool multigroup = std::any_of(plan.stages.begin(), plan.stages.end(), [&](const Stage& stage) {
        return layout_b_ + stage.inner.size() < plan.layout.num_qubits;
      });
      const bool second_bank = allow_pipeline && lossy && options_.fidelity_error_budget > 0.0 &&
          multigroup &&
          ws_bytes_ <= std::numeric_limits<std::uint64_t>::max() - device_estimate &&
          admission.fits(device_estimate + ws_bytes_);
      const auto resident_bytes = device_estimate + (second_bank ? ws_bytes_ : 0);
      const std::uint64_t native_host_estimate = lossy
          ? backend::hip::PlanarCodec::estimate_host_bytes(
              block_amplitudes_, workspace_layout_, options_.codec, batch_width_) : 0;
      const std::uint64_t host_estimate = checked_sum(raw_block_bytes_ * 4,
          checked_sum(native_host_estimate,pair_capacity_ ? pair_host : 0));
      require_device_capacity(device_estimate, admission);
      require_host_capacity(host_estimate);
      // Reserve the complete footprint before creating any private buffers.
      manager.note_external_device_usage(options_.device_id, ledger_key_, resident_bytes);
      manager.note_external_host_usage(ledger_key_, host_estimate);
      hip_check(hipStreamCreateWithFlags(&stream_, second_bank ? hipStreamNonBlocking : hipStreamDefault),
                "create producer stream");
      banks_ = std::make_unique<WorkspaceBanks>(stream_, ws_bytes_, second_bank);
      if (lossy) {
        codecs_.ensure_encoded_io(io_estimate);
        codecs_.install(std::make_unique<backend::hip::PlanarCodec>(
                            block_amplitudes_, stream_, workspace_layout_, options_.codec,
                            batch_width_),
                        options_.codec);
        verify_codec_allocation(codec_estimate, native_host_estimate);
      }
      if (pair_capacity_)
        pair_codec_ = std::make_unique<backend::hip::NativePairCodec>(pair_capacity_,stream_);
      staging_ = std::make_unique<PinnedStaging>(raw_block_bytes_, stream_);
      if constexpr (kProfiling) {
        hip_check(hipEventCreate(&device_start_), "hipEventCreate(device start)");
        hip_check(hipEventCreate(&device_end_), "hipEventCreate(device end)");
      }
      report_ledger();
    } catch (...) {
      release_resources();
      throw;
    }
  }

  ~HipExecutionContext() override { release_resources(); }
  HipExecutionContext(const HipExecutionContext&) = delete;
  HipExecutionContext& operator=(const HipExecutionContext&) = delete;

  std::uint64_t workspace_amplitudes() const override { return ws_amplitudes_; }

  bool stage_pipeline_enabled() const noexcept override {
    return banks_ && banks_->second_available();
  }

  void select_group_workspace(unsigned bank) override {
    if (!banks_ || bank > (banks_->second_available() ? 1u : 0u))
      throw std::invalid_argument("compqsim: group workspace is unavailable");
    if (bank == banks_->current_bank()) return;
    if (banks_->gate_submission_active() || (result_token_ != 0 && !result_consumed_))
      throw std::logic_error("compqsim: cannot switch an active group workspace");
    banks_->select(bank);
  }

  void begin_overlap_gates() override {
    if (!banks_ || !banks_->second_available()) return;
    ensure_device_window();
    banks_->begin_gates();
  }

  void end_overlap_gates() override {
    if (banks_) banks_->end_gates();
  }

  bool overlap_gates_running(unsigned bank) override {
    return banks_ && banks_->gates_running(bank);
  }

  void wait_overlap_gates() override {
    if (banks_) banks_->wait_gates(stream_);
  }

  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null block payload");
    compression::validate_host_block_payload(meta, payload, len);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* destination = workspace_layout_ == WorkspaceLayout::kSoA ? codecs_.encoded_io() : slot_ptr(rank);
    if (meta.codec != compression::kCodecRaw) {
      ensure_payload_codec(meta);
      destination = codecs_.encoded_io();
    }
    staging_->upload_async(payload, len, destination);
    if (workspace_layout_ == WorkspaceLayout::kSoA && meta.codec == compression::kCodecRaw) {
      // Device Raw queries intentionally upload then read without decode_block.
      codecs_.codec()->decode(meta, codecs_.encoded_io(), slot_view(rank));
    }
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += submit_span_ms(t0);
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
    void* destination = workspace_layout_ == WorkspaceLayout::kSoA ? codecs_.encoded_io() : slot_ptr(rank);
    if (meta.codec != compression::kCodecRaw) {
      ensure_payload_codec(meta);
      destination = codecs_.encoded_io();
    }
    hip_check(hipMemcpyAsync(destination, payload, len, hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D upload)");
    if (workspace_layout_ == WorkspaceLayout::kSoA && meta.codec == compression::kCodecRaw) {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), slot_view(rank));
    }
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += submit_span_ms(t0);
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
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        // Keep the original asynchronous Zero decode contract.
        hip_check(hipMemsetAsync(output.real, 0, block_amplitudes_ * sizeof(float), stream_),
                  "clear zero real plane");
        hip_check(hipMemsetAsync(output.imaginary, 0, block_amplitudes_ * sizeof(float), stream_),
                  "clear zero imaginary plane");
      } else {
        hip_check(hipMemsetAsync(output.aos, 0, raw_block_bytes_, stream_), "hipMemsetAsync(zero block)");
      }
      return;
    }
    ensure_payload_codec(meta);
    const auto start = std::chrono::steady_clock::now();
    if (meta.codec == compression::kCodecLowRank) {
      const backend::hip::NativeDecodeItem item{&meta,codecs_.encoded_io(),output};
      decode_lowrank(&item,1);
    } else if (meta.codec == compression::kCodecPair || meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(meta.codec)) {
      const backend::hip::NativeDecodeItem item{&meta,codecs_.encoded_io(),output};
      pair_codec_->decode(&item,1);
    } else {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), output);
    }
    stats_.codec_decode_ms += milliseconds_since(start);
    report_ledger();
  }

  std::size_t reload_group_native(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (batch_width_ < 2 || codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;
    const auto layout = workspace_layout_ == WorkspaceLayout::kSoA
        ? compression::PayloadLayout::kPlanar : compression::PayloadLayout::kAoS;
    const auto limit = std::min(remaining, batch_width_);
    if (!limit) return 0;
    std::size_t count = 0;
    const bool lowrank = blocks[0]->meta.codec == compression::kCodecLowRank;
    const bool pair = pair_codec_ && remaining && (blocks[0]->meta.codec == compression::kCodecPair ||
        blocks[0]->meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(blocks[0]->meta.codec));
    const auto& packet_codec = (pair || lowrank) ? blocks[0]->meta.codec : options_.codec;
    while (count < limit && blocks[count]->meta.codec == packet_codec &&
           blocks[count]->meta.layout == layout) ++count;
    if (count < 2) return 0;
    return reload_native_blocks(first_rank, blocks, count, nullptr);
  }

  std::size_t reload_native_blocks(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t count, const std::uint64_t* ranks) {
    const bool lowrank = blocks[0]->meta.codec == compression::kCodecLowRank;
    const bool pair = pair_codec_ && (blocks[0]->meta.codec == compression::kCodecPair ||
        blocks[0]->meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(blocks[0]->meta.codec));
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    ensure_codec(options_.codec);
    auto& manager = memory::MemoryManager::instance();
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
    if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
    const auto started = std::chrono::steady_clock::now();
    std::size_t streams = 0;
    if (lowrank) {
      decode_lowrank(native_reload_items_.data(),native_reload_items_.size());
      streams=native_reload_items_.size();
    } else if (pair) {
      pair_codec_->decode(native_reload_items_.data(),native_reload_items_.size());
      streams = native_reload_items_.size();
    } else {
      streams = codecs_.codec()->decode_native_batch(native_reload_items_);
    }
    stats_.native_batched_reload_streams += streams;
    record_batch_width(count, streams);
    stats_.codec_decode_ms += milliseconds_since(started);
    report_ledger();
    return count;
  }


  std::size_t reload_group_native_bucketed(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    static const bool enabled = [] {
      const auto* flag = std::getenv("COMPQSIM_PFPL_BUCKET_RELOAD");
      return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || !pair_codec_ || options_.codec != compression::kCodecPFPLRaw || layout_b_ != 16 ||
        workspace_layout_ != WorkspaceLayout::kAoS || batch_width_ < 2 ||
        codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;

    constexpr std::size_t width = 2 * backend::hip::PlanarCodec::kPfplBatchBlocks;
    enum Kind : unsigned { scalar, pfpl, real, pair, pattern, lowrank, kinds };
    const auto classify = [&](const compression::BlockMeta& meta) -> Kind {
      if (meta.codec == compression::kCodecPFPLRaw) return pfpl;
      if (compression::is_real_projection_codec(meta.codec)) return real;
      if (meta.codec == compression::kCodecPair) return pair;
      if (meta.codec == compression::kCodecTemplate) return pattern;
      if (meta.codec == compression::kCodecLowRank && lowrank_front_enabled()) return lowrank;
      return scalar;
    };
    const auto capacity = [&](Kind kind) { return kind == pfpl ? batch_width_ : pair_capacity_; };
    std::array<std::array<const compression::CompressedBlock*, width>, kinds> buckets;
    std::array<std::array<std::uint64_t, width>, kinds> ranks;
    std::array<std::size_t, kinds> sizes{};
    std::size_t count = 0, contiguous_dispatches = 0, run = 0;
    Kind previous = scalar;
    for (; count < std::min(width, remaining); ++count) {
      const auto* block = blocks[count];
      const auto& meta = block->meta;
      // Aliases are resolved by GroupOperation against the source state.
      if (meta.codec == compression::kCodecOrbitAlias) break;
      const auto kind = classify(meta);
      if (kind != scalar && meta.layout != compression::PayloadLayout::kAoS) return 0;
      if (kind != scalar && (kind != previous ||
          (count && meta.codec != blocks[count - 1]->meta.codec) || run == capacity(kind))) {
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
    for (auto kind : {pfpl, real, pair, pattern, lowrank})
      bucket_dispatches += (sizes[kind] + capacity(kind) - 1) / capacity(kind);
    if (bucket_dispatches >= contiguous_dispatches) return 0;

    auto& manager = memory::MemoryManager::instance();
    const auto reload_scalar = [&](const compression::CompressedBlock& block, std::uint64_t rank) {
      const auto length = block.meta.payload_len;
      if (block.payload.tier == MemoryTier::kDevice)
        upload_block_device(rank, block.meta, manager.device_read(block.payload), length);
      else
        upload_block(rank, block.meta, memory::block_payload_read(block), length);
      decode_block(rank, block.meta);
    };
    static const bool parallel_reload=[] {
      const auto* flag=std::getenv("COMPQSIM_PFPL_PARALLEL_BUCKET_RELOAD");
      return flag && std::strcmp(flag,"1")==0;
    }();
    auto real_count=sizes[real];
    const bool can_overlap=parallel_reload && sizes[pfpl]>1 && real_count>1 &&
        real_count<=capacity(real) && std::all_of(buckets[real].begin(),buckets[real].begin()+real_count,
            [](const auto* block) { return block->payload.tier==MemoryTier::kDevice; });
    if (can_overlap) {
      ensure_device_window();
      std::array<backend::hip::NativeDecodeItem,width> items;
      for (std::size_t i=0;i<real_count;++i) {
        const auto& block=*buckets[real][i];
        const auto& meta=block.meta;
        validate_upload(ranks[real][i],meta,meta.payload_len);
        const auto* payload=manager.device_read(block.payload);
        if (!payload) throw std::invalid_argument("compqsim: null device block payload");
        items[i]={&meta,payload,slot_view(ranks[real][i])};
        if constexpr (kProfiling) stats_.bytes_h2d+=meta.payload_len;
      }
      pair_codec_->start_parallel_real_reload(items.data(),real_count);
      // PFPL uses independent worker buffers and disjoint destination slots.
      try {
        for (std::size_t off=0;off<sizes[pfpl];off+=capacity(pfpl)) {
          const auto count=std::min(capacity(pfpl),sizes[pfpl]-off);
          if (count==1) reload_scalar(*buckets[pfpl][off],ranks[pfpl][off]);
          else reload_native_blocks(0,buckets[pfpl].data()+off,count,ranks[pfpl].data()+off);
        }
        const auto join_started=std::chrono::steady_clock::now();
        pair_codec_->finish_parallel_real_reload();
        const auto join=milliseconds_since(join_started);
        stats_.codec_decode_ms+=join;
        parallel_reload_join_ms_+=join;
        stats_.native_batched_reload_streams+=real_count;
        record_batch_width(real_count,real_count);
      } catch (...) {
        try { pair_codec_->finish_parallel_real_reload(); } catch (...) {}
        throw;
      }
      sizes[pfpl]=sizes[real]=0;
      ++parallel_reload_groups_;
      parallel_reload_packets_+=real_count;
    }
    for (auto kind : {pfpl, real, pair, pattern, lowrank}) {
      for (std::size_t off = 0; off < sizes[kind]; off += capacity(kind)) {
        const auto size = std::min(capacity(kind), sizes[kind] - off);
        if (size == 1) reload_scalar(*buckets[kind][off], ranks[kind][off]);
        else reload_native_blocks(0, buckets[kind].data() + off, size, ranks[kind].data() + off);
      }
    }
    for (std::size_t i = 0; i < sizes[scalar]; ++i) reload_scalar(*buckets[scalar][i], ranks[scalar][i]);
    ++bucket_reload_groups_;
    bucket_reload_saved_dispatches_ += contiguous_dispatches - bucket_dispatches;
    return count;
  }

  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override {
    if (ws_qubits > ws_qubits_) throw std::invalid_argument("compqsim: gate workspace exceeds capacity");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    backend::hip::apply_gates(workspace_view(), std::uint64_t{1} << ws_qubits,
                              gates, count, gate_submission_stream(), workspace_layout_);
    if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
  }

  void scale_working_set(std::complex<double> factor) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const float2 f = make_float2(static_cast<float>(factor.real()), static_cast<float>(factor.imag()));
    const std::uint64_t blocks = std::max<std::uint64_t>(1, ws_valid_amplitudes_ / (2 * kStagingThreads));
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL((scale_working_set_kernel<WorkspaceLayout::kSoA>),
                         dim3(static_cast<unsigned>(blocks)), dim3(kStagingThreads), 0,
                         gate_submission_stream(), workspace_view(), ws_valid_amplitudes_, f);
    } else {
      hipLaunchKernelGGL((scale_working_set_kernel<WorkspaceLayout::kAoS>),
                         dim3(static_cast<unsigned>(blocks)), dim3(kStagingThreads), 0,
                         gate_submission_stream(), workspace_view(), ws_valid_amplitudes_, f);
    }
    hip_check(hipGetLastError(), "scale kernel launch");
    if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
  }

  bool native_pair_enabled() const noexcept override { return bool(pair_codec_); }

  void configure_abs_rate_stage(double energy, std::uint64_t amplitudes) override {
    abs_rate_energy_ = energy;
    abs_rate_amplitudes_ = amplitudes;
    if (pair_codec_) pair_codec_->configure_budget_route_stage(energy,amplitudes);
    if (pair_codec_) pair_codec_->configure_budget_baseline(energy, amplitudes);
  }

  void configure_native_pair(double direction, double lo, double hi, std::size_t stage) override {
    pair_codec_->configure({direction,lo,hi},stage);
    lowrank_first_trial_ = stage!=lowrank_stage_;
    lowrank_stage_ = stage;
    shadow_window_=0;
    lowrank_pair_pricing_ = {};
    lowrank_pair_joint_audit_ = {};
    lowrank_offer_ = {direction,lo,hi,true};
    lowrank_tried_ = lowrank_kept_ = lowrank_real_ = 0;
    lowrank_before_ = lowrank_after_ = 0;
    lowrank_ms_ = 0.;
    lowrank_post_ = lowrank_front_kept_ = 0;
    lowrank_front_budget_skipped_ = lowrank_post_deferred_ = 0;
    lowrank_front_stats_ = {};
    lowrank_front_ms_ = lowrank_batch_ms_ = 0.;
    lowrank_front_results_ = nullptr;
    pfpl_zero_guard_offer_ = {direction, lo, hi};
    unified_credit_ = 0.;
    unified_orbit_owner_=false;
    unified_orbit_owner_credit_=0.L;
    unified_orbit_owners_=unified_orbit_debit_owners_=0;
  }

  void configure_orbit_group_order(const pauli_orbit::Mask& mask, std::uint64_t group_xor,
                                  std::uint64_t slot_xor, std::uint64_t local_xor) override {
    const auto* enable = std::getenv("COMPQSIM_ORBIT_ALIAS");
    const bool active = enable && enable[0]=='1' && enable[1]=='\0' && layout_b_==16 &&
                       workspace_layout_==WorkspaceLayout::kAoS && options_.codec==compression::kCodecPFPLRaw;
    orbit_alias_trial_.configure(mask,active ? group_xor : 0,active ? unsigned(slot_xor) : 0,unsigned(local_xor));
  }

  void observe_orbit_alias_group(std::uint64_t group, const BlockId* ids, std::size_t count) override {
    if (!orbit_alias_trial_.enabled()) return;
    const auto required = backend::hip::orbit_alias::Trial::bytes_for(count);
    if (required > orbit_alias_trial_.device_bytes()) require_device_capacity(required-orbit_alias_trial_.device_bytes());
    orbit_alias_trial_.observe(group,ids,unsigned(count),workspace_view().aos,stream_);
    static const bool reserve_orbit_debit=[] {
      const auto* value=std::getenv("COMPQSIM_UNIFIED_ORBIT_RESERVE");
      return value && std::strcmp(value,"1")==0;
    }();
    unified_orbit_owner_=reserve_orbit_debit && unified_affine_slope_>0.L &&
        compression::unified_window::mode()==compression::unified_window::Mode::legacy_credit &&
        orbit_alias_trial_.is_cross_group_owner(group);
    unified_orbit_owner_credit_=0.L;
    unified_guarded_group_credit_=unified_credit_;
    report_ledger();
  }

  void finalize_orbit_alias_group(std::uint64_t group, std::vector<compression::CompressedBlock>& blocks) override {
    if (compression::unified_window::mode()!=compression::unified_window::Mode::off &&
        collect_quality_ && !exact_trial_) {
      const auto direction=unified_charge_direction();
      orbit_alias_trial_.finish_group(group,blocks,trial_quality_, &unified_credit_,direction,
          pfpl_zero_guard_offer_[1],pfpl_zero_guard_offer_[2],&unified_alias_rejected_,
          unified_affine_slope_,unified_guarded_group_credit_);
    } else orbit_alias_trial_.finish_group(group,blocks,trial_quality_);
    if (shadow_debit_enabled() && collect_quality_ && !exact_trial_) {
      for (const auto& block : blocks) {
        if (const auto* alias=std::get_if<compression::OrbitAliasParams>(&block.meta.params))
          std::fprintf(stderr,"SHADOW_ALIAS stage=%zu block=%llu owner=%llu bytes=%llu\n",
              lowrank_stage_,static_cast<unsigned long long>(block.id),
              static_cast<unsigned long long>(alias->owner),
              static_cast<unsigned long long>(communication::envelope_header_size(block.meta)+block.meta.payload_len));
      }
    }
    if (unified_orbit_owner_ && orbit_alias_trial_.is_cross_group_owner(group)) {
      ++unified_orbit_owners_;
      if (unified_orbit_owner_credit_<0.L) ++unified_orbit_debit_owners_;
    }
    // The group schedule visits the mate immediately after its representative.
    // The mate's provisional credit is removed by the existing alias settlement.
    // On mismatch its independently certified packet remains in the ledger.
    unified_orbit_owner_=false;
    unified_orbit_owner_credit_=0.L;
  }

  void apply_orbit_alias(std::uint64_t rank, const compression::OrbitAliasParams& alias) override {
    hip_check(backend::hip::orbit_reload::apply_in_place(slot_view(rank),block_amplitudes_,
        alias.owner<<layout_b_,alias.local_xor,alias.parity,alias.phase,stream_),"reload orbit alias");
  }

  std::size_t orbit_alias_batch_width() const override { return batch_width_; }

  void apply_orbit_alias_batch(std::uint64_t first, const compression::OrbitAliasParams* aliases,
                               std::size_t count) override {
    using backend::hip::orbit_reload::BatchItem;
    if (!count) return;
    if (count==1) { apply_orbit_alias(first,*aliases); return; }
    const auto bytes = count*sizeof(BatchItem);
    if (bytes>orbit_reload_items_.bytes) {
      require_device_capacity(bytes);
      orbit_reload_items_.reset();
      orbit_reload_items_.allocate(bytes);
    }
    std::vector<BatchItem> items;
    items.reserve(count);
    for (std::size_t i=0;i<count;++i) {
      const auto& alias=aliases[i];
      BatchItem item{slot_view(first+i),alias.owner<<layout_b_,alias.local_xor,alias.parity,alias.phase};
      if (!backend::hip::orbit_reload::valid_batch_item(item,block_amplitudes_))
        throw std::invalid_argument("compqsim: invalid batched orbit alias");
      items.push_back(item);
    }
    staging_->upload_async(reinterpret_cast<const std::byte*>(items.data()),bytes,orbit_reload_items_.data);
    hip_check(backend::hip::orbit_reload::apply_batch_in_place(static_cast<const BatchItem*>(orbit_reload_items_.data),
              count,block_amplitudes_,stream_),"reload batched orbit aliases");
    report_ledger();
  }

  void configure_trial(double bound, bool exact,
                       std::size_t expected_blocks) override {
    if (!(bound >= 0.0) || !std::isfinite(bound)) {
      throw std::invalid_argument("compqsim: invalid trial bound");
    }
    collect_quality_ = false;
    expected_trial_blocks_ = 0;
    trial_quality_.clear();
    if (expected_blocks > trial_quality_.max_size()) {
      throw std::length_error("compqsim: trial quality stage size exceeds the vector limit");
    }
    if (trial_quality_.capacity() < expected_blocks) {
      // Admit the entire stage before its first window. The old capacity stays
      // in the ledger while reserve temporarily owns both allocations.
      require_host_capacity(std::uint64_t(expected_blocks) * sizeof(compression::BlockQuality));
      trial_quality_.reserve(expected_blocks);
    }
    trial_bound_ = bound;
    exact_trial_ = exact;
    expected_trial_blocks_ = expected_blocks;
    collect_quality_ = true;
    report_ledger();
  }

  void configure_pfpl_direct(double target_squared, double seed_abs) override {
    pfpl_direct_target_ = target_squared;
    pfpl_direct_seed_ = seed_abs;
  }

  void configure_pfpl_capture(std::size_t stage, unsigned attempt) override {
    pfpl_capture_active_ = stage == 1 && attempt == 0;
    pfpl_capture_next_window_ = 0;
    if (!pfpl_capture_active_) return;
    const auto* file = std::getenv("COMPQSIM_PFPL_CAPTURE_FILE");
    if (!file || file[0] != '/' || std::strpbrk(file, "\r\n"))
      throw std::invalid_argument("compqsim: PFPL capture requires an absolute private file prefix");
    pfpl_capture_prefix_ = file;
    const auto* windows = std::getenv("COMPQSIM_PFPL_CAPTURE_WINDOW");
    std::string_view setting = windows && *windows ? windows : "0";
    pfpl_capture_windows_.clear();
    while (true) {
      const auto comma = setting.find(',');
      const auto item = setting.substr(0, comma);
      std::size_t index = 0;
      const auto end = item.data() + item.size();
      const auto parsed = std::from_chars(item.data(), end, index);
      if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("compqsim: invalid PFPL capture window index list");
      pfpl_capture_windows_.push_back(index);
      if (comma == std::string_view::npos) break;
      setting.remove_prefix(comma + 1);
    }
    std::sort(pfpl_capture_windows_.begin(), pfpl_capture_windows_.end());
    if (std::adjacent_find(pfpl_capture_windows_.begin(), pfpl_capture_windows_.end()) != pfpl_capture_windows_.end())
      throw std::invalid_argument("compqsim: duplicate PFPL capture window index");
  }

  void append_zero_quality(std::size_t count) override {
    if (!collect_quality_ || exact_trial_ ||
        count > expected_trial_blocks_ - trial_quality_.size()) {
      throw std::logic_error("compqsim: skipped Zero quality is outside the active lossy trial");
    }
    // configure_trial reserved the complete stage; this cannot allocate.
    trial_quality_.resize(trial_quality_.size() + count);
  }

  std::vector<compression::BlockQuality> take_trial_quality() override {
    if (banks_ && (banks_->gate_submission_active() || banks_->any_gate_pending()))
      throw std::logic_error("compqsim: stage quality requested before group gates were consumed");
    if (lowrank_tried_ || lowrank_front_stats_.seen || lowrank_front_budget_skipped_) {
      std::fprintf(stderr,"LOWRANK_ENCODE stage=%zu tried=%u kept=%u real=%u before=%llu after=%llu "
                         "ms=%.6f post_tried=%u front_seen=%u front_screened=%u front_quoted=%u "
                         "front_price_miss=%u front_fit=%u front_kept=%u stock_avoided=%u front_ms=%.6f "
                         "front_price_eligible=%u front_deferred=%u front_ranked_batches=%u front_swaps=%u "
                         "front_selected_savings=%llu front_visit_savings=%llu front_budget_skipped=%u post_deferred=%u "
                         "holdout_scored=%u holdout_invalid=%u holdout_swaps=%u holdout_rejected=%u holdout_ms=%.6f "
                         "holdout_expected=%.6f bytes_expected=%.6f "
                         "validation_decodes=0\n",lowrank_stage_,lowrank_tried_,lowrank_kept_,lowrank_real_,
                   static_cast<unsigned long long>(lowrank_before_),static_cast<unsigned long long>(lowrank_after_),
                   lowrank_ms_,lowrank_post_,lowrank_front_stats_.seen,lowrank_front_stats_.screened,
                   lowrank_front_stats_.quoted,lowrank_front_stats_.price_miss,lowrank_front_stats_.fit,
                   lowrank_front_kept_,lowrank_front_kept_,lowrank_front_ms_,lowrank_front_stats_.price_eligible,
                   lowrank_front_stats_.deferred,lowrank_front_stats_.ranked_batches,lowrank_front_stats_.swaps,
                   static_cast<unsigned long long>(lowrank_front_stats_.selected_savings),
                   static_cast<unsigned long long>(lowrank_front_stats_.visit_savings),
                   lowrank_front_budget_skipped_,lowrank_post_deferred_,lowrank_front_stats_.holdout_scored,
                   lowrank_front_stats_.holdout_invalid,lowrank_front_stats_.holdout_swaps,
                   lowrank_front_stats_.holdout_rejected,lowrank_front_stats_.holdout_ms,
                   lowrank_front_stats_.holdout_expected,lowrank_front_stats_.bytes_expected);
    }
    orbit_alias_trial_.report();
    if (unified_orbit_owners_)
      std::fprintf(stderr,"UNIFIED_ORBIT_RESERVE owners=%llu debit=%llu\n",
          static_cast<unsigned long long>(unified_orbit_owners_),
          static_cast<unsigned long long>(unified_orbit_debit_owners_));
    if (unified_batches_)
      std::fprintf(stderr,"UNIFIED_WINDOW_BUDGET batches=%llu structure_rejected=%llu "
          "post_skipped=%llu alias_rejected=%llu credit=%.17Lg\n",
          static_cast<unsigned long long>(unified_batches_),
          static_cast<unsigned long long>(unified_structure_rejected_),
          static_cast<unsigned long long>(unified_post_skipped_),
          static_cast<unsigned long long>(unified_alias_rejected_),unified_credit_);
    unified_batches_=unified_structure_rejected_=unified_post_skipped_=unified_alias_rejected_=0;
    if (lowrank_pair_joint_audit_.rejected) {
      const auto& a=lowrank_pair_joint_audit_;
      std::fprintf(stderr,"LOWRANK_PAIR_JOINT_AUDIT stage=%zu windows=%u rejected=%u solo_after=%u "
                          "complementary_pairs=%u coverable=%u windows_with_pair=%u best_pair_saved=%llu\n",
                   lowrank_stage_,a.windows,a.rejected,a.solo_after,a.complementary_pairs,a.coverable,
                   a.windows_with_pair,static_cast<unsigned long long>(a.best_pair_saved));
    }
    if (lowrank_pair_pricing_.windows) {
      const auto& p=lowrank_pair_pricing_;
      std::fprintf(stderr,"LOWRANK_PAIR_PRICED stage=%zu windows=%u eligible=%u fitted=%u kept=%u "
                          "joint_rejected=%u saved=%llu\n",lowrank_stage_,p.windows,p.eligible,p.fitted,p.kept,
                   p.joint_rejected,static_cast<unsigned long long>(p.saved));
    }
    const auto& q=live_real_quote_;
    if (q.windows)
      std::fprintf(stderr,"REAL_LIVE_QUOTE windows=%zu raw_reference=%zu real_wins=%zu stock_wins=%zu "
                          "selected_stock=%zu reference_bytes=%llu stock_bytes=%llu real_bytes=%llu "
                          "false_win_bytes=%llu raw_reference_stock=%llu raw_reference_budget=%llu ms=%.6f\n",
          q.windows,q.raw_reference,q.real_wins,q.stock_wins,q.selected_stock,
          static_cast<unsigned long long>(q.reference_bytes),static_cast<unsigned long long>(q.stock_bytes),
          static_cast<unsigned long long>(q.real_bytes),static_cast<unsigned long long>(q.false_win_bytes),
          static_cast<unsigned long long>(q.raw_reference_stock),
          static_cast<unsigned long long>(q.raw_reference_budget),q.ms);
    if (q.screened)
      std::fprintf(stderr,"REAL_LIVE_SCREEN skipped=%zu full_quotes=%zu\n",q.screened,q.windows);
    const auto& stock=structure_stock_stats_;
    if (stock.calls)
      std::fprintf(stderr,"PFPL_STRUCTURE_STOCK calls=%zu prepared=%zu screened=%zu reused=%zu "
                         "committed=%zu discarded=%zu policy_invalidated=%zu ms=%.6f\n",
                   stock.calls,stock.prepared,stock.screened,stock.reused,stock.committed,stock.discarded,
                   stock.policy_invalidated,stock.ms);
    if (stock.early_candidates)
      std::fprintf(stderr,"PFPL_FAST_LIVE_GATE candidates=%zu screened=%zu audit_misses=%zu audit_missed_bytes=%llu\n",
                   stock.early_candidates,stock.early_screened,stock.early_missed,
                   static_cast<unsigned long long>(stock.early_missed_bytes));
    structure_stock_stats_={};
    if (q.route_audited)
      std::fprintf(stderr,"PFPL_REAL_ROUTE_AUDIT compared=%zu disagreed=%zu missed_bytes=%llu unknown=%zu\n",
                   q.route_audited,q.route_disagreed,static_cast<unsigned long long>(q.route_missed_bytes),
                   q.route_unknown_bytes);
    live_real_quote_={};
    if (shadow_debit_enabled())
      std::fprintf(stderr,"SHADOW_STAGE_END stage=%zu windows=%zu\n",lowrank_stage_,shadow_window_);
    if (auto* codec = codecs_.codec()) codec->report_block_abs_trial();
    if (pair_codec_) pair_codec_->report_trial();
    if (early_nomination_handoffs_) {
      std::fprintf(stderr,"PFPL_OVERLAP_NOMINATION early_handoffs=%zu\n",early_nomination_handoffs_);
      early_nomination_handoffs_ = 0;
    }
    if (parallel_reload_groups_) {
      std::fprintf(stderr,"PFPL_PARALLEL_BUCKET groups=%zu packets=%zu join_ms=%.6f\n",
                   parallel_reload_groups_,parallel_reload_packets_,parallel_reload_join_ms_);
      parallel_reload_groups_=parallel_reload_packets_=0;
      parallel_reload_join_ms_=0.;
    }
    if (bucket_reload_groups_) {
      std::fprintf(stderr, "PFPL_BUCKET_RELOAD groups=%zu saved_dispatches=%zu\n",
                   bucket_reload_groups_, bucket_reload_saved_dispatches_);
      bucket_reload_groups_ = bucket_reload_saved_dispatches_ = 0;
    }
    auto result = std::move(trial_quality_);
    trial_quality_ = {};
    collect_quality_ = false;
    expected_trial_blocks_ = 0;
    report_ledger();
    return result;
  }

  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits) override {
    if (block_qubits != layout_b_)
      throw std::invalid_argument("compqsim: encode block geometry differs from the context");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const std::uint64_t token = issue_result_token();
    const auto input = backend::hip::as_const(slot_view(rank));
    EncodedResult result;
    result.token = token;
    result.ws_rank = rank;
    if (!collect_quality_) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        ensure_codec(options_.codec);
        planar_source_ = codecs_.codec()->pack_raw(input, block_amplitudes_);
      }
      result.meta.codec = compression::kCodecRaw;
      result.meta.format_version = compression::kFormatVersion;
      result.meta.scalar_type = compression::ScalarType::kFp32;
      result.meta.layout = compression::PayloadLayout::kAoS;
      result.meta.amplitude_count = static_cast<std::uint32_t>(block_amplitudes_);
      result.meta.payload_len = static_cast<std::uint32_t>(raw_block_bytes_);
      result.meta.params = compression::RawParams{};
      result.length = raw_block_bytes_;
      result.from_encoded_io = workspace_layout_ == WorkspaceLayout::kSoA;
      if constexpr (kProfiling) {
        ++stats_.encode_calls_raw;
        host_submit_ms_ += submit_span_ms(t0);
      }
      return result;
    }
    ensure_codec(options_.codec);
    const bool prepared = encode_batch_next_ < encode_batch_inputs_.size();
    if (prepared && (exact_trial_ || banks_->current_bank() != encode_batch_bank_ ||
                     rank != encode_batch_first_rank_ + encode_batch_next_))
      throw std::logic_error("compqsim: prepared encode does not match the active trial");
    const bool pair = pair_codec_ && !exact_trial_ &&
        (prepared ? pair_batch_ : pair_codec_->encode_batch({input},trial_bound_));
    const auto* front = prepared ? lowrank_front_results_ : nullptr;
    const auto slot = encode_batch_next_;
    const bool settle_window = compression::unified_window::mode()!=compression::unified_window::Mode::off &&
        !exact_trial_ && (!prepared || slot + 1 == encode_batch_inputs_.size());
    std::optional<compression::unified_window::Moments> final_moments;
    backend::hip::PlanarEncodeResult encoded;
    if (front && (*front)[slot]) {
      const auto& candidate=(*front)[slot];
      install_lowrank(encoded,candidate,candidate.incumbent_bytes);
      ++lowrank_front_kept_;
    } else if (pair) {
      encoded=pair_codec_->at(prepared ? slot : 0);
    } else if (prepared) {
      if (shadow_debit_enabled()) compqsim_final_proof_use_stock();
      // A compacted stock batch describes only the Generic part of a mixed window.
      encoded=codecs_.codec()->encode_prepared(front ? lowrank_stock_slot_[slot] : slot,
                                               settle_window && !front ? &final_moments : nullptr);
    } else {
      if (!exact_trial_ && budget_pfpl_stock()) {
        if (shadow_debit_enabled()) {
          compqsim_final_proof_clear_inputs();
          compqsim_final_proof_input(input.aos,lowrank_block_);
        }
        codecs_.codec()->prepare_budget_encode_batch({input}, nullptr, nullptr,
            pair_codec_ && pair_codec_->prefer_safe_stock());
        if (shadow_debit_enabled()) compqsim_final_proof_use_stock();
        encoded=codecs_.codec()->encode_prepared(0, settle_window ? &final_moments : nullptr);
      } else {
        encoded=exact_trial_ ? codecs_.codec()->encode_raw(input) : codecs_.codec()->encode(input,trial_bound_);
      }
    }
    if (prepared && !live_stock_sizes_.empty() &&
        communication::envelope_header_size(encoded.meta)+encoded.meta.payload_len!=live_stock_sizes_[slot])
      throw std::logic_error("compqsim: live PFPL byte quote disagrees with committed packet");
    if (prepared && slot==0) encoded.stats.compress_ms+=lowrank_batch_ms_;
    if (prepared) ++encode_batch_next_;
    if (encoded.quality.moments.nonfinite != 0)
      throw std::runtime_error("compqsim: non-finite amplitude in working set; simulation failed");
    if (!front && (!lowrank_front_enabled() || pair)) {
      if (compression::unified_window::mode()==compression::unified_window::Mode::off)
        try_lowrank(input,encoded);
      else if (!exact_trial_) ++unified_post_skipped_;
    }
    if (shadow_debit_enabled())
      shadow_report_final(encoded,prepared,slot);
    compression::validate_block_meta(encoded.meta);
    result.meta = encoded.meta;
    result.length = encoded.meta.payload_len;
    result.from_encoded_io = true;
    planar_source_ = encoded.device_payload;
    if (result.length != 0 && planar_source_ == nullptr)
      throw std::runtime_error("compqsim: encoder returned a null nonempty payload");
    stats_.native_compress_calls += encoded.stats.native_compress_calls;
    stats_.native_batched_scan_blocks += encoded.stats.prepared_scan;
    stats_.native_batched_quality_blocks += encoded.stats.prepared_quality;
    stats_.native_planes += encoded.stats.native_planes + encoded.stats.native_streams;
    stats_.abs_rejections += encoded.stats.abs_rejected ? 1 : 0;
    stats_.codec_compress_ms += encoded.stats.compress_ms;
    stats_.codec_validation_ms += encoded.stats.validation_ms;
    stats_.codec_prepare_ms += encoded.stats.prepare_ms;
    append_quality(encoded.quality);
    if (settle_window) unified_settle(prepared ? encode_batch_inputs_.size() : 1, final_moments);
    if constexpr (kProfiling) {
      // Count returned block results per trial, including later-rejected stages.
      // Exact Zero blocks are excluded; native plane attempts have a separate counter.
      if (compression::is_lossy_codec(encoded.meta.codec)) ++stats_.encode_calls_lossy;
      if (encoded.meta.codec == compression::kCodecRaw) ++stats_.encode_calls_raw;
      if (encoded.stats.raw_fallback) ++stats_.raw_fallbacks;
      host_submit_ms_ += submit_span_ms(t0);
    }
    report_ledger();
    return result;
  }

  bool budget_pfpl_stock() const {
    static const bool enabled = [] {
      const auto* value = std::getenv("COMPQSIM_PFPL_BUDGET_ONLY");
      return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled && layout_b_ == 16 && workspace_layout_ == WorkspaceLayout::kAoS &&
           options_.codec == compression::kCodecPFPLRaw;
  }


  static bool shadow_debit_enabled() {
    static const auto* flag=std::getenv("COMPQSIM_SHADOW_DEBIT");
    return flag && std::strcmp(flag,"1")==0;
  }

  void shadow_report_final(const backend::hip::PlanarEncodeResult& encoded,
                           bool prepared,std::size_t slot) const {
    const auto& tag=encoded.meta.codec;
    const bool structure=tag==compression::kCodecPair || tag==compression::kCodecTemplate ||
                         compression::is_real_projection_codec(tag) || tag==compression::kCodecLowRank;
    if (!structure && (!prepared || !shadow_quote_bytes_ || slot!=0)) return;
    const auto& m=encoded.quality.moments;
    const bool id_valid=prepared && slot<shadow_ids_.size();
    compression::BlockMeta raw;
    raw.amplitude_count=static_cast<std::uint32_t>(block_amplitudes_);
    raw.payload_len=static_cast<std::uint32_t>(raw_block_bytes_);
    const auto raw_bytes=communication::envelope_header_size(raw)+raw.payload_len;
    std::fprintf(stderr,"SHADOW_FINAL stage=%zu window=%zu window_blocks=%zu slot=%zu id_valid=%d block=%llu "
        "kind=%s n=%.17g mr=%.17g e=%.17g bytes=%llu stock_bytes=%llu stock_e=%.17g raw_bytes=%llu\n",
        lowrank_stage_,shadow_window_,prepared ? encode_batch_inputs_.size() : 1,slot,int(id_valid),
        static_cast<unsigned long long>(id_valid ? shadow_ids_[slot] : 0),tag.c_str(),m.n,m.d_re,m.e,
        static_cast<unsigned long long>(communication::envelope_header_size(encoded.meta)+encoded.meta.payload_len),
        static_cast<unsigned long long>(prepared ? shadow_quote_bytes_ : 0),
        prepared ? shadow_quote_e_ : -1.,static_cast<unsigned long long>(raw_bytes));
  }

  void shadow_note_quote(std::uint64_t bytes) {
    if (!shadow_debit_enabled()) return;
    shadow_quote_bytes_=bytes;
    shadow_quote_e_=compqsim_shadow_prepared_budget_e_upper();
  }

  std::vector<BlockId> shadow_ids_;
  std::size_t shadow_window_=0;
  std::uint64_t shadow_quote_bytes_=0;
  double shadow_quote_e_=-1.;

  struct LiveRealQuote {
    std::size_t windows=0, raw_reference=0, real_wins=0, stock_wins=0, selected_stock=0;
    std::size_t screened=0;
    std::size_t route_audited=0, route_disagreed=0, route_unknown_bytes=0;
    std::uint64_t route_missed_bytes=0;
    std::uint64_t reference_bytes=0, stock_bytes=0, real_bytes=0;
    std::uint64_t false_win_bytes=0, raw_reference_stock=0, raw_reference_budget=0;
    double ms=0.;
  } live_real_quote_;
  std::vector<std::size_t> live_stock_sizes_;


  struct StructureStockPacket {
    std::uint64_t bytes=0;
    std::size_t streams=0;
    bool prefer_safe=false;
    std::vector<std::size_t> sizes;
  } structure_stock_packet_;
  struct StructureStockStats {
    std::size_t calls=0, prepared=0, screened=0, reused=0, committed=0, discarded=0;
    std::size_t policy_invalidated=0;
    std::size_t early_candidates=0, early_screened=0, early_missed=0;
    std::uint64_t early_missed_bytes=0;
    double ms=0.;
  } structure_stock_stats_;

  static std::uint64_t quote_structure_budget_stock(void* user,std::uint64_t candidate_bytes) {
    return static_cast<HipExecutionContext*>(user)->prepare_structure_budget_stock(candidate_bytes);
  }

  std::uint64_t prepare_structure_budget_stock(std::uint64_t candidate_bytes,
                                               bool use_live_screen=false) {
    auto& packet=structure_stock_packet_;
    auto& stats=structure_stock_stats_;
    ++stats.calls;
    invalidate_structure_budget_stock();
    if (packet.bytes) {
      ++stats.reused;
      return packet.bytes;
    }
    static const bool enable_screen=[] {
      const auto* value=std::getenv("COMPQSIM_PFPL_TEMPLATE_BUDGET_SCREEN");
      return value && std::strcmp(value,"1")==0;
    }();
    const bool screen=candidate_bytes && (use_live_screen ? live_real_quote_mode()==4 : enable_screen);
    const auto started=std::chrono::steady_clock::now();
    auto* codec=codecs_.codec();
    const bool prefer_safe=pair_codec_->prefer_safe_stock();
    if (screen) codec->configure_live_quote_screen(candidate_bytes,use_live_screen);
    const auto planes=codec->prepare_budget_encode_batch(encode_batch_inputs_,nullptr,nullptr,prefer_safe);
    const bool early_candidate=screen && codec->live_quote_early_candidate();
    if (screen) {
      const bool skip=codec->live_quote_screen_skipped();
      codec->configure_live_quote_screen(0);
      stats.early_candidates+=early_candidate;
      if (skip) {
        stats.early_screened+=early_candidate;
        ++stats.screened;
        stats.ms+=milliseconds_since(started);
        return 0;
      }
    }
    packet.bytes=codec->inspect_budget_packet_bytes(encode_batch_inputs_,packet.sizes);
    shadow_note_quote(packet.bytes);
    if (early_candidate && packet.bytes<candidate_bytes) {
      ++stats.early_missed;
      stats.early_missed_bytes+=candidate_bytes-packet.bytes;
    }
    packet.streams=planes;
    packet.prefer_safe=prefer_safe;
    ++stats.prepared;
    stats.ms+=milliseconds_since(started);
    return packet.bytes;
  }

  void discard_structure_budget_stock() {
    if (!structure_stock_packet_.bytes) return;
    codecs_.codec()->discard_budget_packet();
    structure_stock_packet_={};
    ++structure_stock_stats_.discarded;
  }

  void invalidate_structure_budget_stock() {
    if (structure_stock_packet_.bytes &&
        structure_stock_packet_.prefer_safe!=pair_codec_->prefer_safe_stock()) {
      discard_structure_budget_stock();
      ++structure_stock_stats_.policy_invalidated;
    }
  }

  void select_structure_budget_stock(std::size_t& streams) {
    if (!structure_stock_packet_.bytes) return;
    streams=structure_stock_packet_.streams;
    live_stock_sizes_.swap(structure_stock_packet_.sizes);
    structure_stock_packet_={};
    ++structure_stock_stats_.committed;
  }

  static int live_real_quote_mode() {
    static const auto mode=[] {
      const auto* value=std::getenv("COMPQSIM_PFPL_REAL_LIVE_QUOTE");
      if (value && std::strcmp(value,"audit")==0) return 1;
      if (value && std::strcmp(value,"select")==0) return 2;
      if (value && std::strcmp(value,"raw")==0) return 3;
      if (value && std::strcmp(value,"screen")==0) return 4;
      return 0;
    }();
    return mode;
  }

  static bool defer_real_quote() {
    static const bool enabled=[] {
      const auto* value=std::getenv("COMPQSIM_PFPL_BUDGET_DEFER_REAL_QUOTE");
      return value && std::strcmp(value,"1")==0;
    }();
    const auto mode=live_real_quote_mode();
    return enabled && (mode==2 || mode==4);
  }

  static bool defer_real_pack() {
    static const bool enabled=[] {
      const auto* value=std::getenv("COMPQSIM_PFPL_BUDGET_DEFER_REAL_PACK");
      return value && std::strcmp(value,"1")==0;
    }();
    return enabled && defer_real_quote();
  }

  static bool price_real_before_pack(void* user,std::uint64_t bytes) {
    return static_cast<HipExecutionContext*>(user)->live_stock_wins_before_real_pack(bytes);
  }

  bool live_stock_wins_before_real_pack(std::uint64_t real) {
    const auto started=std::chrono::steady_clock::now();
    const auto stock=prepare_structure_budget_stock(real,true);
    auto& q=live_real_quote_;
    q.ms+=milliseconds_since(started);
    const int route=pair_codec_->live_budget_real_route();
    if (route) {
      ++q.route_audited;
      const bool prefers_real=!stock || real<=stock;
      if ((route>0)!=prefers_real) {
        ++q.route_disagreed;
        if (stock) q.route_missed_bytes+=prefers_real ? stock-real : real-stock;
        else ++q.route_unknown_bytes;
      }
    }
    if (!stock) {
      ++q.screened;
      return false;
    }
    ++q.windows;
    q.stock_bytes+=stock;
    q.real_bytes+=real;
    q.real_wins+=real<=stock;
    if (stock>=real) return false;
    ++q.stock_wins;
    ++q.selected_stock;
    q.false_win_bytes+=real-stock;
    return true;
  }

  bool compare_live_real_quote(std::size_t& streams) {
    const auto mode=live_real_quote_mode();
    if (!mode || !budget_pfpl_stock() || !pair_batch_ || !pair_codec_) return false;
    const auto prior=pair_codec_->real_comparison_quote();
    if (!prior && !pair_codec_->real_comparison_deferred()) return false;
    if (mode==3 && !pair_codec_->real_comparison_was_raw()) return false;
    const auto started=std::chrono::steady_clock::now();
    auto* codec=codecs_.codec();
    std::uint64_t real=0;
    for (std::size_t i=0;i<encode_batch_inputs_.size();++i) {
      const auto& meta=pair_codec_->at(i).meta;
      real+=communication::envelope_header_size(meta)+meta.payload_len;
    }
    auto& q=live_real_quote_;
    const bool reuse=structure_stock_packet_.bytes!=0;
    std::size_t planes=0;
    std::uint64_t stock=0;
    if (reuse) {
      ++structure_stock_stats_.reused;
      planes=structure_stock_packet_.streams;
      stock=structure_stock_packet_.bytes;
      live_stock_sizes_=structure_stock_packet_.sizes;
    } else {
      if (mode==4) codec->configure_live_quote_screen(real);
      planes=codec->prepare_budget_encode_batch(encode_batch_inputs_,nullptr,nullptr,
                                                pair_codec_->prefer_safe_stock());
      if (mode==4) {
        const bool skip=codec->live_quote_screen_skipped();
        codec->configure_live_quote_screen(0);
        if (skip) {
          ++q.screened;
          q.ms+=milliseconds_since(started);
          return false;
        }
      }
      stock=codec->inspect_budget_packet_bytes(encode_batch_inputs_,live_stock_sizes_);
      shadow_note_quote(stock);
    }
    ++q.windows;
    q.reference_bytes+=prior;
    q.stock_bytes+=stock;
    q.real_bytes+=real;
    if (pair_codec_->real_comparison_was_raw()) {
      ++q.raw_reference;
      q.raw_reference_stock+=stock;
      q.raw_reference_budget+=prior;
    }
    q.real_wins+=real<=stock;
    q.stock_wins+=stock<real;
    if (stock<real) q.false_win_bytes+=real-stock;
    q.ms+=milliseconds_since(started);
    if (mode>=2 && stock<real) {
      ++q.selected_stock;
      streams=planes;
      pair_batch_=false;
      return true;
    }
    if (mode==1) {
      // Verify the quote against normal finalization on every audit block.
      // The candidate payload is scratch and never persisted in audit mode.
      for (std::size_t i=0;i<live_stock_sizes_.size();++i) {
        const auto candidate=codec->encode_prepared(i);
        const auto bytes=communication::envelope_header_size(candidate.meta)+candidate.meta.payload_len;
        if (bytes!=live_stock_sizes_[i])
          throw std::logic_error("compqsim: live PFPL audit quote disagrees with finalized packet");
      }
      if (reuse) {
        structure_stock_packet_={};
        ++structure_stock_stats_.discarded;
      }
    } else if (!reuse) codec->discard_budget_packet();
    live_stock_sizes_.clear();
    return false;
  }

  std::size_t prepare_pfpl_stock(const std::vector<backend::hip::ConstComplexView>& inputs,
                                 void (*after_submit)(void*), void* user) {
    if (budget_pfpl_stock()) return codecs_.codec()->prepare_budget_encode_batch(inputs, after_submit, user,
        pair_codec_ && pair_codec_->prefer_safe_stock());
    return codecs_.codec()->prepare_encode_batch(inputs, trial_bound_, after_submit, user);
  }

  void prepare_group_encode_batch(std::uint64_t first_rank, std::uint64_t remaining,
                                  void (*after_submit)(void*) = nullptr, void* user = nullptr) override {
    prepare_group_encode_batch_for_ids(first_rank,remaining,nullptr,after_submit,user);
  }

  void prepare_group_encode_batch_for_ids(std::uint64_t first_rank, std::uint64_t remaining,
      const BlockId* ids, void (*after_submit)(void*), void* user) override {
    lowrank_block_ = ids && remaining ? *ids : ~BlockId{0};
    const auto bank = banks_->current_bank();
    if (!collect_quality_ || exact_trial_ || layout_b_ != 16 ||
        (!budget_pfpl_stock() && !(trial_bound_ > 0.0))) return;
    if (encode_batch_next_ < encode_batch_inputs_.size()) {
      if (banks_->current_bank() != encode_batch_bank_ || first_rank != encode_batch_first_rank_ + encode_batch_next_)
        throw std::logic_error("compqsim: batch ranks must be consumed in order");
      return;
    }
    const bool pfpl_preview = workspace_layout_ == WorkspaceLayout::kAoS &&
        options_.codec == compression::kCodecPFPLRaw &&
        backend::hip::PlanarCodec::pfpl_encode_preview_enabled();
    if (!remaining || (remaining < 2 && !pfpl_preview && !pair_codec_) ||
        (!batch_width_ && options_.codec == compression::kCodecPcodec)) return;
    [[maybe_unused]] const auto t0 = profile_now();
    [[maybe_unused]] const auto prior_host_submit = host_submit_ms_;
    ensure_device_window();
    ensure_codec(options_.codec);
    const auto limit = pair_codec_ ? pair_capacity_
        : batch_width_ ? batch_width_ : backend::hip::PlanarCodec::kScanBatchBlocks;
    const auto count = std::min<std::uint64_t>(remaining, limit);
    encode_batch_inputs_.clear();
    encode_batch_inputs_.reserve(count);
    if (shadow_debit_enabled()) {
      ++shadow_window_;
      shadow_ids_.clear();
      if (ids) shadow_ids_.assign(ids,ids+count);
      shadow_quote_bytes_=0;
      shadow_quote_e_=-1.;
    }
    for (std::uint64_t offset = 0; offset < count; ++offset)
      encode_batch_inputs_.push_back(backend::hip::as_const(slot_view(first_rank + offset)));
    if (shadow_debit_enabled()) {
      compqsim_final_proof_clear_inputs();
      if (ids) {
        for (std::size_t offset=0;offset<count;++offset)
          compqsim_final_proof_input(encode_batch_inputs_[offset].aos,ids[offset]);
      }
    }
    if (pfpl_capture_active_ && count == backend::hip::PlanarCodec::kPfplBatchBlocks)
      capture_pfpl_window(first_rank);
    if (pfpl_preview) codecs_.codec()->configure_pfpl_direct(pfpl_direct_target_, pfpl_direct_seed_);
    if (pfpl_preview) {
      codecs_.codec()->configure_abs_rate_stage(abs_rate_energy_, abs_rate_amplitudes_);
      codecs_.codec()->configure_unified_window_credit(unified_available_credit(),orbit_alias_trial_.enabled(),unified_direction(),
                                                       unified_affine_direction_,unified_affine_slope_);
    }
    if (pfpl_preview)
      codecs_.codec()->configure_pfpl_zero_guard(
          pfpl_zero_guard_offer_[0], pfpl_zero_guard_offer_[1], pfpl_zero_guard_offer_[2]);
    lowrank_front_results_ = nullptr;
    lowrank_batch_ms_ = 0.;
    std::size_t streams = 0;
    live_stock_sizes_.clear();
    static const bool overlap_nomination = [] {
      const auto* flag = std::getenv("COMPQSIM_PFPL_OVERLAP_NOMINATION");
      return flag && std::strcmp(flag, "1") == 0;
    }();
    if (after_submit && overlap_nomination && budget_pfpl_stock()) {
      // Input descriptors already refer to this bank. The callback only
      // queues gates on the admitted other bank and restores this selection.
      after_submit(user);
      if (banks_->current_bank() != bank || banks_->gate_submission_active())
        throw std::logic_error("compqsim: nomination callback did not restore the encoding workspace");
      after_submit = nullptr;
      ++early_nomination_handoffs_;
    }
    const auto budget_quote=budget_pfpl_stock() ? &quote_structure_budget_stock : nullptr;
    static const bool prekey_rate_quote=[] {
      const auto* option=std::getenv("COMPQSIM_PROOF_PREKEY_RATE_V2");
      return option && std::strcmp(option,"1")==0;
    }();
    if (prekey_rate_quote && budget_quote && pair_codec_)
      pair_codec_->configure_budget_route_window(unified_charge_direction(),unified_available_credit());
    pair_batch_=pair_codec_ && pair_codec_->encode_batch(encode_batch_inputs_,trial_bound_,ids,
                                                         budget_quote,this,
                                                         budget_quote && defer_real_quote(),
                                                         budget_quote && trial_bound_==0. && defer_real_pack()
                                                             ? &price_real_before_pack : nullptr);
    invalidate_structure_budget_stock();
    if (compression::unified_window::mode()!=compression::unified_window::Mode::off &&
        pair_batch_ && !unified_pair_allowed()) {
      pair_batch_=false;
      ++unified_structure_rejected_;
    }
    if (compare_live_real_quote(streams)) {
      select_structure_budget_stock(streams);
      // The actual generic packets are already prepared. Keep their
      // geometry/order intact and consume them through the normal path.
      if (after_submit) after_submit(user);
    } else if (pair_batch_) {
      discard_structure_budget_stock();
      price_lowrank_after_pair();
      if (after_submit) after_submit(user);
      streams=count;
    } else if (structure_stock_packet_.bytes) {
      select_structure_budget_stock(streams);
      if (after_submit) after_submit(user);
    } else {
      auto remaining_stock = lowrank_front_stock(pfpl_preview,ids);
      if (!lowrank_front_results_) {
        streams=prepare_pfpl_stock(encode_batch_inputs_,after_submit,user);
      } else if (remaining_stock.empty()) {
        if (after_submit) after_submit(user);
        streams=count;
      } else {
        streams=prepare_pfpl_stock(remaining_stock,after_submit,user);
        streams+=count-remaining_stock.size();
      }
    }
    if (banks_->current_bank() != bank || banks_->gate_submission_active())
      throw std::logic_error("compqsim: gate callback did not restore the encoding workspace");
    stats_.native_batched_encode_streams += streams;
    record_batch_width(count, streams);
    encode_batch_first_rank_ = first_rank;
    encode_batch_bank_ = bank;
    encode_batch_next_ = 0;
    if constexpr (kProfiling)
      host_submit_ms_ += std::max(0.0, submit_span_ms(t0) - (host_submit_ms_ - prior_host_submit));
  }

  void persist(const EncodedResult& result, std::byte* destination, std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.length != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      staging_->download_wait(destination, result.length, result_source(result));
      if constexpr (kProfiling) {
        stats_.bytes_d2h += result.length;
        host_submit_ms_ += submit_span_ms(t0);
      }
    }
    result_consumed_ = true;
  }

  void persist_to_device(const EncodedResult& result, void* destination,
                         std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.length != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      hip_check(hipMemcpyAsync(destination, result_source(result), result.length,
                               hipMemcpyDeviceToDevice, stream_), "hipMemcpyAsync(D2D persist)");
      if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
    }
    result_consumed_ = true;
  }

  void persist_async(const EncodedResult& result, std::byte* destination,
                     std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.length != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      static_cast<void>(
          staging_->download_submit(destination, result.length, result_source(result)));
      if constexpr (kProfiling) {
        stats_.bytes_d2h += result.length;
        host_submit_ms_ += submit_span_ms(t0);
      }
    }
    // A zero packet consumes the token without any memcpy. Nonzero source
    // reads are now queued on the same stream that the next codec use waits on.
    result_consumed_ = true;
  }

  bool poll_persists() override { return staging_->poll_all_downloads(); }

  void read_workspace(std::byte* output, std::uint64_t bytes) override {
    if (bytes > ws_bytes_) throw std::invalid_argument("compqsim: workspace read exceeds capacity");
    if (bytes == 0) return;
    if (output == nullptr) throw std::invalid_argument("compqsim: null workspace read output");
    [[maybe_unused]] const auto t0 = profile_now();
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      // Preserve the external AoS byte prefix, including a partial final
      // amplitude, without allocating an AoS mirror of the whole workspace.
      std::uint64_t offset = 0;
      while (offset < bytes) {
        const auto length = std::min(raw_block_bytes_, bytes - offset);
        const auto amplitudes = (length + sizeof(float2) - 1) / sizeof(float2);
        const auto input = backend::hip::as_const(backend::hip::offset_view(
            workspace_view(), offset / sizeof(float2)));
        backend::hip::pack_interleaved(input, workspace_layout_, amplitudes,
            static_cast<float2*>(codecs_.encoded_io()), stream_);
        staging_->download_wait(output + offset, length, codecs_.encoded_io());
        offset += length;
      }
    } else {
      staging_->download_wait(output, bytes, workspace_view().aos);
    }
    if constexpr (kProfiling) {
      stats_.bytes_d2h += bytes;
      host_submit_ms_ += submit_span_ms(t0);
    }
  }

  void synchronize() override {
    if constexpr (kProfiling) {
      if (device_window_open_)
        hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
    }
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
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

  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }

 private:
  static std::uint64_t checked_sum(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
      throw std::overflow_error("compqsim: context memory size overflows");
    }
    return a + b;
  }

  static double milliseconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }





  void capture_pfpl_window(std::uint64_t first_rank) {
    const auto index = pfpl_capture_next_window_++;
    if (!std::binary_search(pfpl_capture_windows_.begin(), pfpl_capture_windows_.end(), index)) return;
    const auto blocks = encode_batch_inputs_.size();
    const auto bytes = blocks * raw_block_bytes_;
    require_host_capacity(bytes);
    std::vector<float2> input(blocks * block_amplitudes_);
    for (std::size_t i = 0; i < blocks; ++i) {
      hip_check(hipMemcpyAsync(input.data() + i * block_amplitudes_, encode_batch_inputs_[i].aos,
                               raw_block_bytes_, hipMemcpyDeviceToHost, stream_),
                "read explicit PFPL stage-2 capture");
    }
    hip_check(hipStreamSynchronize(stream_), "finish explicit PFPL stage-2 capture");
    const auto name = pfpl_capture_prefix_ + "." + std::to_string(index) + ".f32";
    std::unique_ptr<std::FILE, decltype(&std::fclose)> output(std::fopen(name.c_str(), "wbx"), std::fclose);
    if (!output || std::fwrite(input.data(), sizeof(float2), input.size(), output.get()) != input.size())
      throw std::runtime_error("compqsim: failed to write PFPL capture " + name);
    if (std::fclose(output.release()) != 0)
      throw std::runtime_error("compqsim: failed to close PFPL capture " + name);
    std::fprintf(stderr, "PFPL_CAPTURE stage=1 attempt=0 window=%zu first_slot=%llu blocks=%zu "
                 "bytes=%zu nominal_abs=%.17g target_squared=%.17g file=%s\n",
                 index, static_cast<unsigned long long>(first_rank), blocks, std::size_t(bytes),
                 trial_bound_, pfpl_direct_target_, name.c_str());
  }

  struct DeviceAdmission {
    std::uint64_t occupied, budget, available;
    bool fits(std::uint64_t required) const noexcept {
      return occupied <= budget && required <= budget - occupied && required <= available;
    }
  };

  DeviceAdmission device_admission() const {
    auto& manager = memory::MemoryManager::instance();
    const auto occupied = manager.device_occupied_bytes(options_.device_id);
    const auto budget = manager.device_budget_bytes(options_.device_id, options_.device_memory_budget_mb);
    // The physical reserve belongs to free memory, outside the user budget.
    std::size_t free = 0, total = 0;
    hip_check(hipMemGetInfo(&free, &total), "hipMemGetInfo(context admission)");
    const std::uint64_t reserve = std::max<std::uint64_t>(std::uint64_t{64} << 20, total / 20);
    return {occupied, budget, free > reserve ? free - reserve : 0};
  }

  void require_device_capacity(std::uint64_t required, const DeviceAdmission& capacity) const {
    if (!capacity.fits(required))
      throw std::invalid_argument("compqsim: device memory budget exceeded before context allocation: occupied " +
                                  std::to_string(capacity.occupied) + ", additional " + std::to_string(required) +
                                  ", budget " + std::to_string(capacity.budget));
  }

  void require_device_capacity(std::uint64_t required) const {
    require_device_capacity(required, device_admission());
  }

  bool host_capacity_fits(std::uint64_t additional) const {
    if (options_.host_memory_budget_mb == 0) return true;
    auto& manager = memory::MemoryManager::instance();
    const auto occupied = manager.host_usage().occupied_bytes();
    const auto budget = options_.host_memory_budget_mb << 20;
    return occupied <= budget && additional <= budget - occupied;
  }

  void require_host_capacity(std::uint64_t additional) const {
    if (host_capacity_fits(additional)) return;
    memory::MemoryManager::instance().reclaim_idle(false);
    if (!host_capacity_fits(additional))
      throw std::invalid_argument("compqsim: host memory budget exceeded before context allocation");
  }

  void record_batch_width(std::size_t blocks, std::size_t streams) {
    if (streams)
      stats_.native_max_submitted_batch_blocks =
          std::max<std::uint64_t>(stats_.native_max_submitted_batch_blocks, blocks);
  }

  std::size_t select_batch_width(const DeviceAdmission& admission) const {
    using backend::hip::PlanarCodec;
    if (layout_b_ != 16 || options_.fidelity_error_budget == 0.0) return 0;
    const bool pcodec = options_.codec == compression::kCodecPcodec;
    const auto limit = std::min<std::uint64_t>(ws_amplitudes_ / block_amplitudes_,
        pcodec ? PlanarCodec::kPcodecBatchBlocks : PlanarCodec::kPfplBatchBlocks);
    // PFPL workers use scalar for singletons. Allocating two one-block slots
    // would therefore reserve workspaces without batching AoS packets.
    const auto minimum = pcodec ? 2u : 4u;
    for (std::size_t width = limit; width >= minimum; width = pcodec ? width - 1 : width / 2) {
      const auto codec_bytes = PlanarCodec::estimate_device_bytes(
          block_amplitudes_, workspace_layout_, options_.codec, width);
      const auto host_bytes = PlanarCodec::estimate_host_bytes(
          block_amplitudes_, workspace_layout_, options_.codec, width);
      const auto device = checked_sum(checked_sum(ws_bytes_, raw_block_bytes_ * width), codec_bytes);
      if (admission.fits(device) && host_capacity_fits(checked_sum(raw_block_bytes_ * 4, host_bytes)))
        return width;
    }
    return 0;
  }

  void verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const {
    if (codecs_.codec()->workspace_bytes() != device_estimate ||
        codecs_.codec()->host_workspace_bytes() != host_estimate) {
      throw std::runtime_error("compqsim: native codec allocation exceeded its reserved estimate");
    }
  }

  void ensure_payload_codec(const compression::BlockMeta& meta) {
    const auto layout = workspace_layout_ == WorkspaceLayout::kSoA
        ? compression::PayloadLayout::kPlanar : compression::PayloadLayout::kAoS;
    if (!compression::is_lossy_codec(meta.codec) || meta.layout != layout)
      throw std::invalid_argument("compqsim: packet layout differs from the selected profile");
    if (meta.codec == compression::kCodecPair || meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(meta.codec)) {
      if (!pair_codec_) throw std::invalid_argument("compqsim: pair reload needs the pair runtime");
      return;
    }
    if (meta.codec == compression::kCodecLowRank) {
      ensure_codec(compression::kCodecPFPLRaw);
      return;
    }
    ensure_codec(meta.codec);
  }

  void ensure_codec(const std::string& codec) {
    if (codecs_.has_codec() && codecs_.name() == codec) return;
    hip_check(hipStreamSynchronize(stream_), "drain before codec replacement");
    // A codec replacement reuses the existing encoded-input buffer. Only a
    // context that never owned one allocates it here; the buffer's ownership
    // stays with CodecSession across the install below.
    const auto input_bytes = codecs_.capacity() == 0 ? raw_block_bytes_ : 0;
    codecs_.clear_codec();
    report_ledger();
    const auto width = codec == options_.codec ? batch_width_ : 0;
    const auto estimate = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes_, workspace_layout_, codec, width);
    const auto host_estimate = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes_, workspace_layout_, codec, width);
    require_device_capacity(checked_sum(estimate, input_bytes));
    require_host_capacity(host_estimate);
    auto& manager = memory::MemoryManager::instance();
    manager.note_external_device_usage(options_.device_id, ledger_key_,
        checked_sum(device_bytes(), checked_sum(estimate, input_bytes)));
    manager.note_external_host_usage(ledger_key_, checked_sum(host_bytes(), host_estimate));
    try {
      codecs_.ensure_encoded_io(raw_block_bytes_);
      auto codec_object = std::make_unique<backend::hip::PlanarCodec>(
          block_amplitudes_, stream_, workspace_layout_, codec, width);
      codecs_.install(std::move(codec_object), codec);
      verify_codec_allocation(estimate, host_estimate);
    } catch (...) {
      codecs_.release();
      report_ledger();
      throw;
    }
    report_ledger();
  }








  void validate_meta(const compression::BlockMeta& meta) const {
    compression::validate_block_meta(meta);
    if (meta.amplitude_count != block_amplitudes_ || meta.payload_len > raw_block_bytes_) {
      throw std::invalid_argument("compqsim: block metadata differs from context geometry");
    }
  }

  void validate_upload(std::uint64_t rank, const compression::BlockMeta& meta, std::uint64_t len) const {
    validate_meta(meta);
    validate_slot(rank);
    if (len != meta.payload_len) throw std::invalid_argument("compqsim: upload payload length mismatch");
  }

  void validate_persist(const EncodedResult& result, const void* destination,
                        std::uint64_t capacity) const {
    if (result.token == 0 || result.token != result_token_ || result_consumed_) {
      throw std::invalid_argument("compqsim: persist: encoded result is stale or already consumed");
    }
    validate_meta(result.meta);
    if (result.length != result.meta.payload_len || result.length > capacity ||
        (result.length != 0 && destination == nullptr)) {
      throw std::invalid_argument("compqsim: persist capacity or payload length is invalid");
    }
  }

  const void* result_source(const EncodedResult& result) const {
    return result.from_encoded_io ? planar_source_ : slot_ptr(result.ws_rank);
  }

  std::uint64_t issue_result_token() {
    result_consumed_ = false;
    planar_source_ = nullptr;
    return ++result_token_;
  }

  static unsigned lowrank_limit() {
    const auto* text=std::getenv("COMPQSIM_LOWRANK_BLOCKS");
    if (!text) return 0;
    unsigned value=0;
    const auto* end=text+std::strlen(text);
    const auto result=std::from_chars(text,end,value);
    if (result.ec!=std::errc{} || result.ptr!=end || value>4096)
      throw std::invalid_argument("compqsim: invalid low-rank pilot sample limit");
    return value;
  }

  static bool lowrank_front_enabled() {
    static const bool enabled = [] {
      const auto* value=std::getenv("COMPQSIM_LOWRANK_FRONT");
      return value && std::strcmp(value,"1")==0;
    }();
    return enabled;
  }

  static bool lowrank_tail_audit() {
    static const auto enabled = [] {
      const auto* value=std::getenv("COMPQSIM_LOWRANK_TAIL_AUDIT");
      return value && std::strcmp(value,"1")==0;
    }();
    return enabled;
  }

  static bool lowrank_holdout_score() {
    static const auto enabled = [] {
      const auto* value=std::getenv("COMPQSIM_LOWRANK_HOLDOUT_SCORE");
      return value && std::strcmp(value,"1")==0;
    }();
    return enabled;
  }

  static double lowrank_holdout_gate() {
    static const double threshold = [] {
      const auto* value=std::getenv("COMPQSIM_LOWRANK_HOLDOUT_GATE");
      if (!value || !*value) return 0.;
      char* end=nullptr;
      const auto threshold=std::strtod(value,&end);
      return end!=value && !*end && std::isfinite(threshold) && threshold>0. ? threshold : 0.;
    }();
    return threshold;
  }

  static b16_lowrank::FitOrder lowrank_fit_order() {
    static const auto order = [] {
      const auto* value=std::getenv("COMPQSIM_LOWRANK_PRIORITY");
      if (value && std::strcmp(value,"batch")==0) return b16_lowrank::FitOrder::batch;
      if (value && std::strcmp(value,"stage")==0) return b16_lowrank::FitOrder::stage;
      return b16_lowrank::FitOrder::visit;
    }();
    return order;
  }

  unsigned lowrank_fit_cap(unsigned limit,std::size_t progress) const {
    if (lowrank_fit_order()!=b16_lowrank::FitOrder::stage || !expected_trial_blocks_) return limit;
    // Front and post fits share this credit. A fit can only consume a slot once
    // its visit is covered, leaving later windows a chance without holding raw blocks.
    const auto visited=std::min(progress,expected_trial_blocks_);
    const auto scaled=std::uint64_t(visited)*limit;
    return unsigned(scaled/expected_trial_blocks_+(scaled%expected_trial_blocks_!=0));
  }

  static bool lowrank_uniform_stock() {
    for (const auto* key : {"COMPQSIM_PFPL_DIRECT","COMPQSIM_PFPL_BLOCK_ABS","COMPQSIM_PFPL_ZERO_GUARD"}) {
      const auto* value=std::getenv(key);
      if (value && *value && std::strcmp(value,"0")!=0) return false;
    }
    return true;
  }

  void ensure_lowrank() {
    if (lowrank_codec_) return;
    const bool front=lowrank_front_enabled() && pair_capacity_!=0;
    const auto gate=front ? lowrank_holdout_gate() : 0.;
    const bool holdout=front && lowrank_holdout_score();
    const auto capacity=front ? pair_capacity_ : 1;
    require_device_capacity(b16_lowrank::Codec::device_bytes(capacity,front,holdout || gate>0.));
    require_host_capacity(b16_lowrank::Codec::host_bytes(capacity));
    lowrank_codec_=std::make_unique<b16_lowrank::Codec>(capacity,front,holdout,gate);
    report_ledger();
  }

  void decode_lowrank(const backend::hip::NativeDecodeItem* items,std::size_t count) {
    ensure_lowrank();
    lowrank_codec_->decode(items,count,stream_);
  }

  std::vector<backend::hip::ConstComplexView> lowrank_front_stock(bool pfpl_preview,const BlockId* ids) {
    if (budget_pfpl_stock() || !lowrank_front_enabled() || !pfpl_preview || !ids || !pair_codec_ ||
        !lowrank_first_trial_ || !lowrank_offer_.available || !(lowrank_offer_.direction>0.) ||
        !lowrank_uniform_stock()) return {};
    static const auto limit=lowrank_limit();
    if (!limit) return {};
    const auto quote=[&](const auto& views,const unsigned char* eligible,std::size_t* prices) {
      pair_codec_->quote_lowrank_stock(views,eligible,trial_bound_,prices);
    };
    if (lowrank_tail_audit()) {
      ensure_lowrank();
      lowrank_codec_->audit_front(encode_batch_inputs_,ids,lowrank_stage_,lowrank_offer_,stream_,quote);
    }
    const auto cap=lowrank_fit_cap(limit,trial_quality_.size()+encode_batch_inputs_.size());
    if (lowrank_tried_>=cap) {
      lowrank_front_budget_skipped_+=unsigned(encode_batch_inputs_.size());
      return {};
    }
    const auto started=std::chrono::steady_clock::now();
    ensure_lowrank();
    const auto prior=lowrank_front_stats_.fit;
    const auto& candidates=lowrank_codec_->prepare_front(
        encode_batch_inputs_,cap-lowrank_tried_,lowrank_fit_order(),lowrank_offer_,stream_,quote,lowrank_front_stats_);
    lowrank_tried_+=lowrank_front_stats_.fit-prior;
    lowrank_batch_ms_=milliseconds_since(started);
    lowrank_front_ms_+=lowrank_batch_ms_;
    lowrank_ms_+=lowrank_batch_ms_;
    if (std::none_of(candidates.begin(),candidates.end(),[](const auto& c) { return bool(c); })) return {};
    std::vector<backend::hip::ConstComplexView> stock;
    stock.reserve(encode_batch_inputs_.size());
    for (std::size_t i=0;i<candidates.size();++i) {
      if (candidates[i]) continue;
      lowrank_stock_slot_[i]=stock.size();
      stock.push_back(encode_batch_inputs_[i]);
    }
    lowrank_front_results_=&candidates;
    return stock;
  }

  void price_lowrank_after_pair() {
    static const bool enabled=[] {
      const auto* value=std::getenv("COMPQSIM_LOWRANK_PRICE_PAIR");
      return value && std::strcmp(value,"1")==0;
    }();
    if (!enabled || !lowrank_front_enabled() || !lowrank_first_trial_ ||
        !lowrank_offer_.available || !(lowrank_offer_.direction > 0.)) return;
    static const auto limit=lowrank_limit();
    if (!limit) return;

    const auto count=encode_batch_inputs_.size();
    lowrank_priced_pair_results_.assign(count,{});
    // The front result replaces stride-based post fitting for this window.
    lowrank_front_results_=&lowrank_priced_pair_results_;
    auto& pricing=lowrank_pair_pricing_;
    ++pricing.windows;
    const auto cap=lowrank_fit_cap(limit,trial_quality_.size()+count);
    if (lowrank_tried_>=cap) return;
    const auto started=std::chrono::steady_clock::now();

    const auto accepted=[&](long double n,long double q,long double error) {
      const bool legacy=n>0. && q>0. && error>=0. && error<=lowrank_offer_.direction*q &&
          lowrank_offer_.norm_lo*n<=q && q<=lowrank_offer_.norm_hi*n;
      const auto mode=compression::unified_window::mode();
      if (mode==compression::unified_window::Mode::off) return legacy;
      if (mode==compression::unified_window::Mode::legacy_credit && !legacy) return false;
      return unified_accepts({n,q,error},count);
    };
    std::vector<backend::hip::ConstComplexView> views;
    views.reserve(count);
    std::vector<std::size_t> slots, prices;
    slots.reserve(count);
    prices.reserve(count);
    long double n=0., q=0., error=0.;
    constexpr auto minimum_packet=communication::kEnvelopePrefixSize+compression::lowrank_wire::kMinPacketBytes;
    for (std::size_t i=0;i<count;++i) {
      const auto& incumbent=pair_codec_->at(i);
      const auto& quality=incumbent.quality.moments;
      n+=quality.n;
      q+=quality.o;
      error+=quality.e;
      if (!compression::is_real_projection_codec(incumbent.meta.codec) &&
          incumbent.meta.codec!=compression::kCodecPair) continue;
      const auto bytes=communication::envelope_header_size(incumbent.meta)+incumbent.meta.payload_len;
      if (bytes<=minimum_packet) continue;
      views.push_back(encode_batch_inputs_[i]);
      slots.push_back(i);
      prices.push_back(bytes);
    }
    pricing.eligible+=unsigned(views.size());
    if (views.empty() || !accepted(n,q,error)) return;

    ensure_lowrank();
    const auto quote=[&](const auto&,const unsigned char* eligible,std::size_t* output) {
      for (std::size_t i=0;i<prices.size();++i) if (eligible[i]) output[i]=prices[i];
    };
    const auto prior=lowrank_front_stats_.fit;
    const auto& candidates=lowrank_codec_->prepare_front(
        views,cap-lowrank_tried_,lowrank_fit_order(),lowrank_offer_,stream_,quote,lowrank_front_stats_);
    const auto fitted=lowrank_front_stats_.fit-prior;
    lowrank_tried_+=fitted;
    pricing.fitted+=fitted;
    static const bool audit_joint=[] {
      const auto* value=std::getenv("COMPQSIM_LOWRANK_PRICE_PAIR_JOINT_AUDIT");
      return value && std::strcmp(value,"1")==0;
    }();
    constexpr std::size_t max_audit_blocks=64;
    struct SwapDelta {
      long double n, q, error;
      std::uint64_t saved;
    };
    std::vector<SwapDelta> rejected;
    for (std::size_t i=0;i<candidates.size();++i) {
      const auto& candidate=candidates[i];
      if (!candidate) continue;
      const auto slot=slots[i];
      const auto& before=pair_codec_->at(slot).quality.moments;
      const auto& after=candidate.quality.moments;
      const auto n_next=n-before.n+after.n;
      const auto q_next=q-before.o+after.o;
      const auto error_next=error-before.e+after.e;
      // A locally valid replacement may still exhaust slack used by other incumbents.
      if (!accepted(n_next,q_next,error_next)) {
        ++pricing.joint_rejected;
        if (audit_joint && candidates.size()<=max_audit_blocks) {
          const auto saved=prices[i]-communication::kEnvelopePrefixSize-candidate.payload_bytes;
          rejected.push_back({static_cast<long double>(after.n)-before.n,
                              static_cast<long double>(after.o)-before.o,
                              static_cast<long double>(after.e)-before.e,saved});
        }
        continue;
      }
      n=n_next;
      q=q_next;
      error=error_next;
      lowrank_priced_pair_results_[slot]=candidate;
      ++pricing.kept;
      pricing.saved+=prices[i]-communication::kEnvelopePrefixSize-candidate.payload_bytes;
    }
    if (!rejected.empty()) {
      auto& audit=lowrank_pair_joint_audit_;
      ++audit.windows;
      audit.rejected+=unsigned(rejected.size());
      std::array<bool,max_audit_blocks> solo{}, covered{};
      for (std::size_t i=0;i<rejected.size();++i) {
        const auto& a=rejected[i];
        solo[i]=accepted(n+a.n,q+a.q,error+a.error);
        audit.solo_after+=solo[i];
      }
      std::uint64_t best=0;
      for (std::size_t i=0;i<rejected.size();++i) {
        if (solo[i]) continue;
        const auto& a=rejected[i];
        for (std::size_t j=i+1;j<rejected.size();++j) {
          if (solo[j]) continue;
          const auto& b=rejected[j];
          if (!accepted(n+a.n+b.n,q+a.q+b.q,error+a.error+b.error)) continue;
          ++audit.complementary_pairs;
          covered[i]=covered[j]=true;
          best=std::max(best,a.saved+b.saved);
        }
      }
      audit.coverable+=unsigned(std::count(covered.begin(),covered.end(),true));
      audit.windows_with_pair+=best>0;
      audit.best_pair_saved+=best;
    }
    lowrank_batch_ms_=milliseconds_since(started);
    lowrank_front_ms_+=lowrank_batch_ms_;
    lowrank_ms_+=lowrank_batch_ms_;
  }

  void try_lowrank(backend::hip::ConstComplexView input,backend::hip::PlanarEncodeResult& encoded) {
    static const auto limit=lowrank_limit();
    if (!limit || exact_trial_ || !lowrank_first_trial_ || layout_b_!=16 || !input.aos ||
        !lowrank_offer_.available || !(lowrank_offer_.direction>0.) || !(encoded.quality.moments.n>0.) ||
        encoded.meta.codec==compression::kCodecTemplate || lowrank_block_>=expected_trial_blocks_ ||
        lowrank_tried_>=limit) return;
    const auto stride=std::max<std::size_t>(1,expected_trial_blocks_/limit);
    if (lowrank_tried_ && lowrank_block_%stride!=lowrank_stage_%stride) return;
    const auto price=communication::envelope_header_size(encoded.meta)+encoded.meta.payload_len;
    constexpr auto smallest=communication::kEnvelopePrefixSize+compression::lowrank_wire::kMinPacketBytes;
    if (price<=smallest) return;
    if (lowrank_front_enabled() && lowrank_tried_>=lowrank_fit_cap(limit,trial_quality_.size()+1)) {
      ++lowrank_post_deferred_;
      return;
    }
    ensure_lowrank();
    ++lowrank_tried_;
    ++lowrank_post_;
    const auto started=std::chrono::steady_clock::now();
    const auto& candidate=lowrank_codec_->prepare(input,price,lowrank_offer_,stream_);
    const auto time=milliseconds_since(started);
    lowrank_ms_+=time;
    encoded.stats.compress_ms+=time;
    if (!candidate) return;
    install_lowrank(encoded,candidate,price);
  }

  void install_lowrank(backend::hip::PlanarEncodeResult& encoded,const b16_lowrank::Candidate& candidate,
                       std::size_t price) {
    const auto stored=communication::kEnvelopePrefixSize+candidate.payload_bytes;
    if (stored>=price) throw std::logic_error("compqsim: low-rank quote failed its byte contract");
    encoded.meta.codec=compression::kCodecLowRank;
    encoded.meta.layout=compression::PayloadLayout::kAoS;
    encoded.meta.amplitude_count=std::uint32_t(block_amplitudes_);
    encoded.meta.params=compression::RawParams{};
    encoded.meta.payload_len=std::uint32_t(candidate.payload_bytes);
    encoded.device_payload=candidate.device_payload;
    encoded.quality=candidate.quality;
    encoded.stats.prepared_quality=true;
    ++encoded.stats.native_compress_calls;
    ++encoded.stats.native_streams;
    ++lowrank_kept_;
    lowrank_real_+=candidate.real;
    lowrank_before_+=price;
    lowrank_after_+=stored;
  }

  void append_quality(const compression::BlockQuality& quality) {
    if (trial_quality_.size() >= expected_trial_blocks_) {
      throw std::logic_error("compqsim: trial quality protocol exceeded the expected stage block count");
    }
    trial_quality_.push_back(quality);
  }

  std::uint64_t device_bytes() const {
    return (banks_ ? banks_->allocated_bytes() : 0) + codecs_.capacity() +
           (lowrank_codec_ ? lowrank_codec_->device_bytes() : 0) +
           orbit_alias_trial_.device_bytes() + orbit_reload_items_.bytes +
           (codecs_.has_codec() ? codecs_.codec()->workspace_bytes() : 0) +
           (pair_codec_ ? backend::hip::NativePairCodec::device_bytes(pair_capacity_) : 0);
  }

  std::uint64_t host_bytes() const {
    return (staging_ ? 4 * staging_->slot_bytes() : 0) +
           (codecs_.has_codec() ? codecs_.codec()->host_workspace_bytes() : 0) +
           (lowrank_codec_ ? lowrank_codec_->host_bytes() : 0) +
           std::uint64_t(trial_quality_.capacity()) * sizeof(compression::BlockQuality) +
           (pair_codec_ ? backend::hip::NativePairCodec::host_bytes(pair_capacity_) : 0);
  }

  void report_ledger() {
    auto& manager = memory::MemoryManager::instance();
    manager.note_external_device_usage(options_.device_id, ledger_key_, device_bytes());
    manager.note_external_host_usage(ledger_key_, host_bytes());
  }

  void validate_slot(std::uint64_t rank) const {
    if (rank >= ws_amplitudes_ / block_amplitudes_) {
      throw std::invalid_argument("compqsim: workspace slot rank is out of range");
    }
  }

  hipStream_t gate_submission_stream() const {
    return banks_ ? banks_->submission_stream(stream_) : stream_;
  }

  backend::hip::ComplexView workspace_view() const {
    void* workspace = banks_->current();
    if (workspace_layout_ == WorkspaceLayout::kAoS)
      return {static_cast<float2*>(workspace), nullptr, nullptr};
    auto* real = static_cast<float*>(workspace);
    // The plane stride is allocated capacity, never the stage's valid extent.
    return {nullptr, real, real + ws_amplitudes_};
  }

  backend::hip::ComplexView slot_view(std::uint64_t rank) const {
    validate_slot(rank);
    return backend::hip::offset_view(workspace_view(), rank * block_amplitudes_);
  }

  void* slot_ptr(std::uint64_t rank) const {
    if (workspace_layout_ != WorkspaceLayout::kAoS)
      throw std::logic_error("compqsim: contiguous slot pointer requested for SoA workspace");
    return slot_view(rank).aos;
  }

  void ensure_device_window() {
    if (result_token_ != 0 && !result_consumed_) {
      throw std::logic_error("compqsim: consume the encoded result before reusing its source");
    }
    hip_check(hipSetDevice(options_.device_id), "hipSetDevice(context)");
    if constexpr (kProfiling) {
      if (!device_window_open_) {
        hip_check(hipEventRecord(device_start_, stream_), "hipEventRecord(device start)");
        device_window_open_ = true;
      }
    }
  }

  void release_resources() noexcept {
    if (device_selected_) static_cast<void>(hipSetDevice(options_.device_id));
    if (stream_) static_cast<void>(hipStreamSynchronize(stream_));
    staging_.reset();
    orbit_alias_trial_.release();
    orbit_reload_items_.reset();
    lowrank_codec_.reset();
    pair_codec_.reset();
    codecs_.release();
    banks_.reset();
    if (device_start_) static_cast<void>(hipEventDestroy(device_start_));
    if (device_end_) static_cast<void>(hipEventDestroy(device_end_));
    if (stream_) static_cast<void>(hipStreamDestroy(stream_));
    stream_ = nullptr;
    if (device_selected_) {
      auto& manager = memory::MemoryManager::instance();
      manager.note_external_device_usage(options_.device_id, ledger_key_, 0);
      manager.note_external_host_usage(ledger_key_, 0);
    }
  }

  Options options_;
  WorkspaceLayout workspace_layout_ = WorkspaceLayout::kAoS;
  RunStats stats_;
  std::uint32_t layout_b_ = 0;
  std::uint32_t ws_qubits_ = 0;
  std::uint64_t block_amplitudes_ = 0;
  std::uint64_t raw_block_bytes_ = 0;
  std::uint64_t ws_amplitudes_ = 0;
  std::uint64_t ws_valid_amplitudes_ = 0;
  std::uint64_t ws_bytes_ = 0;
  bool device_selected_ = false;
  hipStream_t stream_ = nullptr;
  std::unique_ptr<WorkspaceBanks> banks_;
  struct {
    unsigned windows=0, eligible=0, fitted=0, kept=0, joint_rejected=0;
    std::uint64_t saved=0;
  } lowrank_pair_pricing_;
  struct {
    unsigned windows=0, rejected=0, solo_after=0, complementary_pairs=0, coverable=0, windows_with_pair=0;
    std::uint64_t best_pair_saved=0;
  } lowrank_pair_joint_audit_;
  std::vector<b16_lowrank::Candidate> lowrank_priced_pair_results_;
  CodecSession codecs_;
  backend::hip::orbit_alias::Trial orbit_alias_trial_;
  backend::hip::DeviceBuffer orbit_reload_items_;
  std::unique_ptr<b16_lowrank::Codec> lowrank_codec_;
  std::size_t lowrank_stage_ = ~std::size_t{0};
  BlockId lowrank_block_ = ~BlockId{0};
  b16_lowrank::Offer lowrank_offer_{};
  bool lowrank_first_trial_ = false;
  unsigned lowrank_tried_ = 0, lowrank_kept_ = 0, lowrank_real_ = 0;
  unsigned lowrank_post_ = 0, lowrank_front_kept_ = 0;
  unsigned lowrank_front_budget_skipped_ = 0, lowrank_post_deferred_ = 0;
  std::uint64_t lowrank_before_ = 0, lowrank_after_ = 0;
  double lowrank_ms_ = 0., lowrank_front_ms_ = 0., lowrank_batch_ms_ = 0.;
  b16_lowrank::FrontWork lowrank_front_stats_{};
  const std::vector<b16_lowrank::Candidate>* lowrank_front_results_ = nullptr;
  std::array<std::size_t,backend::hip::PlanarCodec::kPfplBatchBlocks> lowrank_stock_slot_{};
  std::unique_ptr<backend::hip::NativePairCodec> pair_codec_;
  std::size_t pair_capacity_ = 0;
  bool pair_batch_ = false;
  std::size_t batch_width_ = 0;
  std::size_t early_nomination_handoffs_ = 0;
  std::size_t bucket_reload_groups_ = 0, bucket_reload_saved_dispatches_ = 0;
  std::size_t parallel_reload_groups_ = 0, parallel_reload_packets_ = 0;
  double parallel_reload_join_ms_ = 0.;
  std::uint64_t encode_batch_first_rank_ = 0;
  unsigned encode_batch_bank_ = 0;
  std::size_t encode_batch_next_ = 0;
  std::vector<backend::hip::ConstComplexView> encode_batch_inputs_;
  std::vector<backend::hip::NativeDecodeItem> native_reload_items_;
  const void* planar_source_ = nullptr;
  std::uint64_t result_token_ = 0;
  bool result_consumed_ = false;
  bool collect_quality_ = false;
  bool exact_trial_ = false;
  double trial_bound_ = 0.0;
  double pfpl_direct_target_ = 0., pfpl_direct_seed_ = 0.;
  std::array<double, 3> pfpl_zero_guard_offer_{};
  bool pfpl_capture_active_ = false;
  std::size_t pfpl_capture_next_window_ = 0;
  std::string pfpl_capture_prefix_;
  std::vector<std::size_t> pfpl_capture_windows_;
  std::size_t expected_trial_blocks_ = 0;
  std::vector<compression::BlockQuality> trial_quality_;

  long double unified_credit_=0.;
  double unified_direction_=0.;
  long double unified_affine_direction_=0.L, unified_affine_slope_=0.L;
  long double unified_orbit_owner_credit_=0.L;
  long double unified_guarded_group_credit_=0.L;
  bool unified_orbit_owner_=false;
  std::uint64_t unified_orbit_owners_=0, unified_orbit_debit_owners_=0;

  long double unified_available_credit() const {
    if (!unified_orbit_owner_) return unified_credit_;
    // C is settled stage credit and S is the current representative's credit.
    // The next packet must leave C+c >= 0 and C+S+2*c >= 0, where c is its credit.
    // This funds the whole representative a second time before the mate is seen.
    namespace uw = compression::unified_window;
    if (uw::guarded_requested()) {
      const auto pair=uw::guarded_add(unified_credit_,unified_orbit_owner_credit_);
      return std::min(unified_credit_,pair==0.L ? 0.L : uw::down(pair*.5L));
    }
    return std::min(unified_credit_, (unified_credit_+unified_orbit_owner_credit_)*.5L);
  }

  bool unified_guarded_stage_state(long double& direction,long double& slope,
                                   long double& lo,long double& hi) const override {
    direction=unified_affine_direction_;
    slope=unified_affine_slope_;
    lo=pfpl_zero_guard_offer_[1];
    hi=pfpl_zero_guard_offer_[2];
    return compression::unified_window::guarded_requested() &&
        std::isfinite(unified_credit_) && unified_credit_>=0.L && slope>direction && direction>=0.L;
  }

  void configure_unified_affine(long double direction, long double slope) override {
    unified_affine_direction_=direction;
    unified_affine_slope_=slope;
  }

  long double unified_charge_direction() const {
    return unified_affine_slope_>0.L ? unified_affine_direction_ : unified_direction();
  }

  double unified_direction() const {
    return std::max(pfpl_zero_guard_offer_[0],unified_direction_);
  }
  void configure_unified_stage_ceiling(double direction) override {
    unified_direction_=direction;
  }
  std::uint64_t unified_batches_=0, unified_structure_rejected_=0, unified_post_skipped_=0;
  std::uint64_t unified_alias_rejected_=0;

  long double unified_slot_energy(std::size_t count) const {
    return abs_rate_amplitudes_ ? static_cast<long double>(abs_rate_energy_) *
        block_amplitudes_ * count / abs_rate_amplitudes_ : 0.L;
  }

  bool unified_accepts(compression::unified_window::Moments moments, std::size_t count,
                       compression::unified_window::GuardedCreditUpdate* update=nullptr) const {
    namespace uw = compression::unified_window;
    const auto direction=unified_charge_direction();
    if (uw::guarded_requested())
      return uw::guarded_proposal_accepts(moments,direction,unified_affine_slope_,
          pfpl_zero_guard_offer_[1],pfpl_zero_guard_offer_[2],unified_available_credit(),update);
    return uw::accepts(moments, direction, pfpl_zero_guard_offer_[1], pfpl_zero_guard_offer_[2],
                       uw::allowance(direction, moments.n, unified_slot_energy(count), unified_available_credit()),
                       unified_affine_slope_);
  }

  bool unified_pair_allowed() const {
    compression::unified_window::Moments moments;
    for (std::size_t i=0; i<encode_batch_inputs_.size(); ++i)
      moments.add(pair_codec_->at(i).quality.moments);
    return unified_accepts(moments, encode_batch_inputs_.size());
  }

  void unified_settle(std::size_t count,
      const std::optional<compression::unified_window::Moments>& final_moments) {
    namespace uw = compression::unified_window;
    if (count>trial_quality_.size()) throw std::logic_error("unified window statistics missing");
    uw::Moments moments;
    if (final_moments) {
      moments = *final_moments;
    } else {
      for (std::size_t i=trial_quality_.size()-count; i<trial_quality_.size(); ++i)
        moments.add(trial_quality_[i].moments);
    }
    uw::GuardedCreditUpdate update;
    if (!unified_accepts(moments,count,&update))
      throw std::logic_error("unified window writeback exceeded its allowance");
    if (uw::guarded_requested()) {
      // Admission may use a smaller available credit to reserve for an orbit mate.
      unified_credit_=uw::guarded_add(unified_credit_,update.earned);
      if (unified_orbit_owner_)
        unified_orbit_owner_credit_=uw::guarded_add(unified_orbit_owner_credit_,update.earned);
    } else {
      const auto earned=uw::credit(unified_charge_direction(),moments,unified_affine_slope_);
      unified_credit_+=earned;
      if (unified_orbit_owner_) unified_orbit_owner_credit_+=earned;
    }
    ++unified_batches_;
  }

  double abs_rate_energy_ = 0.;
  std::uint64_t abs_rate_amplitudes_ = 0;
  std::unique_ptr<PinnedStaging> staging_;
  std::string ledger_key_;
  double host_submit_ms_ = 0.0;
  bool device_window_open_ = false;
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
};

}  // namespace

std::unique_ptr<ExecutionContext> create_execution_context(const Options& options,
                                                          const ExecutionPlan& plan) {
  return std::make_unique<HipExecutionContext>(options, plan);
}

std::unique_ptr<ExecutionContext> create_query_context(const Options& options,
                                                      const StateLayout& layout) {
  ExecutionPlan plan;
  plan.layout = layout;
  return std::make_unique<HipExecutionContext>(options, plan);
}

}  // namespace compqsim
