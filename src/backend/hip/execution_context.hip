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

    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    ensure_codec(options_.codec);
    auto& manager = memory::MemoryManager::instance();
    native_reload_items_.clear();
    native_reload_items_.reserve(count);
    for (std::size_t offset = 0; offset < count; ++offset) {
      const auto rank = first_rank + offset;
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

  void configure_native_pair(double direction, double lo, double hi, std::size_t stage) override {
    pair_codec_->configure({direction,lo,hi},stage);
    lowrank_first_trial_ = stage!=lowrank_stage_;
    lowrank_stage_ = stage;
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
    report_ledger();
  }

  void finalize_orbit_alias_group(std::uint64_t group, std::vector<compression::CompressedBlock>& blocks) override {
    orbit_alias_trial_.finish_group(group,blocks,trial_quality_);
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
    if (auto* codec = codecs_.codec()) codec->report_block_abs_trial();
    if (pair_codec_) pair_codec_->report_trial();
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
    backend::hip::PlanarEncodeResult encoded;
    if (front && (*front)[slot]) {
      const auto& candidate=(*front)[slot];
      install_lowrank(encoded,candidate,candidate.incumbent_bytes);
      ++lowrank_front_kept_;
    } else if (pair) {
      encoded=pair_codec_->at(prepared ? slot : 0);
    } else if (prepared) {
      encoded=codecs_.codec()->encode_prepared(front ? lowrank_stock_slot_[slot] : slot);
    } else {
      encoded=exact_trial_ ? codecs_.codec()->encode_raw(input) : codecs_.codec()->encode(input,trial_bound_);
    }
    if (prepared && slot==0) encoded.stats.compress_ms+=lowrank_batch_ms_;
    if (prepared) ++encode_batch_next_;
    if (encoded.quality.moments.nonfinite != 0)
      throw std::runtime_error("compqsim: non-finite amplitude in working set; simulation failed");
    if (!front && (!lowrank_front_enabled() || pair)) try_lowrank(input,encoded);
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

  void prepare_group_encode_batch(std::uint64_t first_rank, std::uint64_t remaining,
                                  void (*after_submit)(void*) = nullptr, void* user = nullptr) override {
    prepare_group_encode_batch_for_ids(first_rank,remaining,nullptr,after_submit,user);
  }

  void prepare_group_encode_batch_for_ids(std::uint64_t first_rank, std::uint64_t remaining,
      const BlockId* ids, void (*after_submit)(void*), void* user) override {
    lowrank_block_ = ids && remaining ? *ids : ~BlockId{0};
    const auto bank = banks_->current_bank();
    if (!collect_quality_ || exact_trial_ || !(trial_bound_ > 0.0) || layout_b_ != 16) return;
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
    for (std::uint64_t offset = 0; offset < count; ++offset)
      encode_batch_inputs_.push_back(backend::hip::as_const(slot_view(first_rank + offset)));
    if (pfpl_capture_active_ && count == backend::hip::PlanarCodec::kPfplBatchBlocks)
      capture_pfpl_window(first_rank);
    if (pfpl_preview) codecs_.codec()->configure_pfpl_direct(pfpl_direct_target_, pfpl_direct_seed_);
    if (pfpl_preview)
      codecs_.codec()->configure_pfpl_zero_guard(
          pfpl_zero_guard_offer_[0], pfpl_zero_guard_offer_[1], pfpl_zero_guard_offer_[2]);
    lowrank_front_results_ = nullptr;
    lowrank_batch_ms_ = 0.;
    std::size_t streams = 0;
    pair_batch_=pair_codec_ && pair_codec_->encode_batch(encode_batch_inputs_,trial_bound_,ids);
    if (pair_batch_) {
      price_lowrank_after_pair();
      if (after_submit) after_submit(user);
      streams=count;
    } else {
      auto remaining_stock = lowrank_front_stock(pfpl_preview,ids);
      if (!lowrank_front_results_) {
        streams=codecs_.codec()->prepare_encode_batch(encode_batch_inputs_,trial_bound_,after_submit,user);
      } else if (remaining_stock.empty()) {
        if (after_submit) after_submit(user);
        streams=count;
      } else {
        streams=codecs_.codec()->prepare_encode_batch(remaining_stock,trial_bound_,after_submit,user);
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
      if (device_window_open_) {
        hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
        hip_check(hipEventSynchronize(device_end_), "hipEventSynchronize(device end)");
        float elapsed = 0.0f;
        hip_check(hipEventElapsedTime(&elapsed, device_start_, device_end_), "hipEventElapsedTime");
        stats_.device_ms += double(elapsed);
        device_window_open_ = false;
      }
    }
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    if constexpr (kProfiling) stats_.host_submit_ms = host_submit_ms_;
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
    if (!lowrank_front_enabled() || !pfpl_preview || !ids || !pair_codec_ ||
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
      return n>0. && q>0. && error>=0. && error<=lowrank_offer_.direction*q &&
          lowrank_offer_.norm_lo*n<=q && q<=lowrank_offer_.norm_hi*n;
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
