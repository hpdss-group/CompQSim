#include "compression/window_budget_ledger.hpp"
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
#include <algorithm>
#include <array>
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
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/reload_block.hpp"
#include "backend/workspace_layout.hpp"
#include "build_config.hpp"
#include "compression/alias_selection.hpp"
#include "compression/block_format.hpp"
#include "compression/compression_env.hpp"
#include "compression/fidelity_policy.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#include "runtime/window_scheduler.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"

extern "C" double compqsim_shadow_prepared_budget_e_upper();

extern "C" void compqsim_final_proof_begin(std::size_t stage, unsigned attempt);
extern "C" void compqsim_final_proof_clear_inputs();
extern "C" void compqsim_final_proof_input(const void* pointer, std::uint64_t id);
extern "C" void compqsim_final_proof_use_stock();

#include "backend/hip/codec/planar_device_buffer.hpp"
#include "communication/wire_format.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/hip_error.hpp"
#include "backend/hip/session/pinned_staging.hpp"
#include "backend/hip/session/workspace_banks.hpp"
#include "backend/hip/codec/codec_session.hpp"

namespace compqsim {
namespace {

using compression::shadow_debit_enabled;

// Single source of truth for the execution-context resident memory estimate.
struct ContextMemoryProfile {
  std::uint64_t workspace_bytes = 0;
  std::uint64_t io_bytes = 0;
  std::uint64_t codec_device_bytes = 0;
  std::uint64_t codec_host_bytes = 0;
  std::uint64_t structure_device_bytes = 0;
  std::uint64_t structure_host_bytes = 0;
  std::uint64_t pinned_host_bytes = 0;
  std::uint64_t diagnostic_device_bytes = 0;
  std::size_t structure_capacity = 0;
  std::uint64_t device_bytes(bool second_bank) const {
    return workspace_bytes * (second_bank ? 2 : 1) + io_bytes +
        codec_device_bytes + structure_device_bytes + diagnostic_device_bytes;
  }
  std::uint64_t host_bytes() const {
    return pinned_host_bytes + codec_host_bytes + structure_host_bytes;
  }
};

inline ContextMemoryProfile estimate_context_memory(const Options& options,
                                                    const ExecutionPlan& plan,
                                                    std::size_t batch_width) {
  ContextMemoryProfile profile;
  const auto workspace_layout = workspace_layout_for_options(options);
  const std::uint32_t layout_b = plan.layout.block_qubits;
  if (layout_b >= 29)
    throw std::invalid_argument("compqsim: FP32 Raw block exceeds the u32 payload limit");
  const std::uint64_t block_amplitudes = std::uint64_t{1} << layout_b;
  const std::uint64_t raw_block_bytes = block_amplitudes * sizeof(float2);
  std::uint32_t ws_qubits = layout_b;
  for (const Stage& stage : plan.stages)
    ws_qubits = std::max(ws_qubits,
                         layout_b + static_cast<std::uint32_t>(stage.inner.size()));
  if (ws_qubits >= 61)
    throw std::invalid_argument("compqsim: workspace byte size overflows");
  const std::uint64_t ws_amplitudes = std::uint64_t{1} << ws_qubits;
  profile.workspace_bytes = ws_amplitudes * sizeof(float2);
  const bool lossy = compression::is_lossy_codec(options.codec);
  if (lossy) {
    profile.io_bytes = raw_block_bytes * std::max<std::size_t>(1, batch_width);
    profile.codec_device_bytes = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes, workspace_layout, options.codec, batch_width);
    profile.codec_host_bytes = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes, workspace_layout, options.codec, batch_width);
  }
  if (lossy && options.fidelity_error_budget > 0.0 &&
      workspace_layout == WorkspaceLayout::kAoS && layout_b == 16) {
    profile.structure_capacity =
        std::min<std::size_t>(32, std::max<std::size_t>(1, batch_width));
    profile.structure_device_bytes =
        backend::hip::NativeStructureCodec::device_bytes(profile.structure_capacity);
    profile.structure_host_bytes =
        backend::hip::NativeStructureCodec::host_bytes(profile.structure_capacity);
  }
  profile.pinned_host_bytes = raw_block_bytes * 4;
  if (compression::norm_audit_enabled()) profile.diagnostic_device_bytes = sizeof(double);
  return profile;
}

constexpr unsigned kAuditThreads = 256;

template <WorkspaceLayout Layout>
__global__ void audit_energy_kernel(backend::hip::ConstComplexView input,
                                    std::uint64_t count, double* out) {
  __shared__ double shared[kAuditThreads];
  double local = 0.0;
  for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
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

class HipExecutionContext : public ExecutionContext {
 public:
  HipExecutionContext(const Options& options, const ExecutionPlan& plan,
                      const std::vector<compression::TemplateHintRecipe>& template_hints)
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
      norm_audit_ = compression::norm_audit_enabled();
      if (norm_audit_) audit_result_.allocate(sizeof(double));
      const bool lossy = compression::is_lossy_codec(options_.codec);
      const auto admission = device_admission();
      if (lossy) batch_width_ = select_batch_width(plan, admission);
      const auto profile = estimate_context_memory(options_, plan, batch_width_);
      structure_capacity_ = profile.structure_capacity;
      stats_.native_batch_capacity_blocks = batch_width_;
      // Preserve native batch width; allocate a second bank only if it fits.
      const bool multigroup = std::any_of(plan.stages.begin(), plan.stages.end(), [&](const Stage& stage) {
        return layout_b_ + stage.inner.size() < plan.layout.num_qubits;
      });
      const auto base_device = profile.device_bytes(false);
      const bool second_bank = allow_pipeline && lossy && options_.fidelity_error_budget > 0.0 &&
          multigroup &&
          ws_bytes_ <= std::numeric_limits<std::uint64_t>::max() - base_device &&
          admission.fits(base_device + ws_bytes_);
      const auto resident_bytes = profile.device_bytes(second_bank);
      require_device_capacity(resident_bytes, admission);
      require_host_capacity(profile.host_bytes());
      // Reserve the complete footprint before creating any private buffers.
      publish_ledger(resident_bytes, profile.host_bytes());
      hip_check(hipStreamCreateWithFlags(&stream_, second_bank ? hipStreamNonBlocking : hipStreamDefault),
                "create producer stream");
      banks_ = std::make_unique<WorkspaceBanks>(stream_, ws_bytes_, second_bank);
      if (lossy) {
        codecs_.ensure_encoded_io(profile.io_bytes);
        codecs_.install(std::make_unique<backend::hip::PlanarCodec>(
                            block_amplitudes_, stream_, workspace_layout_, options_.codec,
                            batch_width_));
        verify_codec_allocation(profile.codec_device_bytes, profile.codec_host_bytes);
      }
      if (structure_capacity_)
        structure_codec_ = std::make_unique<backend::hip::NativeStructureCodec>(
            structure_capacity_, stream_, template_hints);
      staging_ = std::make_unique<PinnedStaging>(raw_block_bytes_, stream_);
      if (profile.device_bytes(second_bank) != device_bytes() ||
          profile.host_bytes() != host_bytes())
        throw std::runtime_error("compqsim: context memory estimate does not match allocation");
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
    if (meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(meta.codec)) {
      const backend::hip::NativeDecodeItem item{&meta,codecs_.encoded_io(),output};
      structure_codec_->decode(&item,1);
    } else {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), output);
    }
    stats_.codec_decode_ms += milliseconds_since(start);
    report_ledger();
  }

  std::size_t reload_group_native(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (batch_width_ < 2 || codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;
    const auto limit = std::min(remaining, batch_width_);
    if (!limit) return 0;
    std::size_t count = 0;
    const bool structure = structure_codec_ && remaining && (blocks[0]->meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(blocks[0]->meta.codec));
    const auto& packet_codec = structure ? blocks[0]->meta.codec : options_.codec;
    while (count < limit && blocks[count]->meta.codec == packet_codec) ++count;
    if (count < 2) return 0;
    return reload_native_blocks(first_rank, blocks, count, nullptr);
  }

  std::size_t reload_native_blocks(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t count, const std::uint64_t* ranks) {
    const bool structure = structure_codec_ && (blocks[0]->meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(blocks[0]->meta.codec));
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    ensure_native_codec();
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
    if (structure) {
      structure_codec_->decode(native_reload_items_.data(),native_reload_items_.size());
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
      return !flag || std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || !structure_codec_ || options_.codec != compression::kCodecNative || layout_b_ != 16 ||
        workspace_layout_ != WorkspaceLayout::kAoS || batch_width_ < 2 ||
        codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;

    constexpr std::size_t width = 2 * backend::hip::PlanarCodec::kNativeBatchBlocks;
    enum Kind : unsigned { scalar, pfpl, real, pattern, kinds };
    const auto classify = [&](const compression::BlockMeta& meta) -> Kind {
      if (meta.codec == compression::kCodecNative) return pfpl;
      if (compression::is_real_projection_codec(meta.codec)) return real;
      if (meta.codec == compression::kCodecTemplate) return pattern;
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
      if (meta.codec == compression::kCodecOrbitAlias) break;
      const auto kind = classify(meta);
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
    backend::hip::scale_state(workspace_view(), ws_valid_amplitudes_, factor,
                              gate_submission_stream(), workspace_layout_);
    if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
  }

  bool native_structure_enabled() const noexcept override { return bool(structure_codec_); }

  void configure_orbit_group_order(const pauli_orbit::Mask& mask, std::uint64_t group_xor,
                                  std::uint64_t slot_xor, std::uint64_t local_xor) override {
    const bool active = layout_b_==16 &&
                       workspace_layout_==WorkspaceLayout::kAoS && options_.codec==compression::kCodecNative;
    orbit_alias_trial_.configure(mask,active ? group_xor : 0,active ? unsigned(slot_xor) : 0,unsigned(local_xor));
  }

  void replace_remote_alias_owners(
      std::vector<compression::CompressedBlock> owners) override {
    remote_alias_owners_ = std::move(owners);
  }
  const compression::CompressedBlock* remote_alias_owner(BlockId id) const override {
    for (const auto& block : remote_alias_owners_)
      if (block.id == id) return &block;
    return nullptr;
  }
  void configure_cross_card_alias(bool active) override { cross_card_alias_ = active; }
  void observe_orbit_alias_group(std::uint64_t group, const BlockId* ids, std::size_t count) override {
    // 纯检测:预算快照不在此处创建(未启用 alias 的有损组也须建账,
    // 统一在随后的 begin_group 内按 lossy 与否创建)。
    if (cross_card_alias_ || !orbit_alias_trial_.enabled()) return;
    const auto additional = orbit_alias_trial_.additional_device_bytes(group,count);
    if (additional) require_device_capacity(additional);
    orbit_alias_trial_.observe(group,ids,unsigned(count),workspace_view().aos,stream_);
    report_ledger();
  }

  void finalize_orbit_alias_group(std::uint64_t group, std::vector<compression::CompressedBlock>& blocks) override {
    if (!collect_quality_ || exact_trial_)
      throw std::logic_error("compqsim: alias publication requires a certified compression stage");
    const auto& limits = budget_ledger_.limits();
    if (group_bound_) require_finalize_slice(group, blocks.size());
    // 全零组无预算快照:传空 credit,Trial 的观测未命中路径直接返回、不触碰它;
    // 观测命中(实际编码组)时 credit 必非空(由同一 begin_group 建账保证,缺失抛错)。
    orbit_alias_trial_.finish_group(group, blocks,
        group_bound_ ? trial_quality_.data() + bound_slice_begin_ : nullptr,
        group_credit_ ? &*group_credit_ : nullptr, limits, budget_ledger_.gain_cap());
    if (shadow_debit_enabled()) {
      for (const auto& block : blocks) {
        if (const auto* alias=std::get_if<compression::OrbitAliasParams>(&block.meta.params))
          std::fprintf(stderr,"SHADOW_ALIAS stage=%zu block=%llu owner=%llu bytes=%llu\n",
              shadow_stage_,static_cast<unsigned long long>(block.id),
              static_cast<unsigned long long>(alias->owner),
              static_cast<unsigned long long>(communication::envelope_header_size(block.meta)+block.meta.payload_len));
      }
    }
  }

  std::size_t finalize_cross_card_alias_group(
      std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
      const std::vector<compression::AliasProposal>& proposals) override {
    if (!collect_quality_ || exact_trial_)
      throw std::logic_error("compqsim: cross-card alias requires a certified compression stage");
    if (outputs.empty())
      throw std::logic_error("compqsim: cross-card alias group quality is missing");
    require_finalize_slice(group, outputs.size());
    const auto first = bound_slice_begin_;
    // 提案由 driver 生成端直接产出(含 params 与 saved_bytes);整组认证后
    // 返回应用数,预算拒绝返回 0,非法提案在修改前抛错。
    const auto result = compression::apply_alias_proposals(
        outputs, trial_quality_.data() + first, proposals, budget_ledger_.limits(),
        budget_ledger_.gain_cap(), active_group_credit());
    return result.applied;
  }

  void begin_group(std::uint64_t group) override {
    if (!collect_quality_) return;
    if (group_bound_)
      throw std::logic_error("compqsim: group quality binding already active");
    if (stage_rank_count_ < 1 || stage_blocks_per_group_ == 0)
      throw std::logic_error("compqsim: group quality geometry missing");
    bound_slice_begin_ =
        local_ordinal(group, stage_rank_count_) * stage_blocks_per_group_;
    if (bound_slice_begin_ + stage_blocks_per_group_ > held_trial_blocks_)
      throw std::logic_error("compqsim: group quality slice outside held blocks");
    bound_group_ = group;
    group_bound_ = true;
    if (!exact_trial_) {
      const bool reserve = !cross_card_alias_ && orbit_alias_trial_.enabled() &&
                           orbit_alias_trial_.is_cross_group_owner(group);
      group_credit_ = budget_ledger_.begin_group(reserve);
    }
  }

  // 两个 finalize 共用的切片契约:组号匹配、输出数恰为本组槽数、切片已写全。
  void require_finalize_slice(std::uint64_t group, std::size_t outputs_count) const {
    if (!group_bound_ || bound_group_ != group ||
        outputs_count != stage_blocks_per_group_)
      throw std::logic_error("compqsim: alias finalize slice mismatch");
    require_bound_slice_written();
  }

  // Alias finalize 前置:组切片须已写全,不得读到本组未写/跨组污染的记录。
  void require_bound_slice_written() const {
    if (!group_bound_)
      throw std::logic_error("compqsim: alias finalize without bound group quality");
    for (std::uint64_t i = bound_slice_begin_;
         i < bound_slice_begin_ + stage_blocks_per_group_; ++i)
      if (!quality_written_[static_cast<std::size_t>(i)])
        throw std::logic_error("compqsim: alias finalize before group quality complete");
  }

  void end_group() override {
    if (!group_bound_) return;
    for (std::uint64_t i = bound_slice_begin_;
         i < bound_slice_begin_ + stage_blocks_per_group_; ++i)
      if (!quality_written_[static_cast<std::size_t>(i)])
        throw std::logic_error("compqsim: group quality not fully written");
    if (group_credit_) {
      budget_ledger_.commit(*group_credit_);
      group_credit_.reset();
    }
    group_bound_ = false;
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

  void begin_compression_stage(const CompressionStageConfig& stage) override {
    const auto exact = stage.exact;
    namespace uw = compression::unified_window;
    if (!exact && (!uw::guarded_requested() || uw::mode() == uw::Mode::off))
      throw std::logic_error("compqsim: lossy compression requires a guarded stage");
    stage_fidelity::CertifiedStageLimits limits;
    limits.direction = stage.affine.direction;
    limits.slope = stage.affine.slope;
    limits.lo = stage.offer.norm_lo;
    limits.hi = stage.offer.norm_hi;
    limits.bound = stage.numeric_bound;
    budget_ledger_.begin_stage(limits, !exact && uw::stage_gain_requested(),
                               stage.numeric_bound);
    audit_stage_gate_before_energy_ = 0.0;
    audit_stage_gate_after_energy_ = 0.0;
    audit_gate_pending_ = false;
    window_direction_ = stage.offer.direction;
    budget_stage_energy_ = stage.energy_lower_bound;
    budget_stage_amplitudes_ = stage.amplitudes;
    shadow_stage_ = stage.stage;
    shadow_window_ = 0;
    if (structure_codec_) {
      structure_codec_->configure({stage.offer.direction, stage.offer.norm_lo, stage.offer.norm_hi,
                                   -1.L, 0.L, stage.numeric_bound}, stage.stage);
      if (!exact) structure_codec_->configure_budget_route_stage(stage.energy_lower_bound, stage.amplitudes);
    }
    collect_quality_ = false;
    held_trial_blocks_ = stage.held_blocks;
    stage_blocks_per_group_ = stage.blocks_per_group;
    stage_rank_count_ = stage.rank_count;
    group_bound_ = false;
    group_credit_.reset();
    if (held_trial_blocks_ > trial_quality_.max_size()) {
      throw std::length_error("compqsim: trial quality stage size exceeds the vector limit");
    }
    {
      // 按数组分别计费:容量足够计零(保留容量已计入已占用,原地复用);
      // 需要扩容计完整新缓冲——assign 扩容期新旧缓冲同时存活,峰值 =
      // 已占用的旧缓冲 + 新缓冲,不得按缺口低估。
      const auto charge = [](std::size_t capacity, std::size_t held, std::size_t elem) {
        return capacity < held ? std::uint64_t(held) * elem : std::uint64_t{0};
      };
      const std::uint64_t additional =
          charge(trial_quality_.capacity(), held_trial_blocks_,
                 sizeof(compression::BlockQuality)) +
          charge(quality_written_.capacity(), held_trial_blocks_, sizeof(std::uint8_t));
      if (additional) require_host_capacity(additional);
    }
    // 直索引预分配:每槽对应本 rank 的物理块序,写入标记另行计数防漏写掩盖。
    trial_quality_.assign(held_trial_blocks_, compression::BlockQuality{});
    quality_written_.assign(held_trial_blocks_, std::uint8_t{0});
    exact_trial_ = exact;
    collect_quality_ = true;
    report_ledger();
  }

  void write_zero_quality(std::uint64_t group, std::size_t count) override {
    if (!collect_quality_ || exact_trial_ || stage_rank_count_ < 1 ||
        count > stage_blocks_per_group_) {
      throw std::logic_error("compqsim: skipped Zero quality is outside the active lossy trial");
    }
    // 全零组不创建活跃绑定:按组号直接定位切片写入。
    const std::uint64_t begin =
        local_ordinal(group, stage_rank_count_) * stage_blocks_per_group_;
    for (std::size_t i = 0; i < count; ++i)
      write_quality_at(static_cast<std::size_t>(begin + i), compression::BlockQuality{});
  }

  std::vector<compression::BlockQuality> take_trial_quality() override {
    if (banks_ && (banks_->gate_submission_active() || banks_->any_gate_pending()))
      throw std::logic_error("compqsim: stage quality requested before group gates were consumed");
    orbit_alias_trial_.report();
    if (budget_ledger_.orbit_owners())
      std::fprintf(stderr,"UNIFIED_ORBIT_RESERVE owners=%llu debit=%llu\n",
          static_cast<unsigned long long>(budget_ledger_.orbit_owners()),
          static_cast<unsigned long long>(budget_ledger_.orbit_debit_owners()));
    if (budget_ledger_.windows())
      std::fprintf(stderr,"UNIFIED_WINDOW_BUDGET batches=%llu structure_rejected=%llu credit=%.17Lg\n",
          static_cast<unsigned long long>(budget_ledger_.windows()),
          static_cast<unsigned long long>(unified_structure_rejected_),budget_ledger_.balance());
    unified_structure_rejected_=0;
    const auto& stock=structure_stock_stats_;
    if (stock.calls)
      std::fprintf(stderr,"PFPL_STRUCTURE_STOCK calls=%zu prepared=%zu screened=%zu reused=0 "
                         "committed=%zu discarded=%zu ms=%.6f\n",
                   stock.calls,stock.prepared,stock.screened,stock.committed,stock.discarded,
                   stock.ms);
    structure_stock_stats_={};
    if (shadow_debit_enabled())
      std::fprintf(stderr,"SHADOW_STAGE_END stage=%zu windows=%zu\n",shadow_stage_,shadow_window_);
    if (auto* codec = codecs_.codec()) codec->report_native_trial();
    if (structure_codec_) structure_codec_->report_trial();
    if (bucket_reload_groups_) {
      std::fprintf(stderr, "PFPL_BUCKET_RELOAD groups=%zu saved_dispatches=%zu\n",
                   bucket_reload_groups_, bucket_reload_saved_dispatches_);
      bucket_reload_groups_ = bucket_reload_saved_dispatches_ = 0;
    }
    if (group_bound_)
      throw std::logic_error("compqsim: trial quality taken with an active group");
    std::size_t written = 0;
    for (const auto flag : quality_written_) written += flag;
    if (written != held_trial_blocks_)
      throw std::logic_error("compqsim: trial quality incomplete");
    auto result = std::move(trial_quality_);
    trial_quality_ = {};
    quality_written_ = {};
    collect_quality_ = false;
    held_trial_blocks_ = 0;
    report_ledger();
    return result;
  }

  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits) override {
    if (block_qubits != layout_b_)
      throw std::invalid_argument("compqsim: encode block geometry differs from the context");
    if (collect_quality_) {
      // 提交编码前先验组内槽位范围:越界槽位不得借阶段总界限串入相邻组。
      if (!group_bound_)
        throw std::logic_error("compqsim: encode without bound group quality");
      if (rank >= stage_blocks_per_group_)
        throw std::logic_error("compqsim: encode slot outside bound group");
    }
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const std::uint64_t token = issue_result_token();
    const auto input = backend::hip::as_const(slot_view(rank));
    EncodedResult result;
    result.token = token;
    result.ws_rank = rank;
    if (!collect_quality_) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        ensure_native_codec();
        planar_source_ = codecs_.codec()->pack_raw(input, block_amplitudes_);
      }
      result.meta.codec = compression::kCodecRaw;
      result.meta.format_version = compression::kFormatVersion;
      result.meta.scalar_type = compression::ScalarType::kFp32;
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
    ensure_native_codec();
    auto& window = encode_window_;
    const bool prepared = window.pending();
    if (prepared && (exact_trial_ || banks_->current_bank() != window.bank ||
                     rank != window.first_rank + window.next))
      throw std::logic_error("compqsim: prepared encode does not match the active trial");
    const auto slot = window.next;
    const bool settle_window = !exact_trial_ && (!prepared || slot + 1 == window.inputs.size());
    std::optional<compression::unified_window::Moments> final_moments;
    backend::hip::PlanarEncodeResult encoded;
    if (prepared && window.use_structure) {
      encoded=structure_codec_->at(slot);
      if (settle_window) final_moments=window.structure_moments;
    } else if (prepared) {
      if (shadow_debit_enabled()) compqsim_final_proof_use_stock();
      encoded=codecs_.codec()->encode_prepared(slot, settle_window ? &final_moments : nullptr);
    } else if (exact_trial_) {
      encoded=codecs_.codec()->encode_raw(input);
    } else {
      if (shadow_debit_enabled()) {
        compqsim_final_proof_clear_inputs();
        compqsim_final_proof_input(input.aos,shadow_block_);
      }
      codecs_.codec()->prepare_budget_encode_batch({input}, planar_window_budget(), nullptr, nullptr);
      if (shadow_debit_enabled()) compqsim_final_proof_use_stock();
      encoded=codecs_.codec()->encode_prepared(0, &final_moments);
    }
    if (prepared && !window.quote.sizes.empty() &&
        communication::envelope_header_size(encoded.meta)+encoded.meta.payload_len!=window.quote.sizes[slot])
      throw std::logic_error("compqsim: native byte quote disagrees with committed packet");
    if (prepared) ++window.next;
    if (encoded.quality.moments.nonfinite != 0)
      throw std::runtime_error("compqsim: non-finite amplitude in working set; simulation failed");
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
    stats_.native_planes += encoded.stats.native_streams;
    stats_.abs_rejections += encoded.stats.abs_rejected ? 1 : 0;
    stats_.codec_compress_ms += encoded.stats.compress_ms;
    stats_.codec_validation_ms += encoded.stats.validation_ms;
    stats_.codec_prepare_ms += encoded.stats.prepare_ms;
    write_quality_at(static_cast<std::size_t>(bound_slice_begin_ + rank), encoded.quality);
    if (settle_window)
      unified_settle(prepared ? window.first_rank : rank,
                     prepared ? window.inputs.size() : 1, final_moments);
    if constexpr (kProfiling) {
      // Exact Zero blocks are excluded; native plane attempts have a separate counter.
      if (compression::is_lossy_codec(encoded.meta.codec)) ++stats_.encode_calls_lossy;
      if (encoded.meta.codec == compression::kCodecRaw) ++stats_.encode_calls_raw;
      if (encoded.stats.raw_fallback) ++stats_.raw_fallbacks;
      host_submit_ms_ += submit_span_ms(t0);
    }
    report_ledger();
    return result;
  }

  backend::hip::PlanarWindowBudget planar_window_budget() const {
    const auto& limits = budget_ledger_.limits();
    return {window_direction_, double(limits.lo), double(limits.hi),
            budget_stage_energy_, budget_stage_amplitudes_, active_group_credit().available(),
            limits.direction, limits.slope, budget_ledger_.gain_cap(), limits.bound};
  }


  void shadow_report_final(const backend::hip::PlanarEncodeResult& encoded,
                           bool prepared,std::size_t slot) const {
    const auto& tag=encoded.meta.codec;
    const bool structure=tag==compression::kCodecTemplate ||
                         compression::is_real_projection_codec(tag);
    if (!structure && (!prepared || !shadow_quote_bytes_ || slot!=0)) return;
    const auto& m=encoded.quality.moments;
    const bool id_valid=prepared && slot<shadow_ids_.size();
    compression::BlockMeta raw;
    raw.amplitude_count=static_cast<std::uint32_t>(block_amplitudes_);
    raw.payload_len=static_cast<std::uint32_t>(raw_block_bytes_);
    const auto raw_bytes=communication::envelope_header_size(raw)+raw.payload_len;
    std::fprintf(stderr,"SHADOW_FINAL stage=%zu window=%zu window_blocks=%zu slot=%zu id_valid=%d block=%llu "
        "kind=%s n=%.17g mr=%.17g e=%.17g bytes=%llu stock_bytes=%llu stock_e=%.17g raw_bytes=%llu\n",
        shadow_stage_,shadow_window_,prepared ? encode_window_.inputs.size() : 1,slot,int(id_valid),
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
  std::size_t shadow_stage_ = ~std::size_t{0};
  BlockId shadow_block_ = ~BlockId{0};
  std::size_t shadow_window_=0;
  std::uint64_t shadow_quote_bytes_=0;
  double shadow_quote_e_=-1.;

  // A window owns the ordered views and metadata for one prepared packet set.
  // The selected codec keeps the device buffers until the slots are consumed.
  struct EncodeWindow {
    struct StockQuote {
      std::uint64_t bytes=0;
      std::size_t streams=0;
      std::vector<std::size_t> sizes;
    } quote;
    std::vector<backend::hip::ConstComplexView> inputs;
    backend::hip::PlanarWindowBudget budget;
    std::optional<compression::unified_window::Moments> structure_moments;
    std::uint64_t first_rank=0;
    unsigned bank=0;
    std::size_t next=0;
    bool use_structure=false;

    bool pending() const { return next<inputs.size(); }
  } encode_window_;

  struct StructureStockStats {
    std::size_t calls=0, prepared=0, screened=0, committed=0, discarded=0;
    double ms=0.;
  } structure_stock_stats_;

  std::uint64_t prepare_structure_budget_stock(std::uint64_t candidate_bytes) {
    auto& packet=encode_window_.quote;
    auto& stats=structure_stock_stats_;
    ++stats.calls;
    static const bool enable_screen=[] {
      return true;
    }();
    const bool screen=candidate_bytes && enable_screen;
    const auto started=std::chrono::steady_clock::now();
    auto* codec=codecs_.codec();
    if (screen) codec->configure_live_quote_screen(candidate_bytes);
    const auto planes=codec->prepare_budget_encode_batch(
        encode_window_.inputs,encode_window_.budget,nullptr,nullptr);
    if (screen) {
      const bool skip=codec->live_quote_screen_skipped();
      codec->configure_live_quote_screen(0);
      if (skip) {
        ++stats.screened;
        stats.ms+=milliseconds_since(started);
        return 0;
      }
    }
    packet.bytes=codec->inspect_budget_packet_bytes(encode_window_.inputs,packet.sizes);
    shadow_note_quote(packet.bytes);
    packet.streams=planes;
    ++stats.prepared;
    stats.ms+=milliseconds_since(started);
    return packet.bytes;
  }

  std::size_t prepare_window_codec(const BlockId* ids, void (*after_submit)(void*), void* user) {
    auto& window=encode_window_;
    window.quote={};
    window.budget=planar_window_budget();
    window.use_structure=false;
    if (batch_width_ && structure_codec_) {
      auto& structure=*structure_codec_;
      structure.configure_real_residual(window.budget.stage_gain_cap,window.budget.credit);
      structure.configure_budget_route_window(budget_ledger_.limits().direction);
      // 两步编排:generate(筛选+模板候选)→ 本层 generic 报价 →
      // finish(比价/real/统计在 codec 内)。结构结果的账本复核与
      // generic 包的丢弃/复用仍在下方统一处置。
      const auto candidate=structure.generate_candidate(window.inputs,ids);
      const std::uint64_t quoted=
          candidate ? prepare_structure_budget_stock(candidate->structure_bytes) : 0;
      window.use_structure=structure.finish_candidate(quoted);
    }
    window.structure_moments.reset();
    if (window.use_structure) {
      compression::unified_window::Moments moments;
      for (std::size_t i=0; i<window.inputs.size(); ++i)
        moments.add(structure_codec_->at(i).quality.moments);
      if (budget_ledger_.accepts(active_group_credit(), moments)) {
        window.structure_moments=moments;
      } else {
        window.use_structure=false;
        ++unified_structure_rejected_;
      }
    }

    if (!window.use_structure && window.quote.bytes) {
      // Retain the prepared Generic packet and its per-slot byte quote.
      ++structure_stock_stats_.committed;
      if (after_submit) after_submit(user);
      return window.quote.streams;
    }
    if (window.use_structure) {
      if (window.quote.bytes) {
        codecs_.codec()->discard_budget_packet();
        window.quote={};
        ++structure_stock_stats_.discarded;
      }
      if (after_submit) after_submit(user);
      return window.inputs.size();
    }
    return codecs_.codec()->prepare_budget_encode_batch(window.inputs,window.budget,after_submit,user);
  }

  void prepare_group_encode_batch_for_ids(std::uint64_t first_rank, std::uint64_t remaining,
      const BlockId* ids, void (*after_submit)(void*), void* user) override {
    shadow_block_ = ids && remaining ? *ids : ~BlockId{0};
    const auto bank = banks_->current_bank();
    if (!collect_quality_ || exact_trial_ || !remaining) return;
    auto& window = encode_window_;
    if (window.pending()) {
      if (banks_->current_bank() != window.bank || first_rank != window.first_rank + window.next)
        throw std::logic_error("compqsim: batch ranks must be consumed in order");
      return;
    }
    [[maybe_unused]] const auto t0 = profile_now();
    [[maybe_unused]] const auto prior_host_submit = host_submit_ms_;
    ensure_device_window();
    ensure_native_codec();
    const auto count = std::min<std::uint64_t>(remaining,
        std::max(structure_capacity_, batch_width_));
    if (first_rank + count > stage_blocks_per_group_)
      throw std::logic_error("compqsim: encode batch outside bound group");
    window.inputs.clear();
    window.inputs.reserve(count);
    if (shadow_debit_enabled()) {
      ++shadow_window_;
      shadow_ids_.clear();
      if (ids) shadow_ids_.assign(ids,ids+count);
      shadow_quote_bytes_=0;
      shadow_quote_e_=-1.;
    }
    for (std::uint64_t offset = 0; offset < count; ++offset)
      window.inputs.push_back(backend::hip::as_const(slot_view(first_rank + offset)));
    if (shadow_debit_enabled()) {
      compqsim_final_proof_clear_inputs();
      if (ids) {
        for (std::size_t offset=0;offset<count;++offset)
          compqsim_final_proof_input(window.inputs[offset].aos,ids[offset]);
      }
    }
    const auto streams=prepare_window_codec(ids,after_submit,user);
    if (banks_->current_bank() != bank || banks_->gate_submission_active())
      throw std::logic_error("compqsim: gate callback did not restore the encoding workspace");
    stats_.native_batched_encode_streams += streams;
    record_batch_width(count, streams);
    window.first_rank = first_rank;
    window.bank = bank;
    window.next = 0;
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

  void read_workspace_range(std::uint64_t first_amplitude, std::byte* output,
                            std::uint64_t bytes) override {
    if (first_amplitude + (bytes + sizeof(StateAmplitude) - 1) / sizeof(StateAmplitude) >
        ws_valid_amplitudes_)
      throw std::invalid_argument("compqsim: workspace range read exceeds valid range");
    if (bytes == 0) return;
    if (output == nullptr)
      throw std::invalid_argument("compqsim: null workspace range read output");
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      std::uint64_t offset = 0;
      while (offset < bytes) {
        const auto length = std::min(raw_block_bytes_, bytes - offset);
        const auto amplitudes = (length + sizeof(float2) - 1) / sizeof(float2);
        const auto input = backend::hip::as_const(backend::hip::offset_view(
            workspace_view(), first_amplitude + offset / sizeof(float2)));
        backend::hip::pack_interleaved(input, workspace_layout_, amplitudes,
            static_cast<float2*>(codecs_.encoded_io()), stream_);
        staging_->download_wait(output + offset, length, codecs_.encoded_io());
        offset += length;
      }
    } else {
      const auto input = backend::hip::offset_view(workspace_view(), first_amplitude);
      staging_->download_wait(output, bytes, input.aos);
    }
  }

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

  bool norm_audit_enabled() const noexcept override { return norm_audit_; }
  void audit_begin_gate_group() override {
    if (!norm_audit_ || audit_gate_pending_) return;
    audit_gate_before_ = audit_energy(ws_valid_amplitudes_, gate_submission_stream());
    audit_gate_pending_ = true;
  }
  void audit_end_gate_group() override {
    if (!norm_audit_ || !audit_gate_pending_) return;
    const double after = audit_energy(ws_valid_amplitudes_, stream_);
    audit_gate_pending_ = false;
    if (std::isfinite(audit_gate_before_) && audit_gate_before_ >= 0.0)
      audit_stage_gate_before_energy_ += audit_gate_before_;
    if (std::isfinite(after) && after >= 0.0)
      audit_stage_gate_after_energy_ += after;
  }
  void audit_take_gate_energies(double& before, double& after) override {
    before = audit_stage_gate_before_energy_;
    after = audit_stage_gate_after_energy_;
    audit_stage_gate_before_energy_ = 0.0;
    audit_stage_gate_after_energy_ = 0.0;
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

  std::size_t select_batch_width(const ExecutionPlan& plan,
                                 const DeviceAdmission& admission) const {
    using backend::hip::PlanarCodec;
    if (options_.fidelity_error_budget == 0.0) return 0;
    // Multichunk blocks use the dedicated directory path without batch slots.
    if (block_amplitudes_ > (std::uint64_t{1} << 16)) return 0;
    const auto limit = std::min<std::uint64_t>(ws_amplitudes_ / block_amplitudes_,
                                              PlanarCodec::kNativeBatchBlocks);
    const auto fits = [&](std::size_t width) {
      const auto profile = estimate_context_memory(options_, plan, width);
      return admission.fits(profile.device_bytes(false)) &&
          host_capacity_fits(profile.host_bytes());
    };
    for (std::size_t width = limit; width >= 4; width /= 2)
      if (fits(width)) return width;
    // Small workspaces still need at least two slots for the native codec.
    return 2;
  }

  void verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const {
    if (codecs_.codec()->workspace_bytes() != device_estimate ||
        codecs_.codec()->host_workspace_bytes() != host_estimate) {
      throw std::runtime_error("compqsim: native codec allocation exceeded its reserved estimate");
    }
  }

  void ensure_payload_codec(const compression::BlockMeta& meta) {
    if (!compression::is_lossy_codec(meta.codec))
      throw std::invalid_argument("compqsim: packet layout differs from the selected profile");
    if (meta.codec == compression::kCodecTemplate ||
        compression::is_real_projection_codec(meta.codec)) {
      if (!structure_codec_) throw std::invalid_argument("compqsim: native structure reload needs its runtime");
      return;
    }
    ensure_native_codec();
  }

  void ensure_native_codec() {
    if (codecs_.has_codec()) return;
    hip_check(hipStreamSynchronize(stream_), "drain before native codec initialization");
    const auto input_bytes = codecs_.capacity() == 0 ? raw_block_bytes_ : 0;
    const auto estimate = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes_, workspace_layout_, compression::kCodecNative, batch_width_);
    const auto host_estimate = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes_, workspace_layout_, compression::kCodecNative, batch_width_);
    require_device_capacity(checked_sum(estimate, input_bytes));
    require_host_capacity(host_estimate);
    publish_ledger(checked_sum(device_bytes(), checked_sum(estimate, input_bytes)),
                   checked_sum(host_bytes(), host_estimate));
    try {
      codecs_.ensure_encoded_io(raw_block_bytes_);
      auto codec_object = std::make_unique<backend::hip::PlanarCodec>(
          block_amplitudes_, stream_, workspace_layout_, compression::kCodecNative, batch_width_);
      codecs_.install(std::move(codec_object));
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

  void write_quality_at(std::size_t offset, const compression::BlockQuality& quality) {
    if (offset >= held_trial_blocks_)
      throw std::logic_error("compqsim: trial quality offset outside held blocks");
    if (quality_written_[offset])
      throw std::logic_error("compqsim: trial quality written twice");
    quality_written_[offset] = std::uint8_t{1};
    trial_quality_[offset] = quality;
  }

  std::uint64_t device_bytes() const {
    return (banks_ ? banks_->allocated_bytes() : 0) + codecs_.capacity() +
           orbit_alias_trial_.device_bytes() + orbit_reload_items_.bytes + audit_result_.bytes +
           (codecs_.has_codec() ? codecs_.codec()->workspace_bytes() : 0) +
           (structure_codec_ ? backend::hip::NativeStructureCodec::device_bytes(structure_capacity_) : 0);
  }

  std::uint64_t host_bytes() const {
    return (staging_ ? 4 * staging_->slot_bytes() : 0) +
           (codecs_.has_codec() ? codecs_.codec()->host_workspace_bytes() : 0) +
           std::uint64_t(trial_quality_.capacity()) * sizeof(compression::BlockQuality) +
           std::uint64_t(quality_written_.capacity()) * sizeof(std::uint8_t) +
           (structure_codec_ ? backend::hip::NativeStructureCodec::host_bytes(structure_capacity_) : 0);
  }

  void publish_ledger(std::uint64_t device, std::uint64_t host) {
    auto& manager = memory::MemoryManager::instance();
    if (device != ledger_device_bytes_) {
      manager.note_external_device_usage(options_.device_id, ledger_key_, device);
      ledger_device_bytes_ = device;
    }
    if (host != ledger_host_bytes_) {
      manager.note_external_host_usage(ledger_key_, host);
      ledger_host_bytes_ = host;
    }
  }

  void report_ledger() {
    publish_ledger(device_bytes(), host_bytes());
  }

  double audit_energy(std::uint64_t amplitudes, hipStream_t stream) {
    if (!norm_audit_ || !amplitudes || !audit_result_.data) return 0.0;
    if (amplitudes > ws_amplitudes_) amplitudes = ws_amplitudes_;
    auto* out = static_cast<double*>(audit_result_.data);
    if (workspace_layout_ == WorkspaceLayout::kSoA)
      hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kSoA>), dim3(1),
                         dim3(kAuditThreads), 0, stream,
                         backend::hip::as_const(workspace_view()), amplitudes, out);
    else
      hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kAoS>), dim3(1),
                         dim3(kAuditThreads), 0, stream,
                         backend::hip::as_const(workspace_view()), amplitudes, out);
    hip_check(hipGetLastError(), "audit energy launch");
    double value = 0.0;
    hip_check(hipMemcpyAsync(&value, out, sizeof(value), hipMemcpyDeviceToHost, stream),
              "audit energy readback");
    hip_check(hipStreamSynchronize(stream), "audit energy synchronize");
    return value;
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
    structure_codec_.reset();
    codecs_.release();
    banks_.reset();
    if (device_start_) static_cast<void>(hipEventDestroy(device_start_));
    if (device_end_) static_cast<void>(hipEventDestroy(device_end_));
    if (stream_) static_cast<void>(hipStreamDestroy(stream_));
    stream_ = nullptr;
    if (device_selected_) publish_ledger(0, 0);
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
  CodecSession codecs_;
  backend::hip::orbit_alias::Trial orbit_alias_trial_;
  bool cross_card_alias_ = false;
  backend::hip::DeviceBuffer orbit_reload_items_;
  std::unique_ptr<backend::hip::NativeStructureCodec> structure_codec_;
  std::vector<compression::CompressedBlock> remote_alias_owners_;
  std::size_t structure_capacity_ = 0;
  std::size_t batch_width_ = 0;
  std::size_t bucket_reload_groups_ = 0, bucket_reload_saved_dispatches_ = 0;
  std::vector<backend::hip::NativeDecodeItem> native_reload_items_;
  const void* planar_source_ = nullptr;
  std::uint64_t result_token_ = 0;
  bool result_consumed_ = false;
  bool collect_quality_ = false;
  bool exact_trial_ = false;
  std::size_t held_trial_blocks_ = 0;
  std::uint64_t stage_blocks_per_group_ = 0;
  int stage_rank_count_ = 1;
  std::vector<compression::BlockQuality> trial_quality_;
  std::vector<std::uint8_t> quality_written_;
  bool group_bound_ = false;
  std::uint64_t bound_group_ = 0;
  std::uint64_t bound_slice_begin_ = 0;
  double window_direction_ = 0.;
  compression::WindowBudgetLedger budget_ledger_;
  std::optional<compression::WindowBudgetLedger::GroupCredit> group_credit_;

  const compression::WindowBudgetLedger::GroupCredit& active_group_credit() const {
    if (!group_credit_)
      throw std::logic_error("compqsim: lossy group budget not begun");
    return *group_credit_;
  }
  compression::WindowBudgetLedger::GroupCredit& active_group_credit() {
    return const_cast<compression::WindowBudgetLedger::GroupCredit&>(
        static_cast<const HipExecutionContext&>(*this).active_group_credit());
  }
  std::uint64_t unified_structure_rejected_ = 0;

  std::optional<stage_fidelity::CertifiedStageLimits> certified_stage_limits() const override {
    return budget_ledger_.certify_balance();
  }

  void unified_settle(std::uint64_t first_slot, std::size_t count,
      const std::optional<compression::unified_window::Moments>& final_moments) {
    namespace uw = compression::unified_window;
    uw::Moments moments;
    if (final_moments) {
      moments = *final_moments;
    } else {
      if (!group_bound_) throw std::logic_error("unified window statistics missing");
      const auto begin = bound_slice_begin_ + first_slot;
      if (begin + count > held_trial_blocks_)
        throw std::logic_error("unified window statistics missing");
      for (std::uint64_t i = begin; i < begin + count; ++i)
        moments.add(trial_quality_[static_cast<std::size_t>(i)].moments);
    }
    if (!budget_ledger_.settle(active_group_credit(), moments))
      throw std::logic_error("unified window writeback exceeded its allowance");
  }

  double budget_stage_energy_ = 0.;
  std::uint64_t budget_stage_amplitudes_ = 0;
  bool norm_audit_ = false;
  bool audit_gate_pending_ = false;
  double audit_gate_before_ = 0.0;
  double audit_stage_gate_before_energy_ = 0.0;
  double audit_stage_gate_after_energy_ = 0.0;
  backend::hip::DeviceBuffer audit_result_;
  std::unique_ptr<PinnedStaging> staging_;
  std::string ledger_key_;
  std::uint64_t ledger_device_bytes_ = 0, ledger_host_bytes_ = 0;
  double host_submit_ms_ = 0.0;
  bool device_window_open_ = false;
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
};

}  // namespace

ContextMemoryEstimate estimate_context_memory(const Options& options,
                                              const ExecutionPlan& plan) {
  using backend::hip::PlanarCodec;
  ContextMemoryEstimate result;
  const std::uint32_t b = plan.layout.block_qubits;
  if (b >= 29)
    throw std::invalid_argument("compqsim: FP32 Raw block exceeds the u32 payload limit");
  const std::uint64_t block_amplitudes = std::uint64_t{1} << b;
  const bool lossy = compression::is_lossy_codec(options.codec);
  const auto occupied_device = memory::MemoryManager::instance().device_occupied_bytes(
      options.device_id >= 0 ? options.device_id : 0);
  const std::uint64_t device_budget = options.device_memory_budget_mb
      ? (std::uint64_t(options.device_memory_budget_mb) << 20)
      : std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t device_room =
      device_budget > occupied_device ? device_budget - occupied_device : 0;
  const std::uint64_t host_budget = options.host_memory_budget_mb
      ? (std::uint64_t(options.host_memory_budget_mb) << 20)
      : std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t host_used =
      memory::MemoryManager::instance().host_usage().occupied_bytes();
  const std::uint64_t host_room = host_budget > host_used ? host_budget - host_used : 0;

  const auto base_profile = estimate_context_memory(options, plan, 0);
  const std::uint64_t ws_amplitudes = base_profile.workspace_bytes / sizeof(float2);
  const auto multigroup = std::any_of(plan.stages.begin(), plan.stages.end(),
      [&](const Stage& stage) {
        return b + stage.inner.size() < plan.layout.num_qubits;
      });
  const auto fits = [&](std::size_t width) {
    const auto profile = estimate_context_memory(options, plan, width);
    return profile.device_bytes(false) <= device_room &&
           profile.host_bytes() <= host_room;
  };
  std::size_t width = 0;
  if (lossy && options.fidelity_error_budget > 0.0 &&
      block_amplitudes <= (std::uint64_t{1} << 16)) {
    const auto limit = std::min<std::uint64_t>(
        ws_amplitudes / block_amplitudes, PlanarCodec::kNativeBatchBlocks);
    for (std::size_t candidate = limit; candidate >= 4; candidate /= 2) {
      if (fits(candidate)) {
        width = candidate;
        break;
      }
    }
    if (!width) width = 2;  // context will reject cleanly if even this fails
  }
  const auto profile = estimate_context_memory(options, plan, width);
  const bool second_bank = lossy && options.fidelity_error_budget > 0.0 && multigroup &&
      profile.workspace_bytes <=
          std::numeric_limits<std::uint64_t>::max() - profile.device_bytes(false) &&
      profile.device_bytes(false) + profile.workspace_bytes <= device_room;
  result.device_bytes = profile.device_bytes(second_bank);
  result.host_bytes = profile.host_bytes();
  result.batch_width = width;
  result.second_bank = second_bank;
  return result;
}

std::unique_ptr<ExecutionContext> create_execution_context(
    const Options& options, const ExecutionPlan& plan,
    const std::vector<compression::TemplateHintRecipe>& template_hints) {
  return std::make_unique<HipExecutionContext>(options, plan, template_hints);
}

std::unique_ptr<ExecutionContext> create_query_context(const Options& options,
                                                      const StateLayout& layout) {
  ExecutionPlan plan;
  plan.layout = layout;
  return std::make_unique<HipExecutionContext>(
      options, plan, std::vector<compression::TemplateHintRecipe>{});
}

}  // namespace compqsim
