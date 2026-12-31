#pragma once
// HipExecutionContext 内部类声明与资源池定义(供 session 多编译单元共享)。
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/gate_group.hpp"
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/reload_block.hpp"
#include "backend/workspace_layout.hpp"
#include "build_config.hpp"
#include "compression/quality/alias_selection.hpp"
#include "compression/quality/window_encoder.hpp"
#include "compression/block_format.hpp"
#include "compression/native_packet.hpp"
#include "core/startup_env.hpp"
#include "compression/quality/budget_ledger.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"

#include "backend/hip/codec/planar_device_buffer.hpp"
#include "compression/envelope_format.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/hip_error.hpp"
#include "core/packet_copies.hpp"
#include "backend/hip/session/pinned_staging.hpp"
#include "backend/hip/session/workspace_banks.hpp"
#include "compression/quality/stage_quality_state.hpp"
#include "backend/hip/session/context_planning.hpp"
#include "backend/hip/codec/codec_session.hpp"


namespace compqsim {
namespace hip_session_detail {

using namespace context_planning;
// Idle memory buys the same amount of physical and quota headroom. Live
// packets and unused segments of a partly leased page remain fully charged.
struct DeviceAdmission {
  std::uint64_t occupied, budget, reclaimable, room;
  bool fits(std::uint64_t required) const noexcept { return required <= room; }
};

class PinnedIntBuffer {
 public:
  PinnedIntBuffer() = default;
  ~PinnedIntBuffer() { reset(); }
  PinnedIntBuffer(const PinnedIntBuffer&) = delete;
  PinnedIntBuffer& operator=(const PinnedIntBuffer&) = delete;
  PinnedIntBuffer(PinnedIntBuffer&& o) noexcept
      : data_(o.data_), size_(o.size_), cap_(o.cap_) {
    o.data_ = nullptr;
    o.size_ = 0;
    o.cap_ = 0;
  }
  PinnedIntBuffer& operator=(PinnedIntBuffer&& o) noexcept {
    if (this != &o) {
      reset();
      data_ = o.data_;
      size_ = o.size_;
      cap_ = o.cap_;
      o.data_ = nullptr;
      o.size_ = 0;
      o.cap_ = 0;
    }
    return *this;
  }

  void ensure(std::size_t n) {
    if (n > cap_) {
      int* ptr = nullptr;
      hip_check(hipHostMalloc(&ptr, n * sizeof(int), hipHostMallocDefault),
                "hipHostMalloc(resident_status)");
      if (data_) static_cast<void>(hipHostFree(data_));
      data_ = ptr;
      cap_ = n;
    }
    size_ = n;
  }
  void clear() noexcept { size_ = 0; }
  void reset() noexcept {
    if (data_) static_cast<void>(hipHostFree(data_));
    data_ = nullptr;
    size_ = 0;
    cap_ = 0;
  }
  int* data() noexcept { return data_; }
  const int* data() const noexcept { return data_; }
  int& operator[](std::size_t i) noexcept { return data_[i]; }
  int operator[](std::size_t i) const noexcept { return data_[i]; }
  std::size_t size() const noexcept { return size_; }
  std::size_t capacity() const noexcept { return size_; }

 private:
  int* data_ = nullptr;
  std::size_t size_ = 0;
  std::size_t cap_ = 0;
};

struct ContextResourceKey {
  int device_id = -1;
  WorkspaceLayout layout = WorkspaceLayout::kAoS;
  std::uint64_t ws_bytes = 0;
  bool second_bank = false;
  bool lossy = false;
  compression::Representation representation = compression::Representation::kRaw;
  std::uint64_t block_amplitudes = 0;
  std::size_t batch_width = 0;
  bool dither_key_replay = false;
  std::uint64_t encoded_io_bytes = 0;
  std::size_t structure_capacity = 0;
  std::uint64_t staging_slot_bytes = 0;
  std::uint64_t alias_reload_bytes = 0;
  bool norm_audit = false;

  bool operator==(const ContextResourceKey& o) const noexcept {
    return device_id == o.device_id && layout == o.layout && ws_bytes == o.ws_bytes &&
           second_bank == o.second_bank && lossy == o.lossy &&
           representation == o.representation && block_amplitudes == o.block_amplitudes &&
           batch_width == o.batch_width && dither_key_replay == o.dither_key_replay &&
           encoded_io_bytes == o.encoded_io_bytes &&
           structure_capacity == o.structure_capacity &&
           staging_slot_bytes == o.staging_slot_bytes &&
           alias_reload_bytes == o.alias_reload_bytes && norm_audit == o.norm_audit;
  }
};

struct CachedContextResources {
  ContextResourceKey key{};
  std::uint64_t device_bytes = 0;
  std::uint64_t host_bytes = 0;
  hipStream_t stream = nullptr;
  std::unique_ptr<WorkspaceBanks> banks;
  CodecSession codecs;
  std::unique_ptr<backend::hip::NativeStructureCodec> structure_codec;
  std::unique_ptr<PinnedStaging> staging;
  backend::hip::DeviceBuffer orbit_reload_items;
  backend::hip::DeviceBuffer audit_result;
  PinnedIntBuffer resident_status;

  void release() noexcept {
    if (key.device_id >= 0) static_cast<void>(hipSetDevice(key.device_id));
    staging.reset();
    audit_result.reset();
    orbit_reload_items.reset();
    structure_codec.reset();
    codecs.release();
    banks.reset();
    resident_status.reset();
    if (stream) {
      static_cast<void>(hipStreamDestroy(stream));
      stream = nullptr;
    }
    device_bytes = 0;
    host_bytes = 0;
  }
  ~CachedContextResources() { release(); }
  CachedContextResources() = default;
  CachedContextResources(const CachedContextResources&) = delete;
  CachedContextResources& operator=(const CachedContextResources&) = delete;
  CachedContextResources(CachedContextResources&& o) noexcept
      : key(o.key),
        device_bytes(o.device_bytes),
        host_bytes(o.host_bytes),
        stream(o.stream),
        banks(std::move(o.banks)),
        codecs(std::move(o.codecs)),
        structure_codec(std::move(o.structure_codec)),
        staging(std::move(o.staging)),
        orbit_reload_items(std::move(o.orbit_reload_items)),
        audit_result(std::move(o.audit_result)),
        resident_status(std::move(o.resident_status)) {
    o.stream = nullptr;
    o.device_bytes = 0;
    o.host_bytes = 0;
    o.key.device_id = -1;
  }
  CachedContextResources& operator=(CachedContextResources&& o) noexcept {
    if (this != &o) {
      release();
      key = o.key;
      device_bytes = o.device_bytes;
      host_bytes = o.host_bytes;
      stream = o.stream;
      banks = std::move(o.banks);
      codecs = std::move(o.codecs);
      structure_codec = std::move(o.structure_codec);
      staging = std::move(o.staging);
      orbit_reload_items = std::move(o.orbit_reload_items);
      audit_result = std::move(o.audit_result);
      resident_status = std::move(o.resident_status);
      o.stream = nullptr;
      o.device_bytes = 0;
      o.host_bytes = 0;
      o.key.device_id = -1;
    }
    return *this;
  }
};

class ContextResourcePool {
 public:
  static ContextResourcePool& instance() {
    static_cast<void>(WorkspaceBankPool::instance());
    static ContextResourcePool pool;
    return pool;
  }

  std::optional<CachedContextResources> acquire(const ContextResourceKey& key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = slots_.find(key.device_id);
    if (it != slots_.end() && it->second.key == key) {
      auto res = std::move(it->second);
      slots_.erase(it);
      return res;
    }
    return std::nullopt;
  }

  void evict(int device_id) noexcept {
    std::optional<CachedContextResources> dropped;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = slots_.find(device_id);
      if (it != slots_.end()) {
        dropped = std::move(it->second);
        slots_.erase(it);
      }
    }
    if (dropped) dropped->release();
  }

  void release(CachedContextResources&& res) noexcept {
    std::optional<CachedContextResources> replaced;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = slots_.find(res.key.device_id);
      if (it != slots_.end()) {
        replaced = std::move(it->second);
        it->second = std::move(res);
      } else {
        slots_.emplace(res.key.device_id, std::move(res));
      }
    }
    if (replaced) replaced->release();
  }

  std::uint64_t cached_bytes(int device_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = slots_.find(device_id);
    return it == slots_.end() ? 0 : it->second.device_bytes;
  }

  std::uint64_t cached_host_bytes(int device_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = slots_.find(device_id);
    return it == slots_.end() ? 0 : it->second.host_bytes;
  }

  bool matches(int device_id, const ContextResourceKey& key) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = slots_.find(device_id);
    return it != slots_.end() && it->second.key == key;
  }

  ~ContextResourcePool() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& kv : slots_) kv.second.release();
    slots_.clear();
  }

 private:
  mutable std::mutex mu_;
  std::unordered_map<int, CachedContextResources> slots_;
};


DeviceAdmission device_admission(const Options& options);

class HipExecutionContext : public ExecutionContext {
 public:
  HipExecutionContext(const Options& options, const ExecutionPlan& plan,
                      const std::vector<StageProductPrior>& stage_priors,
                      const RuntimeSwitches& runtime_switches,
                      std::size_t rank_count = 1);
  ~HipExecutionContext() override { release_resources(); }
  HipExecutionContext(const HipExecutionContext&) = delete;
  HipExecutionContext& operator=(const HipExecutionContext&) = delete;
  std::uint64_t workspace_amplitudes() const override { return ws_amplitudes_; }
  bool stage_pipeline_enabled() const noexcept override;
  void select_group_workspace(unsigned bank) override;
  bool successor_ready() const override;
  void begin_overlap_gates() override;
  void end_overlap_gates() override;
  void prefetch_screen() override;
  void wait_overlap_gates() override;
  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override;
  void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                           const void* payload, std::uint64_t len) override;
  void set_valid_range(std::uint64_t amplitudes) override;
  void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) override;
  void clear_zero_slots(backend::hip::ComplexView output, std::size_t count, hipStream_t queue);
  void validate_zero(std::uint64_t rank, const compression::CompressedBlock& block) const;
  std::size_t reload_zero_run(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining);
  std::size_t reload_group_native(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override;
  std::size_t reload_native_blocks(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t count, const std::uint64_t* ranks);
  void decode_batch_to_views(
      const std::vector<std::pair<const compression::CompressedBlock*,
                                  backend::hip::ComplexView>>& items,
      std::size_t* streams_out = nullptr);
  bool can_batch_structures() const;
  bool can_refill_group(std::uint64_t blocks) const override;
  void offer_refill(std::vector<const compression::CompressedBlock*> inputs) override;
  void refill_released(std::size_t released);
  std::size_t reload_resident(std::uint64_t first_rank,
                              const compression::CompressedBlock* const* blocks,
                              std::size_t available, const std::uint64_t* ranks = nullptr,
                              bool require_all = false, std::size_t released = 0);
  void consume_resident(std::size_t count, hipStream_t queue);
  void drain_resident_scratch();
  void finish_resident();
  std::size_t reload_group_native_bucketed(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override;
  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override;
  void scale_working_set(std::complex<double> factor) override;
  CompressionCounters compression_counters() const override;
  void configure_orbit_group_order(const pauli_orbit::Mask& mask, std::uint64_t group_xor,
                                   std::uint64_t slot_xor, std::uint64_t local_xor) override;
  void replace_remote_alias_owners(
      std::vector<compression::CompressedBlock> owners) override;
  void store_remote_alias_owner(compression::CompressedBlock owner) override;
  void release_remote_alias_owner(BlockId id) override;
  const compression::CompressedBlock* remote_alias_owner(BlockId id) const override;
  void observe_orbit_alias_group(std::uint64_t group, const BlockId* ids, std::size_t count) override;
  std::size_t finalize_orbit_alias_group(
      std::uint64_t group, std::vector<compression::CompressedBlock>& blocks,
      const compression::CompressedBlock* const* owner_blocks) override;
  void begin_group(std::uint64_t group) override;
  void end_group() override;
  void cancel_group() noexcept override;
  void apply_orbit_alias(std::uint64_t rank, const compression::OrbitAliasParams& alias) override;
  std::size_t orbit_alias_batch_width() const override;
  void apply_orbit_alias_batch(std::uint64_t first, const compression::OrbitAliasParams* aliases,
                               std::size_t count) override;
  void begin_compression_stage(const CompressionStageConfig& stage) override;
  void write_zero_quality(std::uint64_t group, std::size_t count) override;
  std::vector<compression::BlockQuality> take_trial_quality() override;
  StageQualityRecords take_quality_for_reduction() override;
  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits) override;
  backend::hip::PlanarWindowBudget planar_window_budget() const;
  struct EncodeWindow {
    std::vector<backend::hip::ConstComplexView> inputs;
    backend::hip::PlanarWindowBudget budget;
    std::uint64_t first_rank=0;
    unsigned bank=0;
    std::size_t next=0;
    // 逐槽计划(单一真源,按原始槽位顺序):每槽来源决定取包后端,最终表示
    // 由取回结果的 BlockMeta 决定。generic_prepared/generic_submitted 只
    // 描述当前 Planar 备包集合(掩码提交的实际子集),不是选择标记。
    compression::WindowPlan plan;
    bool plan_active=false;
    bool generic_prepared=false;
    std::vector<char> generic_submitted;
    // Actual writeback moments accumulated per consumed slot; settlement
    // uses these (not the prepare-time precheck moments) so ledger
    // accounting always matches what was written.
    compression::unified_window::Moments actual_moments;
    void (*after_submit)(void*)=nullptr;
    void* after_user=nullptr;
    bool after_fired=false;
    void fire_after_submit() {
      if (!after_fired && after_submit) { after_fired=true; after_submit(after_user); }
    }
    static void forward_after_submit(void* self) {
      static_cast<EncodeWindow*>(self)->fire_after_submit();
    }

    bool pending() const { return next<inputs.size(); }
  } encode_window_;
  struct StructureStockStats {
    std::size_t prepared=0, committed=0, discarded=0;
  } structure_stock_stats_;
  std::size_t prepare_window_codec(const BlockId* ids, std::size_t consecutive,
                                   void (*after_submit)(void*), void* user);
  bool encode_batch_pending() const override { return encode_window_.pending(); }
  void prepare_group_encode_batch_for_ids(std::uint64_t first_rank, std::uint64_t remaining,
      const BlockId* ids, void (*after_submit)(void*), void* user) override;
  void persist(const EncodedResult& result, std::byte* destination, std::uint64_t capacity) override;
  void persist_to_device(const EncodedResult& result, void* destination,
                         std::uint64_t capacity) override;
  void persist_async(const EncodedResult& result, std::byte* destination,
                     std::uint64_t capacity) override;
  bool poll_persists() override { return staging_->poll_all_downloads(); }
  void read_workspace_range(std::uint64_t first_amplitude, std::byte* output,
                            std::uint64_t bytes) override;
  void read_workspace(std::byte* output, std::uint64_t bytes) override;
  void synchronize() override;
  void audit_begin_gate_group() override;
  void audit_end_gate_group() override;
  void audit_take_gate_energies(double& before, double& after) override;
  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }
 private:
  bool dither_key_replay_ = false;  // 构造期 runtime_switches 快照(PlanarCodec 重放透传)
  PacketCopies<backend::hip::PlanarCodec::kNativeBatchBlocks> packet_copies_{};
  unsigned copy_count_ = 0;
  void finish_persist();
  void flush_packet_copies();
  static std::uint64_t checked_sum(std::uint64_t a, std::uint64_t b);
  static double milliseconds_since(std::chrono::steady_clock::time_point start);
  void require_device_capacity(std::uint64_t required, DeviceAdmission capacity) const;
  void require_device_capacity(std::uint64_t required) const;
  bool host_capacity_fits(std::uint64_t additional) const;
  void require_host_capacity(std::uint64_t additional) const;
  void record_batch_width(std::size_t blocks, std::size_t streams);
  void verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const;
  void ensure_payload_codec(const compression::BlockMeta& meta);
  void ensure_native_codec();
  void validate_meta(const compression::BlockMeta& meta) const;
  void* upload_destination(std::uint64_t rank, const compression::BlockMeta& meta);
  void decode_soa_raw_upload(std::uint64_t rank, const compression::BlockMeta& meta);
  void read_workspace_transfer(std::uint64_t first_amplitude, std::byte* output,
                               std::uint64_t bytes);
  void validate_upload(std::uint64_t rank, const compression::BlockMeta& meta, std::uint64_t len) const;
  void validate_persist(const EncodedResult& result, const void* destination,
                        std::uint64_t capacity) const;
  const void* result_source(const EncodedResult& result) const;
  std::uint64_t issue_result_token();
  std::uint64_t device_bytes() const;
  std::uint64_t host_bytes() const;
  void publish_ledger(std::uint64_t device, std::uint64_t host);
  void report_ledger();
  double audit_energy(std::uint64_t amplitudes, hipStream_t stream);
  void validate_slot(std::uint64_t rank) const;
  backend::hip::ComplexView workspace_view() const;
  backend::hip::ComplexView slot_view(std::uint64_t rank) const;
  void* slot_ptr(std::uint64_t rank) const;
  void require_consumed() const;
  void ensure_device_window();
  void release_resources() noexcept;
  Options options_;
  WorkspaceLayout workspace_layout_ = WorkspaceLayout::kAoS;
  RunStats stats_;
  std::uint32_t layout_b_ = 0;
  std::size_t narrow_begin_ = 0;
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
  backend::hip::DeviceBuffer orbit_reload_items_;
  std::unique_ptr<backend::hip::NativeStructureCodec> structure_codec_;
  std::unordered_map<BlockId, compression::CompressedBlock> remote_alias_owners_;
  std::size_t structure_capacity_ = 0;
  std::uint64_t prior_accounting_bytes_ = 0;
  std::size_t batch_width_ = 0;
  bool pace_encode_ = false;
  bool prime_workers_ = false;
  const void* planar_source_ = nullptr;
  struct Refill {
    std::vector<const compression::CompressedBlock*> inputs;
    std::size_t issued = 0;
  } refill_;
  PinnedIntBuffer resident_status_;
  ContextResourceKey pool_key_{};
  bool pool_eligible_ = false;
  std::size_t resident_pending_ = 0;
  bool resident_refilled_ = false;
  unsigned resident_bank_ = 0;
  std::uint64_t result_token_ = 0;
  bool result_consumed_ = false;
  StageQualityState quality_state_;
  double window_direction_ = 0.;
  compression::WindowBudgetLedger budget_ledger_;
  backend::hip::GatePlanHitCounters gate_plan_hits_{};
  std::optional<stage_fidelity::CertifiedStageLimits> certified_stage_limits() const override;
  void unified_settle(std::uint64_t first_slot, std::size_t count,
      const std::optional<compression::unified_window::Moments>& final_moments);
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
  std::uint64_t quality_reservation_bytes_ = 0;
  double host_submit_ms_ = 0.0;
  bool device_window_open_ = false;
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
};

}  // namespace hip_session_detail
}  // namespace compqsim
