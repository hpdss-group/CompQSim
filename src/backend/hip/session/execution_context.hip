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
#include "compression/compression_env.hpp"
#include "compression/quality/budget_ledger.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/engine/batch_backend.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"

#include "backend/hip/codec/planar_device_buffer.hpp"
#include "compression/envelope_format.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/hip_error.hpp"
#include "backend/hip/packet_copy.hpp"
#include "backend/hip/session/pinned_staging.hpp"
#include "backend/hip/session/workspace_banks.hpp"
#include "compression/quality/stage_quality_state.hpp"
#include "backend/hip/session/context_planning.hpp"
#include "backend/hip/codec/codec_session.hpp"

namespace compqsim {
namespace {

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
  }
  ~CachedContextResources() { release(); }
  CachedContextResources() = default;
  CachedContextResources(const CachedContextResources&) = delete;
  CachedContextResources& operator=(const CachedContextResources&) = delete;
  CachedContextResources(CachedContextResources&& o) noexcept
      : key(o.key),
        device_bytes(o.device_bytes),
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
    o.key.device_id = -1;
  }
  CachedContextResources& operator=(CachedContextResources&& o) noexcept {
    if (this != &o) {
      release();
      key = o.key;
      device_bytes = o.device_bytes;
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

  ~ContextResourcePool() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& kv : slots_) kv.second.release();
    slots_.clear();
  }

 private:
  mutable std::mutex mu_;
  std::unordered_map<int, CachedContextResources> slots_;
};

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

class HipExecutionContext : public ExecutionContext {
 public:
#include "backend/hip/session/execution_context_lifecycle.inc"
#include "backend/hip/session/execution_context_quality.inc"
#include "backend/hip/session/execution_context_codec.inc"
#include "backend/hip/session/execution_context_audit.inc"
#include "backend/hip/session/execution_context_internals.inc"
};

}  // namespace

std::uint64_t native_stage_traffic(const Stage& stage, const StateLayout& layout,
                                   std::uint64_t prior_mixing) {
  BlockGroupIterator groups(layout, stage.inner);
  const std::uint32_t ws_qubits =
      layout.block_qubits + static_cast<std::uint32_t>(stage.inner.size());

  // Build structural PreparedGate entries without trigonometric coefficients
  // (fused_gate_traffic inspects only gate types, qubit indices/masks, and workspace_scale).
  constexpr std::size_t kLightSkip = static_cast<std::size_t>(-1);
  struct LightOp {
    std::uint32_t select_bits[2];
    std::size_t indices[4] = {static_cast<std::size_t>(-1), static_cast<std::size_t>(-1), static_cast<std::size_t>(-1), static_cast<std::size_t>(-1)};
  };
  std::vector<PreparedGate> gates;
  std::vector<LightOp> ops;
  gates.reserve(stage.ops.size());
  bool direct = true;
  std::uint64_t selectors = 0;
  for (const auto& op : stage.ops) {
    if (op.select_bits[0] != kNoSelectBit || op.select_bits[1] != kNoSelectBit) {
      direct = false;
      for (auto bit : op.select_bits)
        if (bit != kNoSelectBit && (prior_mixing & (std::uint64_t{1} << bit)))
          selectors |= std::uint64_t{1} << groups.outer_bit_position(bit);
    }
  }
  if (!direct) ops.reserve(stage.ops.size());

  auto append_light = [&](const GateOp& src, bool unconditional) {
    GateType type = src.type;
    if (type == GateType::U3 && src.params[0] == 0. &&
        std::isfinite(src.params[1] + src.params[2])) {
      type = GateType::P;
    }
    const double p0 = (src.type == GateType::U3 && type == GateType::P)
                          ? (src.params[1] + src.params[2])
                          : src.params[0];
    if (p0 == 0. && (type == GateType::RX || type == GateType::RY ||
                     type == GateType::RZ || type == GateType::P)) {
      return;  // simplified to I, elided by GatePreparer
    }
    constexpr unsigned kFirstSparsePhaseBit = 4;
    if (unconditional && type == GateType::RZ && src.qubits[0] >= kFirstSparsePhaseBit) {
      type = GateType::P;
    }
    if (type == GateType::I) return;
    PreparedGate g{};
    g.type = type;
    g.q0 = src.qubits[0];
    g.mask0 = std::uint64_t{1} << g.q0;
    if (src.qubits.size() == 2) {
      g.q1 = src.qubits[1];
      g.mask1 = std::uint64_t{1} << g.q1;
    }
    gates.push_back(g);
  };

  for (const auto& op : stage.ops) {
    const bool unconditional =
        op.select_bits[0] == kNoSelectBit && op.select_bits[1] == kNoSelectBit;
    const auto start = gates.size();
    LightOp prepared{{op.select_bits[0], op.select_bits[1]}};
    for (unsigned slot = 0; slot < (unconditional ? 1u : 4u); ++slot) {
      const auto& effect = op.effects[slot];
      const auto index = gates.size();
      if (effect.kind == OpEffect::Kind::Gate) {
        append_light(effect.gate, unconditional);
      } else if (effect.kind == OpEffect::Kind::Scale &&
                 effect.scale != std::complex<double>(1., 0.)) {
        PreparedGate g{};
        g.type = GateType::I;
        g.workspace_scale = true;
        gates.push_back(g);
      }
      if (index != gates.size()) prepared.indices[slot] = index;
    }
    if (!direct && start != gates.size()) ops.push_back(prepared);
  }

  if (direct) {
    if (gates.empty()) return 0;
    return backend::hip::fused_gate_traffic(gates.data(), gates.size(), ws_qubits) * 8;
  }

  std::vector<PreparedGate> batch;
  batch.reserve(ops.size());
  std::uint64_t traffic = 0;
  const auto visit = [&](std::uint64_t group) {
    batch.clear();
    for (const auto& op : ops) {
      unsigned slot = 0;
      if (op.select_bits[0] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[0]);
      if (op.select_bits[1] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[1]) << 1;
      const auto index = op.indices[slot];
      if (index != kLightSkip) batch.push_back(gates[index]);
    }
    if (!batch.empty())
      traffic += backend::hip::fused_gate_traffic(batch.data(), batch.size(), ws_qubits);
  };
  if (__builtin_popcountll(selectors) <= 3) {
    for (auto set = selectors;; set = (set - 1) & selectors) {
      visit(set);
      if (!set) break;
    }
    return traffic * (8 >> __builtin_popcountll(selectors));
  }
  for (unsigned i = 0; i < 4; ++i) {
    const auto sample = (i * 0x9e3779b97f4a7c15ULL) & selectors;
    visit(sample);
    visit(selectors ^ sample);
  }
  return traffic;
}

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

ContextMemoryEstimate estimate_context_memory(
    const Options& options, const ExecutionPlan& plan,
    const ContextMemorySnapshot& snapshot, bool norm_audit) {
  const auto allocation = select_context_allocation(
      options, plan, context_geometry(plan), norm_audit, snapshot.rank_count,
      [&](std::uint64_t total) { return total <= snapshot.device_room_bytes; },
      [&](std::uint64_t total) { return total <= snapshot.host_room_bytes; });
  ContextMemoryEstimate result;
  result.device_bytes = allocation.profile.device_bytes(allocation.second_bank);
  result.host_bytes = allocation.profile.host_bytes();
  return result;
}

std::unique_ptr<ExecutionContext> create_execution_context(
    const Options& options, const ExecutionPlan& plan,
    const std::vector<StageProductPrior>& stage_priors,
    const compression::RuntimeSwitches& runtime_switches, std::size_t rank_count) {
  return std::make_unique<HipExecutionContext>(
      options, plan, stage_priors, runtime_switches, rank_count);
}

std::unique_ptr<QueryContext> create_query_context(const Options& options,
                                                      const StateLayout& layout) {
  ExecutionPlan plan;
  plan.layout = layout;
  return std::make_unique<HipExecutionContext>(
      options, plan, std::vector<StageProductPrior>{},
      compression::RuntimeSwitches{});
}

}  // namespace compqsim
