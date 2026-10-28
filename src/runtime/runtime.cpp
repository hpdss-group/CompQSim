#include "runtime/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

struct HostScratchLease {
  std::string key;
  HostScratchLease(std::string name, std::uint64_t bytes) : key(std::move(name)) {
    memory::MemoryManager::instance().note_external_host_usage(key, bytes);
  }
  ~HostScratchLease() { memory::MemoryManager::instance().note_external_host_usage(key, 0); }
};

}  // namespace

// Host 预算 = 持久保留(在用)+ 池空闲保留 + 待提交载荷 + 每块元数据开销;
// 超限时先回收池空闲保留(空闲容量可回收)再复查。
// host_memory_budget_mb == 0 时不检查。口径(阶段②定稿):本 rank 持久
// 载荷与池保留总量;触发点不变(init + 每提交安全点),失败仍归执行类 Abort。
void check_host_budget(const CompressedState& state, const Options& options,
                       std::uint64_t pending_bytes, std::uint64_t block_count) {
  if (options.host_memory_budget_mb == 0) {
    return;
  }
  auto& manager = memory::MemoryManager::instance();
  (void)state;
  const std::uint64_t meta_overhead = manager.metadata_bytes() +
      block_count * (sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*));
  const auto total_required = [&] {
    const memory::Accounting host = manager.global_accounting(MemoryTier::kHost);
    return host.reserved_in_use + host.reserved_idle_retained + manager.external_host_bytes() + pending_bytes +
           meta_overhead;
  };
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  if (total_required() <= budget) {
    return;
  }
  // 超限:回收 Host 池空闲保留后复查(设备空闲与 Host 预算无关)。
  manager.reclaim_idle(false);
  if (total_required() > budget) {
    const memory::Accounting host = manager.global_accounting(MemoryTier::kHost);
    throw_invalid("host memory budget exceeded: required " +
                  std::to_string(total_required() >> 20) + " MiB (in-use " +
                  std::to_string(host.reserved_in_use >> 20) + " + idle " +
                  std::to_string(host.reserved_idle_retained >> 20) + " + pending " +
                  std::to_string(pending_bytes >> 20) + " + meta), budget " +
                  std::to_string(budget >> 20) + " MiB");
  }
}

namespace {

// Restore the original hipSZ ABS initialization: encode |0> and one zero
// template, then copy that native template to every remaining held block.
// Temporary and persistent buffers use the current budget/lease accounting.
void initialize_interleaved_abs(CompressedState& state, const Options& options,
                                ExecutionContext& context) {
  const auto& layout = state.layout();
  auto& manager = memory::MemoryManager::instance();
  const auto bytes = layout.block_bytes();
  check_host_budget(state, options, bytes, 0);
  HostScratchLease seed("interleaved-seed:" + std::to_string(state.storage_set()), bytes);
  std::vector<StateAmplitude> values(layout.block_amplitudes(), {0.0f, 0.0f});
  compression::BlockMeta raw_meta;
  raw_meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  raw_meta.payload_len = static_cast<std::uint32_t>(bytes);
  const compression::CodecParams requested = compression::HipSZParams{0, options.abs_error_bound, 0};
  context.upload_block(0, raw_meta, reinterpret_cast<const std::byte*>(values.data()), bytes);
  const auto zero_encoded = context.encode_block(0, layout.block_qubits, requested);
  if (zero_encoded.length != zero_encoded.meta.payload_len)
    throw_invalid("initialization: zero template encoded length mismatch");
  check_host_budget(state, options, zero_encoded.length, 0);
  HostScratchLease zero_host_lease("interleaved-zero:" + std::to_string(state.storage_set()),
                                   zero_encoded.length);
  std::vector<std::byte> zero_host(zero_encoded.length);
  context.persist(zero_encoded, zero_host.data(), zero_encoded.length);
  context.synchronize();

  // A temporary CompressedBlock owns the template lease, including exceptions.
  compression::CompressedBlock zero_device;
  zero_device.meta = zero_encoded.meta;
  zero_device.payload = manager.try_allocate_device(zero_encoded.length, options.device_id,
                                                     options.device_memory_budget_mb);
  if (!zero_device.payload.null()) {
    manager.device_allocator(options.device_id)->copy_h2d(zero_host.data(),
        manager.device_write(zero_device.payload, zero_encoded.length), zero_encoded.length);
  }
  for (std::uint64_t k = 0; k < state.initial_block_count(); ++k) {
    const auto id = state.initial_block_id(k);
    compression::CompressedBlock block;
    block.id = id;
    if (id != 0) {
      block.meta = zero_encoded.meta;
      check_host_budget(state, options, 0, 1);
      if (!zero_device.payload.null()) {
        block.payload = manager.try_allocate_device(block.meta.payload_len, options.device_id,
                                                     options.device_memory_budget_mb);
      }
      if (block.payload.null()) {
        check_host_budget(state, options, memory::MemoryManager::round_capacity(block.meta.payload_len), 1);
        block.payload = manager.allocate_payload(block.meta.payload_len);
        std::memcpy(manager.host_write(block.payload, block.meta.payload_len), zero_host.data(),
                    block.meta.payload_len);
      } else {
        manager.device_allocator(options.device_id)->copy_d2d(
            manager.device_write(block.payload, block.meta.payload_len),
            manager.device_read(zero_device.payload), block.meta.payload_len);
        if constexpr (kProfiling) context.stats().bytes_h2d += block.meta.payload_len;
      }
    } else {
      values[0] = {1.0f, 0.0f};
      context.upload_block(0, raw_meta, reinterpret_cast<const std::byte*>(values.data()), bytes);
      const auto encoded = context.encode_block(0, layout.block_qubits, requested);
      if (encoded.length != encoded.meta.payload_len)
        throw_invalid("initialization: encoded length mismatch");
      block.meta = encoded.meta;
      check_host_budget(state, options, 0, 1);
      block.payload = manager.try_allocate_device(encoded.length, options.device_id,
                                                   options.device_memory_budget_mb);
      if (block.payload.null()) {
        check_host_budget(state, options, memory::MemoryManager::round_capacity(encoded.length), 1);
        block.payload = manager.allocate_payload(encoded.length);
        context.persist(encoded, manager.host_write(block.payload, encoded.length), encoded.length);
      } else {
        context.persist_to_device(encoded, manager.device_write(block.payload, encoded.length),
                                  encoded.length);
      }
      context.synchronize();
    }
    if constexpr (kContractChecks || kProfiling) state.note_transient(block.meta.payload_len);
    state.publish(std::move(block));
  }
  if (state.held_count() != state.initial_block_count())
    throw_invalid("initialization: interleaved state incomplete");
  context.stats().encode_round_error_bounds.push_back(options.abs_error_bound);
}

}  // namespace

void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context) {
  [[maybe_unused]] const auto t0 = profile_now();
  if (options.codec == compression::kCodecHipSZ &&
      options.error_control == ErrorControl::kAbsolute &&
      options.hipsz_layout == HipSZLayout::kInterleaved) {
    initialize_interleaved_abs(state, options, context);
    if constexpr (kProfiling) context.stats().init_wall_ms = ms_since(t0);
    return;
  }
  const auto& layout = state.layout();
  auto& manager = memory::MemoryManager::instance();
  for (std::uint64_t k = 0; k < state.initial_block_count(); ++k) {
    const BlockId id = state.initial_block_id(k);
    compression::CompressedBlock block;
    block.id = id;
    block.meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
    // Initialization is exact and outside the stage budget. A zero marker avoids
    // materializing all empty blocks without introducing unbudgeted compression.
    if (id != 0 && options.codec != compression::kCodecRaw) {
      check_host_budget(state, options, 0, 1);
      block.meta.codec = compression::kCodecZero;
      block.meta.params = compression::ZeroParams{};
    } else {
      block.meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
      check_host_budget(state, options, layout.block_bytes(), 1);
      HostScratchLease seed("seed:" + std::to_string(state.storage_set()), layout.block_bytes());
      std::vector<StateAmplitude> values(layout.block_amplitudes(), {0.0f, 0.0f});
      if (id == 0) values[0] = {1.0f, 0.0f};
      block.payload = manager.try_allocate_device(layout.block_bytes(), options.device_id,
                                                   options.device_memory_budget_mb);
      if (block.payload.null()) {
        check_host_budget(state, options, layout.block_bytes(), 1);
        block.payload = manager.allocate_payload(layout.block_bytes());
        std::memcpy(manager.host_write(block.payload, layout.block_bytes()), values.data(),
                    layout.block_bytes());
      } else {
        manager.device_allocator(options.device_id)->copy_h2d(
            values.data(), manager.device_write(block.payload, layout.block_bytes()),
            layout.block_bytes());
        if constexpr (kProfiling) context.stats().bytes_h2d += layout.block_bytes();
      }
    }
    state.publish(std::move(block));
  }
  if (state.held_count() != state.initial_block_count())
    throw_invalid("initialization: state incomplete");
  if constexpr (kProfiling) context.stats().init_wall_ms = ms_since(t0);
  context.stats().encode_round_error_bounds.push_back(0.0);
}

StagePreparation prepare_stage(const Stage& stage, std::uint32_t block_qubits) {
  StagePreparation prep;
  prep.ws_qubits = block_qubits + static_cast<std::uint32_t>(stage.inner.size());
  std::vector<GateOp> local_ops;
  prep.effect_index.resize(stage.ops.size());
  for (std::size_t oi = 0; oi < stage.ops.size(); ++oi) {
    const StageOp& op = stage.ops[oi];
    prep.effect_index[oi].fill(-1);
    for (int slot = 0; slot < 4; ++slot) {
      if (op.effects[slot].kind == OpEffect::Kind::Gate) {
        prep.effect_index[oi][slot] = static_cast<int>(local_ops.size());
        local_ops.push_back(op.effects[slot].gate);
      }
    }
  }
  prep.prepared = prepare_gates(local_ops, prep.ws_qubits);
  return prep;
}

void submit_gate_template(const Stage& stage, const StagePreparation& prep,
                          const BlockGroupIterator& it, std::uint64_t group,
                          ExecutionContext& context) {
  std::vector<PreparedGate> batch;
  for (std::size_t oi = 0; oi < stage.ops.size(); ++oi) {
    const StageOp& op = stage.ops[oi];
    int slot = 0;
    if (op.select_bits[0] != kNoSelectBit) {
      slot |= static_cast<int>(it.outer_value(group, op.select_bits[0]));
    }
    if (op.select_bits[1] != kNoSelectBit) {
      slot |= static_cast<int>(it.outer_value(group, op.select_bits[1])) << 1;
    }
    const OpEffect& effect = op.effects[slot];
    if (effect.kind == OpEffect::Kind::Gate) {
      const int idx = prep.effect_index[oi][slot];
      batch.push_back(prep.prepared[static_cast<std::size_t>(idx)]);
    } else if (effect.kind == OpEffect::Kind::Scale) {
      if (!batch.empty()) {
        context.apply_gates_ws(batch.data(), batch.size(), prep.ws_qubits);
        batch.clear();
      }
      context.scale_working_set(effect.scale);
    }
    // Skip:只跳过当前操作
  }
  if (!batch.empty()) {
    context.apply_gates_ws(batch.data(), batch.size(), prep.ws_qubits);
  }
}

}  // namespace compqsim
