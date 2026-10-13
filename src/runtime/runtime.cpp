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
  const StorageStats storage = state.storage_statistics();
  const std::uint64_t meta_overhead =
      (storage.block_count + block_count) * sizeof(compression::BlockMeta);
  const auto total_required = [&] {
    const memory::Accounting host = manager.global_accounting(MemoryTier::kHost);
    return host.reserved_in_use + host.reserved_idle_retained + pending_bytes +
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

void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context) {
  [[maybe_unused]] const auto t0 = profile_now();
  const StateLayout& layout = state.layout();
  const compression::CodecParams requested =
      compression::make_requested_params(options.codec, options.abs_error_bound);
  const bool identity_host_path =
      std::holds_alternative<compression::RawParams>(requested);

  const std::uint64_t block_amps = layout.block_amplitudes();

  // 各 rank 只构造自己持有的块(归属枚举经 placement:owned id = rank + k·R,
  // k 升序插入)。
  const BlockPlacement& placement = state.placement();
  for (std::uint64_t k = 0; k < state.owned_block_count(); ++k) {
    const BlockId id = placement.owned_id(state.shard_rank(), k);
    // 纯数据块:块 0 的振幅 0 为 1,其余全零。
    std::vector<Amplitude> amps(block_amps, Amplitude(0.0, 0.0));
    if (id == 0) {
      amps[0] = Amplitude(1.0, 0.0);
    }

    if (identity_host_path) {
      // Raw 恒等编码:零设备操作,直接构造载荷字节(池分配;本 rank 持有
      // 即潜在自身路径,先试设备驻留,无路径降级 Host)。
      compression::BlockMeta meta;
      meta.codec = compression::kCodecRaw;
      meta.format_version = compression::kFormatVersion;
      meta.amplitude_count = static_cast<std::uint32_t>(block_amps);
      meta.payload_len = static_cast<std::uint32_t>(block_amps * 16);
      meta.params = compression::RawParams{};
      auto& manager = memory::MemoryManager::instance();
      BufferHandle handle = manager.try_allocate_device(
          meta.payload_len, options.device_id, options.device_memory_budget_mb);
      compression::CompressedBlock block;
      block.id = id;
      block.meta = meta;
      if (handle.null()) {
        handle = manager.allocate_payload(meta.payload_len);
        std::memcpy(manager.host_write(handle, meta.payload_len), amps.data(),
                    meta.payload_len);
      } else {
        // Raw 载荷即振幅字节:分配器直拷 H2D 落设备驻留缓冲(不经工作集
        // 槽/编码调用 —— 恒等编码无设备计算)。
        memory::DeviceAllocator* allocator =
            manager.device_allocator(options.device_id);
        allocator->copy_h2d(amps.data(), manager.device_write(handle,
                                                              meta.payload_len),
                            meta.payload_len);
        if constexpr (kProfiling) {
          context.stats().bytes_h2d += meta.payload_len;
        }
      }
      block.payload = handle;
      state.replace_block(std::move(block));
      continue;
    }

    // 有损编码:上传槽位 0(Raw 载荷即振幅字节)→ 设备编码 → 显式结果
    // → persist 到池缓冲(Raw 回退按 Raw 长度)。
    compression::BlockMeta raw_meta;
    raw_meta.codec = compression::kCodecRaw;
    raw_meta.format_version = compression::kFormatVersion;
    raw_meta.amplitude_count = static_cast<std::uint32_t>(block_amps);
    raw_meta.payload_len = static_cast<std::uint32_t>(block_amps * 16);
    raw_meta.params = compression::RawParams{};
    context.upload_block(0, raw_meta,
                         reinterpret_cast<const std::byte*>(amps.data()),
                         raw_meta.payload_len);
    const EncodedResult encoded =
        context.encode_block(0, layout.block_qubits, requested);
    if (encoded.meta.payload_len != encoded.length) {
      throw_invalid("initialization: encoded length mismatch");
    }
    compression::CompressedBlock block;
    block.id = id;
    block.meta = encoded.meta;
    auto& manager = memory::MemoryManager::instance();
    block.payload = manager.try_allocate_device(encoded.length, options.device_id,
                                                options.device_memory_budget_mb);
    if (block.payload.null()) {
      block.payload = manager.allocate_payload(encoded.length);
      context.persist(encoded,
                      manager.host_write(block.payload, encoded.length),
                      encoded.length);
    } else {
      context.persist_to_device(
          encoded, manager.device_write(block.payload, encoded.length),
          encoded.length);
    }
    context.synchronize();
    if constexpr (kContractChecks || kProfiling) {
      state.note_transient(encoded.length);  // 初始化期暂存峰值:仅契约/统计构建维护
    }
    state.replace_block(std::move(block));
  }

  if (!state.complete()) {
    throw_invalid("initialization: state incomplete");
  }
  if constexpr (kProfiling) {
    context.stats().init_wall_ms = ms_since(t0);
  }
  // 初始化本身是一个编码轮次的约定误差界(Raw 轮为零);与统计开关无关。
  context.stats().encode_round_error_bounds.push_back(
      std::holds_alternative<compression::RawParams>(requested)
          ? 0.0
          : options.abs_error_bound);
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

std::vector<compression::CompressedBlock> execute_group(
    const Stage& stage, const StagePreparation& prep, const BlockGroupIterator& it,
    std::uint64_t group, const Options& options, ExecutionContext& context,
    const std::vector<const compression::CompressedBlock*>& inputs,
    const std::vector<bool>* device_outputs) {
  const std::uint64_t blocks_per_group = it.blocks_per_group();
  if (inputs.size() != blocks_per_group) {
    throw_invalid("execute_group: inputs size " + std::to_string(inputs.size()) +
                  " != blocks per group " + std::to_string(blocks_per_group));
  }
  if (prep.effect_index.size() != stage.ops.size()) {
    throw_invalid("execute_group: preparation does not match stage ops");
  }
  const std::uint32_t b = it.layout().block_qubits;
  const std::uint64_t block_bytes = it.layout().block_bytes();
  const compression::CodecParams requested =
      compression::make_requested_params(options.codec, options.abs_error_bound);
  // 容量校验上界 = 请求 codec 上界与 raw 块字节的较大者(回退载荷是
  // raw 字节,可超过 hipSZ 上界)。
  const std::uint64_t capacity_bound =
      std::max(compression::max_encoded_bytes(options.codec, b), block_bytes);

  // 输入:上传 → 解码,逐块完成(输入完成)。编码 IO 设备缓冲整组共用,
  // 必须“上传一块、解码一块”——后一块的上传会覆盖缓冲中前一块的载荷
  // (Raw 恒等解码不受影响,载荷直达各自的工作集槽位)。
  std::vector<BlockId> ids(static_cast<std::size_t>(blocks_per_group));
  for (std::uint64_t rank = 0; rank < blocks_per_group; ++rank) {
    const compression::CompressedBlock& block = *inputs[static_cast<std::size_t>(rank)];
    ids[static_cast<std::size_t>(rank)] = block.id;
    auto& manager = memory::MemoryManager::instance();
    if (block.payload.tier == MemoryTier::kDevice) {
      // 设备驻留输入:D2D 上传(不经 Host staging)。
      context.upload_block_device(rank, block.meta,
                                  manager.device_read(block.payload),
                                  block.meta.payload_len);
    } else {
      context.upload_block(rank, block.meta, memory::block_payload_read(block),
                           block.meta.payload_len);
    }
    context.decode_block(rank, block.meta);
  }

  // 门执行:单一有序模板序列按原序解释。按组由 select 位取值查 effects
  // 表选择局部效果;连续 Gate 效果合并为一次 apply 提交,遇 Scale 必须
  // 先提交已收集的 Gate 批再执行 Scale(Scale 两侧的门不得合并提交——
  // 原序即时应用契约)。
  {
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

  // 编码 + 持久化(长度完成 → 载荷完成),新载荷独立于临时编码缓冲;
  // 不写持久分片。顺序约束:编码完成 → persist 完成 → 临时缓冲可复用。
  std::vector<compression::CompressedBlock> updated;
  updated.reserve(static_cast<std::size_t>(blocks_per_group));
  for (std::uint64_t rank = 0; rank < blocks_per_group; ++rank) {
    const EncodedResult encoded =
        context.encode_block(rank, b, requested);
    if (encoded.meta.payload_len != encoded.length) {
      throw_invalid("encode: metadata length mismatch");
    }
    if (encoded.length > capacity_bound) {
      throw_invalid("encode: payload length " + std::to_string(encoded.length) +
                    " exceeds capacity bound " + std::to_string(capacity_bound));
    }
    if (encoded.meta.codec == compression::kCodecRaw && encoded.length != block_bytes) {
      throw_invalid("encode: raw payload length must equal block bytes");
    }
    compression::CompressedBlock block;
    block.id = ids[static_cast<std::size_t>(rank)];
    block.meta = encoded.meta;
    auto& manager = memory::MemoryManager::instance();
    // 按实际编码长度取持久缓冲(Raw 回退即 Raw 长度);调用方指定的
    // Device 首选输出先试设备驻留(预算无路径即降级 Host,可完成性
    // 由 Host 路径保证)。
    const bool prefer_device =
        device_outputs != nullptr && (*device_outputs)[static_cast<std::size_t>(rank)];
    if (prefer_device) {
      block.payload = manager.try_allocate_device(encoded.length, options.device_id,
                                                  options.device_memory_budget_mb);
    }
    if (block.payload.null()) {
      block.payload = manager.allocate_payload(encoded.length);
      context.persist(encoded, manager.host_write(block.payload, encoded.length),
                      encoded.length);
    } else {
      context.persist_to_device(encoded, manager.device_write(block.payload,
                                                              encoded.length),
                                encoded.length);
    }
    updated.push_back(std::move(block));
  }
  context.synchronize();  // 载荷完成:设备缓冲可复用
  return updated;
}

}  // namespace compqsim
