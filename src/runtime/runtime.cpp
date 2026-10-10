#include "runtime/runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "planner/plan_validation.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

[[maybe_unused]] double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
}

}  // namespace

// Host 预算 = 持久载荷 + 每块元数据开销 + 当前组新旧载荷共存。
// host_memory_budget_mb == 0 时不检查,仅统计峰值。
void check_host_budget(const CompressedState& state, const Options& options,
                       std::uint64_t pending_bytes, std::uint64_t block_count) {
  if (options.host_memory_budget_mb == 0) {
    return;
  }
  const StorageStats storage = state.storage_statistics();
  const std::uint64_t meta_overhead =
      (storage.block_count + block_count) * sizeof(compression::BlockMeta);
  const std::uint64_t required =
      storage.payload_bytes + pending_bytes + meta_overhead;
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  if (required > budget) {
    throw_invalid("host memory budget exceeded: required " +
                  std::to_string(required >> 20) + " MiB (payload " +
                  std::to_string(storage.payload_bytes >> 20) + " + pending " +
                  std::to_string(pending_bytes >> 20) + " + meta), budget " +
                  std::to_string(budget >> 20) + " MiB");
  }
}

void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context) {
  [[maybe_unused]] const auto t0 = std::chrono::steady_clock::now();
  const StateLayout& layout = state.layout();
  const compression::CodecParams requested =
      compression::make_requested_params(options.codec, options.abs_error_bound);
  const bool identity_host_path =
      std::holds_alternative<compression::RawParams>(requested);

  const std::uint64_t block_amps = layout.block_amplitudes();

  // 各 rank 只构造自己持有的块(owned id = shard_rank + k·R,k 升序插入)。
  for (std::uint64_t k = 0; k < state.owned_block_count(); ++k) {
    const BlockId id =
        static_cast<BlockId>(state.shard_rank()) +
        k * static_cast<std::uint64_t>(state.shard_size());
    // 纯数据块:块 0 的振幅 0 为 1,其余全零。
    std::vector<Amplitude> amps(block_amps, Amplitude(0.0, 0.0));
    if (id == 0) {
      amps[0] = Amplitude(1.0, 0.0);
    }

    if (identity_host_path) {
      // Raw 恒等编码:零设备操作,Host 直接构造载荷字节。
      compression::BlockMeta meta;
      meta.codec = compression::kCodecRaw;
      meta.format_version = compression::kFormatVersion;
      meta.amplitude_count = static_cast<std::uint32_t>(block_amps);
      meta.payload_len = static_cast<std::uint32_t>(block_amps * 16);
      meta.params = compression::RawParams{};
      compression::CompressedBlock block;
      block.id = id;
      block.meta = meta;
      block.payload.resize(meta.payload_len);
      std::memcpy(block.payload.data(), amps.data(), meta.payload_len);
      state.replace_block(std::move(block));
      continue;
    }

    // 有损编码:上传槽位 0(Raw 载荷即振幅字节)→ 设备编码 → 回传。
    compression::BlockMeta raw_meta;
    raw_meta.codec = compression::kCodecRaw;
    raw_meta.format_version = compression::kFormatVersion;
    raw_meta.amplitude_count = static_cast<std::uint32_t>(block_amps);
    raw_meta.payload_len = static_cast<std::uint32_t>(block_amps * 16);
    raw_meta.params = compression::RawParams{};
    context.upload_block(0, raw_meta,
                         reinterpret_cast<const std::byte*>(amps.data()),
                         raw_meta.payload_len);
    compression::BlockMeta meta;
    std::uint64_t len = 0;
    context.encode_block(0, layout.block_qubits, requested, meta, len);
    compression::CompressedBlock block;
    block.id = id;
    block.meta = meta;
    block.payload.resize(len);
    context.download_block(0, layout.block_qubits, block.payload.data(), len);
    context.synchronize();
    if (meta.payload_len != len) {
      throw_invalid("initialization: encoded length mismatch");
    }
    state.note_transient(len);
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
    const std::vector<const compression::CompressedBlock*>& inputs) {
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
    context.upload_block(rank, block.meta, block.payload.data(), block.payload.size());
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

  // 编码 + 回传(长度完成 → 载荷完成),新载荷暂存;不写持久分片。
  std::vector<compression::CompressedBlock> updated;
  updated.reserve(static_cast<std::size_t>(blocks_per_group));
  for (std::uint64_t rank = 0; rank < blocks_per_group; ++rank) {
    compression::BlockMeta meta;
    std::uint64_t len = 0;
    context.encode_block(rank, b, requested, meta, len);
    if (meta.payload_len != len) {
      throw_invalid("encode: metadata length mismatch");
    }
    if (len > capacity_bound) {
      throw_invalid("encode: payload length " + std::to_string(len) +
                    " exceeds capacity bound " + std::to_string(capacity_bound));
    }
    if (meta.codec == compression::kCodecRaw && len != block_bytes) {
      throw_invalid("encode: raw payload length must equal block bytes");
    }
    compression::CompressedBlock block;
    block.id = ids[static_cast<std::size_t>(rank)];
    block.meta = meta;
    block.payload.resize(len);
    context.download_block(rank, b, block.payload.data(), len);
    updated.push_back(std::move(block));
  }
  context.synchronize();  // 载荷完成:设备缓冲可复用
  return updated;
}

}  // namespace compqsim
