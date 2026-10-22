#include "runtime/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "build_config.hpp"
#include "codec/block_format.hpp"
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
      (storage.block_count + block_count) * sizeof(codec::BlockMeta);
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
  const codec::CodecParams requested =
      codec::make_requested_params(options.codec, options.abs_error_bound,
                                   options.rel_error_bound);
  const std::uint64_t block_amps = layout.block_amplitudes();
  // 本轮约定误差界:各块解析后的实际绝对界取最大(rel 模式逐块为
  // rel × max|x|;abs 模式即请求值;Raw 块贡献 0)。轮末推入记录。
  double round_eb = 0.0;

  codec::BlockMeta raw_meta;
  raw_meta.codec = codec::kCodecRaw;
  raw_meta.format_version = codec::kFormatVersion;
  raw_meta.amplitude_count = static_cast<std::uint32_t>(block_amps);
  raw_meta.payload_len = static_cast<std::uint32_t>(block_amps * 16);
  raw_meta.params = codec::RawParams{};

  // 各 rank 只构造自己持有的块(归属枚举经 placement:owned id = rank + k·R,
  // k 升序插入)。初始态除块 0 外全部为零块,直接发布规范 Zero 状态
  //(零证书 + 空载荷):无编码、无模板字节、无搬运。Zero 块的解码语义
  // 是全 +0.0,与旧路径(恒等构造/模板复制的零编码字节)逐位一致。
  for (std::uint64_t k = 0; k < state.initial_block_count(); ++k) {
    const BlockId id = state.initial_block_id(k);

    if (id != 0) {
      state.publish(codec::make_zero_block(
          id, options.codec, requested, static_cast<std::uint32_t>(block_amps)));
      continue;
    }

    // 块 0(唯一非零块):上传槽位 0(Raw 载荷即振幅字节)→ 设备编码 →
    // 显式结果 → persist 到池缓冲(Raw 回退按 Raw 长度)。
    // Raw 恒等路径:零设备操作,直接构造载荷字节(池分配;本 rank 持有
    // 即潜在自身路径,先试设备驻留,无路径降级 Host)。
    if (std::holds_alternative<codec::RawParams>(requested)) {
      std::vector<Amplitude> amps(block_amps, Amplitude(0.0, 0.0));
      amps[0] = Amplitude(1.0, 0.0);
      auto& manager = memory::MemoryManager::instance();
      codec::CompressedBlock block;
      block.id = id;
      block.meta = raw_meta;
      BufferHandle handle = manager.try_allocate_device(
          raw_meta.payload_len, options.device_id, options.device_memory_budget_mb);
      if (handle.null()) {
        handle = manager.allocate_payload(raw_meta.payload_len);
        std::memcpy(manager.host_write(handle, raw_meta.payload_len), amps.data(),
                    raw_meta.payload_len);
      } else {
        // Raw 载荷即振幅字节:分配器直拷 H2D 落设备驻留缓冲(不经工作集
        // 槽/编码调用 —— 恒等编码无设备计算)。
        memory::DeviceAllocator* allocator = manager.device_allocator(options.device_id);
        allocator->copy_h2d(amps.data(), manager.device_write(handle,
                                                              raw_meta.payload_len),
                            raw_meta.payload_len);
        if constexpr (kProfiling) {
          context.stats().bytes_h2d += raw_meta.payload_len;
        }
      }
      block.payload = handle;
      state.publish(std::move(block));
      continue;
    }

    std::vector<Amplitude> amps(block_amps, Amplitude(0.0, 0.0));
    amps[0] = Amplitude(1.0, 0.0);
    context.upload_block(0, raw_meta,
                         reinterpret_cast<const std::byte*>(amps.data()),
                         raw_meta.payload_len);
    const EncodedResult encoded =
        context.encode_block(0, layout.block_qubits, requested);
    if (encoded.meta.payload_len != encoded.length) {
      throw_invalid("initialization: encoded length mismatch");
    }
    codec::CompressedBlock block;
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
    if (const auto* p = std::get_if<codec::HipSZpParams>(&encoded.meta.params)) {
      round_eb = std::max(round_eb, p->error_bound);  // 解析后的实际绝对界
    }
    state.publish(std::move(block));
  }

  if (state.held_count() != state.initial_block_count()) {
    throw_invalid("initialization: state incomplete");
  }
  if constexpr (kProfiling) {
    context.stats().init_wall_ms = ms_since(t0);
  }
  // 初始化本身是一个编码轮次的约定误差界(各块解析后的实际界取最大;
  // Raw 轮为零);与统计开关无关。
  context.stats().encode_round_error_bounds.push_back(round_eb);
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
