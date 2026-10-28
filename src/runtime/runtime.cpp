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

  compression::BlockMeta raw_meta;
  raw_meta.codec = compression::kCodecRaw;
  raw_meta.format_version = compression::kFormatVersion;
  raw_meta.amplitude_count = static_cast<std::uint32_t>(block_amps);
  raw_meta.payload_len = static_cast<std::uint32_t>(block_amps * sizeof(StateAmplitude));
  raw_meta.params = compression::RawParams{};

  // 有损编码的零块模板:初始态除块 0 外全部为零块,而编码对相同输入
  // 逐字节确定(hipSZ 适配契约:同一 kernel + 同一几何)—— 完整编码一
  // 个零块取得模板载荷,其余零块复制模板,免除逐块的上传/守护/压缩/
  // 读回/同步往返(多 rank 大规模下 init 的主导成本)。设备侧模板为
  // 临时暂存(≤ 单块字节;容量不足(DeviceOOMError)则零块全部走 Host
  // 载荷,普通错误仍上抛;裸分配不经池,经台账登记使自动预算可见)。
  constexpr const char* kZeroTemplateLedgerKey = "init-zero-template";
  std::vector<std::byte> zero_template;
  compression::BlockMeta zero_meta;
  memory::DeviceAllocator* zero_template_allocator = nullptr;
  void* zero_template_dev = nullptr;
  if (!identity_host_path) {
    std::vector<StateAmplitude> zeros(block_amps, StateAmplitude(0.0f, 0.0f));
    context.upload_block(0, raw_meta,
                         reinterpret_cast<const std::byte*>(zeros.data()),
                         raw_meta.payload_len);
    const EncodedResult zero_encoded =
        context.encode_block(0, layout.block_qubits, requested);
    if (zero_encoded.meta.payload_len != zero_encoded.length) {
      throw_invalid("initialization: zero template encoded length mismatch");
    }
    zero_meta = zero_encoded.meta;
    zero_template.resize(zero_encoded.length);
    context.persist(zero_encoded, zero_template.data(), zero_encoded.length);
    context.synchronize();
    if constexpr (kContractChecks || kProfiling) {
      state.note_transient(zero_encoded.length);
    }
    zero_template_allocator =
        memory::MemoryManager::instance().device_allocator(options.device_id);
    if (zero_template_allocator != nullptr) {
      try {
        zero_template_dev = zero_template_allocator->allocate(zero_encoded.length);
      } catch (const memory::DeviceOOMError&) {
        zero_template_dev = nullptr;  // 容量不足:降级,零块走 Host 载荷
      }
      if (zero_template_dev != nullptr) {
        memory::MemoryManager::instance().note_external_device_usage(
            options.device_id, kZeroTemplateLedgerKey, zero_encoded.length);
        zero_template_allocator->copy_h2d(zero_template.data(), zero_template_dev,
                                          zero_encoded.length);
      }
    }
  }

  // 各 rank 只构造自己持有的块(归属枚举经 placement:owned id = rank + k·R,
  // k 升序插入)。
  for (std::uint64_t k = 0; k < state.initial_block_count(); ++k) {
    const BlockId id = state.initial_block_id(k);

    if (identity_host_path) {
      // 纯数据块:块 0 的振幅 0 为 1,其余全零。Raw 恒等编码:零设备操
      // 作,直接构造载荷字节(池分配;本 rank 持有即潜在自身路径,先试
      // 设备驻留,无路径降级 Host)。
      std::vector<StateAmplitude> amps(block_amps, StateAmplitude(0.0f, 0.0f));
      if (id == 0) {
        amps[0] = StateAmplitude(1.0f, 0.0f);
      }
      auto& manager = memory::MemoryManager::instance();
      BufferHandle handle = manager.try_allocate_device(
          raw_meta.payload_len, options.device_id, options.device_memory_budget_mb);
      compression::CompressedBlock block;
      block.id = id;
      block.meta = raw_meta;
      if (handle.null()) {
        handle = manager.allocate_payload(raw_meta.payload_len);
        std::memcpy(manager.host_write(handle, raw_meta.payload_len), amps.data(),
                    raw_meta.payload_len);
      } else {
        // Raw 载荷即振幅字节:分配器直拷 H2D 落设备驻留缓冲(不经工作集
        // 槽/编码调用 —— 恒等编码无设备计算)。
        memory::DeviceAllocator* allocator =
            manager.device_allocator(options.device_id);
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

    if (id != 0) {
      // 零块:复制模板载荷(设备首选 D2D;无设备模板或无路径降级 Host)。
      compression::CompressedBlock block;
      block.id = id;
      block.meta = zero_meta;
      auto& manager = memory::MemoryManager::instance();
      block.payload =
          zero_template_dev != nullptr
              ? manager.try_allocate_device(zero_meta.payload_len, options.device_id,
                                            options.device_memory_budget_mb)
              : BufferHandle{};
      if (!block.payload.null()) {
        zero_template_allocator->copy_d2d(
            manager.device_write(block.payload, zero_meta.payload_len),
            zero_template_dev, zero_meta.payload_len);
        if constexpr (kProfiling) {
          // 与 upload_block_device 同口径:D2D 搬运计入上传字节。
          context.stats().bytes_h2d += zero_meta.payload_len;
        }
      } else {
        block.payload = manager.allocate_payload(zero_meta.payload_len);
        std::memcpy(manager.host_write(block.payload, zero_meta.payload_len),
                    zero_template.data(), zero_meta.payload_len);
      }
      if constexpr (kContractChecks || kProfiling) {
        state.note_transient(zero_meta.payload_len);
      }
      state.publish(std::move(block));
      continue;
    }

    // 块 0(唯一非零块):上传槽位 0(Raw 载荷即振幅字节)→ 设备编码 →
    // 显式结果 → persist 到池缓冲(Raw 回退按 Raw 长度)。
    std::vector<StateAmplitude> amps(block_amps, StateAmplitude(0.0f, 0.0f));
    amps[0] = StateAmplitude(1.0f, 0.0f);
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
    state.publish(std::move(block));
  }

  if (zero_template_dev != nullptr) {
    // 零块 D2D 为分配器同步拷贝:模板最后一次读取已完成,可安全释放。
    zero_template_allocator->deallocate(zero_template_dev);
    memory::MemoryManager::instance().note_external_device_usage(
        options.device_id, kZeroTemplateLedgerKey, 0);
  }

  if (state.held_count() != state.initial_block_count()) {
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
