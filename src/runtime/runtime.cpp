#include "runtime/runtime.hpp"
#include "runtime/distribution.hpp"
#include "core/errors.hpp"

#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "memory/host_lease.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"

namespace compqsim {

// Host 预算 = 持久保留(在用)+ 池空闲保留 + 待提交载荷 + 每块元数据开销;
// 超限时先回收池空闲保留(空闲容量可回收)再复查。
// host_memory_budget_mb == 0 时不检查。口径(阶段②定稿):本 rank 持久
// 载荷与池保留总量;触发点不变(init + 每提交安全点),失败仍归执行类 Abort。
void check_host_budget(const Options& options,
                       std::uint64_t pending_bytes, std::uint64_t block_count) {
  auto& manager = memory::MemoryManager::instance();
  if (options.host_memory_budget_mb == 0) {
    return;
  }
  const std::uint64_t meta_overhead = block_count * memory::kBlockMetaOverheadBytes;
  const auto total_required = [&] {
    const memory::HostUsage host = manager.host_usage();
    return host.occupied_bytes() + pending_bytes + meta_overhead;
  };
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  if (total_required() <= budget) {
    return;
  }
  // 超限:回收 Host 池空闲保留后复查(设备空闲与 Host 预算无关)。
  manager.reclaim_idle(false);
  if (const memory::HostUsage host = manager.host_usage(); total_required() > budget) {
    throw_invalid("host memory budget exceeded: required " +
                  std::to_string(total_required() >> 20) + " MiB (in-use " +
                  std::to_string(host.reserved_in_use >> 20) + " + idle " +
                  std::to_string(host.reserved_idle_retained >> 20) + " + external " +
                  std::to_string(host.external_bytes >> 20) + " + pending " +
                  std::to_string(pending_bytes >> 20) + " + meta " +
                  std::to_string((host.metadata_bytes + meta_overhead) >> 20) + "), budget " +
                  std::to_string(budget >> 20) + " MiB");
  }
}

void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context,
                      const HostPressureReclaim* reclaim, const StageDistribution* first) {
  // 实际需求预算门:先按本次待分配量由注入回收消除真实压力,再复查。
  const auto ensure_budget = [&](std::uint64_t pending_bytes, std::uint64_t block_count) {
    if (reclaim != nullptr) (*reclaim)(options, pending_bytes, block_count);
    check_host_budget(options, pending_bytes, block_count);
  };
  [[maybe_unused]] const auto t0 = profile_now();
  const auto& layout = state.layout();
  if (layout.block_qubits > 28) {
    throw_invalid("initialize_state: block_qubits > 28 exceeds u32 BlockMeta payload range");
  }
  auto& manager = memory::MemoryManager::instance();
  const bool bulk_zero = use_zero_directory(options, layout);
  if (bulk_zero) state.enable_zero_directory();
  const auto publish = [&](BlockId id) {
    compression::CompressedBlock block;
    block.id = id;
    block.meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
    // Initialization is exact and outside the stage budget. A zero marker avoids
    // materializing all empty blocks without introducing unbudgeted compression.
    if (id != 0 && options.codec != "raw") {
      ensure_budget(0, 1);
      block.meta.representation = compqsim::compression::Representation::kZero;
      block.meta.params = compression::ZeroParams{};
    } else {
      block.meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
      ensure_budget(layout.block_bytes(), 1);
      memory::HostLease seed("seed:" + std::to_string(state.storage_set()),
                             layout.block_bytes());
      std::vector<StateAmplitude> values(layout.block_amplitudes(), {0.0f, 0.0f});
      if (id == 0) values[0] = {1.0f, 0.0f};
      block.payload = manager.try_allocate_device(layout.block_bytes(), options.device_id,
                                                   options.device_memory_budget_mb);
      if (block.payload.null()) {
        ensure_budget(layout.block_bytes(), 1);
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
  };
  const int rank = state.shard_rank();
  if (first) {
    const auto& it = first->iterator();
    for (std::uint64_t i = 0; i < first->schedule().held_groups(rank); ++i) {
      const auto group = first->local_group(rank, i);
      if (bulk_zero && group != 0) {
        state.publish_zero_group(it, group);
        continue;
      }
      for (std::uint64_t slot = 0; slot < it.blocks_per_group(); ++slot)
        publish(it.block_id(group, slot));
    }
  } else {
    for (std::uint64_t k = 0; k < state.initial_block_count(); ++k)
      publish(state.initial_block_id(k));
  }
  if (state.held_count() != (first ? first->held_count(rank) : state.initial_block_count()))
    throw_invalid("initialization: state incomplete");
  if constexpr (kProfiling) context.stats().init_wall_ms = ms_since(t0);
  context.stats().encode_round_error_bounds.push_back(0.0);
}

}  // namespace compqsim
