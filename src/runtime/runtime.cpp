#include "runtime/runtime.hpp"
#include "runtime/distribution.hpp"
#include "core/errors.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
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
void check_host_budget_metadata(const Options& options,
                                std::uint64_t pending_bytes, std::uint64_t metadata_bytes) {
  auto& manager = memory::MemoryManager::instance();
  if (options.host_memory_budget_mb == 0) {
    return;
  }
  const std::uint64_t meta_overhead = metadata_bytes;
  const auto total_required = [&] {
    const memory::HostUsage host = manager.host_usage();
    return host.occupied_bytes() + pending_bytes + meta_overhead;
  };
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  if (total_required() <= budget) {
    return;
  }
  // 超限:先定量回收缺口对应的空闲保留(大槽优先),再复查。
  manager.reclaim_host_idle(total_required() - budget);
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

void check_host_budget(const Options& options,
                       std::uint64_t pending_bytes, std::uint64_t block_count) {
  if (block_count > std::numeric_limits<std::uint64_t>::max() /
                        memory::kBlockMetaOverheadBytes) {
    throw_invalid("host memory budget metadata calculation overflows");
  }
  check_host_budget_metadata(options, pending_bytes,
                             block_count * memory::kBlockMetaOverheadBytes);
}

namespace {

struct InitializationGeometry {
  std::uint64_t held = 0;
  bool bulk_zero = false;
  std::uint64_t directory_bytes = 0;
  std::uint64_t explicit_payload_blocks = 0;
  std::uint64_t explicit_metadata_bytes = 0;
  std::uint64_t temporary_bytes = 0;
};

std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b) {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
    throw_invalid("initialization cost overflows");
  return a * b;
}

std::uint64_t checked_add_u64(std::uint64_t a, std::uint64_t b) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a)
    throw_invalid("initialization cost overflows");
  return a + b;
}

InitializationGeometry initialization_geometry(const CompressedState& state,
                                               const Options& options,
                                               const StageDistribution* first) {
  const auto& layout = state.layout();
  const int rank = state.shard_rank();
  InitializationGeometry geom;
  geom.held = first ? first->held_count(rank) : state.initial_block_count();
  geom.bulk_zero = use_zero_directory(options, layout);
  if (geom.bulk_zero) {
    // Every page this rank can touch: rotating shards can touch all pages
    // while holding a fraction of the blocks.
    const std::uint64_t total_pages = (layout.num_blocks() + 1023) / 1024;
    geom.directory_bytes = checked_mul_u64(
        std::min(geom.held, total_pages), memory::ZeroDirectory::page_bytes());
  }
  const bool owns_seed = geom.held != 0 && (first ? first->holder(0) == rank
                                                  : state.initial_block_id(0) == 0);
  geom.explicit_payload_blocks =
      options.codec == "raw" ? geom.held : (owns_seed ? 1 : 0);
  const std::uint64_t explicit_metadata_blocks =
      geom.bulk_zero ? geom.explicit_payload_blocks : geom.held;
  geom.explicit_metadata_bytes =
      checked_mul_u64(explicit_metadata_blocks, memory::kBlockMetaOverheadBytes);
  // One reusable seed amplitude buffer (registered via HostLease) coexists
  // with published metadata and Host-landed payloads.
  geom.temporary_bytes =
      geom.explicit_payload_blocks != 0 ? layout.block_bytes() : 0;
  return geom;
}

InitializationCost build_initialization_cost(const InitializationGeometry& geom,
                                             std::uint64_t block_bytes,
                                             std::uint64_t device_blocks) {
  InitializationCost cost;
  cost.directory_bytes = geom.directory_bytes;
  cost.explicit_metadata_bytes = geom.explicit_metadata_bytes;
  const std::uint64_t host_blocks = geom.explicit_payload_blocks - device_blocks;
  cost.persistent_payload_bytes =
      host_blocks == 0
          ? 0
          : checked_mul_u64(host_blocks, memory::MemoryManager::round_capacity(block_bytes));
  cost.temporary_bytes = geom.temporary_bytes;
  const std::uint64_t meta = checked_add_u64(cost.directory_bytes, cost.explicit_metadata_bytes);
  const std::uint64_t payload =
      checked_add_u64(cost.persistent_payload_bytes, cost.temporary_bytes);
  (void)checked_add_u64(meta, payload);
  return cost;
}

void release_plan_leases(std::vector<BufferHandle>& leases) noexcept {
  auto& manager = memory::MemoryManager::instance();
  for (const BufferHandle& handle : leases) {
    if (!handle.null()) manager.release_payload(handle);
  }
  leases.clear();
}

}  // namespace

InitializationPlan::~InitializationPlan() {
  release_plan_leases(device_leases);
}

InitializationPlan::InitializationPlan(InitializationPlan&& other) noexcept
    : cost(other.cost),
      device_leases(std::move(other.device_leases)),
      preallocated_device(other.preallocated_device),
      admitted(other.admitted) {
  other.device_leases.clear();
  other.preallocated_device = false;
  other.admitted = false;
}

InitializationPlan& InitializationPlan::operator=(InitializationPlan&& other) noexcept {
  if (this != &other) {
    release_plan_leases(device_leases);
    cost = other.cost;
    device_leases = std::move(other.device_leases);
    preallocated_device = other.preallocated_device;
    admitted = other.admitted;
    other.device_leases.clear();
    other.preallocated_device = false;
    other.admitted = false;
  }
  return *this;
}

InitializationCost initialization_cost(const CompressedState& state, const Options& options,
                                       const StageDistribution* first) {
  const auto geom = initialization_geometry(state, options, first);
  const auto& layout = state.layout();
  // Payloads that fit on the device do not become persistent host
  // occupancy; only the expected Host-landed remainder does (worst-case
  // device admission at the same block length, shared with allocation).
  const auto& manager = memory::MemoryManager::instance();
  const std::uint64_t device_blocks =
      geom.explicit_payload_blocks == 0
          ? 0
          : manager.device_admissible_blocks(options.device_id,
                                             options.device_memory_budget_mb,
                                             layout.block_bytes(),
                                             geom.explicit_payload_blocks);
  return build_initialization_cost(geom, layout.block_bytes(), device_blocks);
}

InitializationPlan prepare_initialization(const CompressedState& state, const Options& options,
                                          const HostPressureReclaim* reclaim,
                                          const StageDistribution* first) {
  const auto& layout = state.layout();
  if (layout.block_qubits > 28) {
    throw_invalid("initialize_state: block_qubits > 28 exceeds u32 BlockMeta payload range");
  }
  InitializationPlan plan;
  if (options.host_memory_budget_mb == 0) {
    plan.admitted = true;
    return plan;
  }
  const auto geom = initialization_geometry(state, options, first);
  auto& manager = memory::MemoryManager::instance();
  // Phase 1: commit actual device placement before judging the Host budget.
  // Any device OOM or budget spill lands in Host accounting here rather than
  // silently bypassing admission during publication.
  plan.preallocated_device = true;
  if (geom.explicit_payload_blocks != 0 &&
      manager.device_allocator(options.device_id) != nullptr) {
    const std::uint64_t predicted = manager.device_admissible_blocks(
        options.device_id, options.device_memory_budget_mb, layout.block_bytes(),
        geom.explicit_payload_blocks);
    plan.device_leases.reserve(static_cast<std::size_t>(predicted));
    for (std::uint64_t i = 0; i < geom.explicit_payload_blocks; ++i) {
      BufferHandle handle = manager.try_allocate_device(
          layout.block_bytes(), options.device_id, options.device_memory_budget_mb,
          static_cast<std::size_t>(geom.explicit_payload_blocks - i));
      if (handle.null()) break;
      plan.device_leases.push_back(handle);
    }
  }
  plan.cost = build_initialization_cost(geom, layout.block_bytes(),
                                        plan.device_leases.size());
  const std::uint64_t total_cost = plan.cost.total();
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  if (reclaim != nullptr) (*reclaim)(options, total_cost);
  auto occupied = manager.host_usage().occupied_bytes();
  if (occupied > budget || total_cost > budget - occupied) {
    const std::uint64_t deficit =
        occupied > budget ? (occupied - budget) + total_cost
                          : total_cost - (budget - occupied);
    manager.reclaim_host_idle(deficit);
    occupied = manager.host_usage().occupied_bytes();
  }
  plan.admitted = occupied <= budget && total_cost <= budget - occupied;
  return plan;
}

void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context, InitializationPlan plan,
                      const StageDistribution* first) {
  [[maybe_unused]] const auto t0 = profile_now();
  const auto& layout = state.layout();
  if (layout.block_qubits > 28) {
    throw_invalid("initialize_state: block_qubits > 28 exceeds u32 BlockMeta payload range");
  }
  if (!plan.admitted) {
    throw_invalid("initialize_state: initialization plan was not admitted");
  }
  auto& manager = memory::MemoryManager::instance();
  const bool bulk_zero = use_zero_directory(options, layout);
  if (bulk_zero) state.enable_zero_directory();
  // Allocate one reusable seed amplitude buffer for all explicit blocks so
  // transient Host usage stays bounded to a single block.
  std::optional<memory::HostLease> seed_lease;
  std::vector<StateAmplitude> seed_values;
  const auto ensure_seed_buffer = [&]() {
    if (seed_lease) return;
    seed_lease.emplace("seed:" + std::to_string(state.storage_set()),
                       layout.block_bytes());
    seed_values.assign(layout.block_amplitudes(), {0.0f, 0.0f});
  };
  const auto publish = [&](BlockId id) {
    compression::CompressedBlock block;
    block.id = id;
    block.meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
    if (id != 0 && options.codec != "raw") {
      block.meta.representation = compqsim::compression::Representation::kZero;
      block.meta.params = compression::ZeroParams{};
    } else {
      block.meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
      ensure_seed_buffer();
      if (id == 0) seed_values[0] = {1.0f, 0.0f};
      if (plan.preallocated_device) {
        if (!plan.device_leases.empty()) {
          block.payload = plan.device_leases.back();
          plan.device_leases.pop_back();
        }
      } else {
        block.payload = manager.try_allocate_device(layout.block_bytes(), options.device_id,
                                                    options.device_memory_budget_mb);
      }
      if (block.payload.null()) {
        block.payload = manager.allocate_payload(layout.block_bytes());
        std::memcpy(manager.host_write(block.payload, layout.block_bytes()),
                    seed_values.data(), layout.block_bytes());
      } else {
        manager.device_allocator(options.device_id)->copy_h2d(
            seed_values.data(), manager.device_write(block.payload, layout.block_bytes()),
            layout.block_bytes());
        if constexpr (kProfiling) context.stats().bytes_h2d += layout.block_bytes();
      }
      if (id == 0) seed_values[0] = {0.0f, 0.0f};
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

void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context,
                      const HostPressureReclaim* reclaim, const StageDistribution* first) {
  auto plan = prepare_initialization(state, options, reclaim, first);
  if (!plan.admitted) {
    const memory::HostUsage host = memory::MemoryManager::instance().host_usage();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    const std::uint64_t pending =
        plan.cost.persistent_payload_bytes + plan.cost.temporary_bytes;
    const std::uint64_t meta =
        plan.cost.directory_bytes + plan.cost.explicit_metadata_bytes;
    const std::uint64_t required = host.occupied_bytes(pending, meta);
    throw_invalid("host memory budget exceeded: required " +
                  std::to_string(required >> 20) + " MiB (in-use " +
                  std::to_string(host.reserved_in_use >> 20) + " + idle " +
                  std::to_string(host.reserved_idle_retained >> 20) + " + external " +
                  std::to_string(host.external_bytes >> 20) + " + pending " +
                  std::to_string(pending >> 20) + " + meta " +
                  std::to_string((host.metadata_bytes + meta) >> 20) + "), budget " +
                  std::to_string(budget >> 20) + " MiB");
  }
  initialize_state(state, options, context, std::move(plan), first);
}

}  // namespace compqsim
