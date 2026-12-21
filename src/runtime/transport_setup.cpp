// 会话 transport 创建/重建的共同决策与账本管理(计划 C6/C9)。
// 集体调用次序(全体一致,分歧只经票归约):
//   1 设备已解析票(AND) → 2 容量票(AND) → 3 tile(MIN) →
//   4 unique-id 广播 → 5 本地创建 → 6 成功票(AND,失败全体回滚)。
#include "runtime/transport_setup.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "communication/bulk_wave_plan.hpp"
#include "communication/mpi_session.hpp"
#include "compqsim/execution_session.hpp"
#include "core/device_bulk_transport.hpp"
#include "core/errors.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim {
namespace runtime {
namespace {

// GATE0 实测 comm 固定占用 ~478MB;预算预留 512MiB(实测值经票后复核)。
constexpr std::uint64_t kCommReserveBytes = std::uint64_t{512} << 20;
constexpr std::uint64_t kTileMaxBytes = std::uint64_t{8} << 20;
constexpr const char* kTransportLedgerKey = "rccl:transport";
constexpr const char* kStagingLedgerKey = "rccl:staging";
constexpr const char* kStagingHostLedgerKey = "rccl:staging_host";

// 与会话单例镜像的账本登记状态(reset 钩子据此清零)。
struct LedgerState {
  bool installed = false;
  int device_id = -1;
  std::uint64_t transport_bytes = 0;   // comm footprint + 2C
  std::uint64_t staging_device_bytes = 0;
  std::uint64_t staging_host_bytes = 0;
};

LedgerState& ledger() {
  static LedgerState state;
  return state;
}

void clear_ledger() {
  auto& state = ledger();
  if (!state.installed) return;
  auto& mgr = memory::MemoryManager::instance();
  mgr.note_external_device_usage(state.device_id, kTransportLedgerKey, 0);
  mgr.note_external_device_usage(state.device_id, kStagingLedgerKey, 0);
  mgr.note_external_host_usage(kStagingHostLedgerKey, 0);
  state = LedgerState{};
}

std::uint32_t physical_hash_for(int device_id) {
  auto* allocator = memory::MemoryManager::instance().device_allocator(device_id);
  if (allocator == nullptr) {
    try {
      memory::MemoryManager::instance().attach_device_allocator(
          device_id, memory::create_device_allocator(device_id));
      allocator = memory::MemoryManager::instance().device_allocator(device_id);
    } catch (...) {
      return 0;
    }
  }
  return allocator != nullptr ? allocator->physical_id_hash() : 0;
}

SessionTransportStatus status_of() {
  SessionTransportStatus status;
  status.ready = true;
  status.has_transport = communication::detail::session_bulk_transport() != nullptr;
  if (status.has_transport) {
    status.arena_capacity =
        communication::detail::session_bulk_transport()->arena_capacity();
    status.tile_bytes = communication::detail::session_bulk_tile_bytes();
  }
  return status;
}

}  // namespace

void release_session_transport() {
  communication::detail::reset_session_bulk_transport();
}

SessionTransportStatus ensure_session_transport(const SessionTransportRequest& request) {
  const auto info = execution_session_info();
  if (info.size == 1) {
    return SessionTransportStatus{true, false, 0, 0};
  }
  // 1) 设备已解析票:R>1 无设备 → 协调拒绝(计划 C8)。
  if (!communication::allreduce_and(request.device_id >= 0)) {
    throw UniformConfigError(
        "distributed execution (size>1) requires a resolved local device");
  }
  const int device_id = request.device_id;
  const std::uint32_t physical = physical_hash_for(device_id);
  const auto key = communication::detail::session_bulk_transport_key();
  const bool have_matching = key.installed && key.world_size == info.size &&
                             key.device_id == device_id &&
                             key.physical_hash == physical;
  // 重建决策先于创建:全体 AND 判定无需重建(票无条件参与,防集合错位)。
  const bool keep_all = communication::allreduce_and(have_matching);
  if (have_matching && keep_all) {
    // 预算重验(不重建):实际占用超用户预算 → 一致拒绝。
    auto& mgr = memory::MemoryManager::instance();
    const std::uint64_t occupied = mgr.device_occupied_bytes(device_id);
    const std::uint64_t budget =
        mgr.device_budget_bytes(device_id, request.device_memory_budget_mb);
    const bool within = request.device_memory_budget_mb == 0 || occupied <= budget;
    if (!communication::allreduce_and(within)) {
      throw UniformConfigError(
          "device memory budget below installed RCCL transport footprint");
    }
    return status_of();
  }
  // 走到重建路径的 rank 必须先全员同意(上行 AND 已消费一次集体)。
  // 任一 rank 不匹配 → 全体进入下方创建序列;但须确保已安装者在创建前释放:
  // 本地释放是私有的,若某 rank 占用中则其本地抛错(编程前置条件破坏,
  // 调用方不得在交换/查询进行中调用 ensure)。
  if (key.installed) {
    if (communication::detail::bulk_transport_users() != 0) {
      throw std::invalid_argument(
          "compqsim: ensure_session_transport during active transport use");
    }
    release_session_transport();
  } else {
    // 未安装本 rank 也必须参与后续集体;已安装 rank 的释放是本地动作,
    // 不引入额外集体(释放无对端交互)。
  }
  // 2) 容量计算与容量票。
  auto& mgr = memory::MemoryManager::instance();
  memory::DeviceAllocator* allocator = mgr.device_allocator(device_id);
  std::optional<std::uint64_t> capacity;
  std::uint64_t occupied_before = 0;
  if (allocator != nullptr) {
    occupied_before = mgr.device_occupied_bytes(device_id);
    const std::uint64_t budget =
        mgr.device_budget_bytes(device_id, request.device_memory_budget_mb);
    const std::uint64_t quota =
        budget > occupied_before ? budget - occupied_before : 0;
    const std::uint64_t physical =
        memory::physical_room(allocator->free_bytes(), allocator->total_bytes());
    std::uint64_t available = std::min(quota, physical);
    available = available > kCommReserveBytes ? available - kCommReserveBytes : 0;
    if (request.arena_capacity_override) {
      const std::uint64_t floor = 16ull * static_cast<std::uint64_t>(info.size - 1);
      if (*request.arena_capacity_override >= floor &&
          *request.arena_capacity_override % 16 == 0) {
        capacity = *request.arena_capacity_override;
      }
    } else {
      capacity = communication::arena_capacity(available, request.fixed_context_bytes,
                                               request.min_workspace_bytes, info.size);
    }
  }
  if (!communication::allreduce_and(capacity.has_value())) {
    throw UniformConfigError(
        "device memory budget too small for RCCL communicator + dual arena");
  }
  const std::uint64_t local_capacity = *capacity;
  // 3) 查询共同片长。
  const std::uint64_t tile =
      std::min(kTileMaxBytes, communication::allreduce_min_u64(local_capacity));
  // 4) unique-id 广播(root 生成)。
  std::array<std::byte, 128> unique_id{};
  if (info.rank == 0) unique_id = bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(unique_id.begin(), unique_id.end());
    communication::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), unique_id.begin());
  }
  // 5) 本地创建(失败不抛穿:记为本 rank 不成功,走第 6 步全体回滚)。
  bulk::BulkTransportConfig cfg;
  cfg.rank = info.rank;
  cfg.size = info.size;
  cfg.device_id = device_id;
  cfg.arena_capacity = local_capacity;
  cfg.staging_capacity = std::min(request.staging_cap_bytes, kTileMaxBytes);
  if (request.host_memory_budget_mb != 0) {
    // staging 上限受创建时 Host 余量约束(计划 C6/I12);交换 prepare 期再按
    // 当时余量复核请求量,transport 只授予两者较小者。
    const std::uint64_t host_budget = request.host_memory_budget_mb << 20;
    const std::uint64_t host_occupied = mgr.host_usage().occupied_bytes();
    const std::uint64_t room = host_budget > host_occupied ? host_budget - host_occupied : 0;
    cfg.staging_capacity = std::min(cfg.staging_capacity, room);
  }
  cfg.tile_bytes = tile;
  cfg.unique_id = unique_id;
  cfg.on_staging_grown = [device_id](std::uint64_t dev_delta, std::uint64_t host_delta) {
    auto& state = ledger();
    if (!state.installed) return;
    state.staging_device_bytes += dev_delta;
    state.staging_host_bytes += host_delta;
    auto& manager = memory::MemoryManager::instance();
    manager.note_external_device_usage(device_id, kStagingLedgerKey,
                                       state.staging_device_bytes);
    manager.note_external_host_usage(kStagingHostLedgerKey, state.staging_host_bytes);
  };
  std::unique_ptr<bulk::DeviceBulkTransport> transport;
  bool created = false;
  try {
    transport = bulk::create_device_bulk_transport(cfg);
    created = true;
  } catch (...) {
    created = false;
  }
  bool within_budget = created;
  if (created && request.device_memory_budget_mb != 0) {
    const std::uint64_t budget =
        mgr.device_budget_bytes(device_id, request.device_memory_budget_mb);
    const std::uint64_t post = occupied_before + transport->comm_footprint_bytes() +
                               2 * local_capacity;
    within_budget = post <= budget;
  }
  // 6) 成功票:任一失败 → 全体回滚(本地销毁 + 账本清零已由析构/未登记保证)。
  if (!communication::allreduce_and(created && within_budget)) {
    transport.reset();  // 回滚:comm/arena/staging 全释放,不留半套缓存
    throw UniformConfigError(
        "RCCL transport creation failed or exceeds device memory budget");
  }
  // 登记账本(comm 实测 + 双 arena)后安装。
  {
    auto& state = ledger();
    state.installed = true;
    state.device_id = device_id;
    state.transport_bytes = transport->comm_footprint_bytes() + 2 * local_capacity;
    state.staging_device_bytes = 0;
    state.staging_host_bytes = 0;
    mgr.note_external_device_usage(device_id, kTransportLedgerKey, state.transport_bytes);
  }
  communication::detail::install_session_bulk_transport(
      std::move(transport),
      communication::detail::BulkTransportKey{true, info.size, device_id, physical}, tile);
  return status_of();
}

}  // namespace runtime

namespace communication::detail {
// 会话 transport 销毁前的账本注销钩子(finalize/reset 共用)。
void on_bulk_transport_reset() { runtime::clear_ledger(); }
}  // namespace communication::detail

}  // namespace compqsim
