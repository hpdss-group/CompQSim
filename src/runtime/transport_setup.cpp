// 会话 transport 创建/重建的共同决策与账本管理(计划 C6/C9)。
// 集体调用次序(全体一致,分歧只经票归约):
//   1 设备已解析票(AND) → 2 keep 判断票(AND;[keep] 预算票 AND 后返回 /
//   [重建] 在用票 AND) → 3 容量票(MIN 错误票) → 4 tile(MIN) →
//   5 unique-id 广播 → 6 本地创建 → 7 成功票(MIN 错误票,失败全体回滚)。
#include "runtime/transport_setup.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "communication/bulk_wave_plan.hpp"
#include "communication/mpi_session.hpp"
#include "compqsim/execution_session.hpp"
#include "core/device_bulk_transport.hpp"
#include "backend/execution_context.hpp"
#include "core/errors.hpp"
#include "core/fnv1a.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim {
namespace runtime {
namespace {

// GATE0 实测 comm 固定占用 ~478MB;预算预留 512MiB(实测值经票后复核)。
constexpr std::uint64_t kCommReserveBytes = std::uint64_t{512} << 20;
constexpr std::uint64_t kTileMaxBytes = std::uint64_t{8} << 20;
constexpr const char* kTransportLedgerKey = "rccl:transport";
constexpr const char* kStagingHostLedgerKey = "rccl:staging_host";
constexpr std::uint64_t kNoErrorVote = std::numeric_limits<std::uint64_t>::max();

// 统一 64 位物理设备标识:FNV-1a(device_physical_id(device_id))。
// 与 verify_device_uniqueness 共享同一函数;失败抛错由调用方汇入票面。
std::uint64_t physical_id_hash64(int device_id) {
  ::compqsim::detail::Fnv1a h;
  const std::string pid = device_physical_id(device_id);
  h.bytes(pid.data(), pid.size());
  return h.state;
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

// MIN 错误票:无错投 kNoErrorVote,出错投本 rank;任一出错时由首错 rank
// 广播其真实错误字符串并抛 UniformConfigError(保留根因,不只报"失败")。
// 调用方保证全体一致进入(本函数恰一次 MIN + 至多一次广播)。
void vote_error_or_throw(const std::string& local_error, int rank) {
  const std::uint64_t ticket = communication::allreduce_min_u64(
      local_error.empty() ? kNoErrorVote : static_cast<std::uint64_t>(rank));
  if (ticket == kNoErrorVote) return;
  std::string message;
  if (static_cast<int>(ticket) == rank) message = local_error;
  std::vector<std::byte> bytes(
      reinterpret_cast<const std::byte*>(message.data()),
      reinterpret_cast<const std::byte*>(message.data()) + message.size());
  communication::broadcast_bytes(bytes, static_cast<int>(ticket));
  throw UniformConfigError(
      std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
}

}  // namespace

void release_session_transport() {
  communication::detail::reset_session_bulk_transport();
}

bool release_idle_staging() {
  auto* transport = communication::detail::session_bulk_transport();
  if (transport == nullptr || transport->exclusive_held() ||
      transport->staging_in_use() == 0) {
    return false;
  }
  try {
    transport->release_staging();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "compqsim: idle staging release failed: %s\n",
                 e.what() != nullptr ? e.what() : "unknown error");
    std::fflush(stderr);
    communication::session_abort(42);
  }
  return true;
}

std::uint64_t reclaim_host_pressure(const Options& options, std::uint64_t pending_bytes,
                                    std::uint64_t block_count) {
  if (options.host_memory_budget_mb == 0) return 0;
  auto& manager = memory::MemoryManager::instance();
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  const std::uint64_t meta = block_count * memory::kBlockMetaOverheadBytes;
  const auto required = [&] {
    return manager.host_usage().occupied_bytes() + pending_bytes + meta;
  };
  if (required() <= budget) return 0;
  std::uint64_t reclaimed = manager.reclaim_idle(false);
  if (required() > budget) {
    auto* transport = communication::detail::session_bulk_transport();
    const std::uint64_t staging = transport != nullptr ? transport->staging_in_use() : 0;
    if (release_idle_staging()) reclaimed += staging;
  }
  return reclaimed;
}

void verify_device_uniqueness(int device_id, int local_rank) {
  std::string physical_error;
  std::uint64_t physical_hash = 0;
  try {
    physical_hash = physical_id_hash64(device_id);
  } catch (const std::exception& e) {
    physical_error = e.what();
  }
  if (!communication::allreduce_and(physical_error.empty())) {
    throw UniformConfigError(
        "device binding failed: " +
        (physical_error.empty() ? std::string("peer rank failed") : physical_error));
  }
  const std::vector<std::uint64_t> node_ids =
      communication::local_allgather_u64(physical_hash);
  for (std::size_t i = 0; i < node_ids.size(); ++i) {
    if (node_ids[i] == physical_hash && static_cast<int>(i) != local_rank) {
      physical_error =
          "device uniqueness violated on this node: local ranks " + std::to_string(i) +
          " and " + std::to_string(local_rank) +
          " bound the same physical device (one rank per device)";
      break;
    }
  }
  if (!communication::allreduce_and(physical_error.empty())) {
    throw UniformConfigError(physical_error.empty()
        ? "device uniqueness violated on a peer rank (one rank per device)"
        : physical_error);
  }
}

namespace detail {

SessionTransportStatus ensure_session_transport_with_uid_gen(
    const SessionTransportRequest& request,
    std::function<std::array<std::byte, 128>()> uid_fn) {
  const auto info = execution_session_info();
  if (info.size == 1) {
    return SessionTransportStatus{true, false, 0, 0};
  }
  // 1) 设备已解析票:R>1 无设备 → 协调拒绝。
  if (!communication::allreduce_and(request.device_id >= 0)) {
    throw UniformConfigError(
        "distributed execution (size>1) requires a resolved local device");
  }
  const int device_id = request.device_id;
  // 物理标识(本地,失败记 local_error 延迟到 Step 2 票,绝不在集体前抛出)。
  std::string local_error;
  std::uint64_t physical = 0;
  bool hash_ok = true;
  try {
    physical = physical_id_hash64(device_id);
  } catch (const std::exception& e) {
    hash_ok = false;
    local_error = e.what();
  }
  const auto key = communication::detail::session_bulk_transport_key();
  const bool have_matching = hash_ok && key.installed && key.world_size == info.size &&
                             key.device_id == device_id &&
                             key.physical_hash == physical;
  // 重建决策先于创建:全体 AND 判定无需重建(票无条件参与,防集合错位)。
  const bool keep_all = communication::allreduce_and(have_matching);
  if (have_matching && keep_all) {
    auto& mgr = memory::MemoryManager::instance();
    const std::uint64_t occupied = mgr.device_occupied_bytes(device_id);
    const std::uint64_t budget =
        mgr.device_budget_bytes(device_id, request.device_memory_budget_mb);
    const bool within = request.device_memory_budget_mb == 0 || occupied <= budget;
    if (!communication::allreduce_and(within)) {
      throw UniformConfigError(
          "device memory budget below installed RCCL transport footprint");
    }
    // 预算变化不触发回收:闲置 staging 只在之后的安全预算门确认真实压力
    // 时经 reclaim_host_pressure 释放,容量足够则跨 run 原样保留。
    return status_of();
  }
  // 重建路径全员进入:旧 transport 在用与否先经集体票决定(任一 rank 在用
  // 全体一致拒绝,不释放、不卡死)。
  if (!communication::allreduce_and(!communication::detail::bulk_transport_in_use())) {
    throw std::invalid_argument(
        "compqsim: ensure_session_transport during active transport use");
  }
  if (key.installed) release_session_transport();
  // 2) 容量计算与容量票(MIN 错误票,保留根因)。
  auto& mgr = memory::MemoryManager::instance();
  std::optional<std::uint64_t> capacity;
  std::uint64_t occupied_before = 0;
  if (local_error.empty()) {
    try {
      memory::DeviceAllocator* allocator = mgr.device_allocator(device_id);
      if (allocator == nullptr) {
        mgr.attach_device_allocator(device_id, memory::create_device_allocator(device_id));
        allocator = mgr.device_allocator(device_id);
      }
      if (allocator != nullptr) {
        occupied_before = mgr.device_occupied_bytes(device_id);
        const std::uint64_t budget =
            mgr.device_budget_bytes(device_id, request.device_memory_budget_mb);
        const std::uint64_t quota =
            budget > occupied_before ? budget - occupied_before : 0;
        const std::uint64_t physical_room =
            memory::physical_room(allocator->free_bytes(), allocator->total_bytes());
        std::uint64_t available = std::min(quota, physical_room);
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
    } catch (const std::exception& e) {
      local_error = e.what();
      capacity = std::nullopt;
    }
  }
  vote_error_or_throw(capacity ? std::string{} : (local_error.empty()
      ? std::string("device memory budget too small for RCCL communicator + dual arena")
      : local_error), info.rank);
  const std::uint64_t local_capacity = *capacity;
  // 3) 查询共同片长。
  const std::uint64_t tile =
      std::min(kTileMaxBytes, communication::allreduce_min_u64(local_capacity));
  // 4) unique-id 广播(root 生成;成功位与 ID 同包广播)。
  std::array<std::byte, 128> unique_id{};
  bool uid_ok = true;
  std::string uid_error;
  if (info.rank == 0) {
    try {
      unique_id = uid_fn();
    } catch (const std::exception& e) {
      uid_ok = false;
      uid_error = e.what();
    } catch (...) {
      uid_ok = false;
      uid_error = "unique id generation failed";
    }
  }
  {
    std::vector<std::byte> bytes;
    bytes.reserve(129);
    bytes.push_back(static_cast<std::byte>(uid_ok ? 1 : 0));
    bytes.insert(bytes.end(), unique_id.begin(), unique_id.end());
    communication::broadcast_bytes(bytes, 0);
    if (bytes.size() == 129) {
      uid_ok = bytes[0] != std::byte{0};
      std::copy(bytes.begin() + 1, bytes.end(), unique_id.begin());
    } else {
      uid_ok = false;
    }
  }
  // 5) 本地创建(失败记真实错误,走 6 步错误票)。
  bulk::BulkTransportConfig cfg;
  cfg.rank = info.rank;
  cfg.size = info.size;
  cfg.device_id = device_id;
  cfg.arena_capacity = local_capacity;
  cfg.staging_capacity = std::min(request.staging_cap_bytes, kTileMaxBytes);
  cfg.tile_bytes = tile;
  cfg.unique_id = unique_id;
  cfg.on_staging_changed = [](std::uint64_t host_total) {
    memory::MemoryManager::instance().note_external_host_usage(kStagingHostLedgerKey,
                                                               host_total);
  };
  std::unique_ptr<bulk::DeviceBulkTransport> transport;
  std::string create_error;
  bool created = false;
  if (uid_ok) {
    try {
      transport = bulk::create_device_bulk_transport(cfg);
      created = true;
    } catch (const std::exception& e) {
      create_error = e.what();
    } catch (...) {
      create_error = "RCCL transport creation failed";
    }
  }
  bool within_budget = created;
  if (created && request.device_memory_budget_mb != 0) {
    const std::uint64_t budget =
        mgr.device_budget_bytes(device_id, request.device_memory_budget_mb);
    const std::uint64_t post = occupied_before + transport->comm_footprint_bytes() +
                               2 * local_capacity;
    within_budget = post <= budget;
  }
  std::string step_error;
  if (!uid_ok) {
    step_error = uid_error.empty() ? std::string("RCCL unique id generation failed") : uid_error;
  } else if (!created) {
    step_error = create_error.empty() ? std::string("RCCL transport creation failed")
                                      : create_error;
  } else if (!within_budget) {
    step_error = "RCCL transport exceeds device memory budget";
  }
  // 6) 成功票(MIN 错误票):任一失败 → 本地回滚后广播根因并全体抛错。
  const std::uint64_t ticket = communication::allreduce_min_u64(
      step_error.empty() ? kNoErrorVote : static_cast<std::uint64_t>(info.rank));
  if (ticket != kNoErrorVote) {
    transport.reset();
    std::string message;
    if (static_cast<int>(ticket) == info.rank) message = step_error;
    std::vector<std::byte> bytes(
        reinterpret_cast<const std::byte*>(message.data()),
        reinterpret_cast<const std::byte*>(message.data()) + message.size());
    communication::broadcast_bytes(bytes, static_cast<int>(ticket));
    throw UniformConfigError(
        std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
  }
  // 成功票已通过:此后的账本登记/安装失败无法再经票协调(全体已离开
  // 票面),直接作业级终止。on_reset 只注销设备账本;Host staging 账本由
  // 物理释放回调唯一负责(受控释放先于 reset 完成,见 mpi_session)。
  try {
    mgr.note_external_device_usage(device_id, kTransportLedgerKey,
                                   transport->comm_footprint_bytes() + 2 * local_capacity);
    communication::detail::install_session_bulk_transport(
        std::move(transport),
        communication::detail::BulkTransportKey{true, info.size, device_id, physical}, tile,
        [device_id] {
          auto& manager = memory::MemoryManager::instance();
          manager.note_external_device_usage(device_id, kTransportLedgerKey, 0);
        });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "compqsim: transport ledger/install failed: %s\n",
                 e.what() != nullptr ? e.what() : "unknown error");
    std::fflush(stderr);
    communication::session_abort(42);
  }
  return status_of();
}

}  // namespace detail

SessionTransportStatus ensure_session_transport(const SessionTransportRequest& request) {
  return detail::ensure_session_transport_with_uid_gen(
      request, [] { return bulk::generate_rccl_unique_id(); });
}

}  // namespace runtime
}  // namespace compqsim
