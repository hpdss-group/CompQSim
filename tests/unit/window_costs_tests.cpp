// window_costs lives in compqsim_dist; only MPI builds link it.
#if defined(COMPQSIM_TESTS_HAS_MPI)
// Owner 传输/缓存内存核算:阶段起始取包计价与窗口去重扣减。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>

#include <vector>

#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/window_driver.hpp"
#include "state/orbit_alias_table.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"

namespace {
using namespace compqsim;
namespace mem = memory;

std::uint64_t envelope_bytes() {
  // 生产口径:两线格式统一的单块包开销上界(wire_format.hpp)。
  return communication::kPacketBlockOverheadBytes;
}

using compqsim::test::raw_meta;

CompressedState make_state(const StateLayout& layout, int rank, int size,
                           std::uint32_t payload_len, const std::set<BlockId>& ids) {
  static std::uint64_t next_run = 700001;
  CompressedState state(layout, rank, size, next_run++);
  for (const BlockId id : ids)
    state.publish(mem::make_block(id, raw_meta(4, payload_len), std::byte{0}, payload_len));
  return state;
}

std::set<BlockId> all_ids(const StateLayout& layout) {
  std::set<BlockId> ids;
  for (BlockId id = 0; id < layout.num_blocks(); ++id) ids.insert(id);
  return ids;
}

class AdmissionAllocator final : public mem::DeviceAllocator {
 public:
  void* allocate(std::uint64_t) override {
    return reinterpret_cast<void*>(std::uintptr_t{0x100000} + ++allocations_ * 0x10000);
  }
  void deallocate(void*) override {}
  std::uint64_t free_bytes() const override { return total; }
  std::uint64_t total_bytes() const override { return total; }
  void copy_d2h(const void*, void*, std::uint64_t) override {}
  void copy_h2d(const void*, void*, std::uint64_t) override {}
  static constexpr std::uint64_t total = std::uint64_t{64} << 20;

 private:
  std::uint64_t allocations_ = 0;
};
}  // namespace

TEST_CASE("owner transfer charge: receiver pays frame+lease, sender pays frame",
            "[window-costs][alias]") {
  CHECK(owner_transfer_charge(20, 7, true, false) ==
        20 + memory::MemoryManager::round_capacity(20) + 7);
  CHECK(owner_transfer_charge(20, 7, false, false) == 27);
  CHECK(owner_transfer_charge(20, 7, false, true) ==
        27 + memory::MemoryManager::round_capacity(20));
}

TEST_CASE("owner registry hit removes ordinary send and receive charges only",
          "[window-costs][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const auto sched = ordinary_stage_schedule(it.group_count(), 2, ExecutorPolicy::kRoundRobin);
  const WindowScheduler scheduler(2);
  const WindowSchedule window = scheduler.schedule(sched, 1, 1);  // group 1 -> executor 1
  REQUIRE(window.executor_at(0) == 1);
  CompressedState source = make_state(layout, 1, 2, 5, all_ids(layout));

  const auto without = transient_footprints(it, window, dist, source,
                                            it.blocks_per_group(), 100, 1, nullptr);
  OwnerRegistry registry;
  std::uint64_t remote_blocks = 0;
  std::uint64_t held_blocks = 0;
  for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
    const BlockId id = it.block_id(window.group_at(0), r);
    registry.insert({id, 1});
    if (dist.holder(id) != 1) {
      ++remote_blocks;
    } else {
      ++held_blocks;
    }
  }
  const auto with = transient_footprints(it, window, dist, source,
                                         it.blocks_per_group(), 100, 1, &registry);
  // 命中只删远端接收份额(每块 capacity+信封);输出暂存与本地发送不变,
  // 阶段起始副本计价保留在取包增量(不在窗口足迹内重复出现)。
  CHECK(with[0] + remote_blocks * (100 + envelope_bytes()) +
            held_blocks * (5 + envelope_bytes()) ==
        without[0]);

  // 发送侧对称:命中块不进发送意图、不计到达。
  CompressedState sender_state = make_state(layout, 0, 2, 5, all_ids(layout));
  const WindowSchedule both = scheduler.schedule(sched, 0, 2);
  const auto flow_plain = plan_input_flow(it, both, dist, sender_state, it.blocks_per_group(), 0);
  const auto flow_hit = plan_input_flow(it, both, dist, sender_state, it.blocks_per_group(), 0,
                                        &registry);
  CHECK(flow_hit.sent_ids.size() < flow_plain.sent_ids.size());
  for (const auto& [id, dest] : registry) {
    (void)dest;
    CHECK(std::find(flow_hit.sent_ids.begin(), flow_hit.sent_ids.end(), id) ==
          flow_hit.sent_ids.end());
  }
}

TEST_CASE("stage owner fetch check accounts quality reservations already made",
          "[window-costs][alias]") {
  // 合计口径:取包增量与已入账占用(此处以外部登记模拟质量缓冲预订)
  // 各自单项可容纳、合计超限时必须拒绝——这正是预订后权威复核的算术。
  Options options;
  options.host_memory_budget_mb = 4;
  auto& manager = memory::MemoryManager::instance();
  const std::uint64_t base = manager.host_usage().occupied_bytes();
  const std::uint64_t budget = std::uint64_t{4} << 20;
  REQUIRE(base < budget);
  const std::uint64_t quality = (budget - base) / 2;
  manager.note_external_host_usage("window-costs-test:stage-owner", quality);
  const std::uint64_t room_after_quality = budget - base - quality;
  CHECK(stage_owner_fetch_admissible(room_after_quality, options));
  CHECK_FALSE(stage_owner_fetch_admissible(room_after_quality + 1, options));
  manager.note_external_host_usage("window-costs-test:stage-owner", 0);
  CHECK(stage_owner_fetch_admissible(room_after_quality + quality, options));
}

TEST_CASE("local admission is the pure prefix computation behind admit_window",
          "[window-costs][admission]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(2);
  const auto sched = ordinary_stage_schedule(it.group_count(), 2, ExecutorPolicy::kRoundRobin);
  const WindowSchedule candidate = scheduler.schedule(sched, 0, 2);
  CompressedState source = make_state(layout, 0, 2, 5, {0, 1, 2, 3});
  Options options;
  const std::uint64_t bpg = it.blocks_per_group();

  const auto admitted = local_admission(it, candidate, dist, source, options, bpg,
                                        100, std::uint64_t{1} << 30, 0, 0, false, 0, 0,
                                        nullptr);
  CHECK(admitted.width == candidate.group_count());
  CHECK(admitted.prefetch_ok);

  const auto starved = local_admission(it, candidate, dist, source, options, bpg,
                                       100, 1, 0, 0, false, 0, 0, nullptr);
  CHECK(starved.width == 0);

  const auto coexist = local_admission(it, candidate, dist, source, options, bpg,
                                       100, std::uint64_t{1} << 30, 0,
                                       (std::uint64_t{1} << 30) + 1, false, 0, 0, nullptr);
  CHECK_FALSE(coexist.prefetch_ok);
}

TEST_CASE("persistent admission allocates whole blocks to device before host",
          "[window-costs][admission]") {
  constexpr std::uint64_t KiB = 1024;
  constexpr std::uint64_t kBlock = 512 * KiB;
  const std::uint64_t budget = AdmissionAllocator::total;
  auto& manager = mem::MemoryManager::instance();
  manager.reclaim_idle(true);
  manager.attach_device_allocator(0, std::make_unique<AdmissionAllocator>());
  Options options;
  options.device_id = 0;
  options.device_memory_budget_mb = budget >> 20;
  options.host_memory_budget_mb = budget >> 20;
  const std::uint64_t device_base = manager.device_occupied_bytes(0);
  const std::uint64_t host_base = manager.host_usage().occupied_bytes();
  REQUIRE(device_base + 256 * KiB < budget);
  REQUIRE(host_base + 896 * KiB < budget);
  struct ExternalGuard {
    mem::MemoryManager& manager;
    ~ExternalGuard() {
      manager.note_external_device_usage(0, "window-costs-test:device", 0);
      manager.note_external_host_usage("window-costs-test:host", 0);
    }
  } guard{manager};
  auto set_rooms = [&](std::uint64_t device_room, std::uint64_t host_room) {
    manager.note_external_device_usage(
        0, "window-costs-test:device", budget - device_base - device_room);
    manager.note_external_host_usage(
        "window-costs-test:host", budget - host_base - host_room);
  };
  PersistentPrefixCost cost;
  cost.payload_blocks = 2;
  cost.block_capacity = kBlock;

  // Reviewer probe: 256 KiB device + 896 KiB host cannot hold two 512 KiB
  // blocks; both spill to Host and overflow the budget.
  set_rooms(256 * KiB, 896 * KiB);
  CHECK_FALSE(persistent_admissible(cost, options));

  // One whole device block and one Host block fit exactly.
  set_rooms(kBlock, 896 * KiB);
  CHECK(persistent_admissible(cost, options));
  // Host-only transient charge reduces the room available to the spilled block.
  cost.host_only = 1;
  set_rooms(kBlock, kBlock);
  CHECK_FALSE(persistent_admissible(cost, options));
  cost.host_only = 0;
  set_rooms(kBlock, kBlock);
  CHECK(persistent_admissible(cost, options));
}

TEST_CASE("admission credits reusable idle slots without dropping peak capacity",
          "[window-costs][admission]") {
  constexpr std::uint64_t KiB = 1024;
  constexpr std::uint64_t kBlock = 512 * KiB;
  constexpr std::uint64_t budget_bytes = std::uint64_t{64} << 20;
  auto& manager = mem::MemoryManager::instance();
  manager.reclaim_idle(true);
  struct Cleanup {
    mem::MemoryManager& manager;
    ~Cleanup() {
      manager.note_external_device_usage(0, "window-costs-test:idle-device", 0);
      manager.note_external_host_usage("window-costs-test:idle-host", 0);
      manager.reclaim_idle(true);
    }
  } cleanup{manager};

  // Two reusable Host idle slots cover two blocks even with zero Host room;
  // a third block still needs new physical capacity and is rejected.
  {
    Options options;
    options.device_id = 7;  // no device allocator attached on this id
    options.host_memory_budget_mb = budget_bytes >> 20;
    const auto first = manager.allocate_payload(kBlock, MemoryTier::kHost);
    const auto second = manager.allocate_payload(kBlock, MemoryTier::kHost);
    manager.release_payload(second);
    manager.release_payload(first);
    REQUIRE(manager.reusable_payload_slots(MemoryTier::kHost, kBlock) >= 2);
    const std::uint64_t occupied = manager.host_usage().occupied_bytes();
    REQUIRE(occupied < budget_bytes);
    manager.note_external_host_usage("window-costs-test:idle-host",
                                     budget_bytes - occupied);
    PersistentPrefixCost cost;
    cost.block_capacity = kBlock;
    cost.payload_blocks = 2;
    CHECK(persistent_admissible(cost, options));
    cost.payload_blocks = 3;
    CHECK_FALSE(persistent_admissible(cost, options));
    manager.note_external_host_usage("window-costs-test:idle-host", 0);
    manager.reclaim_idle(false);
  }

  // Device idle slots of the compatible capacity are reusable under the
  // allocator's own admission/reuse order; only the configured number fits
  // once the budget is tight.
  {
    manager.attach_device_allocator(0, std::make_unique<AdmissionAllocator>());
    const auto first = manager.allocate_payload(kBlock, MemoryTier::kDevice, 0);
    const auto second = manager.allocate_payload(kBlock, MemoryTier::kDevice, 0);
    manager.release_payload(second);
    manager.release_payload(first);
    REQUIRE(manager.reusable_payload_slots(MemoryTier::kDevice, kBlock, 0) == 2);
    const std::uint64_t occupied = manager.device_occupied_bytes(0);
    REQUIRE(occupied < budget_bytes);
    manager.note_external_device_usage(0, "window-costs-test:idle-device",
                                       budget_bytes - occupied);
    CHECK(manager.device_admissible_blocks(0, budget_bytes >> 20, kBlock, 2) == 2);
    CHECK(manager.device_admissible_blocks(0, budget_bytes >> 20, kBlock, 3) == 2);
    Options options;
    options.device_id = 0;
    options.device_memory_budget_mb = budget_bytes >> 20;
    options.host_memory_budget_mb = budget_bytes >> 20;
    PersistentPrefixCost cost;
    cost.block_capacity = kBlock;
    cost.payload_blocks = 2;
    CHECK(persistent_admissible(cost, options));
  }
}

TEST_CASE("stage owner pricing classifies local refs and charges remote fetches",
          "[window-costs][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution current = StageDistribution::initial(layout, 2);
  const WindowScheduler scheduler(2);
  const StageDistribution next(layout, {2}, ordinary_stage_schedule(8, 2, scheduler.policy()));
  CompressedState source = make_state(layout, 0, 2, 5, all_ids(layout));

  // 找一条远程记录(alias 的现任 executor=0,owner 现持有者=1)与一条本地记录。
  std::vector<orbit_alias_table::Record> records;
  for (BlockId alias = 0; alias < layout.num_blocks() && records.size() < 2; ++alias) {
    for (BlockId owner = 0; owner < layout.num_blocks(); ++owner) {
      const int executor = next.holder(alias);
      const int holder = current.holder(owner);
      const bool remote = records.empty() && executor == 0 && holder == 1;
      const bool local = records.size() == 1 && executor == 0 && holder == 0;
      if (remote || local) {
        orbit_alias_table::Record record;
        record.alias = alias;
        record.owner = owner;
        records.push_back(record);
        break;
      }
    }
  }
  REQUIRE(records.size() == 2);

  Options options;
  options.host_memory_budget_mb = 1;
  const auto pricing = price_stage_owners(records, current, next, source, options, layout, 0);
  REQUIRE(pricing.local_refs.size() == 1);
  CHECK(pricing.local_refs[0] ==
        std::make_pair(records[1].alias, records[1].owner));
  REQUIRE(pricing.requests.size() == 1);
  CHECK(pricing.requests[0] == std::make_pair(records[0].owner, 0));
  const std::uint64_t cap = std::max(
      compression::max_encoded_bytes(
          compression::representation_for_options_codec(options.codec), 2),
      layout.block_bytes());
  CHECK(pricing.increment ==
        owner_transfer_charge(cap, communication::kPacketBlockOverheadBytes, true, false));
  CHECK(pricing.error.empty());

  // 无 Host 预算时不计价(增量恒 0),分类不变。
  const auto unpriced = price_stage_owners(records, current, next, source, Options{}, layout, 0);
  CHECK(unpriced.increment == 0);
  CHECK(unpriced.requests.size() == 1);
}

TEST_CASE("stage local index sparse scans match full scans", "[window-costs]") {
  const StateLayout layout(7, 2);
  const std::vector<std::uint32_t> inner{2};
  const BlockGroupIterator it(layout, inner);
  const std::uint64_t bpg = it.blocks_per_group();
  REQUIRE(it.group_count() == 16);
  for (const int ranks : {2, 3, 5}) {
    for (const bool pair : {false, true}) {
      StageSchedule sched;
      sched.group_count = it.group_count();
      sched.ranks = ranks;
      sched.pair = pair;
      if (pair) {
        sched.group_xor = 8;
        sched.pivot = 8;
      }
      const WindowScheduler scheduler(ranks);
      const StageDistribution source = StageDistribution::initial(layout, ranks);
      OwnerRegistry registry;
      for (BlockId id = 0; id < layout.num_blocks(); ++id) {
        if (id % 2 == 0) {
          registry.insert({id, sched.executor(it.locate(id).group)});
        }
      }
      REQUIRE_FALSE(registry.empty());
      const auto make_rank_state = [&](int me) {
        std::set<BlockId> ids;
        for (BlockId id = 0; id < layout.num_blocks(); ++id) {
          if (source.holder(id) == me) ids.insert(id);
        }
        return make_state(layout, me, ranks, 5, ids);
      };
      std::uint64_t cursor = 0;
      while (cursor < it.group_count()) {
        const auto cand = scheduler.candidate_count(sched, cursor);
        REQUIRE(cand > 0);
        const WindowSchedule full = scheduler.schedule(sched, cursor, cand);
        std::vector<WindowSchedule> windows{full};
        if (full.group_count() > 1) windows.push_back(full.prefix(1));
        for (const WindowSchedule& window : windows) {
          for (int me = 0; me < ranks; ++me) {
            CompressedState sparse_state = make_rank_state(me);
            const auto local_index =
                StageLocalIndex::build(it, sched, sparse_state);
            CompressedState fallback_state = make_rank_state(me);

            const auto flow_sparse = plan_input_flow(it, window, source, sparse_state, bpg, me,
                                                     &registry, &local_index);
            const auto flow_fallback = plan_input_flow(it, window, source, fallback_state, bpg,
                                                       me, &registry, nullptr);
            CHECK(flow_sparse.expected_arrivals == flow_fallback.expected_arrivals);
            CHECK(flow_sparse.sent_ids == flow_fallback.sent_ids);
            CHECK(flow_sparse.local_input_ids == flow_fallback.local_input_ids);
            REQUIRE(flow_sparse.outbound.size() == flow_fallback.outbound.size());
            for (std::size_t oi = 0; oi < flow_sparse.outbound.size(); ++oi) {
              CHECK(flow_sparse.outbound[oi].dst == flow_fallback.outbound[oi].dst);
              REQUIRE(flow_sparse.outbound[oi].blocks.size() ==
                      flow_fallback.outbound[oi].blocks.size());
              for (std::size_t bi = 0; bi < flow_sparse.outbound[oi].blocks.size(); ++bi) {
                CHECK(flow_sparse.outbound[oi].blocks[bi]->id ==
                      flow_fallback.outbound[oi].blocks[bi]->id);
              }
            }

            const auto footprints_sparse = transient_footprints(
                it, window, source, sparse_state, bpg, 100, me, &registry, &local_index);
            const auto footprints_fallback = transient_footprints(
                it, window, source, fallback_state, bpg, 100, me, &registry, nullptr);
            CHECK(footprints_sparse == footprints_fallback);

            for (const bool transactional : {false, true}) {
              const auto costs_sparse = persistent_prefix_costs(
                  it, window, source, sparse_state, bpg, 100, me, transactional, 100, 13,
                  &registry, &local_index);
              const auto costs_fallback = persistent_prefix_costs(
                  it, window, source, fallback_state, bpg, 100, me, transactional, 100, 13,
                  &registry, nullptr);
              REQUIRE(costs_sparse.size() == costs_fallback.size());
              for (std::size_t ci = 0; ci < costs_sparse.size(); ++ci) {
                CHECK(costs_sparse[ci].payload_blocks == costs_fallback[ci].payload_blocks);
                CHECK(costs_sparse[ci].block_capacity == costs_fallback[ci].block_capacity);
                CHECK(costs_sparse[ci].host_only == costs_fallback[ci].host_only);
              }
            }
          }
        }
        cursor = full.visit_end();
      }
    }
  }
}

TEST_CASE("stage local index retire set is held plus alias-only extras",
          "[window-costs]") {
  const StateLayout layout(6, 2);
  const BlockGroupIterator it(layout, {2});
  const auto sched = ordinary_stage_schedule(it.group_count(), 2, ExecutorPolicy::kRoundRobin);
  // 本 rank 持有 {1,5,9};alias 表含已持有(5,重复项)、未持有(7,3)与重复(7)。
  CompressedState state = make_state(layout, 0, 2, 5, {1, 5, 9});
  const std::vector<std::pair<BlockId, BlockId>> alias_table{
      {5, 1}, {7, 5}, {3, 9}, {7, 5}};

  const auto idx = StageLocalIndex::build(it, sched, state, &alias_table);
  REQUIRE(idx.held.size() == 3);
  // 退休集合 = held ∪ {7,3}:尾段恰是 alias-only 差集(去重后 2 项),
  // 与 held 不交;旧实现整份拷贝 held 进 retire 的浪费已消除。
  REQUIRE(idx.retire_extra.size() == 2);
  std::set<BlockId> union_ids;
  for (const auto& e : idx.held) CHECK(union_ids.insert(e.id).second);
  for (const auto& e : idx.retire_extra) CHECK(union_ids.insert(e.id).second);
  CHECK(union_ids == std::set<BlockId>{1, 3, 5, 7, 9});
  // 两段各自按 (visit,slot,id) 升序:range() 的二分前提成立。
  const auto sorted = [](const std::vector<StageLocalIndex::Entry>& v) {
    return std::is_sorted(v.begin(), v.end(),
                          [](const StageLocalIndex::Entry& a,
                             const StageLocalIndex::Entry& b) {
                            if (a.visit != b.visit) return a.visit < b.visit;
                            if (a.slot != b.slot) return a.slot < b.slot;
                            return a.id < b.id;
                          });
  };
  CHECK(sorted(idx.held));
  CHECK(sorted(idx.retire_extra));

  // 无 alias 表:尾段为空,退休集合退化为 held 本身(不拷贝)。
  const auto plain = StageLocalIndex::build(it, sched, state);
  CHECK(plain.held.size() == 3);
  CHECK(plain.retire_extra.empty());

  // Zero-length payload must not throw in owner_transfer_charge.
  CHECK(owner_transfer_charge(0, 7, true, false) == 7);
  CHECK(owner_transfer_charge(0, 7, false, true) == 7);
}

#endif  // COMPQSIM_TESTS_HAS_MPI
