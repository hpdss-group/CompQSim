// window_costs 在 core 库(纯计算),CPU-only 构建同样链接。
// Owner 传输/缓存内存核算:阶段起始取包计价与窗口去重扣减。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>

#include <vector>

#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/prefetch_controller.hpp"
#include "runtime/window_driver.hpp"
#include "state/orbit_alias_table.hpp"
#include "runtime/window_scheduler.hpp"
#include "runtime/source_retirement.hpp"
#include "state/compressed_state.hpp"

namespace {
using namespace compqsim;
namespace mem = memory;
namespace cf = compression;

// RCCL 计价常数(与 window_costs.cpp 同步):未知元数据信封上界 41B;
// Raw 已知元数据信封头 20B(cf::kEnvelopePrefixSize)。
constexpr std::uint64_t kMaxEnvelopeBytes = 41;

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

TEST_CASE("owner transfer charge: receiver pays landing+envelope+frame, sender pays envelope+frame",
            "[window-costs][alias]") {
  // RCCL:接收 = 落点容量 + 信封 + 分帧头(36);发送 = 信封 + 分帧头。
  CHECK(owner_transfer_charge(20, 7, true) ==
        memory::MemoryManager::round_capacity(20) + 7 + 36);
  CHECK(owner_transfer_charge(20, 7, false) == 43);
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
  // 命中只删远端接收份额(每块 capacity+最大信封)与本地信封临时;输出暂存不变,
  // 阶段起始副本计价保留在取包增量(不在窗口足迹内重复出现)。
  CHECK(with[0] + remote_blocks * (100 + kMaxEnvelopeBytes) +
            held_blocks * cf::kEnvelopePrefixSize ==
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

  const auto admitted = local_admission(
      it, candidate,
      AdmissionInputs{dist, source, options, bpg, 100, std::uint64_t{1} << 30, 0, 0, false,
                      0, 0, nullptr});
  CHECK(admitted.width == candidate.group_count());
  CHECK(admitted.prefetch_ok);

  const auto starved = local_admission(
      it, candidate, AdmissionInputs{dist, source, options, bpg, 100, 1, 0, 0, false, 0, 0,
                                     nullptr});
  CHECK(starved.width == 0);

  const auto coexist = local_admission(
      it, candidate,
      AdmissionInputs{dist, source, options, bpg, 100, std::uint64_t{1} << 30, 0,
                      (std::uint64_t{1} << 30) + 1, false, 0, 0, nullptr});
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

TEST_CASE("stage alias plan routes first-touch owner transfers and local metadata synthesis",
          "[window-costs][alias]") {
  const StateLayout layout(6, 2);  // 16 blocks, group = id >> 1 with inner {2}
  const StageDistribution current = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const auto schedule = ordinary_stage_schedule(it.group_count(), 2,
                                                ExecutorPolicy::kRoundRobin);
  const StageDistribution next(layout, {2}, schedule);

  // needs_alias_ref == false: owner 6 (source 0 -> dst 1), alias 2 (next dst
  // 1) triggers the first-touch owner transfer in alias 2's first window.
  orbit_alias_table::Record follow;
  follow.alias = 2;
  follow.owner = 6;
  const auto source_plan = build_stage_alias_plan({follow}, current, next, it, schedule, 0);
  const auto dest_plan = build_stage_alias_plan({follow}, current, next, it, schedule, 1);
  CHECK(source_plan.retirement_refs.empty());
  CHECK_FALSE(source_plan.cache_targets.empty());
  CHECK(source_plan.alias_metadata.empty());
  REQUIRE(dest_plan.alias_metadata.count(2) == 1);
  REQUIRE(dest_plan.owner_events.size() == 1);
  CHECK(dest_plan.owner_events[0].owner == 6);
  CHECK(dest_plan.owner_events[0].trigger_visit == 1);  // min(alias visit 1, owner visit 3)
  CHECK(std::find(dest_plan.cached_owner_last_reads.begin(),
                  dest_plan.cached_owner_last_reads.end(),
                  std::make_pair(std::uint64_t{3}, BlockId{6})) !=
        dest_plan.cached_owner_last_reads.end());

  WindowScheduler scheduler(2);
  const WindowSchedule window = scheduler.schedule(schedule, 1, 1);  // group 1 -> rank 1
  REQUIRE(window.group_at(0) == 1);
  CompressedState rank0_state = make_state(layout, 0, 2, 5, {});
  auto owner_meta = raw_meta(4, 5);
  rank0_state.publish(mem::make_block(6, owner_meta, std::byte{0}, 5));
  cf::BlockMeta alias_meta;
  alias_meta.representation = cf::Representation::kAlias;
  alias_meta.amplitude_count = 4;
  alias_meta.payload_len = 0;
  alias_meta.params = cf::OrbitAliasParams{6, 0, 0, 0};
  cf::CompressedBlock alias_block;
  alias_block.id = 2;
  alias_block.meta = alias_meta;
  rank0_state.publish(std::move(alias_block));
  CompressedState rank1_state = make_state(layout, 1, 2, 5, {});
  const auto source_flow = plan_input_flow(it, window, current, rank0_state,
                                           it.blocks_per_group(), 0, nullptr, nullptr,
                                           &source_plan);
  CHECK(source_flow.expected_arrivals == 0);
  REQUIRE(source_flow.outbound.size() == 1);
  REQUIRE(source_flow.outbound[0].blocks.size() == 1);
  CHECK(source_flow.outbound[0].blocks[0]->id == 6);  // alias metadata not sent
  const auto dest_flow = plan_input_flow(it, window, current, rank1_state,
                                         it.blocks_per_group(), 1, nullptr, nullptr,
                                         &dest_plan);
  CHECK(dest_flow.expected_arrivals == 1);
  CHECK(std::find(dest_flow.owner_arrival_ids.begin(), dest_flow.owner_arrival_ids.end(), 6) !=
        dest_flow.owner_arrival_ids.end());
  CHECK(std::find(dest_flow.synthesized_alias_ids.begin(),
                  dest_flow.synthesized_alias_ids.end(), 2) !=
        dest_flow.synthesized_alias_ids.end());
  bool found_synth = false, found_owner = false;
  for (const auto& transfer : dest_flow.transfers) {
    if (transfer.id == 2 && transfer.dst == 1 && transfer.local_synthesis) found_synth = true;
    if (transfer.id == 6 && transfer.dst == 1 && transfer.owner_cache) found_owner = true;
  }
  CHECK(found_synth);
  CHECK(found_owner);
}

TEST_CASE("local alias synthesis avoids the window kAlias envelope charge",
          "[window-costs][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution current = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const auto schedule = ordinary_stage_schedule(it.group_count(), 2,
                                                ExecutorPolicy::kRoundRobin);
  const StageDistribution next(layout, {2}, schedule);
  // source == alias_dst == rank 1, alias metadata currently held by rank 0.
  orbit_alias_table::Record local;
  local.alias = 2;
  local.owner = 3;
  const auto plan = build_stage_alias_plan({local}, current, next, it, schedule, 1);
  REQUIRE(plan.alias_metadata.count(2) == 1);
  CHECK(plan.owner_events.empty());
  REQUIRE(plan.retirement_refs.size() == 1);
  WindowScheduler scheduler(2);
  const WindowSchedule window = scheduler.schedule(schedule, 1, 1);
  CompressedState state = make_state(layout, 1, 2, 5, {3});
  const auto without = transient_footprints(it, window, current, state,
                                            it.blocks_per_group(), 100, 1, nullptr, nullptr,
                                            nullptr);
  const auto with = transient_footprints(it, window, current, state,
                                         it.blocks_per_group(), 100, 1, nullptr, nullptr,
                                         &plan);
  REQUIRE(without.size() == 1);
  CHECK(with[0] < without[0]);
  CHECK(without[0] - with[0] == 100 + kMaxEnvelopeBytes);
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
  const auto ids = [&](const StageLocalIndex& index, const StageLocalIndex::Rows& rows) {
    std::vector<BlockId> out;
    index.for_window(rows, 0, it.group_count(),
                     [&](std::uint64_t, BlockId id) { out.push_back(id); });
    return out;
  };
  CHECK(ids(idx, idx.held) == std::vector<BlockId>{1, 5, 9});
  CHECK(ids(idx, idx.retire_extra) == std::vector<BlockId>{3, 7});
  const auto plain = StageLocalIndex::build(it, sched, state);
  CHECK(ids(plain, plain.held) == ids(idx, idx.held));
  CHECK(ids(plain, plain.retire_extra).empty());

  // Zero-length payload must not throw in owner_transfer_charge.
  CHECK(owner_transfer_charge(0, 7, true) == 43);
  CHECK(owner_transfer_charge(0, 7, false) == 43);
}

TEST_CASE("stage local index preserves visit order and the exclusive end at full key width",
          "[window-costs]") {
  // 33 id bits + 31 visit bits fill uint64_t exactly. With 34 id bits
  // the last visit must not wrap into an earlier one.
  for (const unsigned d : {33u, 34u}) {
    CAPTURE(d);
    const StateLayout layout(d + 2, 2);
    const BlockGroupIterator it(layout, {3, 5});  // Slots occupy id bits 1 and 3.
    const auto sched = ordinary_stage_schedule(it.group_count(), 2, ExecutorPolicy::kRoundRobin);
    const auto last = layout.num_blocks() - 1;
    const auto end = it.group_count();
    const auto state = make_state(layout, 0, 2, 5, {0, 1, 2, 4, 8, 9, 10, last - 2, last});
    const std::vector<std::pair<BlockId, BlockId>> aliases{
        {3, 1}, {last, 1}, {last - 8, 1}, {3, 1}};
    const auto index = StageLocalIndex::build(it, sched, state, &aliases);
    CHECK(std::holds_alternative<StageLocalIndex::PackedRows>(index.held) == (d == 33));
    const auto window = [&](const StageLocalIndex::Rows& rows, std::uint64_t a, std::uint64_t b) {
      std::vector<BlockId> result;
      index.for_window(rows, a, b, [&](std::uint64_t visit, BlockId id) {
        CHECK(visit >= a);
        CHECK(visit < b);
        result.push_back(id);
      });
      return result;
    };
    CHECK(window(index.held, 0, 2) == std::vector<BlockId>{0, 2, 8, 10, 1, 9});
    CHECK(window(index.held, 2, 3) == std::vector<BlockId>{4});
    CHECK(window(index.held, 3, end - 1).empty());
    CHECK(window(index.held, end - 1, end) == std::vector<BlockId>{last - 2, last});
    CHECK(window(index.held, end, end).empty());
    CHECK(window(index.retire_extra, 0, end) == std::vector<BlockId>{3, last - 8});
  }
}

TEST_CASE("persistent staging delta tracks host outbound payloads, not envelopes",
          "[window-costs][admission]") {
  // me=0 持有组 0/1 全部块;组 1 执行者为 rank 1 → id 2,3 是 Host 出边。
  // staging 需求须按出边载荷长度计(2x2MiB),不能按信封/元数据反推;
  // 断言用相对差值(当前持有量变化引起的 host_only 增量),与计划器位置细节无关。
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(2);
  const auto sched = ordinary_stage_schedule(it.group_count(), 2, ExecutorPolicy::kRoundRobin);
  const WindowSchedule window = scheduler.schedule(sched, 0, 2);
  constexpr std::uint64_t kPayload = std::uint64_t{2} << 20;
  CompressedState source = make_state(layout, 0, 2, kPayload, all_ids(layout));
  const auto costs_at = [&](std::uint64_t current_staging) {
    return persistent_prefix_costs(it, window, dist, source, it.blocks_per_group(), kPayload, 0,
                                   false, 0, 0, nullptr, nullptr, nullptr, current_staging);
  };
  const auto costs = costs_at(0);
  const auto covered = costs_at(2 * kPayload);
  const auto partial = costs_at(kPayload);
  REQUIRE(costs.size() == 2);
  // 未持有 staging 时多计 4MiB(两块出边载荷);全持有时不计;半持有补差额 2MiB。
  CHECK(costs.back().host_only - covered.back().host_only == 2 * kPayload);
  CHECK(costs.back().host_only - partial.back().host_only == kPayload);
}

TEST_CASE("persistent staging delta is gated to sharded states", "[window-costs][admission]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(2);
  const auto sched = ordinary_stage_schedule(it.group_count(), 2, ExecutorPolicy::kRoundRobin);
  const WindowSchedule window = scheduler.schedule(sched, 0, 2);
  constexpr std::uint32_t kPayload = 4096;
  CompressedState sharded = make_state(layout, 0, 2, kPayload, all_ids(layout));
  CompressedState solo = make_state(layout, 0, 1, kPayload, all_ids(layout));
  const auto sharded_costs = persistent_prefix_costs(
      it, window, dist, sharded, it.blocks_per_group(), kPayload, 0, false, 0, 0, nullptr,
      nullptr, nullptr, 0);
  const auto solo_costs = persistent_prefix_costs(it, window, dist, solo, it.blocks_per_group(),
                                                  kPayload, 0, false, 0, 0, nullptr, nullptr,
                                                  nullptr, 0);
  // 同一窗口:分片状态多计两块出边 staging(2x4096),单 rank 状态零计价。
  CHECK(sharded_costs.back().host_only - solo_costs.back().host_only == 2 * kPayload);
}

TEST_CASE("zero window proof requires complete global coverage", "[window]") {
  StateLayout layout(6, 2);
  BlockGroupIterator groups(layout, {2, 3});
  ZeroGroupCoverage cover(groups);

  auto make_zero = [&](std::uint64_t g, std::uint64_t slot) {
    cf::CompressedBlock b;
    b.id = groups.block_id(g, slot);
    b.meta.representation = cf::Representation::kZero;
    b.meta.params = cf::ZeroParams{};
    b.meta.amplitude_count = 4;
    return b;
  };

  SECTION("missing one block is incomplete until it is supplied") {
    for (std::uint64_t slot = 0; slot < 3; ++slot) {
      cover.observe(make_zero(0, slot));
    }
    REQUIRE_FALSE(cover.complete(0));
    cover.observe(make_zero(0, 3));
    REQUIRE(cover.complete(0));
  }

  SECTION("completing one group does not complete another group") {
    for (std::uint64_t slot = 0; slot < 4; ++slot) {
      cover.observe(make_zero(0, slot));
    }
    REQUIRE(cover.complete(0));
    REQUIRE_FALSE(cover.complete(1));
    for (std::uint64_t slot = 0; slot < 3; ++slot) {
      cover.observe(make_zero(1, slot));
    }
    REQUIRE_FALSE(cover.complete(1));
    cover.observe(make_zero(1, 3));
    REQUIRE(cover.complete(1));
  }

  SECTION("empty kAlias payload does not count as zero") {
    for (std::uint64_t slot = 0; slot < 3; ++slot) {
      cover.observe(make_zero(1, slot));
    }
    cf::CompressedBlock alias = make_zero(1, 3);
    alias.meta.representation = cf::Representation::kAlias;
    alias.meta.params = cf::OrbitAliasParams{};
    cover.observe(alias);
    REQUIRE_FALSE(cover.complete(1));
    cover.observe(make_zero(1, 3));
    REQUIRE(cover.complete(1));
  }

  SECTION("amplitude_count mismatch does not count as zero") {
    for (std::uint64_t slot = 0; slot < 3; ++slot) {
      cover.observe(make_zero(2, slot));
    }
    cf::CompressedBlock bad_count = make_zero(2, 3);
    bad_count.meta.amplitude_count = 3;
    cover.observe(bad_count);
    REQUIRE_FALSE(cover.complete(2));
    cover.observe(make_zero(2, 3));
    REQUIRE(cover.complete(2));
  }

  SECTION("duplicate observation beyond four is conservatively incomplete") {
    for (std::uint64_t slot = 0; slot < 4; ++slot) {
      cover.observe(make_zero(3, slot));
    }
    REQUIRE(cover.complete(3));
    cover.observe(make_zero(3, 0));
    REQUIRE_FALSE(cover.complete(3));
  }
}

TEST_CASE("mixed static windows omit only certified targets on every rank",
          "[window-costs][stage_route][mixed-zero]") {
  const StateLayout layout(12, 2);
  const auto src = StageDistribution::initial(layout, 4);
  const BlockGroupIterator it(layout, {2, 3, 4, 5, 6, 7});
  const auto route = StageRoute::compile(src, it);
  REQUIRE(route);
  const auto sched = ordinary_stage_schedule(it.group_count(), 4, ExecutorPolicy::kRoundRobin);
  const WindowSchedule window(sched, 0, 4);
  for (int rank = 0; rank < 4; ++rank) {
    // Every group has 16 slots per source. Only 1 and 3 have complete
    // coverage. Their executors still have to send to both 0 and 2.
    ZeroGroupCoverage cover(it);
    cover.counts()[0] = 63;
    cover.counts()[1] = cover.counts()[3] = 64;
    std::set<BlockId> ids;
    for (BlockId id = rank; id < 256; id += 4) ids.insert(id);
    auto state = make_state(layout, rank, 4, 32, ids);
    const auto flow = plan_routed_input_flow(it, window, *route, state, rank, &cover, false);
    CHECK_FALSE(flow.proven_zero);
    CHECK(flow.local_zero == (rank % 2 == 1));
    CHECK(flow.expected_arrivals == (rank % 2 ? 0u : 48u));
    CHECK(flow.sent_ids.size() == (rank % 2 ? 32u : 16u));
    CHECK(flow.outbound.size() == (rank % 2 ? 2u : 1u));
    for (const auto& peer : flow.outbound) {
      CHECK(peer.dst != rank);
      CHECK(peer.dst % 2 == 0);
      CHECK(peer.blocks.size() == 16);
      for (const auto* block : peer.blocks) {
        CHECK(block->id % 4 == static_cast<unsigned>(rank));
        CHECK(block->id / 64 == static_cast<unsigned>(peer.dst));
      }
    }

    // A short prefix leaves ranks 2 and 3 without a local group.
    const auto prefix = plan_routed_input_flow(it, window.prefix(2), *route, state, rank,
                                               &cover, false);
    CHECK_FALSE(prefix.proven_zero);
    CHECK(prefix.local_zero == (rank == 1));
    CHECK(prefix.expected_arrivals == (rank == 0 ? 48u : 0u));
    CHECK(prefix.sent_ids.size() == (rank == 0 ? 0u : 16u));

    cover.counts()[0] = cover.counts()[2] = 64;
    const auto all = plan_routed_input_flow(it, window, *route, state, rank, &cover, false);
    CHECK(all.proven_zero);
    CHECK(all.local_zero);
    CHECK(all.expected_arrivals == 0);
    CHECK(all.outbound.empty());
    CHECK(all.sent_ids.empty());

    const auto plain = plan_routed_input_flow(it, window, *route, state, rank, nullptr, false);
    CHECK_FALSE(plain.proven_zero);
    CHECK_FALSE(plain.local_zero);
    CHECK(plain.expected_arrivals == 48);
    CHECK(plain.sent_ids.size() == 48);
  }
}

TEST_CASE("footprint pricing must precede registering delivered owner keys",
          "[window-costs][alias][submission-order]") {
  // Two-rank stage where rank 1 executes a group requiring an alias block
  // whose owner lives on rank 0. First-touch owner delivery produces a
  // delivered_owner_keys entry; pricing footprints BEFORE registering that key
  // must include the owner transfer charge, whereas pricing AFTER registering
  // silently drops it.
  const StateLayout layout(6, 2);
  const StageDistribution current = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const auto schedule = ordinary_stage_schedule(it.group_count(), 2,
                                                ExecutorPolicy::kRoundRobin);
  const StageDistribution next(layout, {2}, schedule);
  // Block 0 (held by rank 0) is the owner of alias block 2 (used by rank 1's
  // group 1).
  orbit_alias_table::Record remote_owner;
  remote_owner.alias = 2;
  remote_owner.owner = 0;
  const auto plan = build_stage_alias_plan({remote_owner}, current, next, it, schedule, 1);
  REQUIRE(plan.alias_metadata.count(2) == 1);
  REQUIRE_FALSE(plan.owner_events.empty());

  WindowScheduler scheduler(2);
  const WindowSchedule window = scheduler.schedule(schedule, 0, 2);
  CompressedState state = make_state(layout, 1, 2, 5, {1, 3});
  OwnerRegistry registry;
  const auto flow = plan_input_flow(it, window, current, state, it.blocks_per_group(),
                                    1, &registry, nullptr, &plan);
  REQUIRE_FALSE(flow.delivered_owner_keys.empty());

  const auto fp_before_register = transient_footprints(
      it, window, current, state, it.blocks_per_group(), 100, 1, &registry, nullptr, &plan);
  for (const auto& key : flow.delivered_owner_keys) registry.insert(key);
  const auto fp_after_register = transient_footprints(
      it, window, current, state, it.blocks_per_group(), 100, 1, &registry, nullptr, &plan);

  REQUIRE(fp_before_register.size() == 2);
  REQUIRE(fp_after_register.size() == 2);
  // Pre-registration pricing charges the first-touch owner delivery; post-registration
  // pricing treats it as already resident and drops the charge.
  CHECK(fp_before_register[1] > fp_after_register[1]);
  CHECK(fp_before_register[1] - fp_after_register[1] >= memory::MemoryManager::round_capacity(100) + kMaxEnvelopeBytes);
}

TEST_CASE("PrefetchController enforces 5-state transitions and atomic single handoff",
          "[window-costs][prefetch-state-machine]") {
  struct FakeExchange {
    bool ready = false;
    int poll_calls = 0;
    int complete_calls = 0;
    int payload = 42;
    bool poll() {
      ++poll_calls;
      return ready;
    }
    int complete() {
      ++complete_calls;
      return payload;
    }
  };
  struct FakeInputs {
    int value = 0;
  };
  struct FakeGroup {
    int id = 0;
    explicit FakeGroup(int v) : id(v) {}
  };
  using Controller =
      compqsim::window_detail::BasicPrefetchController<FakeExchange, FakeInputs, FakeGroup>;
  using State = Controller::State;

  const auto make_window = [] {
    const auto sched = ordinary_stage_schedule(4, 2, ExecutorPolicy::kRoundRobin);
    return WindowSchedule(sched, 0, 2);
  };
  const auto collect = [](int raw, const WindowFlow&) { return FakeInputs{raw + 1}; };

  SECTION("Idle -> ExchangeInFlight -> atomic adopt -> Idle (single handoff)") {
    Controller ctrl;
    CHECK(ctrl.is_idle());
    CHECK_FALSE(ctrl.poll_inflight());
    CHECK(ctrl.prepared_group() == nullptr);
    CHECK_FALSE(ctrl.adopt().has_value());
    CHECK_THROWS(ctrl.window());
    CHECK_THROWS(ctrl.flow());
    CHECK_THROWS(ctrl.ready_inputs());

    ctrl.submit(make_window(), WindowFlow{}, {128}, FakeExchange{false, 0, 0, 10});
    CHECK(ctrl.state() == State::kExchangeInFlight);
    CHECK_FALSE(ctrl.poll_inflight());
    CHECK_THROWS(ctrl.ready_inputs());

    auto adopted = ctrl.adopt();
    REQUIRE(adopted.has_value());
    CHECK(ctrl.is_idle());
    CHECK(adopted->in_flight_op.has_value());
    CHECK_FALSE(adopted->ready_inputs.has_value());
    CHECK_FALSE(adopted->ready_group.has_value());
    CHECK_FALSE(adopted->prefetched_zero);
    CHECK(adopted->footprints == std::vector<std::uint64_t>{128});
    CHECK(adopted->in_flight_op->complete() == 10);
    // Second adopt must return nullopt (every input adopted at most once).
    CHECK_FALSE(ctrl.adopt().has_value());
  }

  SECTION("Idle -> ExchangeInFlight -> Received -> atomic adopt -> Idle") {
    Controller ctrl;
    ctrl.submit(make_window(), WindowFlow{}, {64}, FakeExchange{true, 0, 0, 20});
    CHECK(ctrl.poll_inflight());
    ctrl.complete_receive(collect);
    CHECK(ctrl.state() == State::kReceived);
    CHECK(ctrl.ready_inputs().value == 21);
    CHECK_FALSE(ctrl.poll_inflight());

    auto adopted = ctrl.adopt();
    REQUIRE(adopted.has_value());
    CHECK(ctrl.is_idle());
    CHECK_FALSE(adopted->in_flight_op.has_value());
    REQUIRE(adopted->ready_inputs.has_value());
    CHECK(adopted->ready_inputs->value == 21);
    CHECK_FALSE(adopted->ready_group.has_value());
    CHECK_FALSE(adopted->prefetched_zero);
  }

  SECTION("Idle -> ExchangeInFlight -> Received -> Zero -> atomic adopt -> Idle") {
    Controller ctrl;
    ctrl.submit(make_window(), WindowFlow{}, {}, FakeExchange{true, 0, 0, 30});
    ctrl.complete_receive(collect);
    ctrl.mark_zero();
    CHECK(ctrl.is_zero());

    auto adopted = ctrl.adopt();
    REQUIRE(adopted.has_value());
    CHECK(ctrl.is_idle());
    CHECK_FALSE(adopted->in_flight_op.has_value());
    REQUIRE(adopted->ready_inputs.has_value());
    CHECK(adopted->ready_inputs->value == 31);
    CHECK_FALSE(adopted->ready_group.has_value());
    CHECK(adopted->prefetched_zero);
  }

  SECTION("Idle -> ExchangeInFlight -> Received -> GroupPrepared -> atomic adopt -> Idle") {
    Controller ctrl;
    ctrl.submit(make_window(), WindowFlow{}, {256}, FakeExchange{true, 0, 0, 40});
    ctrl.complete_receive(collect);
    auto& grp = ctrl.prepare_group(99);
    CHECK(grp.id == 99);
    CHECK(ctrl.is_group_prepared());
    REQUIRE(ctrl.prepared_group() != nullptr);
    CHECK(ctrl.prepared_group()->id == 99);

    auto adopted = ctrl.adopt();
    REQUIRE(adopted.has_value());
    CHECK(ctrl.is_idle());
    CHECK_FALSE(adopted->in_flight_op.has_value());
    REQUIRE(adopted->ready_inputs.has_value());
    CHECK(adopted->ready_inputs->value == 41);
    REQUIRE(adopted->ready_group.has_value());
    CHECK(adopted->ready_group->id == 99);
    CHECK_FALSE(adopted->prefetched_zero);
  }

  SECTION("Illegal transitions throw protocol errors without masking") {
    Controller ctrl;
    CHECK_THROWS(ctrl.complete_receive(collect));
    CHECK_THROWS(ctrl.mark_zero());
    CHECK_THROWS(ctrl.prepare_group(1));

    ctrl.submit(make_window(), WindowFlow{}, {}, FakeExchange{true, 0, 0, 5});
    // Cannot double-submit, mark_zero, or prepare_group while in flight.
    CHECK_THROWS(ctrl.submit(make_window(), WindowFlow{}, {}, FakeExchange{}));
    CHECK_THROWS(ctrl.mark_zero());
    CHECK_THROWS(ctrl.prepare_group(1));

    ctrl.complete_receive(collect);
    // Cannot submit or receive again while received.
    CHECK_THROWS(ctrl.submit(make_window(), WindowFlow{}, {}, FakeExchange{}));
    CHECK_THROWS(ctrl.complete_receive(collect));

    ctrl.mark_zero();
    // Cannot submit, receive, mark_zero, or prepare_group from kZero.
    CHECK_THROWS(ctrl.submit(make_window(), WindowFlow{}, {}, FakeExchange{}));
    CHECK_THROWS(ctrl.complete_receive(collect));
    CHECK_THROWS(ctrl.mark_zero());
    CHECK_THROWS(ctrl.prepare_group(1));
    REQUIRE(ctrl.adopt().has_value());

    ctrl.submit(make_window(), WindowFlow{}, {}, FakeExchange{true, 0, 0, 7});
    ctrl.complete_receive(collect);
    ctrl.prepare_group(77);
    // Cannot submit, receive, mark_zero, or prepare_group again from kGroupPrepared.
    CHECK_THROWS(ctrl.submit(make_window(), WindowFlow{}, {}, FakeExchange{}));
    CHECK_THROWS(ctrl.complete_receive(collect));
    CHECK_THROWS(ctrl.mark_zero());
    CHECK_THROWS(ctrl.prepare_group(88));
  }
}

TEST_CASE("PrefetchController enters terminal failed state and releases resources cleanly on exceptions",
          "[window-costs][prefetch-state-machine][fault-injection]") {
  struct Counters {
    int op_live = 0;
    int op_destroys = 0;
    int complete_calls = 0;
    int inputs_live = 0;
    int inputs_destroys = 0;
    int group_live = 0;
  };
  struct TrackedExchange {
    Counters* c = nullptr;
    bool throw_on_complete = false;
    bool moved_from = false;
    TrackedExchange(Counters* counters, bool fail) : c(counters), throw_on_complete(fail) {
      ++c->op_live;
    }
    TrackedExchange(TrackedExchange&& o) noexcept
        : c(o.c), throw_on_complete(o.throw_on_complete), moved_from(o.moved_from) {
      o.moved_from = true;
    }
    TrackedExchange& operator=(TrackedExchange&&) = delete;
    TrackedExchange(const TrackedExchange&) = delete;
    ~TrackedExchange() {
      if (!moved_from && c) {
        --c->op_live;
        ++c->op_destroys;
      }
    }
    bool poll() const { return true; }
    int complete() {
      ++c->complete_calls;
      if (throw_on_complete) throw std::runtime_error("injected exchange complete failure");
      return 77;
    }
  };
  struct TrackedInputs {
    Counters* c = nullptr;
    int value = 0;
    bool moved_from = false;
    TrackedInputs(Counters* counters, int v) : c(counters), value(v) { ++c->inputs_live; }
    TrackedInputs(TrackedInputs&& o) noexcept
        : c(o.c), value(o.value), moved_from(o.moved_from) {
      o.moved_from = true;
    }
    TrackedInputs& operator=(TrackedInputs&&) = delete;
    TrackedInputs(const TrackedInputs&) = delete;
    ~TrackedInputs() {
      if (!moved_from && c) {
        --c->inputs_live;
        ++c->inputs_destroys;
      }
    }
  };
  struct TrackedGroup {
    Counters* c = nullptr;
    TrackedGroup(Counters* counters, bool fail) : c(counters) {
      if (fail) throw std::runtime_error("injected group prepare failure");
      ++c->group_live;
    }
    TrackedGroup(TrackedGroup&& o) noexcept : c(o.c) { o.c = nullptr; }
    TrackedGroup(const TrackedGroup&) = delete;
    ~TrackedGroup() {
      if (c) --c->group_live;
    }
  };

  using Controller =
      compqsim::window_detail::BasicPrefetchController<TrackedExchange, TrackedInputs, TrackedGroup>;
  const auto make_window = [] {
    const auto sched = ordinary_stage_schedule(4, 2, ExecutorPolicy::kRoundRobin);
    return WindowSchedule(sched, 0, 2);
  };

  SECTION("complete() throws: terminal kFailed, single exchange destroy, no re-completion") {
    Counters c;
    {
      Controller ctrl;
      ctrl.submit(make_window(), WindowFlow{}, {64}, TrackedExchange(&c, true));
      CHECK(c.op_live == 1);
      CHECK_THROWS_AS(
          ctrl.complete_receive([&](int v, const WindowFlow&) { return TrackedInputs(&c, v); }),
          std::runtime_error);
      CHECK(ctrl.is_failed());
      CHECK(c.complete_calls == 1);
      CHECK(c.op_live == 0);
      CHECK(c.op_destroys == 1);
      CHECK(c.inputs_live == 0);
      CHECK_FALSE(ctrl.poll_inflight());
      CHECK(ctrl.prepared_group() == nullptr);
      CHECK_THROWS(ctrl.window());
      CHECK_THROWS(ctrl.flow());
      CHECK_THROWS(ctrl.ready_inputs());
      CHECK_THROWS(ctrl.adopt());
      CHECK_THROWS(ctrl.complete_receive(
          [&](int v, const WindowFlow&) { return TrackedInputs(&c, v); }));
      CHECK_THROWS(ctrl.submit(make_window(), WindowFlow{}, {64}, TrackedExchange(&c, false)));
      CHECK(c.complete_calls == 1);
    }
    CHECK(c.op_live == 0);
    CHECK(c.inputs_live == 0);
  }

  SECTION("collect() throws: terminal kFailed, exchange completed once and released") {
    Counters c;
    {
      Controller ctrl;
      ctrl.submit(make_window(), WindowFlow{}, {64}, TrackedExchange(&c, false));
      CHECK_THROWS_AS(
          ctrl.complete_receive([&](int, const WindowFlow&) -> TrackedInputs {
            throw std::runtime_error("injected collect failure");
          }),
          std::runtime_error);
      CHECK(ctrl.is_failed());
      CHECK(c.complete_calls == 1);
      CHECK(c.op_live == 0);
      CHECK(c.op_destroys == 1);
      CHECK(c.inputs_live == 0);
      CHECK_THROWS(ctrl.adopt());
      CHECK_THROWS(ctrl.ready_inputs());
      CHECK_THROWS(ctrl.complete_receive(
          [&](int v, const WindowFlow&) { return TrackedInputs(&c, v); }));
      CHECK(c.complete_calls == 1);
    }
    CHECK(c.op_live == 0);
    CHECK(c.inputs_live == 0);
  }

  SECTION("prepare_group() throws: terminal kFailed, materialized inputs released cleanly") {
    Counters c;
    {
      Controller ctrl;
      ctrl.submit(make_window(), WindowFlow{}, {64}, TrackedExchange(&c, false));
      ctrl.complete_receive([&](int v, const WindowFlow&) { return TrackedInputs(&c, v); });
      CHECK(c.op_live == 0);
      CHECK(c.inputs_live == 1);
      CHECK_THROWS_AS(ctrl.prepare_group(&c, true), std::runtime_error);
      CHECK(ctrl.is_failed());
      CHECK(c.inputs_live == 0);
      CHECK(c.inputs_destroys == 1);
      CHECK(c.group_live == 0);
      CHECK(ctrl.prepared_group() == nullptr);
      CHECK_THROWS(ctrl.adopt());
      CHECK_THROWS(ctrl.ready_inputs());
      CHECK_THROWS(ctrl.mark_zero());
      CHECK_THROWS(ctrl.prepare_group(&c, false));
    }
    CHECK(c.op_live == 0);
    CHECK(c.inputs_live == 0);
    CHECK(c.group_live == 0);
  }
}
