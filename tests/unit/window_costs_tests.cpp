// window_costs lives in compqsim_dist; only MPI builds link it.
#if defined(COMPQSIM_TESTS_HAS_MPI)
// 跨卡 Alias 内存核算:目标态实际包长、发布时点上界、本地工作区单计。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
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
  return communication::kMessageHeaderSize + compression::kEnvelopePrefixSize +
         compression::kOrbitAliasParamsBytes;
}

compqsim::compression::BlockMeta raw_meta(std::uint32_t payload_len) {
  compqsim::compression::BlockMeta meta;
  meta.codec = compression::kCodecRaw;
  meta.amplitude_count = 4;
  meta.payload_len = payload_len;
  return meta;
}

CompressedState make_state(const StateLayout& layout, int rank, int size,
                           std::uint32_t payload_len, const std::set<BlockId>& ids) {
  static std::uint64_t next_run = 700001;
  CompressedState state(layout, rank, size, next_run++);
  for (const BlockId id : ids)
    state.publish(mem::make_block(id, raw_meta(payload_len), std::byte{0}, payload_len));
  return state;
}

std::set<BlockId> all_ids(const StateLayout& layout) {
  std::set<BlockId> ids;
  for (BlockId id = 0; id < layout.num_blocks(); ++id) ids.insert(id);
  return ids;
}

CrossCardAliasPlan make_cross(const StageDistribution& dist, std::uint64_t bpg) {
  CrossCardAliasPlan cross;
  cross.active = true;
  cross.group_xor = 1;
  cross.block_xor = bpg;
  cross.distribution = &dist;
  return cross;
}
}  // namespace

TEST_CASE("cross-card sender charges the destination packet, not the stale source",
          "[window-costs][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(2);
  const WindowSchedule window = scheduler.schedule(1, 1);  // group 1 -> executor 1
  const CrossCardAliasPlan& cross = [&] {
    static CrossCardAliasPlan plan = make_cross(dist, it.blocks_per_group());
    return plan;
  }();
  // Owners of group 1 are blocks 0,1 (block_xor=2);初始轮转下 holder 分别 0,1。
  REQUIRE(dist.holder(0) == 0);
  REQUIRE(dist.holder(1) == 1);
  REQUIRE(window.executor(1) == 1);

  CompressedState source = make_state(layout, 0, 2, 5, {0, 1, 2, 3});
  CompressedState destination = make_state(layout, 0, 2, 20, all_ids(layout));
  const auto fp = transient_footprints(it, window, dist, source, &destination,
                                       it.blocks_per_group(), 100, 0, &cross, true);
  // 普通发送计源块 2 的旧包长(5);跨卡发送侧 owner 0(holder=本rank)按
  // 目标态实际 20 字节计价(旧源包长不得作新包上界)。owner 1 的 holder
  // 是 executor 本人,远端接收不在本rank。
  CHECK(fp.size() == 1);
  CHECK(fp[0] == 25 + 2 * envelope_bytes());

  // 未发布(预取预估):用容量上界(含发送帧与可能的降级拷贝),且不访问目标态。
  const auto fp_bound = transient_footprints(it, window, dist, source, &destination,
                                             it.blocks_per_group(), 100, 0, &cross, false);
  CHECK(fp_bound[0] ==
        5 + envelope_bytes() + cross_card_transfer_charge(100, envelope_bytes(), false, true));
  // 共用转移估价:接收=帧载荷+租约+信封;发送=帧(+Device 降级拷贝)。
  CHECK(cross_card_transfer_charge(20, 7, true, false) ==
        20 + memory::MemoryManager::round_capacity(20) + 7);
  CHECK(cross_card_transfer_charge(20, 7, false, false) == 27);
  CHECK(cross_card_transfer_charge(20, 7, false, true) ==
        27 + memory::MemoryManager::round_capacity(20));

  // 已发布却缺失目标包:协议错误,不得回退容量界掩盖。
  CompressedState missing = make_state(layout, 0, 2, 20, {2, 3});
  CHECK_THROWS_AS(transient_footprints(it, window, dist, source, &missing,
                                       it.blocks_per_group(), 100, 0, &cross, true),
                  std::runtime_error);
}

TEST_CASE("single-rank alias workspace is charged once per window", "[window-costs][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 1);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(1);
  const WindowSchedule window = scheduler.schedule(1, 2);
  const CrossCardAliasPlan cross = make_cross(dist, it.blocks_per_group());
  CompressedState state = make_state(layout, 0, 1, 32, all_ids(layout));

  const auto without = transient_footprints(it, window, dist, state, &state,
                                            it.blocks_per_group(), 100, 0, nullptr, true);
  const auto with = transient_footprints(it, window, dist, state, &state,
                                         it.blocks_per_group(), 100, 0, &cross, true);
  const std::uint64_t workspace = cross_card_workspace_bytes(layout.block_amplitudes());
  CHECK(workspace == 3 * 4 * sizeof(StateAmplitude));
  REQUIRE(with.size() == 2);
  CHECK(with[0] == without[0] + workspace);
  CHECK(with[1] == without[1]);  // 第二组 owner 不在较早窗口,不重复计

  const auto prefixes = persistent_prefix_costs(it, window, dist, state, &state,
                                                it.blocks_per_group(), 100, 0, false, 0, 0,
                                                &cross, true);
  REQUIRE(prefixes.size() == 2);
  CHECK(prefixes[0].cross_peak == workspace);
  CHECK(prefixes[1].cross_peak == workspace);
}

TEST_CASE("cross-card receiver charges frame and lease coexisting", "[window-costs][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(2);
  const WindowSchedule window = scheduler.schedule(1, 1);
  const CrossCardAliasPlan cross = make_cross(dist, it.blocks_per_group());
  // me=1 为 executor:owner 0 的 holder=0(远端接收),owner 1 为本地。
  REQUIRE(window.executor(1) == 1);
  REQUIRE(dist.holder(0) == 0);
  CompressedState source = make_state(layout, 1, 2, 5, all_ids(layout));
  CompressedState destination = make_state(layout, 1, 2, 20, all_ids(layout));
  const auto without = transient_footprints(it, window, dist, source, &destination,
                                            it.blocks_per_group(), 100, 1, nullptr, true);
  const auto with = transient_footprints(it, window, dist, source, &destination,
                                         it.blocks_per_group(), 100, 1, &cross, true);
  // 增量 = owner0 接收(帧+租约容量上界)+ 本地候选三块数组(整窗一次)。
  CHECK(with[0] - without[0] ==
        cross_card_transfer_charge(100, envelope_bytes(), true, false) +
            cross_card_workspace_bytes(layout.block_amplitudes()));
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
  const WindowSchedule candidate = scheduler.schedule(0, 2);
  CompressedState source = make_state(layout, 0, 2, 5, {0, 1, 2, 3});
  Options options;
  const std::uint64_t bpg = it.blocks_per_group();

  const auto admitted = local_admission(it, candidate, dist, source, nullptr, options, bpg,
                                        100, std::uint64_t{1} << 30, 0, 0, false, 0, 0,
                                        nullptr, true);
  CHECK(admitted.width == candidate.group_count());
  CHECK(admitted.prefetch_ok);

  const auto starved = local_admission(it, candidate, dist, source, nullptr, options, bpg,
                                       100, 1, 0, 0, false, 0, 0, nullptr, true);
  CHECK(starved.width == 0);

  const auto coexist = local_admission(it, candidate, dist, source, nullptr, options, bpg,
                                       100, std::uint64_t{1} << 30, 0,
                                       (std::uint64_t{1} << 30) + 1, false, 0, 0, nullptr,
                                       true);
  CHECK_FALSE(coexist.prefetch_ok);
}

TEST_CASE("stage owner pricing classifies local refs and charges remote fetches",
          "[window-costs][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution current = StageDistribution::initial(layout, 2);
  const WindowScheduler scheduler(2);
  const StageDistribution next(layout, {2}, 2, scheduler.policy());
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
  const auto pricing = price_stage_owners(records, current, next, source, options, layout, 2, 0);
  REQUIRE(pricing.local_refs.size() == 1);
  CHECK(pricing.local_refs[0] ==
        std::make_pair(records[1].alias, records[1].owner));
  REQUIRE(pricing.requests.size() == 1);
  CHECK(pricing.requests[0] == std::make_pair(records[0].owner, 0));
  const std::uint64_t cap = std::max(
      compression::max_encoded_bytes(options.codec, 2), layout.block_bytes());
  CHECK(pricing.increment ==
        cross_card_transfer_charge(cap, communication::kAliasEnvelopeBytes, true, false));
  CHECK(pricing.error.empty());

  // 无 Host 预算时不计价(增量恒 0),分类不变。
  const auto unpriced = price_stage_owners(records, current, next, source, Options{}, layout,
                                          2, 0);
  CHECK(unpriced.increment == 0);
  CHECK(unpriced.requests.size() == 1);
}

#endif  // COMPQSIM_TESTS_HAS_MPI
