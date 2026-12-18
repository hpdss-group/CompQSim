// 阶段起始 Owner 定向取包与别名表按 rank 路由(窗口流水线另有 Trial 收尾):
// 请求由驱动按全局别名表与分布生成并去重登记((owner, dest) 至多一份,
// 同时供本阶段普通窗口输入复用),每 rank 从同一序列导出发送意图,
// 集体 begin() 恒匹配。本地 owner 由调用方原地读取,不进本次传输。
#include "runtime/window_driver_internal.hpp"

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/errors.hpp"
#include "runtime/orbit_alias_exchange.hpp"
#include "state/orbit_alias_table.hpp"

namespace compqsim {
namespace window_detail {

std::vector<compression::CompressedBlock> fetch_owner_blocks(
    CompressedState& source_state, const StageDistribution& distribution, int me,
    communication::BlockExchange& exchange,
    const std::vector<std::pair<BlockId, int>>& requests) {
  std::map<int, communication::OutboundBlocks> by_dst;
  std::uint64_t expected = 0;
  // 请求生成端(price_stage_owners)保证 (owner, requester) 唯一;
  // 同一 owner 仍可被不同 requester 各取一份,故此处只按对转发、不再去重。
  for (const auto& [owner, requester] : requests) {
    const int holder = distribution.holder(owner);
    if (holder == me && requester != me) {
      if (!source_state.is_held(owner))
        throw_protocol("alias owner packet is not held by its holder: " +
                       std::to_string(owner));
      if (source_state.read_held(owner).payload.tier == MemoryTier::kDevice)
        source_state.host_materialize(owner);
      by_dst[requester].blocks.push_back(&source_state.read_held(owner));
    } else if (requester == me && holder != me) {
      ++expected;
    }
  }
  std::vector<communication::OutboundBlocks> outbound;
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    outbound.push_back(std::move(out));
  }
  auto operation = exchange.begin(std::move(outbound));
  auto arrived = operation.complete();
  if (arrived.size() != expected)
    throw_protocol("alias owner fetch: arrived " + std::to_string(arrived.size()) +
                   " blocks, expected " + std::to_string(expected));
  return arrived;
}

// Stage 起始别名表:每 Native R>1 stage 把每条 (alias, owner, transform)
// 记录路由到持有 owner、别名源与下一阶段执行者三方。每 rank 只从与
// 自身相关的记录导出 (owner, requester) 请求与本地引用;无关 rank 不
// 持有无关记录。集体也为空表执行,全体 rank 同序进入稀疏交换。
std::vector<orbit_alias_table::Record> build_alias_table(
    CompressedState& state, const StageDistribution& current,
    const StageDistribution& next_distribution) {
  return route_orbit_alias_records(
      orbit_alias_table::records_of(state),
      [&current, &next_distribution](const orbit_alias_table::Record& r) {
        return std::vector<int>{current.holder(r.owner), current.holder(r.alias),
                                next_distribution.holder(r.alias)};
      });
}

}  // namespace window_detail
}  // namespace compqsim
