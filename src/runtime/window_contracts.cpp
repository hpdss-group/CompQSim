#include "runtime/window_contracts.hpp"

#include <set>
#include <utility>

namespace compqsim {

std::vector<OwnerRequest> cross_card_group_owner_requests(const BlockGroupIterator& iterator,
                                                          std::uint64_t group,
                                                          std::uint64_t window_first_group,
                                                          const CrossCardAliasPlan& cross_card,
                                                          int executor) {
  std::vector<OwnerRequest> requests;
  if (!owner_from_earlier_window(&cross_card, group, window_first_group)) return requests;
  const std::uint64_t bpg = iterator.blocks_per_group();
  requests.reserve(static_cast<std::size_t>(bpg));
  for (std::uint64_t slot = 0; slot < bpg; ++slot) {
    OwnerRequest request;
    request.owner = iterator.block_id(group, slot) ^ cross_card.block_xor;
    request.requester = executor;
    request.holder = cross_card.distribution->holder(request.owner);
    request.remote = request.holder != request.requester;
    requests.push_back(request);
  }
  return requests;
}

WindowRequestPlan build_window_request_plan(const StagePlan& stage_plan,
                                            const BlockGroupIterator& iterator,
                                            const WindowSchedule& window,
                                            const StageDistribution& source,
                                            std::uint64_t blocks_per_group,
                                            std::uint64_t capacity_bound, int me) {
  WindowRequestPlan plan;
  plan.first_group = window.first_group();
  plan.group_count = window.group_count();
  const CrossCardAliasPlan& cross_card = stage_plan.cross_card;
  (void)source;  // owner 持有者取 cross_card 已发布分布;source 仅为签名完整性
  const std::uint64_t frame_envelope = stage_plan.envelope_bytes;
  if (!cross_card.active || cross_card.distribution == nullptr || window.group_count() == 0 ||
      window.first_group() == 0) {
    return plan;
  }
  std::set<std::pair<BlockId, int>> seen;
  std::uint64_t sender_charge = 0;
  bool rebuild_here = false;
  bool any_local_read_here = false;
  (void)blocks_per_group;  // 枚举以 iterator 组几何为准(helper 内部)
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int requester = window.executor(g);
    const auto group_requests = cross_card_group_owner_requests(
        iterator, g, window.first_group(), cross_card, requester);
    if (!group_requests.empty() && requester == me) rebuild_here = true;
    for (const auto& request : group_requests) {
      if (!seen.insert({request.owner, request.requester}).second) continue;
      const int holder = request.holder;
      if (request.remote) {
        plan.requests.push_back(request);
        if (requester == me) {
          plan.owner_load_bytes += capacity_bound;
          plan.receive_frame_bytes +=
              cross_card_transfer_charge(capacity_bound, frame_envelope, true, false);
        } else if (holder == me) {
          // 发送侧按共享上界计价(决策口径不依赖实际包长是否已全局可见)。
          sender_charge +=
              cross_card_transfer_charge(capacity_bound, frame_envelope, false, true);
        }
      } else {
        plan.local_reads.push_back(request);
        if (requester == me) any_local_read_here = true;
      }
    }
  }
  if (rebuild_here) {
    plan.rebuild_scratch_bytes =
        cross_card_workspace_bytes(iterator.layout().block_amplitudes());
  }
  if (any_local_read_here) plan.local_read_workspace_bytes = plan.rebuild_scratch_bytes;
  // 最大同时存活量:接收租约整窗持留,发送帧在取包期,重建临时区在测量期;
  // 上界口径取同时存活之和(不按候选数/重试次数累加)。
  plan.exchange_peak_bytes =
      plan.owner_load_bytes + plan.receive_frame_bytes + sender_charge +
      plan.rebuild_scratch_bytes;
  return plan;
}

}  // namespace compqsim
