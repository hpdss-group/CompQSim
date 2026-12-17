// Structure-aware adaptive encoding 数据契约(HIP-free)。
//
// 唯一执行顺序(见 docs/structure-aware-adaptive-encoding-plan.md):
//   阶段计划(共享关系与成本依据)
//   → 候选窗口只读请求计划 → 按计划计价准入(缩小则重算)
//   → 窗口选择/编码/整窗认证 → 结算到活动组
//   → 组 Alias 冻结提案整组重认证与暂存替换 → 组结束提交一次 → 发布 → 退休。
//
// StagePlan 只含各 rank 共享的事实,不含实际请求;实际请求只在候选窗口
// 请求计划(WindowRequestPlan)中产生,该计划同时驱动准入计价、取包与
// 预取依赖判断,准入通过后直接复用,不再独立推导。
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "compression/quality/moments.hpp"
#include "compression/quality/window_encoder.hpp"
#include "core/types.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/window_scheduler.hpp"

namespace compqsim {

// ---- 阶段计划:共享关系与成本依据(无实际请求) ----
// Alias 变换关系、Owner↔Block 对应与分布来自 CrossCardAliasPlan(值拷贝;
// distribution 为非拥有指针,由驱动在窗口执行期保持存活)。
// 计价一律使用共享上界(capacity_bound)与固定成本系数,不依赖尚未全局
// 可见的实际包长或本地缓存状态;同窗所有 rank 因此得到一致的全局
// 远端请求集合。已提交 Alias 的必要取包信息 = cross_card 关系本身。
struct StagePlan {
  CrossCardAliasPlan cross_card;
  std::uint64_t capacity_bound = 0;       // 单块载荷共享上界(2^b×8)
  std::uint64_t envelope_bytes = 0;       // 跨卡 owner 帧信封口径
  // 准入固定项(池对齐、驻留元数据、固定工作区;见 window_contracts.cpp
  // 的峰值口径说明):与瞬态/持久项按最大同时存活量合并,不按候选数累加。
  std::uint64_t fixed_admission_bytes = 0;
};

// ---- 候选窗口只读请求计划:计价、取包、预取依赖的唯一来源 ----
struct OwnerRequest {
  BlockId owner = 0;
  int requester = -1;
  int holder = -1;
  bool remote = false;  // holder != requester;本地读取不进入远端请求
};

// 只读计划:生成后不修改;准入缩小窗口时为新范围重新生成,旧计划作废。
struct WindowRequestPlan {
  std::uint64_t first_group = 0;
  std::uint64_t group_count = 0;
  std::vector<OwnerRequest> requests;      // 全局远端请求(所有 rank 一致)
  std::vector<OwnerRequest> local_reads;   // 本地 Owner 读取(holder==requester)
  std::uint64_t owner_load_bytes = 0;      // Owner 载荷(共享上界计价)
  std::uint64_t receive_frame_bytes = 0;   // 接收帧(帧 + 解包租约共存)
  std::uint64_t rebuild_scratch_bytes = 0; // 重建临时区(本地候选测量三数组,整窗一次)
  std::uint64_t local_read_workspace_bytes = 0;
  std::uint64_t exchange_peak_bytes = 0;   // 交换峰值(最大同时存活量)
  bool has_remote() const noexcept { return !requests.empty(); }
  // 预取依赖:仅当计划中存在远端 Owner 请求(或其他会阻断预取的 Owner
  // 操作)时才限制输入预取;单纯本地 Owner 读取不阻断。
  bool blocks_prefetch() const noexcept { return has_remote(); }
};

// 单组跨卡 Owner 请求枚举(唯一枚举来源;builder 与准入计价共用):
// owner 来自更早窗口时按 block_xor 配对,holder 取已发布分布。
std::vector<OwnerRequest> cross_card_group_owner_requests(const BlockGroupIterator& iterator,
                                                          std::uint64_t group,
                                                          std::uint64_t window_first_group,
                                                          const CrossCardAliasPlan& cross_card,
                                                          int executor);

// 为候选窗口生成只读请求计划(纯函数:只读 schedule/分布/共享上界)。
// 全局远端请求为空时所有 rank 一致跳过交换。
WindowRequestPlan build_window_request_plan(const StagePlan& stage_plan,
                                            const BlockGroupIterator& iterator,
                                            const WindowSchedule& window,
                                            const StageDistribution& source,
                                            std::uint64_t blocks_per_group,
                                            std::uint64_t capacity_bound, int me);

// ---- 候选与选择结果 ----
// CandidateFact/SlotCandidates/WindowPlan(SlotSource) 与选择逻辑见
// compression/quality/window_encoder.hpp(后端只提供事实并执行选中编码)。

// 窗口编码结果:整窗认证通过后才结算到活动组;账本在重试期间不变。
struct WindowEncodingResult {
  std::vector<compression::CompressedBlock> outputs;
  compression::unified_window::Moments actual;
  unsigned ladder_rung = 0;
  bool settled = false;
};

}  // namespace compqsim
