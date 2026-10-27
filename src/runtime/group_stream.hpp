// GroupStream:本地推进器 —— 同 Stage 最多 max_active 代活跃组共享工作集
// 的逐块交接引擎(S3)。生产配置:max_active = 2(任意 rank 数;前驱逐
// 块交还、后继逐块接入,组对可跨相邻窗口);max_active = 1 仅供测试
//(组末完成;同一引擎)。
//
// 六步推进循环(每轮固定次序):
//   ① 处理已完成 persist:发布结果、回收资源(退休由 sink 承接);
//   ② 推进编码通道(守护→决策→压缩→persist 提交;PersistTask 满时
//      通道保留 —— persist 的读取源(编码缓冲/工作集槽位)绑定产出
//      通道,余量出现即在本通道提交);
//   ③ 按序推进后继输入(仅最年轻组;槽位序,Pending 不消费源);
//   ④ 输入完整时提交该组门;
//   ⑤ 有空闲通道时提交下一块(组序:前驱优先;槽位序);
//   ⑥ 预算增量满足时接纳后继组(调用方驱动 try_admit)。
// 上传槽/PersistTask 暂不可用 → 本轮跳过对应提交,继续服务其他任务。
//
// 预算准入(完成路径保障,先判后预约):增量 = 该组未落实输出 × 保守
// capacity_bound;统一口径 = 外部执行资源 + 池中在用(含退休持有)+
// 预约未分配 + (增量 − 设备空闲可复用抵扣)≤ 设备预算,或同一口径 ≤
// Host 预算(0 = 不限;Host 空闲为精确匹配复用,不抵扣)。设备优先;
// Host 完成额度即预约。放不下时不准入,调用方排空前驱结果后重试
//(退化为单组推进;正确性与容量优先于维持流水)。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backend/execution_context.hpp"
#include "codec/block_format.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/group_operation.hpp"

namespace compqsim {

class GroupStreamSink {
 public:
  virtual ~GroupStreamSink() = default;
  // PayloadReady 完成的输出发布(input_lease = 该槽输入来源读取票据,
  // 可空;发布替换的旧载荷以其为退休完成条件)。回调内不得再驱动本流。
  virtual void on_output(codec::CompressedBlock&& block, Ticket input_lease) = 0;
  virtual void on_group_complete(std::uint64_t group) = 0;
};

class GroupStream {
 public:
  // PersistTask 在飞上限(一个输出块从判定到 PayloadReady 的 persist
  // 任务;输出直接落最终目标,不派生中间载荷)。
  static constexpr std::size_t kMaxPersistTasks = 8;

  // Stage 生命周期内构造(每 Stage 一份;工作集范围/槽位数随 Stage)。
  GroupStream(const Stage& stage, const StagePreparation& prep,
              const BlockGroupIterator& it, const Options& options,
              ExecutionContext& context, std::uint64_t storage_set, int max_active,
              GroupStreamSink& sink);
  ~GroupStream();
  GroupStream(const GroupStream&) = delete;
  GroupStream& operator=(const GroupStream&) = delete;

  // 准入条件:活跃数 < max_active 且最老组门已提交(门提交即可准入
  // 后继;max_active=1 即组末完成)。
  bool can_admit() const;
  // 预算增量判定 + 绑定输入 + 预约。false = 不可接纳(未预约未构造)。
  // device_outputs:逐槽设备输出偏好;生产调用方恒全 true(设备优先,
  // 无设备路径自然降级 Host),空向量 = 强制 Host 输出(测试入口)。
  bool try_admit(std::uint64_t group,
                 std::vector<const codec::CompressedBlock*> inputs,
                 std::vector<bool> device_outputs);
  bool empty() const noexcept { return active_.empty(); }

  // 六步推进;返回 true = 本轮有任何进展(看门狗依据)。
  bool advance();

  // Stage 末收尾:活跃必须已清空;销毁范围追踪票据(等待方已全部越过)。
  void finish();

  // 诊断观察点(测试/调试):活跃组与槽相位快照。
  std::string debug_state() const;

 private:
  struct Active {
    std::uint64_t group = 0;
    std::unique_ptr<GroupOperation> op;
  };
  struct LaneUse {
    GroupOperation* op = nullptr;
    std::size_t slot = 0;
  };

  bool budget_admits(std::uint64_t increment) const;
  void clear_lane_of(const GroupOperation* op, std::size_t slot);
  void note_lane_peak();

  const Stage* stage_;
  const StagePreparation* prep_;
  BlockGroupIterator it_;
  Options options_;  // 副本(执行期不可变)
  ExecutionContext* context_;
  std::uint64_t storage_set_ = 0;
  int max_active_ = 1;
  GroupStreamSink* sink_;
  RangeTracker tracker_;
  std::vector<Active> active_;      // 准入序(前驱在前)
  LaneUse lane_use_[8] = {};        // 通道占用(lane_count ≤ 8)
  std::size_t persist_tasks_ = 0;   // 在飞 PersistTask(kMaxPersistTasks 上限)
  std::uint64_t generation_ = 0;    // 工作集占用代(单调)
  std::uint64_t capacity_bound_ = 0;
  std::uint64_t block_bytes_ = 0;
};

}  // namespace compqsim
