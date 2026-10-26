// GroupOperation:单组的按块执行状态机(逐块输入 → 门 → 逐块编码 →
// 逐块 persist)。共享工作集的跨组交接由 RangeTracker 的范围票据表达
//(前驱逐块交还、后继逐块接入);推进循环(GroupStream)驱动,本类型
// 只实现单组语义,不做调度决策。
//
// 输入侧四类资源身份:Zero 输入无来源读取;Host 载荷在成功拷入 pinned
// 即完成读取义务(try_upload 返回 false 不消费源,同一源可重试);
// Device 载荷的 D2D 读取完成票据在 ws 流记录,作为发布替换时旧载荷的
// 退休完成条件。
//
// 槽位相位(kWaitRange → kWriteSubmitted → kWaitLane → 编码 → persist
// → kDone);结果对象三状态显式:被消费(take_output)/ 搬运已提交
// (kPersistSubmitted)/ 可发布(PayloadReady 完成)。在途操作不支持
// 无接管者丢弃 —— 析构时未完成 = 编程误用(契约构建中止诊断)。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "codec/block_format.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/runtime.hpp"

namespace compqsim {

// 范围追踪器:每工作集一份,同 Stage 内跨组存续。每槽位维护最近实际
// 占用代的范围票据与记录代身份;全零组不经工作集、不推进占用者 ——
// 后继等待的是最近实际占用者,不是逻辑上的上一组。票据在记录后保持
// 稳定,直到被下一代记录覆盖或 Stage 末统一销毁(等待方此刻已全部
// 越过)。
class RangeTracker {
 public:
  // 重置到 slots 个槽位(Stage 边界;旧票据必须已销毁)。
  void reset(std::uint64_t slots);

  // 最近实际占用者的组代(初始 = 无)。
  std::uint64_t occupant() const noexcept { return occupant_; }
  // 组首次向工作集提交写之前推进占用者(仅实际占用者调用)。
  void note_occupant(std::uint64_t generation) { occupant_ = generation; }

  // 槽 r 的前任范围票据:存在、已记录且记录代 == pred_gen 时返回 true。
  // 未记录/代不匹配一律不可用(陈旧已记录事件的逐槽门必须拒绝)。
  bool slot_ticket(std::uint64_t r, std::uint64_t pred_gen, Ticket& out) const;

  // 槽 r 记录本代范围票据(覆盖上一代票据并销毁 —— 其唯一等待方即
  // 本代,ws_wait 已入队)。
  void record(ExecutionContext& ctx, std::uint64_t r, Ticket t,
              std::uint64_t generation);

  // Stage 末销毁全部存活票据(等待方已全部退出)。
  void destroy_all(ExecutionContext& ctx);

  bool empty() const noexcept { return slots_.empty(); }

 private:
  struct SlotRange {
    Ticket ticket;
    std::uint64_t recorded_by = ~0ull;  // 记录代身份(~0 = 未记录)
  };
  std::vector<SlotRange> slots_;
  std::uint64_t occupant_ = ~0ull;
};

class GroupOperation {
 public:
  static constexpr std::size_t kNoSlot = static_cast<std::size_t>(-1);
  enum class SlotPhase : std::uint8_t {
    kWaitRange = 0,     // 等前代范围票据(记录代匹配)
    kWriteSubmitted,    // 输入写已提交
    kWaitLane,          // 门已提交,等空闲编码通道
    kGuardPending,      // 守护在途
    kCompressPending,   // 压缩在途
    kWaitPersistTask,   // 判定就绪但 PersistTask 满(压缩保留通道/raw 释放通道)
    kPersistSubmitted,  // persist 已提交,等 PayloadReady(通道持有)
    kZeroDone,          // 零证书输出已产出(等推进循环取走)
    kDone,
  };

  // 通道任务推进结果(GroupStream 据此维护通道占用)。
  enum class PollOutcome : std::uint8_t {
    kBusy = 0,             // 守护/压缩在途(通道保持占用)
    kZeroDone,             // 零证书:槽完成,通道空闲
    kPersistSubmitted,     // persist 已提交(通道保持占用至 PayloadReady)
    kTaskWaitRaw,          // PersistTask 满;Raw 回退,通道已释放
    kTaskWaitOwned,        // PersistTask 满;压缩成功保留通道(io 所有权)
  };

  // 绑定输入并快照读取身份(不提交任何设备操作;指针稳定:块表/退休
  // 条目保活,快照仅在输入提交时使用)。inputs 按组内槽位序。
  GroupOperation(const Stage& stage, const StagePreparation& prep,
                 const BlockGroupIterator& it, std::uint64_t group,
                 std::uint64_t generation, const Options& options,
                 ExecutionContext& context, RangeTracker& tracker,
                 std::uint64_t storage_set,
                 std::vector<const codec::CompressedBlock*> inputs,
                 std::vector<bool> device_outputs);
  ~GroupOperation();
  GroupOperation(GroupOperation&& other) noexcept;
  GroupOperation& operator=(GroupOperation&& other) noexcept;
  GroupOperation(const GroupOperation&) = delete;
  GroupOperation& operator=(const GroupOperation&) = delete;

  std::size_t slot_count() const noexcept { return ids_.size(); }
  BlockId slot_id(std::size_t r) const { return ids_[r]; }
  SlotPhase slot_phase(std::size_t r) const { return slots_[r].phase; }
  bool complete() const noexcept;

  // ---- 输入(槽位序;Pending 不消费源)----
  // 提交下一批输入(范围等待 + 写 + 解码)。true = 本轮有提交进展;
  // false = 前代范围未就绪或上传槽满(源未消费,可原样重试)。
  bool submit_next_inputs();
  bool inputs_complete() const noexcept { return write_cursor_ >= ids_.size(); }

  // ---- 门(全部输入提交后;恰一次)----
  void submit_gates_once();
  bool gates_submitted() const noexcept { return gates_submitted_; }

  // ---- 编码 ----
  // 下一个待编码槽(kWaitLane 最靠前者;npos = 无)。
  std::size_t next_encode_slot() const;
  // 在空闲通道上启动槽 r 编码(通道先等待本组 gates_done)。
  void start_encode(std::size_t r, int lane);
  // 推进通道上的编码任务;就绪时按 persist_room 分配输出并提交 persist
  //(或挂 kWaitPersistTask)。零证书即时记录范围票据并产出。
  PollOutcome poll_encode(std::size_t r, int lane, bool persist_room);
  // kWaitPersistTask 的 raw 槽借空闲通道提交 persist(通道先等待
  // gates_done —— raw persist 读取工作集槽位)。
  void try_submit_raw_persist(std::size_t r, int lane);

  // ---- 完成 ----
  // PayloadReady 完成查询(persist 已提交的槽)。
  bool persist_ready(std::size_t r);
  // 取走输出(kPersistSubmitted 且 ready / kZeroDone):移动块、销毁
  // ready 票据、冲销该槽的准入预约。槽转 kDone。
  codec::CompressedBlock take_output(std::size_t r);
  // 该槽输入来源读取票据(退休完成条件;Host 源/Zero 输入为空)。
  Ticket input_lease(std::size_t r) const { return slots_[r].input_lease; }
  // kWaitPersistTask 槽是否保留自有通道(压缩成功者 persist 必须在其
  // 产出通道提交;raw 回退者可借任意通道)。
  bool slot_persist_owns_lane(std::size_t r) const {
    return slots_[r].encoded.from_encoded_io;
  }

 private:
  struct InputBind {
    codec::BlockMeta meta;
    bool device_tier = false;
    const std::byte* host_src = nullptr;  // Host 源指针(快照;提交时使用)
    const void* device_src = nullptr;     // Device 源指针(同上)
  };
  struct SlotRun {
    SlotPhase phase = SlotPhase::kWaitRange;
    InputBind in;
    bool range_waited = false;  // 前代范围等待已入队(重试不重复等待)
    Ticket input_lease;      // 设备源 D2D 读取完成票据(可空)
    EncodedResult encoded;   // 长度就绪后的显式结果
    Ticket ready;            // PayloadReady 票据(零证书为空)
    codec::CompressedBlock output;  // persist 提交后持有租约
  };

  void allocate_and_submit_persist(std::size_t r, int lane);

  const Stage* stage_ = nullptr;
  const StagePreparation* prep_ = nullptr;
  const BlockGroupIterator* it_ = nullptr;
  std::uint64_t group_ = 0;
  std::uint64_t generation_ = 0;   // 工作集占用代(范围票据记录身份)
  std::uint64_t pred_gen_ = 0;     // 直接前任(最近实际占用者)代
  const Options* options_ = nullptr;
  ExecutionContext* context_ = nullptr;
  RangeTracker* tracker_ = nullptr;
  std::uint64_t storage_set_ = 0;
  std::vector<BlockId> ids_;
  std::vector<bool> device_outputs_;
  std::vector<SlotRun> slots_;
  std::uint64_t write_cursor_ = 0;
  bool gates_submitted_ = false;
  Ticket gates_done_{};
  bool occupant_noted_ = false;
  codec::CodecParams requested_;
  std::uint64_t capacity_bound_ = 0;
  std::uint64_t block_bytes_ = 0;
};

}  // namespace compqsim
