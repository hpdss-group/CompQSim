// GroupOperation:④有界异步的组执行操作对象(move-only)。
//
// 资源持有者:已绑定输入(操作输入租约,由调用方块表/到达块持有)、
// 执行槽位引用与输出预约(按实际长度分配)、编码结果(返回即完成,
// 载荷由 token 约束)、未完成的设备/传输操作(异步 persist 由上下文推进)。
//
// 编码推进状态(操作内部,无通用 Future):
//   逐槽编码返回即完成 → 分配并持久化;持久载荷就绪(Host:最终拷贝
//   落定;Device:边界 fence)→ 输出可发布。
//
// 交接约定:正常路径必须推进至 advance 返回 true 后取走
// 输出;异常路径遵守作业中止协议。在途操作不支持无接管者的丢弃 ——
// 析构时仍在途 = 编程误用(契约构建中止诊断)。
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/runtime.hpp"

namespace compqsim {

class CompressedState;

class GroupOperation {
 public:
  // 绑定输入并提交上传/解码(流序,不等待);inputs 按组内槽位序
  //(调用方保证与 it.block_id(group, rank) 对应)。
  // Use the pipeline's validated payload bound, including Raw fallback.
  GroupOperation(const Stage& stage, const StagePreparation& prep,
                 const BlockGroupIterator& it, std::uint64_t group,
                 const Options& options, ExecutionContext& context,
                 std::uint64_t capacity_bound,
                 std::vector<const compression::CompressedBlock*> inputs,
                 std::vector<bool> device_outputs,
                 float input_reconstruction_gain = 1.0f, unsigned workspace_bank = 0,
                 const CompressedState* source = nullptr);
  ~GroupOperation();
  GroupOperation(GroupOperation&& other) noexcept;
  GroupOperation& operator=(GroupOperation&& other) noexcept;
  GroupOperation(const GroupOperation&) = delete;
  GroupOperation& operator=(const GroupOperation&) = delete;

  // 推进:门提交(一次)→ 逐槽 编码推进/分配/persist 提交 → 轮询在途
  // persist → 全部落定并 fence 后返回 true(输出可发布)。不阻塞地
  // 返回 false 表示尚有未完成工作。
  bool advance(GroupOperation* successor = nullptr);
  // A prepared successor may enqueue gates without consuming codec state.
  void start_gates();
  bool gates_prelaunched() const noexcept { return phase_ == Phase::kPipeline; }
  unsigned workspace_bank() const noexcept { return workspace_bank_; }

  // 输出取走(advance 返回 true 后;租约随块转移给调用方)。
  std::vector<compression::CompressedBlock> take_outputs();

 private:
  enum class Phase : std::uint8_t {
    kInputs = 0,   // 上传/解码已提交
    kPipeline,     // 编码/持久化推进中
    kDone,         // 全部落定(fence 已含)
    kMoved,        // 被移动
  };

  void submit_inputs(const std::vector<const compression::CompressedBlock*>& inputs,
                     const CompressedState* source);
  void submit_gates();
  bool advance_pipeline(GroupOperation* successor);

  const Stage* stage_ = nullptr;
  const StagePreparation* prep_ = nullptr;
  const BlockGroupIterator* it_ = nullptr;
  std::uint64_t group_ = 0;
  unsigned workspace_bank_ = 0;
  float input_reconstruction_gain_ = 1.0f;
  const Options* options_ = nullptr;
  ExecutionContext* context_ = nullptr;
  std::vector<bool> device_outputs_;
  std::vector<BlockId> ids_;
  std::vector<compression::CompressedBlock> outputs_;  // 租约持有(已提交 persist)
  std::uint64_t capacity_bound_ = 0;
  std::uint64_t block_bytes_ = 0;
  // 编码流水线:当前已完成编码/persist 提交的槽位。
  std::uint64_t encode_cursor_ = 0;
  Phase phase_ = Phase::kMoved;
};

}  // namespace compqsim
