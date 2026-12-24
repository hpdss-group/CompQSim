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
#include <functional>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/gate_group.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"

namespace compqsim {

class CompressedState;

// 编码输出载荷尺寸判定(group_operation 在编码后调用、window_driver
// 发布前再次调用):规则同一,时点不同,两侧检查都必须保留。
enum class PayloadBoundViolation : std::uint8_t { kNone = 0, kCapacity, kRawLength };

inline PayloadBoundViolation payload_bound_violation(std::uint64_t payload_len,
                                                     std::uint64_t block_bytes, bool is_raw) {
  if (payload_len > block_bytes) return PayloadBoundViolation::kCapacity;
  if (is_raw && payload_len != block_bytes) return PayloadBoundViolation::kRawLength;
  return PayloadBoundViolation::kNone;
}

class GroupOperation {
 public:
  // 绑定输入并提交上传/解码(流序,不等待);inputs 按组内槽位序
  //(调用方保证与 it.block_id(group, rank) 对应)。
  // prefer_device_output=false 时输出恒落 Host(测试接缝:便于直接比对
  // 字节;生产恒传 true 设备优先)。
  GroupOperation(const PreparedGateGroup& gates,
                 const BlockGroupIterator& it, std::uint64_t group,
                 const Options& options, ExecutionContext& context,
                 std::vector<const compression::CompressedBlock*> inputs,
                 bool prefer_device_output,
                 float input_reconstruction_gain = 1.0f, unsigned workspace_bank = 0,
                 const CompressedState* source = nullptr);
  ~GroupOperation();
  GroupOperation(GroupOperation&& other) noexcept;
  GroupOperation& operator=(GroupOperation&&) = delete;
  GroupOperation(const GroupOperation&) = delete;
  GroupOperation& operator=(const GroupOperation&) = delete;

  // 后继提供器(计划 C5):编码批次安全点回调内重试,有界 poll;
  // 未就绪返回 nullptr(不阻塞、不重入共享解码器),已构建直接复用。
  using SuccessorProvider = std::function<GroupOperation*()>;

  // 推进:门提交(一次)→ 逐槽 编码推进/分配/persist 提交 → 轮询在途
  // persist → 全部落定并 fence 后返回 true(输出可发布)。不阻塞地
  // 返回 false 表示尚有未完成工作。
  // successor_provider 如有，须返回使用同一执行上下文另一工作区、已绑定
  // 输入的后继组(或 nullptr);在编码批次安全点重试(非 kPersisting)。
  // Release validated inputs once, at first batch submission or before
  // the first output allocation on paths without a submission callback.
  bool advance(SuccessorProvider successor_provider = {},
               std::function<void()> before_output = {});
  // A prepared successor may enqueue gates without consuming codec state.
  void start_gates();
  bool gates_prelaunched() const noexcept {
    return phase_ == Phase::kGatesSubmitted || phase_ == Phase::kPersisting;
  }
  unsigned workspace_bank() const noexcept { return workspace_bank_; }

  // 输出取走(advance 返回 true 后;租约随块转移给调用方)。
  std::vector<compression::CompressedBlock> take_outputs();

  // 质量绑定收口(与 advance 内的 begin_group 成对):成功路径显式
  // 调用,提交账本恰好一次;未 begin(全零跳过经此对象不发生)或已收口
  // 时为 no-op。校验失败时绑定保留给析构取消,不提交余额/窗口计数。
  void end_group();

 private:
  enum class Phase : std::uint8_t {
    kInputs = 0,       // 上传/解码已提交
    kGatesSubmitted,   // 门已提交,待审计收尾与编码(同一次 advance 内瞬态)
    kPersisting,       // 编码已提交,待异步写回落定
    kDone,             // 全部落定(fence 已含)
    kMoved,            // 被移动
  };

  void submit_gates();

  const PreparedGateGroup* gates_ = nullptr;
  const BlockGroupIterator* it_ = nullptr;
  std::uint64_t group_ = 0;
  unsigned workspace_bank_ = 0;
  float input_reconstruction_gain_ = 1.0f;
  const Options* options_ = nullptr;
  ExecutionContext* context_ = nullptr;
  bool prefer_device_output_;
  bool batch_allocations_ = false;
  bool group_open_ = false;  // begin_group 已调用且未 end_group
  std::vector<BlockId> ids_;
  std::vector<compression::CompressedBlock> outputs_;  // 租约持有(已提交 persist)
  GroupOperation* successor_ = nullptr;  // 提供器在本组推进中启动的后继(借用)
  std::uint64_t block_bytes_ = 0;
  Phase phase_ = Phase::kMoved;
};

}  // namespace compqsim
