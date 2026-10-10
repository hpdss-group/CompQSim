// MpiBlockExchange:BlockExchange 的 MPI 实现(描述协商式,ADR 0008 §6)。
// 使用当前执行会话的通信域;R==1 走 self 直接内存移动 fast path(仍经
// 完整线格式编解码,同一实现路径)。
#pragma once

#include <memory>

#include "communication/exchange.hpp"

namespace compqsim {
namespace communication {

class MpiBlockExchange final : public BlockExchange {
 public:
  // cfg.message_bound / receive_budget 由驱动按消息上界双覆盖公式与窗口
  // 预算填好(见 wire_format.hpp 的 message_upper_bound)。
  explicit MpiBlockExchange(ExchangeConfig cfg);
  ~MpiBlockExchange() override;

  int rank() const override;
  int size() const override;

  // 开启一次交换(集体:打包 + Alltoall/Alltoallv 描述协商 + 本地校验),
  // 返回移动所有权持有者;失败语义状态机见 exchange.hpp。MPI 请求仅
  // 存在于操作对象 complete() 的保护区内部。
  ExchangeOperation begin(std::vector<OutboundBlocks> outbound) override;

 private:
  struct State;
  struct Op;  // ExchangeOperation::Impl 的 MPI 实现(定义在 .cpp)
  std::unique_ptr<State> st_;
};

}  // namespace communication
}  // namespace compqsim
