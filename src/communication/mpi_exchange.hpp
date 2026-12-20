// MpiBlockExchange:BlockExchange 的 MPI 实现(描述协商式)。
// 使用当前执行会话的通信域;R==1 走 self 直接内存移动 fast path(仍经
// 完整线格式编解码,同一实现路径)。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "communication/exchange.hpp"
#include "communication/payload_transfer_port.hpp"

namespace compqsim {
namespace communication {

class MpiBlockExchange final : public BlockExchange {
 public:
  // cfg.message_bound 由驱动按消息上界双覆盖公式填好(见
  // wire_format.hpp 的 message_upper_bound);接收总量由窗口准入约束。
  // port 由 runtime 在构造时注入并须存活至本对象析构(步骤 4d)。
  MpiBlockExchange(ExchangeConfig cfg, PayloadTransferPort& port);
  ~MpiBlockExchange() override;

  int rank() const override;
  int size() const override;
  std::size_t ipc_peer_count() const;
  bool has_ipc_peer(int rank) const;
  std::uint64_t ipc_packets_sent() const;

  // 开启一次交换(集体:打包 + Alltoall/Alltoallv 描述协商 + 本地校验),
  // 返回移动所有权持有者;失败语义状态机见 exchange.hpp。MPI 请求在
  // begin() 描述协商后立即贴出(Irecv/Isend),由操作对象在 poll()/
  // complete() 中推进;契约构建打包失败端只贴接收、零发送。
  ExchangeOperation begin(std::vector<OutboundBlocks> outbound) override;

 private:
  struct State;
  struct Op;  // ExchangeOperation::Impl 的 MPI 实现(定义在 .cpp)
  std::unique_ptr<State> st_;
};

}  // namespace communication
}  // namespace compqsim
