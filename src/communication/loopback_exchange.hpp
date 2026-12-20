// LoopbackExchange:进程内多端点回环传输(测试专用)。与 MpiBlockExchange
// 共用 wire_format 与打包阈值,驱动同一协议逻辑(begin/complete 操作对象
// 语义)—— 覆盖 rank 数 > 卡数的逻辑边界(CPU 层测试,R=16 端点等)。
// 单线程推进,严格按轮锁步:所有端点 begin → 任一端点 complete() 推进
// 全网一次传输 → 各端点取回。未全体 begin 即 complete 且无法推进 → 抛错
//(死锁检测,替代悬挂);上一轮未全部取回即开始下一轮 begin → 抛错
//(对应 MPI 集体顺序约束)。
//
// 测试注入点(仅测试使用,生产语义与 MpiBlockExchange 一致):
//   - set_abort_hook:替换作业级失败入口(保护区失败时调用;默认
//     std::abort。测试注入抛出型桩以断言"已贴出后失败走失败入口、
//     不普通返回")。
//   - set_fail_after_post:在"贴出"等价时刻(全网传输完成后)注入失败。
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "communication/exchange.hpp"
#include "communication/payload_transfer_port.hpp"

namespace compqsim {
namespace communication {

class LoopbackNetwork {
 public:
  // port(步骤 4d 注入)须存活至本网络析构;为空时 begin 以测试错误失败。
  LoopbackNetwork(int endpoints, ExchangeConfig cfg = {}, PayloadTransferPort* port = nullptr);

  int size() const;
  BlockExchange& endpoint(int rank);

  // 测试诊断:当前轮尚未 begin 的端点数。
  int unsubmitted() const;

  // 测试注入:作业级失败入口(见文件头)。
  void set_abort_hook(std::function<void()> hook);
  // 测试注入:complete 的"贴出"等价时刻之后注入保护区失败。
  void set_fail_after_post(bool enabled);

 private:
  friend class LoopbackExchange;  // 定义在 loopback_exchange.cpp(测试传输实现)
  friend struct LoopbackOp;       // 同上(操作实现,ExchangeOperation::Impl)
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace communication
}  // namespace compqsim
