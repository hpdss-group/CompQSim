// LoopbackExchange:进程内多端点回环传输(测试专用)。与 MpiBlockExchange
// 共用 wire_format 与打包阈值,驱动同一协议逻辑 —— 覆盖 rank 数 > 卡数的
// 逻辑边界(CPU 层测试,R=16 端点等)。单线程推进,严格按轮锁步:
// 所有端点 submit → 任一端点 wait() 推进全网一次传输 → 各端点取回。
// 未全体 submit 即 wait 且无法推进 → 抛错(死锁检测,替代悬挂);
// 上一轮未全部取回即开始下一轮 submit → 抛错(对应 MPI 集体顺序约束)。
#pragma once

#include <memory>
#include <vector>

#include "communication/exchange.hpp"

namespace compqsim {
namespace communication {

class LoopbackExchange;  // 定义在 loopback_exchange.cpp(测试传输实现)

class LoopbackNetwork {
 public:
  LoopbackNetwork(int endpoints, ExchangeConfig cfg = {});

  int size() const;
  BlockExchange& endpoint(int rank);

  // 测试诊断:当前轮尚未 submit 的端点数。
  int unsubmitted() const;

 private:
  friend class LoopbackExchange;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace communication
}  // namespace compqsim
