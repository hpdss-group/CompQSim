// BlockExchange:块交换抽象(描述协商式,ADR 0008 §6)。Runtime 只描述
// 块传输(dst + 逻辑块);聚合/打包/线格式/MPI 请求全部留在具体通信
// 实现内(RCCL/设备直达等后续优化只替换实现,不改 Runtime)。
//
// 交换序列(输入交换与输出回送复用同一实现):
//   ① submit:各端点提交发送意图;实现内部完成打包与描述协商
//      (每 (src,dst) 包数与各包长度 —— 对称集体,无阻塞 Probe)
//   ② 各端点本地校验并落实接收缓冲(包长 ≤ 消息上界;总量 ≤ 接收预算;
//      分配前检查整数溢出与 MPI 计数限制)
//   ③ wait:集体确认全体就绪(AND)→ 贴数据接收(Irecv 精确长度)
//      → 发数据发送(Isend)→ Waitall → 解包返回收到的块
// 就绪确认失败:所有端点在确认点协同抛出(本端有因带因,无因报 peer),
// 不留未匹配请求;submit 与 wait 之间不得再 submit。
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"

namespace compqsim {
namespace communication {

// 发送意图:目标端点 + 逻辑块(未打包;顺序保持)。
struct OutboundBlocks {
  int dst = 0;
  std::vector<compression::CompressedBlock> blocks;
};

// 交换配置(纯性能参数,不进计划指纹):打包阈值 + 校验上界与预算。
struct ExchangeConfig {
  PackingConfig packing;              // K/B(默认 8 / 4 MiB)
  std::uint64_t message_bound = 0;    // 包长上限(消息上界,双覆盖公式)
  std::uint64_t receive_budget = 0;   // 单次交换接收总字节预算(0 = 不限)
};

class BlockExchange {
 public:
  virtual ~BlockExchange() = default;

  virtual int rank() const = 0;
  virtual int size() const = 0;

  // 提交发送意图(集体入口 ①②:含描述协商与本地校验)。
  virtual void submit(std::vector<OutboundBlocks> outbound) = 0;

  // 完成交换(集体入口 ③:就绪确认 + 数据传输 + 解包)。返回本端点收到
  // 的全部块(按源端点升序、源内保持发送序)。
  virtual std::vector<compression::CompressedBlock> wait() = 0;
};

}  // namespace communication
}  // namespace compqsim
