// RcclBlockExchange: 跨 rank 块交换的唯一生产实现(计划 C1/C2/C4)。
//
// 数据面 = DeviceBulkTransport 的双 arena + RCCL 波次 P2P;
// 控制面 = MPI 稀疏信封交换(RCL1 目录)+ 一次标量 W 全归约。
// begin():目录 NBX → 目录校验 → 落点/只读租约/staging 预留 → W 协商票;
// 失败在首个 RCCL 提交前协调(available 竞态外端口径:合同构建经票
// 协同清理失败,正式构建同票后本地抛出,由执行区走作业级失败)。
// 异常契约(刻意与查询路径区分):W 票前的准备失败经全体投票后以
// std::runtime_error 抛出,模拟执行期按不可恢复故障 Abort(42);结果
// 查询的 staging 拒绝则以 UniformConfigError 恢复性抛出(见
// distributed_result)。两条路径的区分只在这一转换点,不靠异常巧合。
// poll():有界状态步(gather → 提交接受 → 排队 scatter → 事件排干 →
// 下一波);gather 按 copy_h2d 实际接受推进,事件未就绪即返回 false;
// poll()==true ⇒ complete() 纯本地组装(无任何通信等待)。
#pragma once

#include <cstdint>
#include <memory>

#include "communication/exchange.hpp"
#include "communication/payload_transfer_port.hpp"
#include "core/device_bulk_transport.hpp"

namespace compqsim {
namespace communication {

struct RcclExchangeConfig {
  int device_id = -1;                        // 已解析本地设备(-1 = Host-only 线格式等价路径)
  std::uint64_t device_memory_budget_mb = 0; // 落点设备预算(0 = 自动)
  std::uint64_t host_memory_budget_mb = 0;   // Host 总预算(0 = 不限;staging 口径)
};

class RcclBlockExchange final : public BlockExchange {
 public:
  // transport 非拥有(会话唯一持有,见 mpi_session);size==1 时应为 nullptr。
  // port 须存活至本交换器析构。
  RcclBlockExchange(bulk::DeviceBulkTransport* transport, PayloadTransferPort* port,
                    RcclExchangeConfig config);
  ~RcclBlockExchange() override;

  int rank() const override { return rank_; }
  int size() const override { return size_; }
  ExchangeOperation begin(std::vector<OutboundBlocks> outbound) override;

  ExchangeOperation begin_routed(std::vector<OutboundBlocks> outbound,
                                 const DirectoryLookup& lookup) override;

  // 诊断:已完成波次/RCCL 字节(经 transport 计数;R==1 为 0)。
  std::uint64_t waves_submitted() const override;

  struct DirectoryStats {
    std::uint64_t bytes = 0;
    std::uint64_t cross_node_bytes = 0;
    std::uint64_t frames = 0;
    std::uint64_t bitmap_frames = 0;
    std::uint64_t all_zero_frames = 0;
  };
  const DirectoryStats& directory_stats() const noexcept;

  struct State;  // 实现细节(定义于 .cpp;RcclOp 经 opaque State 访问)

 private:
  std::unique_ptr<State> state_;
  int rank_ = 0;
  int size_ = 1;
};

}  // namespace communication
}  // namespace compqsim
