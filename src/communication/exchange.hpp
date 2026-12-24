// BlockExchange:块交换抽象。Runtime 只描述块传输(dst + 逻辑块);
// 目录/波次/传输全部留在具体实现内(唯一生产实现 = RcclBlockExchange:
// MPI RCL1 目录 + 全局波数 W + RCCL 双 arena 波次;Loopback 为测试实现)。
//
// 交换生命周期(单槽:同一时刻至多一个未完成操作,同 transport 至多一个
// 独占租约持有者):
//   begin(发送意图) → ExchangeOperation(移动所有权持有者)
//   收到的块按源端点升序、源内按块 id 升序(目录合同),至多组装一次;
//   poll() 有界推进波次状态机,poll()==true ⇒ complete() 纯本地组装。
//
// ExchangeOperation 失败语义状态机:
//   pending --complete() 成功--> done(资源释放,槽位可复用)
//   begin --准备阶段失败(目录/落点/租约/staging/W 不可行)-->
//          全体一致投票后干净失败并抛错(首个 RCCL 提交前,交换器可复用)
//   pending --提交后任何失败(异步错误/事件异常)-->
//          作业级中止(MPI_Abort 42):绝不带在途提交进入栈展开
//   pending --异常展开析构--> 已提交则作业中止;未提交则本地清理 +
//          交换器毒化(后续 begin 拒绝);正常控制流不得丢弃 pending 操作
//   moved-from --> 无资源,析构 no-op,complete() 抛 std::invalid_argument
//
// 其他约定:
//   - 源块读租约:begin 取得计数型只读租约(按 (slot, generation) 去重),
//     complete()/放弃成对释放;租约期源槽禁止写入/复用/回收,逻辑移除
//     立即扣账但物理槽延迟到最后一个租约释放。begin 后禁止对源块写入
//     (入口拦截验证);指针仅须在 begin() 返回前有效——实现按目录顺序
//     (id 升序)快照元数据,载荷经租约在提交前引用。
//   - complete() 返回 = 目录严格校验通过 + 落点逐字节等于源(两构建一致);
//     窗口级集合核对是驱动职责,不在交换层重复。
//   - 接收完成不等于持久状态已提交 —— 提交由 owner 侧显式进行。
//   - 重复 complete() = std::invalid_argument(编程误用)。
//   - 接口不承诺后台通信进展;调用者通过 poll() 推进。
#pragma once

#include <cstdint>
#include <memory>
#include <functional>
#include <utility>
#include <stdexcept>
#include <vector>

#include "compression/block_format.hpp"

namespace compqsim {
namespace communication {

// 发送意图:目标端点 + 逻辑块的非拥有指针。指针仅须在 begin() 返回前
// 有效且不被修改:begin 在返回前快照元数据(目录)并取得载荷只读租约,
// 此后源槽禁止写入(租约保护),complete() 后调用者可自由修改/释放。
struct OutboundBlocks {
  int dst = 0;
  std::vector<const compression::CompressedBlock*> blocks;
};

// 交换配置(纯参数,不进计划指纹):设备绑定、双预算与 Loopback/单测小容量注入。
// 生产路径使用 RcclExchangeConfig;本结构仅供 LoopbackExchange 与
// LoopbackNetwork 参数传递(无公开 Options 旋钮,计划 C11)。
struct ExchangeConfig {
  int device_id = -1;                 // Resolved local GPU device ID (-1 = Host-only)
  std::uint64_t device_memory_budget_mb = 0;  // Receiver device budget (0 = auto)
  std::uint64_t host_memory_budget_mb = 0;    // Scratch pinned-host budget (0 = unlimited)
  std::uint64_t arena_capacity = 0;   // Loopback/单测注入的单方向容量 C(0=缺省 4MiB)
};

// 一次交换的生命周期持有者(move-only;具体实现经 make() 构造)。
class ExchangeOperation {
 public:
  ExchangeOperation() = default;
  ExchangeOperation(ExchangeOperation&&) noexcept = default;
  // 移动赋值禁用:默认赋值会直接销毁旧 Impl 而不走 abandon()(pending
  // 语义状态机被绕过:在途请求不毒化、轮计数不关闭)。接管操作只能经
  // 移动构造(归零源对象),放弃只能经析构(异常展开路径)。
  ExchangeOperation& operator=(ExchangeOperation&&) noexcept = delete;
  ExchangeOperation(const ExchangeOperation&) = delete;
  ExchangeOperation& operator=(const ExchangeOperation&) = delete;
  ~ExchangeOperation();  // pending 析构 = 异常展开路径(状态机);余为 no-op

  // 集体完成(见顶部状态机;④ = 轮询至完成后解包)。移动后/缺省对象
  // 上调用 = 抛 std::invalid_argument。
  std::vector<compression::CompressedBlock> complete();

  // 非阻塞推进:在途请求全部完成 → 返回 true(此后 complete() 仅解包,
  // 不再等待);未完成返回 false。无在途(未贴出/已完成/回环)→ 恒 true。
  bool poll();

  // An already-finished local operation for windows with provably no wire
  // traffic: poll() == true, complete() returns empty, and no
  // MPI/collective call is issued.
  static ExchangeOperation completed();

  // 内部实现接口(具体交换实现持有;非公共契约)。
  struct Impl {
    virtual ~Impl() = default;
    virtual std::vector<compression::CompressedBlock> complete() = 0;
    // ④:非阻塞推进(默认无在途 → true)。
    virtual bool poll() { return true; }
    // pending 析构路径:贴出前的本地清理 + 毒化 + 诊断;贴出后的中止
    // 语义由具体实现处理(见状态机)。
    virtual void abandon() = 0;
    bool finished = false;  // 已完成/可清理失败 → 析构不再干预
  };
  static ExchangeOperation make(std::unique_ptr<Impl> impl);

 private:
  std::unique_ptr<Impl> impl_;

  Impl* active_impl() const;  // 移动后/缺省 → 抛 std::invalid_argument
};

// Borrowed for the synchronous directory exchange only. Transports which
// don't omit zero headers need no route information.
struct StaticDirectoryRoute;
using DirectoryLookup = std::function<void(int src, int dst, StaticDirectoryRoute&)>;

class BlockExchange {
 public:
  virtual ~BlockExchange() = default;

  virtual int rank() const = 0;
  virtual int size() const = 0;

  // 开启一次交换(集体入口:打包 + 描述协商 + 本地校验,原 submit 语义)。
  // 单槽不变式:上一操作未完成时调用 = 抛错;被放弃操作毒化后的交换器
  // 拒绝新 begin(作业必须走失败路径,不得继续下一轮)。
  virtual ExchangeOperation begin(std::vector<OutboundBlocks> outbound) = 0;

  virtual ExchangeOperation begin_routed(std::vector<OutboundBlocks> outbound,
                                         const DirectoryLookup&) {
    return begin(std::move(outbound));
  }

  // profiling:已提交 RCCL 波次数(实现可选,缺省 0)。
  virtual std::uint64_t waves_submitted() const { return 0; }
};

}  // namespace communication
}  // namespace compqsim
