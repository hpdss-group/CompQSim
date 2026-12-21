// BlockExchange:块交换抽象(描述协商式)。Runtime 只描述
// 块传输(dst + 逻辑块);聚合/打包/线格式/MPI 请求全部留在具体通信
// 实现内(RCCL/设备直达等后续优化只替换实现,不改 Runtime)。
//
// 交换生命周期(单槽:同一时刻至多一个未完成操作):
//   begin(发送意图) → ExchangeOperation(移动所有权持有者)
//   收到的块按源端点升序、源内保持发送序，至多解包一次。
//
// ExchangeOperation 失败语义状态机(多节点基线定稿):
//   pending --complete() 成功--> done(资源释放,槽位可复用)
//   pending --就绪确认失败(契约构建、全体协同)--> failed-clean:
//          抛出;打包失败端发送描述为零但仍按协商入站贴出接收,全体
//          请求排干后槽位释放、交换器可复用
//   pending --保护区任何失败(接收缓冲/请求数组分配、贴出请求后的任何
//          异常、MPI 错误、Waitall 非成功返回)--> 经注入的作业级失败
//          入口立即中止:不返回、绝不带在途请求进入栈展开、绝不先释放
//          相关缓冲 —— Waitall/Testall 确认全部完成后才可释放发送缓冲
//   pending --Waitall 成功后的解包/长度校验失败--> failed-clean:请求
//          已全部完成,抛协议错,交换器可复用
//   pending --异常展开析构--> 有在途请求时立即中止；否则本地清理
//          + 交换器毒化(后续 begin 拒绝) + 契约构建诊断；
//          仅允许随后进入作业级失败路径 —— 正常控制流
//          不得丢弃 pending 操作,异常清理不代表协议已取消或可以继续
//   moved-from --> 无资源,析构 no-op,complete() 抛 std::invalid_argument
//
// 其他约定:
//   - begin() 本身的抛出(dst 越界等本地失败、正式构建的打包失败)发生
//     在返回操作对象之前:槽位保持占用、轮计数保持开启 —— 这类失败由
//     执行区统一中止作业,不承诺交换器可复用(与 complete()
//     的 failed-clean 不同);契约构建的本地校验失败不在此列(延迟到
//     complete() 的就绪确认协同抛出,走 failed-clean)。
//   - 发送缓冲为操作对象所有,complete() 成功前不可修改或释放
//     (MPI 非阻塞发送的缓冲有效性要求)。
//   - complete() 返回 = 解析所必需的线格式校验通过(magic/version/
//     codec/载荷长度一致 —— 两构建一致;尾随字节等防御检查与描述协商
//     的就绪确认仅契约构建)。窗口级集合核对(属于本窗口/无缺失/无
//     重复)是驱动的职责:块数单计数 + 按 id 查找 + 契约构建期望集合
//     核对,不在交换层重复。
//   - 接收完成不等于持久状态已提交 —— 提交由 owner 侧显式进行。
//   - 重复 complete() = std::invalid_argument(编程误用)。
//   - 接口不承诺后台通信进展；调用者通过 poll() 推进。
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"

namespace compqsim {
namespace communication {

// 发送意图:目标端点 + 逻辑块的非拥有指针(未打包;顺序保持)。指针
// 仅须在 begin() 返回前有效且不被修改:begin 在返回前完成打包(载荷
// 拷入操作对象所有的线格式消息),此后发送缓冲与调用者存储无别名,
// 调用者可立即复用/修改/释放源块。发送侧因此无载荷拷贝(唯一拷贝是
// 打包时的线格式成帧)。
struct OutboundBlocks {
  int dst = 0;
  std::vector<const compression::CompressedBlock*> blocks;
};

// 交换配置(纯性能参数,不进计划指纹):打包阈值 + 校验上界与预算。
struct ExchangeConfig {
  PackingConfig packing;              // K/B(默认 8 / 4 MiB)
  std::uint64_t message_bound = 0;    // 包长上限(消息上界,双覆盖公式)
  int device_id = -1;                 // Resolved local GPU device ID (-1 = Host-only wire)
  std::uint64_t device_memory_budget_mb = 0;  // Receiver device budget (0 = auto)
  std::uint64_t host_memory_budget_mb = 0;    // Scratch pinned-host budget (0 = unlimited)
  bool enable_device_ipc = true;      // Enable native intra-node IPC when supported
  std::uint64_t arena_capacity = 0;   // Loopback/单测注入的单方向容量 C(0=生产自动策略)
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

  // 返回 true 表示即便 poll() 已就绪,complete() 仍可能因契约集体确认或
  // 发送侧 IPC ack 等待对端而阻塞;预取重叠路径据此延后 complete()。
  bool complete_may_block() const;

  // An already-finished local operation for windows with provably no wire
  // traffic: poll() == true, complete() returns empty, complete_may_block()
  // == false, and no MPI/collective call is issued.
  static ExchangeOperation completed();

  // 内部实现接口(具体交换实现持有;非公共契约)。
  struct Impl {
    virtual ~Impl() = default;
    virtual std::vector<compression::CompressedBlock> complete() = 0;
    // ④:非阻塞推进(默认无在途 → true)。
    virtual bool poll() { return true; }
    virtual bool complete_may_block() const { return false; }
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

class BlockExchange {
 public:
  virtual ~BlockExchange() = default;

  virtual int rank() const = 0;
  virtual int size() const = 0;

  // 开启一次交换(集体入口:打包 + 描述协商 + 本地校验,原 submit 语义)。
  // 单槽不变式:上一操作未完成时调用 = 抛错;被放弃操作毒化后的交换器
  // 拒绝新 begin(作业必须走失败路径,不得继续下一轮)。
  virtual ExchangeOperation begin(std::vector<OutboundBlocks> outbound) = 0;
};

}  // namespace communication
}  // namespace compqsim
