// MemoryManager:本地编码存储的唯一权威(HIP-free Host 层;设备层经
// DeviceAllocator 接口接入,实现在 backend/hip)。
//
// 职责:本地块记录(状态存储集合,按状态身份 run_id 划分)、Host/Device
// 缓冲池、容量预约(②)、本地迁移与回收(②)、四口径核算。不做:寻找
// 远端块、推导生产者、选择 executor、推进分布式执行。
//
// 资源生命周期契约:
//   - 句柄不拥有资源;持久块表项与操作(交换/组计算)持有租约;
//   - 槽位每次租出/归还推进 generation,陈旧句柄访问被拒(缓冲安全);
//   - 传输接收块属于操作输入,不因同一身份立即安装为当前块记录——只有
//     持久输出完成后才经 install_block 发布;旧记录的撤销与载荷租约
//     释放在当前(同步)实现中同点发生,异步化时再分离;
//   - 进程级单例;生命周期边界由执行会话定义(finalize 时契约断言存储
//     集合已全部释放)。
//
// 核算口径(每份物理分配只计一次):
//   有效载荷字节   = Σ meta.payload_len(集合内已发布记录)
//   实际保留容量   = 在用 + 待回收(②设备延迟释放) + 池空闲保留
//   已预约未分配   = 准入预约(②)
//   尚不可回收     = 状态标记,不重复计分配
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "compression/block_format.hpp"
#include "core/buffer_handle.hpp"
#include "core/types.hpp"
#include "memory/device_allocator.hpp"

namespace compqsim {
namespace memory {

// 四口径核算。
struct Accounting {
  std::uint64_t payload_bytes = 0;             // 有效载荷(已发布记录)
  std::uint64_t reserved_in_use = 0;           // 在用物理分配(租约持有中)
  std::uint64_t reserved_awaiting_reclaim = 0; // 待回收(设备 stream 有序延迟释放)
  std::uint64_t reserved_idle_retained = 0;    // 池空闲保留
  std::uint64_t reserved_pending = 0;          // 已预约未分配(准入)
};

class MemoryManager {
 public:
  MemoryManager(const MemoryManager&) = delete;
  MemoryManager& operator=(const MemoryManager&) = delete;

  // 进程级单例(函数局部静态;析构在进程退出期,集合残留仅契约断言)。
  static MemoryManager& instance();

  // ---- 存储集合(身份 = run_id;会话内单调,失败运行消耗不回收) ----
  // 显式身份创建(生产路径:run_id;重复身份 = 编程误用)。
  void create_set(std::uint64_t set_id);
  // 自动身份(CPU 单测等无会话场景),返回新身份。
  std::uint64_t create_auto_set();
  void destroy_set(std::uint64_t set_id);  // 释放全部记录与租约
  bool has_set(std::uint64_t set_id) const;
  bool sets_empty() const;  // finalize 契约断言用

  // ---- 块表(已发布记录;按 BlockId 组织) ----
  // 发布/替换:安装新块(整块所有权转移);替换时旧块析构自动释放旧
  // 载荷租约(旧记录撤销与租约释放在当前同步实现中同点完成)。
  void install_block(std::uint64_t set_id, compression::CompressedBlock&& block);
  const compression::CompressedBlock* find_block(std::uint64_t set_id, BlockId id) const;
  std::uint64_t block_count(std::uint64_t set_id) const;

  // ---- 载荷租约(操作输入/临时缓冲;非块表) ----
  // 按实际长度选择容量(有界取整;浪费上界见 round_capacity)。
  BufferHandle allocate_payload(std::uint64_t len,
                                MemoryTier tier = MemoryTier::kHost);
  // 归还租约(陈旧/重复释放抛 std::invalid_argument)。
  void release_payload(const BufferHandle& handle);

  // ---- Host 访问(仅 Host 槽;Device 槽抛错——设备数据只经设备侧接口移动) ----
  const std::byte* host_read(const BufferHandle& handle, std::uint64_t len) const;
  std::byte* host_write(const BufferHandle& handle, std::uint64_t len);

  // ---- 核算 ----
  Accounting set_accounting(std::uint64_t set_id) const;   // 集合内已发布口径
  Accounting global_accounting(MemoryTier tier) const;     // 该层整账(含操作持有/空闲)

  // 提交期新旧载荷共存峰值(仅契约/统计构建维护,正式构建恒 0——与
  // StorageStats.peak_transient_bytes 的既定门控一致)。
  void note_transient(std::uint64_t set_id, std::uint64_t pending_bytes);
  std::uint64_t peak_transient(std::uint64_t set_id) const;

  // 空闲容量回收:归还池空闲保留(仅未租出槽),返回回收字节数。
  std::uint64_t reclaim_idle();

  // ②:设备分配器挂载(按 device_id 隔离);①仅接口占位。
  void attach_device_allocator(int device_id, std::unique_ptr<DeviceAllocator> allocator);
  DeviceAllocator* device_allocator(int device_id) const;

  // 容量取整(公开供测试断言有界性):浪费上界 = min(cap-1, 4095)。
  static std::uint64_t round_capacity(std::uint64_t len);

 private:
  MemoryManager() = default;
  ~MemoryManager();  // 契约构建断言无集合残留、无在用租约

  struct Slot {
    std::uint32_t index = 0;         // slots_ 下标(自持,便于释放回收)
    MemoryTier tier = MemoryTier::kHost;
    std::byte* host = nullptr;      // Host 层物理缓冲(new[],容量 = capacity)
    void* device = nullptr;         // Device 层物理缓冲(②;DeviceAllocator 所有)
    std::uint64_t capacity = 0;
    std::uint64_t generation = 0;   // 0 = 从未租出;每次租出/归还推进
    bool leased = false;
    int device_id = -1;             // Device 层隔离键(②)
  };

  struct Set {
    std::map<BlockId, compression::CompressedBlock> blocks;  // 唯一权威块表
    std::uint64_t payload_bytes = 0;
    std::uint64_t peak_transient_bytes = 0;
  };

  Slot& leased_slot(const BufferHandle& handle) const;  // 校验索引/generation/在租

  std::map<std::uint64_t, Set> sets_;
  std::uint64_t next_auto_set_ = 0;  // 自动身份从 1 起(0 保留 = 空门面)
  std::vector<std::unique_ptr<Slot>> slots_;
  std::vector<std::uint32_t> free_slot_indices_;
  std::multimap<std::uint64_t, Slot*> host_free_;   // capacity → 空闲 Host 槽
  std::multimap<std::uint64_t, Slot*> device_free_; // capacity → 空闲 Device 槽(②)
  std::map<int, std::unique_ptr<DeviceAllocator>> device_allocators_;
};

// ---- 便利构造与块级只读访问(测试/线格式/初始化共用) ----

// 按实际长度分配池缓冲并拷入字节,构造完整编码块。
compression::CompressedBlock make_block(BlockId id, const compression::BlockMeta& meta,
                                        const void* data, std::uint64_t len);
// 填充式构造(len 字节 fill)。
compression::CompressedBlock make_block(BlockId id, const compression::BlockMeta& meta,
                                        std::byte fill, std::uint64_t len);
// 块载荷的 Host 只读指针(长度 = meta.payload_len;校验同 host_read)。
const std::byte* block_payload_read(const compression::CompressedBlock& block);

}  // namespace memory
}  // namespace compqsim
