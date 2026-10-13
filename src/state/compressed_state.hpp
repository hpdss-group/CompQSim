// CompressedState:按 BlockId 索引的编码块容器(分布式分片)——本地
// MemoryManager 存储集合的门面。
//
// 唯一块表在 MemoryManager 的存储集合内(按状态身份 run_id 划分);本
// 类型持集合句柄并提供访问入口,不维护第二份权威块表。分片规则经
// BlockPlacement 值类型注入:owner(id) = id mod R,本 rank 持有 owned
// BlockId = shard_rank + k×R。空分片合法。BlockId / 载荷驻留位置 /
// 工作集槽位三者概念分离(核心约定之二);Runtime 只经 read_block /
// replace_block / note_transient 访问;远端读取不经容器 —— 只存在于
// Stage 协议点。
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "state/block_placement.hpp"

namespace compqsim {

struct StorageStats {
  std::uint64_t block_count = 0;           // 已发布块数(本 rank 分片)
  std::uint64_t payload_bytes = 0;         // 有效载荷字节(本 rank,Σ payload_len)
  std::uint64_t reserved_bytes = 0;        // 已发布载荷的实际保留容量(Σ capacity)
  std::uint64_t peak_transient_bytes = 0;  // 提交期新旧载荷共存峰值(仅契约/统计构建维护,正式构建恒 0)
};

class CompressedState {
 public:
  CompressedState() = default;
  // 单分片(R=1)语义:与历史行为一致 —— 全部块驻留本进程。
  explicit CompressedState(StateLayout layout, std::uint64_t storage_set = 0);
  // 分布式分片(轮转):本 rank 持有 id ≡ shard_rank (mod shard_size) 的块。
  CompressedState(StateLayout layout, int shard_rank, int shard_size,
                  std::uint64_t storage_set = 0);
  // 显式归属注入:placement 决定 owner/枚举(内部统一委托)。
  CompressedState(StateLayout layout, int shard_rank, BlockPlacement placement,
                  std::uint64_t storage_set = 0);

  ~CompressedState();  // 销毁存储集合(释放全部记录与载荷租约)
  CompressedState(CompressedState&& other) noexcept;
  CompressedState& operator=(CompressedState&& other) noexcept;
  CompressedState(const CompressedState&) = delete;
  CompressedState& operator=(const CompressedState&) = delete;

  const StateLayout& layout() const noexcept { return layout_; }

  int shard_rank() const noexcept { return shard_rank_; }
  int shard_size() const noexcept { return placement_.shard_size(); }

  // 归属映射(唯一规范入口;查询/初始化/回送路由统一经它)。
  const BlockPlacement& placement() const noexcept { return placement_; }

  // 本状态的存储集合身份(0 = 空门面)。
  std::uint64_t storage_set() const noexcept { return set_; }

  bool owns(BlockId id) const;

  // 本 rank 应持有的块数(可能为 0 —— 空分片)。
  std::uint64_t owned_block_count() const noexcept;

  // 本 rank 应有块全部发布(空分片 => 恒 true)。
  bool complete() const noexcept;

  // 读块:非本 rank 持有或未发布抛 std::invalid_argument。
  const compression::CompressedBlock& read_block(BlockId id) const;

  // 宿主侧取回(测试/线格式发送前的读取语义):Device 驻留块先降级
  // D→H(逻辑内容不变,仅驻留层变化),返回 Host 只读指针
  //(长度 = meta.payload_len)。
  const std::byte* host_materialize(BlockId id) const;

  // 发布/插入块(须 owns(id)):新记录安装为新条目或替换当前记录
  //(旧载荷租约随替换释放)。载荷须来自持久化完成的输出。
  void replace_block(compression::CompressedBlock&& block);

  // 记录当前组待提交新载荷字节数(提交期新旧共存入峰值统计;仅契约/
  // 统计构建调用 —— 正式构建不维护峰值)。
  void note_transient(std::uint64_t pending_bytes);

  StorageStats storage_statistics() const;

 private:
  StateLayout layout_;
  int shard_rank_ = 0;
  BlockPlacement placement_;
  std::uint64_t set_ = 0;  // MemoryManager 存储集合身份
};

}  // namespace compqsim
