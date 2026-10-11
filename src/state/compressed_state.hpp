// CompressedState:按 BlockId 索引的编码块容器(分布式分片,ADR 0008 §4)。
//
// 分片规则经 BlockPlacement 值类型注入(内部实现与外部查询共用同一映射,
// 策略调整只改 block_placement.hpp 与装配点):owner(id) = id mod R,
// 本 rank 持有 owned BlockId = shard_rank + k×R,local_index = id / R —— 仍用
// vector,无 hash map。空分片合法(num_blocks < shard_size 时本 rank 可能
// 一块不持有)。BlockId / 载荷驻留位置 / 工作集槽位三者概念分离(核心
// 约定之二),Runtime 只经 read_block / replace_block / note_transient 访问;
// 远端读取不经容器 —— 只存在于 Stage 协议点。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "state/block_placement.hpp"

namespace compqsim {

struct StorageStats {
  std::uint64_t block_count = 0;           // 已插入块数(本 rank 持有)
  std::uint64_t payload_bytes = 0;         // 有效载荷字节(本 rank)
  std::uint64_t reserved_bytes = 0;        // 容器保留容量估计(字节)
  std::uint64_t peak_transient_bytes = 0;  // 提交期新旧载荷共存峰值(仅契约/统计构建维护,正式构建恒 0)
};

class CompressedState {
 public:
  CompressedState() = default;
  // 单分片(R=1)语义:与历史行为一致 —— 全部块驻留本进程。
  explicit CompressedState(StateLayout layout);
  // 分布式分片(轮转):本 rank 持有 id ≡ shard_rank (mod shard_size) 的块。
  CompressedState(StateLayout layout, int shard_rank, int shard_size);
  // 显式归属注入:placement 决定 owner/local_index/枚举(内部统一委托)。
  CompressedState(StateLayout layout, int shard_rank, BlockPlacement placement);

  const StateLayout& layout() const noexcept { return layout_; }

  int shard_rank() const noexcept { return shard_rank_; }
  int shard_size() const noexcept { return placement_.shard_size(); }

  // 归属映射(唯一规范入口;查询/初始化/回送路由统一经它)。
  const BlockPlacement& placement() const noexcept { return placement_; }

  bool owns(BlockId id) const;

  // 本 rank 应持有的块数(可能为 0 —— 空分片)。
  std::uint64_t owned_block_count() const noexcept;

  // 本 rank 应有块全部插入(空分片 => 恒 true)。
  bool complete() const noexcept;

  // 读块:非本 rank 持有或未插入抛 std::invalid_argument。
  const compression::CompressedBlock& read_block(BlockId id) const;

  // 提交/插入块:必须 owns(id);local_index == size(按 k 升序初始化)或
  // < size(原地替换,写回提交)。
  void replace_block(compression::CompressedBlock&& block);

  // 记录当前组待提交新载荷字节数(提交期新旧共存入峰值统计;仅契约/
  // 统计构建调用 —— 正式构建不维护峰值,ADR 0009 §7)。
  void note_transient(std::uint64_t pending_bytes);

  StorageStats storage_statistics() const;

 private:
  StateLayout layout_;
  int shard_rank_ = 0;
  BlockPlacement placement_;
  std::vector<compression::CompressedBlock> blocks_;  // local_index == 下标
  std::uint64_t payload_bytes_ = 0;
  std::uint64_t peak_transient_bytes_ = 0;
};

}  // namespace compqsim
