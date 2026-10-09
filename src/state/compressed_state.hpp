// CompressedState:按 BlockId 索引的编码块容器(分布式分片,ADR 0008 §4)。
//
// 分片规则封装在本模块(取模规则不散落到 Runtime):owner(id) = id mod R,
// 本 rank 持有 owned BlockId = shard_rank + k×R,local_index = id / R —— 仍用
// vector,无 hash map。空分片合法(num_blocks < shard_size 时本 rank 可能
// 一块不持有)。BlockId / 载荷驻留位置 / 工作集槽位三者概念分离(核心
// 约定之二),Runtime 只经 read_block / replace_block / note_transient 访问;
// 远端读取不经容器 —— 只存在于 Stage 协议点。将来所有权迁移时修改集中
// 在 owner_of 与本地索引实现。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compression/block_format.hpp"
#include "core/layout.hpp"

namespace compqsim {

struct StorageStats {
  std::uint64_t block_count = 0;           // 已插入块数(本 rank 持有)
  std::uint64_t payload_bytes = 0;         // 有效载荷字节(本 rank)
  std::uint64_t reserved_bytes = 0;        // 容器保留容量估计(字节)
  std::uint64_t peak_transient_bytes = 0;  // 提交期新旧载荷共存峰值
};

class CompressedState {
 public:
  CompressedState() = default;
  // 单分片(R=1)语义:与历史行为一致 —— 全部块驻留本进程。
  explicit CompressedState(StateLayout layout);
  // 分布式分片:本 rank 持有 id ≡ shard_rank (mod shard_size) 的块。
  CompressedState(StateLayout layout, int shard_rank, int shard_size);

  const StateLayout& layout() const noexcept { return layout_; }

  int shard_rank() const noexcept { return shard_rank_; }
  int shard_size() const noexcept { return shard_size_; }

  // 分片归属(取模规则唯一所在地;shard_size == 1 时恒 0)。
  static BlockId owner_of(BlockId id, int shard_size) { return id % shard_size; }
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

  // 记录当前组待提交新载荷字节数(提交期新旧共存入峰值统计)。
  void note_transient(std::uint64_t pending_bytes);

  StorageStats storage_statistics() const;

 private:
  StateLayout layout_;
  int shard_rank_ = 0;
  int shard_size_ = 1;
  std::vector<compression::CompressedBlock> blocks_;  // local_index == 下标
  std::uint64_t payload_bytes_ = 0;
  std::uint64_t peak_transient_bytes_ = 0;
};

}  // namespace compqsim
