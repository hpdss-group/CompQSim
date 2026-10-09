// CompressedState:按 BlockId 索引的编码块容器。
//
// 首版为按 ID 索引的连续容器(块恒全在,id == 下标,无 map/hash);
// BlockId / 载荷驻留位置 / 工作集槽位三者概念分离(核心约定之二),
// Runtime 只经 read_block / replace_block / note_transient 访问,不依赖
// 容器下标或 Host 字节数组——将来迁移载荷、增加缓存或更换容器时,
// 修改集中在存取实现。state 只负责容器、插入与统计;资源创建与设备
// 编码由 Runtime 协调(initialize_state)。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compression/block_format.hpp"
#include "core/layout.hpp"

namespace compqsim {

struct StorageStats {
  std::uint64_t block_count = 0;           // 已插入块数
  std::uint64_t payload_bytes = 0;         // 有效载荷字节
  std::uint64_t reserved_bytes = 0;        // 容器保留容量估计(字节)
  std::uint64_t peak_transient_bytes = 0;  // 提交期新旧载荷共存峰值
};

class CompressedState {
 public:
  CompressedState() = default;
  explicit CompressedState(StateLayout layout);

  const StateLayout& layout() const noexcept { return layout_; }

  // 全部块(num_blocks)都已插入。
  bool complete() const noexcept;

  // 读块:id 越界或未插入抛 std::invalid_argument。
  const compression::CompressedBlock& read_block(BlockId id) const;

  // 提交/插入块:id 必须等于当前插入位置(首版按序插入)。
  void replace_block(compression::CompressedBlock&& block);

  // 记录当前组待提交新载荷字节数(提交期新旧共存入峰值统计)。
  void note_transient(std::uint64_t pending_bytes);

  StorageStats storage_statistics() const;

 private:
  StateLayout layout_;
  std::vector<compression::CompressedBlock> blocks_;
  std::uint64_t payload_bytes_ = 0;
  std::uint64_t peak_transient_bytes_ = 0;
};

}  // namespace compqsim
