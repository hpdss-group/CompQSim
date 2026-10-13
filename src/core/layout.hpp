// StateLayout 与块组枚举:持久布局与索引换算的唯一规则来源。
//
// 位序约定:q0 = LSB,全局振幅索引 i = Σ q_k·2^k。
//   - 块 = 2^b 个连续振幅,BlockId = i >> b;
//   - Inner = 额外高位集合(升序、去重、每个 ∈ [b, n));
//   - 工作集局部位 = [0,b) ∪ Inner,工作集位宽 = b + |Inner|;
//   - 组 = Outer 位(高位中不属于 Inner 的位)固定的振幅集合。
// Inner 只含额外高位,保证块与组边界对齐(块不跨组)。工作集位宽上限
// (group_qubits)属于规划/执行配置,不在持久布局中。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/types.hpp"

namespace compqsim {

// 全局位号/位宽安全上限(索引与移位均在 uint64 内)。
constexpr std::uint32_t kMaxQubits = 63;
// “无此位”哨兵。
constexpr std::uint32_t kNoQubit = 0xFFFFFFFFu;

// 持久布局:n 个量子比特按 2^b 振幅分块。构造即校验。
struct StateLayout {
  std::size_t num_qubits = 0;
  std::uint32_t block_qubits = 0;

  StateLayout() = default;
  StateLayout(std::size_t num_qubits_in, std::uint32_t block_qubits_in);

  std::uint64_t num_blocks() const noexcept { return num_blocks_; }        // 2^(n-b)
  std::uint64_t block_amplitudes() const noexcept { return block_amps_; }  // 2^b
  std::uint64_t block_bytes() const noexcept { return block_bytes_; }      // 2^b * 16

 private:
  std::uint64_t num_blocks_ = 0;
  std::uint64_t block_amps_ = 0;
  std::uint64_t block_bytes_ = 0;
};

inline bool operator==(const StateLayout& a, const StateLayout& b) noexcept {
  return a.num_qubits == b.num_qubits && a.block_qubits == b.block_qubits;
}
inline bool operator!=(const StateLayout& a, const StateLayout& b) noexcept {
  return !(a == b);
}

// 索引拆分/拼接(互逆;越界抛 std::invalid_argument)。
BlockId block_of(std::uint64_t global_index, const StateLayout& layout);
std::uint32_t local_of(std::uint64_t global_index, const StateLayout& layout);
std::uint64_t global_index(BlockId block, std::uint32_t local, const StateLayout& layout);

// 全局位 → 工作集局部位:j < b 映射为 j;j ∈ inner 映射为 b + rank(j);
// 其余(Outer 位或越界位)抛 std::invalid_argument。解码与写回共用本规则。
std::uint32_t ws_local_bit(const std::vector<std::uint32_t>& inner,
                           std::uint32_t block_qubits, std::uint32_t global_bit);

// 块组枚举:按 Outer 编号即时计算 BlockId,不物化全表。
class BlockGroupIterator {
 public:
  // inner 升序、去重、每个 ∈ [block_qubits, num_qubits)、
  // block_qubits + |inner| <= 63;违例抛 std::invalid_argument。
  BlockGroupIterator(const StateLayout& layout, std::vector<std::uint32_t> inner);

  const StateLayout& layout() const noexcept { return layout_; }
  const std::vector<std::uint32_t>& inner() const noexcept { return inner_; }

  std::uint64_t group_count() const noexcept { return group_count_; }       // 2^(n-b-|inner|)
  std::uint64_t blocks_per_group() const noexcept { return blocks_per_group_; }  // 2^|inner|

  // 组 group 的第 rank 个块(0 <= group < group_count,0 <= rank < blocks_per_group)。
  // rank 的比特 r 对应 inner[r];group 的比特 s 对应第 s 个 Outer 位(升序)。
  BlockId block_id(std::uint64_t group, std::uint64_t rank) const;

  // 逆映射(与 block_id 互逆):块 → (组, 组内槽位)。分布描述经它把
  // BlockId 折算到组,再由 executor 公式得到持有者。
  struct GroupSlot {
    std::uint64_t group = 0;
    std::uint64_t slot = 0;
  };
  GroupSlot locate(BlockId id) const;

  // rank 对应块解码到工作集的振幅偏移(字节偏移 = ws_offset * 16)。
  std::uint64_t ws_offset(std::uint64_t rank) const;

  // 全局位 → 工作集局部位(规则同 ws_local_bit 自由函数)。
  std::uint32_t ws_local_bit(std::uint32_t global_bit) const;

  // Outer 位 global_bit 在组编号中的比特位置;非 Outer 位抛错。
  std::uint32_t outer_bit_position(std::uint32_t global_bit) const;
  // 组编号 group 中 Outer 位 global_bit 的取值(0/1)。
  unsigned outer_value(std::uint64_t group, std::uint32_t global_bit) const;

 private:
  StateLayout layout_;
  std::vector<std::uint32_t> inner_;
  std::uint64_t group_count_ = 1;
  std::uint64_t blocks_per_group_ = 1;
};

}  // namespace compqsim
