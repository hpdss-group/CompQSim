// CompressedState:本地持有块集合的门面 —— 唯一块表在 MemoryManager 的
// 状态存储集合内(按状态身份 run_id 划分)。
//
// ③持有模型:无固定 Owner。每个逻辑块任一时刻恰有一个当前持有者
//(分布描述见 runtime/distribution.hpp;初始 = 轮转,Stage 完成后 =
// 该 Stage 的 executor)。本类型只表达"本 rank 当前持有哪些块":
//   发布(publish)= executor 持久化完成后安装/替换当前记录;
//   撤销(retract)= 原持有者在最后一次发送/读取完成后移除记录并释放
//   载荷租约;
//   Stage 完成不变量:本地集合 == 该 Stage 分布描述的期望块集合。
// BlockPlacement 仅保留为初始轮转分布(初始化枚举;owner(b) = b mod R)。
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "state/block_placement.hpp"

namespace compqsim {

struct StorageStats {
  std::uint64_t block_count = 0;           // 本 rank 当前持有块数
  std::uint64_t payload_bytes = 0;         // 有效载荷字节(Σ payload_len)
  std::uint64_t reserved_bytes = 0;        // 已发布载荷的实际保留容量(Σ capacity)
  std::uint64_t peak_transient_bytes = 0;  // 提交期新旧载荷共存峰值(仅契约/统计构建维护,正式构建恒 0)
};

class CompressedState {
 public:
  CompressedState() = default;
  // 单分片(R=1)语义:全部块初始驻留本进程。
  explicit CompressedState(StateLayout layout, std::uint64_t storage_set = 0);
  // 分布式分片(初始轮转:初始持有 id ≡ shard_rank (mod shard_size))。
  CompressedState(StateLayout layout, int shard_rank, int shard_size,
                  std::uint64_t storage_set = 0);
  // 显式初始分布注入:placement 决定初始持有枚举。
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

  // 初始轮转分布(仅初始化枚举与 R 语义;不参与执行期路由)。
  const BlockPlacement& placement() const noexcept { return placement_; }

  // 本状态的存储集合身份(0 = 空门面)。
  std::uint64_t storage_set() const noexcept { return set_; }

  // Decode each component, then multiply by this whole-state FP32 gain and
  // round to FP32 before exposing amplitudes. The stage-norm research path
  // also applies it once per materialized group before subsequent gates.
  // This global metadata is independent of every block's codec; it must never
  // be applied independently as a different normalization for each block.
  float reconstruction_gain() const noexcept { return reconstruction_gain_; }
  void set_reconstruction_gain(float gain);
  std::uint64_t state_metadata_bytes() const noexcept {
    return reconstruction_gain_ == 1.0f ? 0 : sizeof(float);
  }

  // ---- 持有集合 ----
  std::uint64_t held_count() const noexcept;
  bool is_held(BlockId id) const noexcept;
  // 读本地持有的块;未持有抛 std::invalid_argument。
  const compression::CompressedBlock& read_held(BlockId id) const;
  // 升序遍历本地持有块:fn(BlockId, const CompressedBlock&)。
  void for_each_held(
      const std::function<void(BlockId, const compression::CompressedBlock&)>& fn) const;

  // ---- 发布/撤销(不变量见文件头) ----
  // 发布/替换:安装新块(整块所有权转移);替换时旧块析构自动释放旧
  // 载荷租约。载荷须来自持久化完成的输出。
  void publish(compression::CompressedBlock&& block);
  // 撤销本地记录并释放载荷租约;未持有抛 std::invalid_argument。
  void retract(BlockId id);

  // 初始持有枚举(流式初始化用):本 rank 初始应持有的块数/第 k 个 id。
  std::uint64_t initial_block_count() const noexcept;
  BlockId initial_block_id(std::uint64_t k) const;

  // 宿主侧取回(Device 驻留块先降级 D→H;逻辑内容不变)。
  const std::byte* host_materialize(BlockId id) const;

  // 记录当前组待提交新载荷字节数(峰值统计;仅契约/统计构建)。
  void note_transient(std::uint64_t pending_bytes);

  StorageStats storage_statistics() const;

 private:
  StateLayout layout_;
  int shard_rank_ = 0;
  BlockPlacement placement_;
  std::uint64_t set_ = 0;  // MemoryManager 存储集合身份
  float reconstruction_gain_ = 1.0f;
};

}  // namespace compqsim
