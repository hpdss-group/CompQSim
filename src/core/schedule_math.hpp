// 调度纯算术:executor 分配策略与组号映射(无状态、无 MPI、无设备依赖,
// runtime 调度与 backend 执行上下文共同使用,故置于 core 层)。
//
// executor 只决定计算位置(StageDistribution::holder 回答持有位置,两者
// 可指向同一 rank 但语义不得合并);StageSchedule 是组→执行位置、访问序、
// 质量切片与持有量的唯一描述。普通调度 executor=(group+shift)%R、访问序
// 物理序;配对调度去掉 pivot 位得连续 pair_index,executor=(pair+shift)%R,
// 访问序按每 R 个配对分块(先代表组、后配对组),使代表组与配对组同卡且
// 同一 rank 上代表紧跟其配对(快照生命周期)。shift 仅来自测试注入的
// ExecutorPolicy(生产恒 0),不改变残差类与切片公式。
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace compqsim {

// executor 分配策略。kRoundRobin = group mod R(默认);
// kRoundRobinShifted = (group + 1) mod R —— 测试专用:同为窗口内排列,
// 用于证明计算结果与调度公式解耦(经 detail::simulate_spmd 显式参数
// 注入,无进程级全局状态)。
enum class ExecutorPolicy : std::uint8_t {
  kRoundRobin = 0,
  kRoundRobinShifted,
};

// MPI-free cluster node topology shared between communication/session initialization,
// runtime StageSchedule / WindowDriver, and cost estimation.
struct ClusterTopology {
  int ranks = 1;
  int node_count = 1;
  std::vector<int> node_offsets;  // size == node_count + 1: [0, L_0, ..., ranks]
  std::vector<int> slot_to_rank;  // canonical slot (sorted by node, then rank) -> MPI rank
  std::vector<int> rank_to_slot;  // MPI rank -> canonical slot

  bool valid() const noexcept {
    if (ranks < 1 || node_count < 1 ||
        node_offsets.size() != static_cast<std::size_t>(node_count + 1) ||
        node_offsets.front() != 0 || node_offsets.back() != ranks ||
        slot_to_rank.size() != static_cast<std::size_t>(ranks) ||
        rank_to_slot.size() != static_cast<std::size_t>(ranks)) {
      return false;
    }
    for (int u = 0; u < node_count; ++u) {
      if (node_offsets[static_cast<std::size_t>(u) + 1] <=
          node_offsets[static_cast<std::size_t>(u)]) {
        return false;
      }
    }
    for (int s = 0; s < ranks; ++s) {
      const int r = slot_to_rank[static_cast<std::size_t>(s)];
      if (r < 0 || r >= ranks || rank_to_slot[static_cast<std::size_t>(r)] != s) {
        return false;
      }
    }
    return true;
  }

  bool multi_node() const noexcept { return valid() && node_count > 1 && ranks > 1; }

  int local_size(int node) const noexcept {
    return node_offsets[static_cast<std::size_t>(node) + 1] -
           node_offsets[static_cast<std::size_t>(node)];
  }

  bool homogeneous() const noexcept {
    if (!valid()) return false;
    const int expected = local_size(0);
    for (int u = 1; u < node_count; ++u) {
      if (local_size(u) != expected) return false;
    }
    return true;
  }

  int node_of_slot(int slot) const noexcept {
    const auto it =
        std::upper_bound(node_offsets.begin() + 1, node_offsets.end(), slot);
    return static_cast<int>(it - node_offsets.begin()) - 1;
  }

  int node_of_rank(int rank) const noexcept {
    return node_of_slot(rank_to_slot[static_cast<std::size_t>(rank)]);
  }

  static ClusterTopology single_node(int rank_count) {
    if (rank_count < 1)
      throw std::invalid_argument("compqsim: ClusterTopology: rank_count < 1");
    ClusterTopology topo;
    topo.ranks = rank_count;
    topo.node_count = 1;
    topo.node_offsets = {0, rank_count};
    topo.slot_to_rank.resize(static_cast<std::size_t>(rank_count));
    topo.rank_to_slot.resize(static_cast<std::size_t>(rank_count));
    for (int r = 0; r < rank_count; ++r) {
      topo.slot_to_rank[static_cast<std::size_t>(r)] = r;
      topo.rank_to_slot[static_cast<std::size_t>(r)] = r;
    }
    return topo;
  }

  static ClusterTopology from_rank_nodes(const std::vector<int>& rank_to_node) {
    if (rank_to_node.empty())
      throw std::invalid_argument("compqsim: ClusterTopology: empty rank_to_node");
    const int ranks = static_cast<int>(rank_to_node.size());
    std::vector<int> unique_nodes = rank_to_node;
    std::sort(unique_nodes.begin(), unique_nodes.end());
    unique_nodes.erase(std::unique(unique_nodes.begin(), unique_nodes.end()),
                       unique_nodes.end());
    const int node_count = static_cast<int>(unique_nodes.size());
    std::vector<std::vector<int>> members(static_cast<std::size_t>(node_count));
    for (int r = 0; r < ranks; ++r) {
      const int u = static_cast<int>(
          std::lower_bound(unique_nodes.begin(), unique_nodes.end(),
                           rank_to_node[static_cast<std::size_t>(r)]) -
          unique_nodes.begin());
      members[static_cast<std::size_t>(u)].push_back(r);
    }
    ClusterTopology topo;
    topo.ranks = ranks;
    topo.node_count = node_count;
    topo.node_offsets.assign(static_cast<std::size_t>(node_count + 1), 0);
    topo.slot_to_rank.reserve(static_cast<std::size_t>(ranks));
    topo.rank_to_slot.assign(static_cast<std::size_t>(ranks), 0);
    int offset = 0;
    for (int u = 0; u < node_count; ++u) {
      for (int r : members[static_cast<std::size_t>(u)]) {
        const int slot = static_cast<int>(topo.slot_to_rank.size());
        topo.slot_to_rank.push_back(r);
        topo.rank_to_slot[static_cast<std::size_t>(r)] = slot;
        ++offset;
      }
      topo.node_offsets[static_cast<std::size_t>(u) + 1] = offset;
    }
    return topo;
  }
};

// Guard against sparse-prefix skew on |0...0>: only enable contiguous-by-node
// hierarchical placement once the top m = ceil(log2(node_count)) bits of outer_mask
// have already been touched by prior_inner_mask so all M nodes hold active blocks.
enum class PlacementMode : std::uint8_t {
  kFlat = 0,
  kNodeContiguous = 1,
  kRankContiguous = 2,
};

inline bool top_bits_covered(std::uint64_t outer_mask, std::uint64_t prior_inner_mask,
                             unsigned count) noexcept {
  if (count == 0) return false;
  std::uint64_t top_bits = 0;
  unsigned found = 0;
  for (int bit = 63; bit >= 0 && found < count; --bit) {
    const std::uint64_t b = std::uint64_t{1} << static_cast<unsigned>(bit);
    if (outer_mask & b) {
      top_bits |= b;
      ++found;
    }
  }
  if (found < count) return false;
  return (top_bits & prior_inner_mask) == top_bits;
}

namespace detail {

inline constexpr bool is_power_of_two_u32(unsigned v) noexcept {
  return v != 0 && (v & (v - 1)) == 0;
}

inline constexpr unsigned floor_log2_u32(unsigned v) noexcept {
  unsigned k = 0;
  while (v > 1) {
    v >>= 1;
    ++k;
  }
  return k;
}

inline constexpr unsigned ceil_log2_u32(unsigned v) noexcept {
  unsigned k = 0;
  for (unsigned n = v > 1 ? v - 1 : 0; n > 0; n >>= 1) ++k;
  return k;
}

}  // namespace detail

inline unsigned ceil_log2_int(int count) noexcept {
  return count > 1 ? detail::ceil_log2_u32(static_cast<unsigned>(count)) : 0;
}

inline PlacementMode select_stage_placement(std::uint64_t outer_mask,
                                            std::uint64_t prior_inner_mask,
                                            int ranks,
                                            const ClusterTopology* topology) noexcept {
  if (ranks <= 1) return PlacementMode::kFlat;
  const unsigned r_bits = ceil_log2_int(ranks);
  if (top_bits_covered(outer_mask, prior_inner_mask, r_bits)) {
    return PlacementMode::kRankContiguous;
  }
  if (topology && topology->multi_node()) {
    const unsigned m_bits = ceil_log2_int(topology->node_count);
    if (top_bits_covered(outer_mask, prior_inner_mask, m_bits)) {
      return PlacementMode::kNodeContiguous;
    }
  }
  return PlacementMode::kFlat;
}

// 一阶段的组调度描述(按值持有):普通或配对,由
// pauli_orbit::decide_stage_schedule 依据 mask 与资格式一次性确定。
// 布局放置只由 placement 一项表示(无派生布尔并行状态)。
struct StageSchedule {
  std::uint64_t group_count = 0;
  std::uint64_t group_xor = 0;
  std::uint64_t pivot = 0;  // group_xor 最高置位值;无配对时 0
  int ranks = 0;
  int shift = 0;
  bool pair = false;
  std::shared_ptr<const ClusterTopology> topology;
  PlacementMode placement = PlacementMode::kFlat;
  // Stable physical-bit placement: coordinate bit position pos (LSB = 0) is
  // sourced from base bit placement_bits[pos]. Count 0 means canonical
  // (identity). Unit coordinate bits never exceed the qubit count (<= 63),
  // so a fixed array keeps StageSchedule copyable without heap allocation.
  std::array<std::uint8_t, 64> placement_bits{};
  std::uint8_t placement_bit_count = 0;

  bool valid() const noexcept { return ranks >= 1 && group_count >= 1; }

  std::uint64_t pairs() const noexcept { return group_count / 2; }

  std::uint64_t unit_count() const noexcept { return pair ? pairs() : group_count; }

  // Apply / invert the stable physical-bit permutation on a unit coordinate
  // (canonical group or pair_index base).
  std::uint64_t placed_unit(std::uint64_t canonical) const noexcept {
    if (placement_bit_count == 0) return canonical;
    std::uint64_t out = 0;
    for (std::size_t pos = 0; pos < placement_bit_count; ++pos) {
      if ((canonical >> placement_bits[pos]) & 1u) out |= std::uint64_t{1} << pos;
    }
    return out;
  }

  std::uint64_t canonical_unit(std::uint64_t placed) const noexcept {
    if (placement_bit_count == 0) return placed;
    std::uint64_t out = 0;
    for (std::size_t pos = 0; pos < placement_bit_count; ++pos) {
      if ((placed >> pos) & 1u) out |= std::uint64_t{1} << placement_bits[pos];
    }
    return out;
  }

  PlacementMode effective_placement() const noexcept {
    if (ranks <= 1 || unit_count() < static_cast<std::uint64_t>(ranks)) {
      return PlacementMode::kFlat;
    }
    if (placement == PlacementMode::kRankContiguous) {
      return PlacementMode::kRankContiguous;
    }
    if (placement == PlacementMode::kNodeContiguous &&
        topology && topology->multi_node() && topology->ranks == ranks) {
      return PlacementMode::kNodeContiguous;
    }
    return PlacementMode::kFlat;
  }

  bool is_hierarchical() const noexcept {
    return effective_placement() != PlacementMode::kFlat;
  }

  bool use_topology_slots() const noexcept {
    return is_hierarchical() && topology && topology->valid() && topology->ranks == ranks;
  }

  int canonical_slot(int rank) const noexcept {
    if (ranks < 1 || rank < 0 || rank >= ranks) return 0;
    const auto r = static_cast<std::uint64_t>(ranks);
    const std::uint64_t s =
        use_topology_slots()
            ? static_cast<std::uint64_t>(topology->rank_to_slot[static_cast<std::size_t>(rank)])
            : static_cast<std::uint64_t>(rank);
    return static_cast<int>((s + r - static_cast<std::uint64_t>(shift) % r) % r);
  }

  std::uint64_t node_unit_begin(int node, std::uint64_t q,
                                std::uint64_t rem) const noexcept {
    const auto p = static_cast<std::uint64_t>(
        topology->node_offsets[static_cast<std::size_t>(node)]);
    return p * q + std::min<std::uint64_t>(p, rem);
  }

  std::uint64_t unit_at_placed(std::uint64_t unit_visit) const noexcept {
    const auto mode = effective_placement();
    if (mode == PlacementMode::kFlat) return unit_visit;
    const auto n = unit_count();
    const auto r = static_cast<std::uint64_t>(ranks);
    const auto q = n / r;
    const auto rem = n % r;
    const auto t = unit_visit / r;
    const auto s = unit_visit % r;
    if (mode == PlacementMode::kRankContiguous) {
      const auto b_s = s * q + std::min<std::uint64_t>(s, rem);
      return b_s + t;
    }
    const int u = topology->node_of_slot(static_cast<int>(s));
    const auto p_u = static_cast<std::uint64_t>(
        topology->node_offsets[static_cast<std::size_t>(u)]);
    const auto l_u = static_cast<std::uint64_t>(topology->local_size(u));
    const auto l = s - p_u;
    const auto b_u = node_unit_begin(u, q, rem);
    return b_u + t * l_u + l;
  }

  std::uint64_t unit_visit_of_placed(std::uint64_t placed) const noexcept {
    const auto mode = effective_placement();
    if (mode == PlacementMode::kFlat) return placed;
    const auto n = unit_count();
    const auto r = static_cast<std::uint64_t>(ranks);
    const auto q = n / r;
    const auto rem = n % r;
    if (mode == PlacementMode::kRankContiguous) {
      const auto split = rem * (q + 1);
      if (placed < split) {
        const auto s = placed / (q + 1);
        const auto t = placed % (q + 1);
        return t * r + s;
      }
      const auto off = placed - split;
      const auto s = rem + off / q;
      const auto t = off % q;
      return t * r + s;
    }
    int lo = 0;
    int hi = topology->node_count;
    while (lo + 1 < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (node_unit_begin(mid, q, rem) <= placed) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int u = lo;
    const auto b_u = node_unit_begin(u, q, rem);
    const auto off = placed - b_u;
    const auto l_u = static_cast<std::uint64_t>(topology->local_size(u));
    const auto t = off / l_u;
    const auto l = off % l_u;
    const auto s =
        static_cast<std::uint64_t>(topology->node_offsets[static_cast<std::size_t>(u)]) + l;
    return t * r + s;
  }

  std::uint64_t unit_at(std::uint64_t unit_visit) const noexcept {
    return canonical_unit(unit_at_placed(unit_visit));
  }

  std::uint64_t unit_visit_of(std::uint64_t unit) const noexcept {
    return unit_visit_of_placed(placed_unit(unit));
  }

  // 去掉 pivot 位:低位不变、高位右移一位。配对组先规范化到代表组
  // (mate 的低位被 group_xor 低位翻转,直接去位会错位),普通调度恒等。
  std::uint64_t pair_index(std::uint64_t group) const noexcept {
    if (!pivot) return group;
    const std::uint64_t canon = is_mate(group) ? (group ^ group_xor) : group;
    const auto below = pivot - 1;
    return (canon & below) | ((canon & ~(pivot | below)) >> 1);
  }

  bool is_mate(std::uint64_t group) const noexcept {
    return pair && pivot && (group & pivot);
  }

  std::uint64_t rep_group(std::uint64_t pair_idx) const noexcept {
    if (!pivot) return pair_idx;
    const auto below = pivot - 1;
    return (pair_idx & below) | ((pair_idx & ~below) << 1);
  }

  int executor(std::uint64_t group) const noexcept {
    const std::uint64_t base = pair ? pair_index(group) : group;
    const std::uint64_t placed = placed_unit(base);
    const auto r = static_cast<std::uint64_t>(ranks);
    if (!is_hierarchical()) {
      return static_cast<int>((placed + static_cast<std::uint64_t>(shift)) % r);
    }
    const auto s = unit_visit_of_placed(placed) % r;
    const auto shifted = (s + static_cast<std::uint64_t>(shift)) % r;
    return use_topology_slots()
               ? topology->slot_to_rank[static_cast<std::size_t>(shifted)]
               : static_cast<int>(shifted);
  }

  // 访问序第 visit 个物理组。配对:chunk=[cR,(c+1)R) 的代表依次、配对依次。
  std::uint64_t group_at(std::uint64_t visit) const {
    if (visit >= group_count)
      throw std::out_of_range("compqsim: stage schedule visit is outside the stage");
    if (!pair) return unit_at(visit);
    const auto chunk_pairs = static_cast<std::uint64_t>(ranks);
    const auto npairs = pairs();
    const auto chunk = visit / (2 * chunk_pairs);
    const auto offset = visit - 2 * chunk * chunk_pairs;
    const auto len = std::min(chunk_pairs, npairs - chunk * chunk_pairs);
    const auto unit_visit =
        chunk * chunk_pairs + (offset < len ? offset : offset - len);
    const auto pair_idx = unit_at(unit_visit);
    const auto rep = rep_group(pair_idx);
    return offset < len ? rep : (rep ^ group_xor);
  }

  // group_at 的 O(1) 逆映射:物理组号 → 访问序位置。
  std::uint64_t visit_index(std::uint64_t group) const {
    if (group >= group_count)
      throw std::out_of_range("compqsim: stage schedule group is outside the stage");
    if (!pair) return unit_visit_of(group);
    const auto chunk_pairs = static_cast<std::uint64_t>(ranks);
    const auto npairs = pairs();
    const auto unit_visit = unit_visit_of(pair_index(group));
    const auto chunk = unit_visit / chunk_pairs;
    const auto len = std::min(chunk_pairs, npairs - chunk * chunk_pairs);
    const auto pos = unit_visit - chunk * chunk_pairs;
    return 2 * chunk * chunk_pairs + pos + (is_mate(group) ? len : 0);
  }

  // 自 cursor 起至当前阶段(代表/配对)边界的剩余组数。
  std::uint64_t phase_remaining(std::uint64_t cursor) const noexcept {
    if (cursor >= group_count) return 0;
    if (!pair) return group_count - cursor;
    const auto chunk_pairs = static_cast<std::uint64_t>(ranks);
    const auto npairs = pairs();
    const auto chunk = cursor / (2 * chunk_pairs);
    const auto offset = cursor - 2 * chunk * chunk_pairs;
    const auto len = std::min(chunk_pairs, npairs - chunk * chunk_pairs);
    return offset < len ? (len - offset) : (2 * len - offset);
  }

  std::uint64_t candidate_count(std::uint64_t cursor) const noexcept {
    return std::min<std::uint64_t>(static_cast<std::uint64_t>(ranks),
                                   phase_remaining(cursor));
  }

  // 本 rank 持有组数(非块数)。
  std::uint64_t held_groups(int rank) const noexcept {
    if (rank < 0 || rank >= ranks) return 0;
    const auto r = static_cast<std::uint64_t>(ranks);
    const auto residue = static_cast<std::uint64_t>(canonical_slot(rank));
    if (!pair) {
      return group_count / r + (residue < group_count % r ? 1 : 0);
    }
    const auto npairs = pairs();
    return 2 * (npairs / r + (residue < npairs % r ? 1 : 0));
  }

  // 所有 rank 持有组数的上界:普通调度为 ceil(group_count / R);
  // 配对调度为 2 * ceil(pairs / R)(与 held_groups(rank) 上界一致)。
  std::uint64_t max_held_groups() const noexcept {
    if (ranks < 1 || group_count == 0) return 0;
    const auto r = static_cast<std::uint64_t>(ranks);
    if (!pair) return (group_count + r - 1) / r;
    const auto npairs = pairs();
    return 2 * ((npairs + r - 1) / r);
  }

  // 本 rank 的先行组序号(质量切片下标基数):普通为同残差类先行数=floor(g/R)
  // (与 shift 无关);配对为 2*(已完成先行 chunk 数)+phase。
  std::uint64_t local_ordinal(std::uint64_t group) const noexcept {
    const auto r = static_cast<std::uint64_t>(ranks);
    const auto base = pair ? pair_index(group) : group;
    const auto placed = placed_unit(base);
    if (!is_hierarchical()) {
      if (pair) {
        return 2 * (placed / r) + (is_mate(group) ? 1 : 0);
      }
      return placed / r;
    }
    const auto t = unit_visit_of_placed(placed) / r;
    return pair ? (2 * t + (is_mate(group) ? 1 : 0)) : t;
  }
};

inline StageSchedule ordinary_stage_schedule(std::uint64_t group_count, int ranks,
                                             ExecutorPolicy policy) noexcept {
  StageSchedule schedule;
  schedule.group_count = group_count;
  schedule.ranks = ranks;
  schedule.shift = policy == ExecutorPolicy::kRoundRobinShifted ? 1 : 0;
  return schedule;
}

}  // namespace compqsim
