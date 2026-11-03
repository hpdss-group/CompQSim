#include "runtime/window_driver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "compression/compensated_response.hpp"
#include "compression/compensated_sum.hpp"
#include "compression/dynamic_lambda.hpp"
#include "compression/invalid_recovery.hpp"
#include "compression/norm_gain.hpp"
#include "compression/terminal_gain_target.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"
#include "runtime/distribution.hpp"
#include "runtime/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_scheduler.hpp"

#ifndef COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN
#define COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN 0
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN
#define COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN 0
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE
#define COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE 0
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY
#define COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY 0
#endif

namespace compqsim {
namespace {

#if COMPQSIM_RESEARCH_FIDELITY_TERMINAL_H_CENTER
std::array<double, 2> modeled_overlap_interval(
    const compression::ErrorController& controller,
    const compression::StageQuality& quality) {
#if defined(COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM) && COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
  const double accumulated = std::hypot(controller.used_angle(), quality.alpha);
#else
  const double accumulated = controller.used_angle() + quality.alpha;
#endif
  const double angle = controller.budget_angle(accumulated);
  const double lower = quality.norm_interval ? quality.log_norm_lower : quality.log_norm;
  const double upper = quality.norm_interval ? quality.log_norm_upper : quality.log_norm;
  return {std::exp(controller.used_log_norm_lower() + lower) * std::pow(std::cos(angle), 2),
          std::exp(controller.used_log_norm_upper() + upper)};
}
#endif

[[noreturn]] void throw_protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

// 契约构建:窗口级期望集合核对 —— 与两构建一致的块数单计数互补,把
// "缺失/重复/意外块"具体化。期望集合来自调度快照 + 当前分布描述。
void verify_expected_block_set(const std::vector<compression::CompressedBlock>& blocks,
                               const std::set<BlockId>& expected, const char* stage) {
  std::set<BlockId> got;
  for (const auto& block : blocks) {
    if (!got.insert(block.id).second) {
      throw_protocol(std::string(stage) + ": duplicate block " + std::to_string(block.id));
    }
    if (expected.find(block.id) == expected.end()) {
      throw_protocol(std::string(stage) + ": unexpected block " + std::to_string(block.id));
    }
  }
  for (const BlockId id : expected) {
    if (got.find(id) == got.end()) {
      throw_protocol(std::string(stage) + ": missing block " + std::to_string(id));
    }
  }
}

// ---- 窗口输入流(③:源 = 当前分布描述,目的 = 组 executor)----

struct WindowFlow {
  std::uint64_t expected_arrivals = 0;  // executor 角色:线格式到达的输入块数
  std::vector<communication::OutboundBlocks> outbound;  // 旧持有者 → executor
  std::vector<BlockId> sent_ids;  // 我作为旧持有者发出的块(发送完成后撤销)
  std::set<BlockId> local_input_ids;  // 源与 executor 都是我(不经线格式)
};

// 输入交换的发送意图与流量对价(单计数):
//   到达核对以 expected_arrivals 与交换后块数一致为准;缺哪块由随后
//   按组绑定的按 id 查找指出。发送意图持有指向本地持有块的非拥有指针:
//   begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me) {
  WindowFlow flow;
  std::map<int, communication::OutboundBlocks> by_dst;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const int src = source.holder(id);
      if (src == me && executor == me) {
        flow.local_input_ids.insert(id);  // 全自发:引用本地记录
      } else if (src == me) {
        // 线格式从 Host 字节打包:Device 驻留块先降级(每块至多一次)。
        if (state.read_held(id).payload.tier == MemoryTier::kDevice) {
          state.host_materialize(id);
        }
        by_dst[executor].blocks.push_back(&state.read_held(id));
        flow.sent_ids.push_back(id);
      } else if (executor == me) {
        ++flow.expected_arrivals;  // 远端旧持有者发给我
      }
    }
  }
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    flow.outbound.push_back(std::move(out));
  }
  return flow;
}

// ---- 窗口准入(③口径:瞬态完整预约 + 执行后持久集中)----

// 每组瞬态对价:作为旧持有者的发送(实际载荷),作为 executor(至多一组)
// 的输入接收(上界)+ 输出暂存(capacity_bound,含 Raw 回退,不重复预约)。
// 线格式成帧(消息头摊销按每块最坏)与信封一并计入。
std::vector<std::uint64_t> transient_footprints(const BlockGroupIterator& it,
                                                const WindowSchedule& window,
                                                const StageDistribution& source,
                                                const CompressedState& state,
                                                std::uint64_t bpg,
                                                std::uint64_t capacity_bound, int me) {
  const std::uint64_t envelope = communication::kMessageHeaderSize +
                                 communication::kEnvelopePrefixSize + compression::kPlanarParamsBytes;
  std::vector<std::uint64_t> footprints;
  footprints.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    std::uint64_t bytes = 0;
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (source.holder(id) == me) {
        bytes += state.read_held(id).meta.payload_len + envelope;  // 发送(实际)
      }
      if (executor == me) {
        bytes += capacity_bound + envelope;  // 接收(上界)或输出暂存
        if (source.holder(id) != me) {
          bytes += capacity_bound + envelope;  // 远端输入的接收
        }
      }
    }
    footprints.push_back(bytes);
  }
  return footprints;
}

// 每组执行后持久增量(executor 发布 / 旧持有者撤销,均按 capacity_bound
// 上界估算;负值计入后续组的余量)。
std::vector<std::int64_t> persistent_deltas(const BlockGroupIterator& it,
                                            const WindowSchedule& window,
                                            const StageDistribution& source,
                                            const CompressedState& state,
                                            std::uint64_t bpg,
                                            std::uint64_t capacity_bound, int me,
                                            bool transactional) {
  capacity_bound = memory::MemoryManager::round_capacity(capacity_bound);
  std::vector<std::int64_t> deltas;
  deltas.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int executor = window.executor(g);
    std::int64_t delta = 0;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool mine_now = state.is_held(id);
      if (executor == me) {
        // 发布:新块按上界;替换按增量(旧容量可能更小)。
        const std::int64_t held_cap =
            mine_now && !transactional ? static_cast<std::int64_t>(state.read_held(id).payload.capacity)
                                      : 0;
        delta += static_cast<std::int64_t>(capacity_bound) - held_cap;
      } else if (!transactional && source.holder(id) == me) {
        // 撤销:发出的旧记录释放。
        delta -= static_cast<std::int64_t>(state.read_held(id).payload.capacity);
      }
    }
    deltas.push_back(delta);
  }
  return deltas;
}

// 持久集中可容纳性:after ≤ 设备余量 + Host 余量(设备先行、溢出 Host
// 的可完成路径;Host 预算 0 = 不限)。上界在准入时点一次确定。
bool persistent_admissible(const std::vector<std::int64_t>& deltas,
                           std::uint64_t current_reserved, std::uint64_t prefix_groups,
                           const Options& options, std::uint64_t host_only,
                           std::uint64_t pending_payload) {
  std::int64_t running = 0;
  for (std::size_t i = 0; i < prefix_groups; ++i) {
    running += deltas[i];
    if (running < 0) {
      running = 0;  // 撤销释放的容量即时可用
    }
  }
  (void)current_reserved;  // Existing allocations are already included in occupied bytes.
  const std::uint64_t after = static_cast<std::uint64_t>(running) + pending_payload;
  auto& manager = memory::MemoryManager::instance();
  std::uint64_t device_room = 0;
  if (manager.has_device_allocator(options.device_id)) {
    const std::uint64_t budget =
        manager.device_budget_bytes(options.device_id, options.device_memory_budget_mb);
    device_room = budget > manager.device_occupied_bytes(options.device_id)
                      ? budget - manager.device_occupied_bytes(options.device_id)
                      : 0;
  }
  std::uint64_t host_room = std::numeric_limits<std::uint64_t>::max();
  if (options.host_memory_budget_mb != 0) {
    const memory::Accounting host = manager.global_accounting(MemoryTier::kHost);
    const std::uint64_t used =
        host.reserved_in_use + host.reserved_idle_retained + manager.external_host_bytes() +
        manager.metadata_bytes();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    host_room = budget > used ? budget - used : 0;
  }
  if (host_only > host_room) return false;
  host_room -= host_only;
  const std::uint64_t total_room =
      device_room > std::numeric_limits<std::uint64_t>::max() - host_room
          ? std::numeric_limits<std::uint64_t>::max()
          : device_room + host_room;
  return after <= total_room;
}

// ---- 运行时观察点(仅测试/诊断消费;不进公开 API) ----
// COMPQSIM_RUNTIME_TRACE=<file>:事件行追加(每次事件独立 open+单次
// append write+close,行级原子;同一进程内的多个用例可各自启停 ——
// 不缓存 fd,避免先运行的无 trace 用例把 fd=-1 缓存给后续用例)。
// 未设置环境变量时仅一次 getenv 判断,其余零开销:
//   EXEC stage=<i> group=<g> rank=<r>      —— 本 rank 真实执行完成的组
//   ADMIT stage=<i> candidate=<c> admitted=<w> —— 窗口准入决策(仅 rank 0)
void trace_line(const char* line, std::size_t n) {
  const char* path = std::getenv("COMPQSIM_RUNTIME_TRACE");
  if (path == nullptr || *path == '\0') {
    return;
  }
  const int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd < 0) {
    return;
  }
  (void)::write(fd, line, n);
  (void)::close(fd);
}

void trace_exec(std::size_t stage_index, std::uint64_t group, int rank) {
  char buf[96];
  const int n = std::snprintf(buf, sizeof buf, "EXEC stage=%zu group=%llu rank=%d\n",
                              stage_index, static_cast<unsigned long long>(group), rank);
  if (n > 0) {
    trace_line(buf, static_cast<std::size_t>(n));
  }
}

void trace_admit(std::size_t stage_index, std::uint64_t candidate, std::uint64_t admitted) {
  char buf[112];
  const int n = std::snprintf(buf, sizeof buf,
                              "ADMIT stage=%zu candidate=%llu admitted=%llu\n", stage_index,
                              static_cast<unsigned long long>(candidate),
                              static_cast<unsigned long long>(admitted));
  if (n > 0) {
    trace_line(buf, static_cast<std::size_t>(n));
  }
}

// ---- 组计算与本地发布(③:executor 即新持有者)----

// 前瞻预取的在途交换(驱动内类型;交替推进用)。
// 组计算(executor 角色):输出即本 rank 的持久结果,首选设备驻留。
// ④:经 GroupOperation 推进式执行,与预取交换交替推进(当前 Group 的
// 设备工作期间推进下一窗口输入传输)。
std::vector<compression::CompressedBlock> compute_window_groups(
    const Stage& stage, std::size_t stage_index, const StagePreparation& prep,
    const BlockGroupIterator& it, const WindowSchedule& window, const Options& options,
    ExecutionContext& context, const std::map<BlockId, compression::CompressedBlock>& inputs,
    const CompressedState& state, std::uint64_t bpg, int me, RunStats& stats,
    communication::ExchangeOperation* prefetch_op) {
  std::uint64_t my_outputs = 0;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    if (window.executor(g) == me) {
      my_outputs += bpg;
    }
  }
  std::vector<compression::CompressedBlock> outputs;
  outputs.reserve(static_cast<std::size_t>(my_outputs));

  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    if (window.executor(g) != me) {
      continue;
    }
    std::vector<const compression::CompressedBlock*> group_inputs(
        static_cast<std::size_t>(bpg));
    // executor 即新持有者:全部输出首选设备驻留。
    std::vector<bool> device_outputs(static_cast<std::size_t>(bpg), true);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const auto found = inputs.find(id);
      const compression::CompressedBlock* src = nullptr;
      if (found != inputs.end()) {
        src = &found->second;  // 线格式到达的操作输入
      } else {
        src = &state.read_held(id);  // 自发输入:引用本地记录
      }
      group_inputs[static_cast<std::size_t>(r)] = src;
    }
    GroupOperation op(stage, prep, it, g, options, context, std::move(group_inputs),
                      std::move(device_outputs), state.reconstruction_gain());
    while (!op.advance()) {
      if (prefetch_op != nullptr) {
        prefetch_op->poll();  // 交替推进:计算推进间隙推进预取传输
        if constexpr (kProfiling) {
          stats.async_overlap_polls++;
        }
      }
    }
    for (auto& block : op.take_outputs()) {
      outputs.push_back(std::move(block));  // 容量已预留,指针稳定
    }
    trace_exec(stage_index, g, me);
    ++stats.attempted_groups;
    if constexpr (kProfiling) {
      stats.groups++;
      stats.blocks_materialized += bpg;
      stats.blocks_encoded += bpg;
    }
  }
  return outputs;
}

// executor 发布:容量/raw 长度为保留的轻量本地守卫(单比较);新旧载荷
// 共存峰值仅契约/统计构建维护(正式构建不执行 pending 累计)。
void publish_outputs(CompressedState& state, const Options& options,
                     std::vector<compression::CompressedBlock> outputs,
                     std::uint64_t block_bytes, std::uint64_t capacity_bound,
                     std::uint64_t* serialized_bytes = nullptr) {
  [[maybe_unused]] std::uint64_t pending_bytes = 0;
  for (auto& block : outputs) {
    if (block.meta.payload_len > capacity_bound) {
      throw_protocol("output block " + std::to_string(block.id) +
                     " payload exceeds capacity bound");
    }
    if (block.meta.codec == compression::kCodecRaw &&
        block.meta.payload_len != block_bytes) {
      throw_protocol("raw output block " + std::to_string(block.id) +
                     " payload length mismatch");
    }
    if constexpr (kContractChecks || kProfiling) {
      pending_bytes += block.meta.payload_len;
    }
    if (serialized_bytes)
      *serialized_bytes += communication::envelope_header_size(block.meta) +
                           std::uint64_t(block.meta.payload_len);
    state.publish(std::move(block));  // 发布:替换或安装当前记录
  }
  if constexpr (kContractChecks || kProfiling) {
    state.note_transient(pending_bytes);
  }
  // 提交点安全点:持久量复查(本 rank 持有量判定,失败归执行类 Abort)。
  check_host_budget(state, options, 0, 0);
}

// Stage 完成不变量(契约构建):本地集合 == 该 Stage 分布描述的期望集合。
void verify_stage_distribution(const BlockGroupIterator& it,
                               const StageDistribution& distribution,
                               const CompressedState& state, std::uint64_t bpg,
                               int me) {
  std::set<BlockId> expected;
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (distribution.holder(id) == me) {
        expected.insert(id);
      }
    }
  }
  std::set<BlockId> held;
  state.for_each_held([&held](BlockId id, const compression::CompressedBlock&) {
    held.insert(id);
  });
  if (held != expected) {
    // 数量一致但集合不符 = "重复一个、遗漏一个"级别的破坏:必须逐集合核对。
    std::string detail;
    for (const BlockId id : held) {
      if (expected.find(id) == expected.end()) {
        detail += " unexpected " + std::to_string(id);
      }
    }
    for (const BlockId id : expected) {
      if (held.find(id) == held.end()) {
        detail += " missing " + std::to_string(id);
      }
    }
    throw_protocol("stage distribution invariant violated:" + detail);
  }
}


// ---- Window admission: independent width and prefetch reductions ----

struct AdmitResult {
  std::uint64_t w = 0;        // 共同执行的窗口组数
  bool prefetch_ok = false;   // 下一窗口输入交换可随当前计算共存
};

// Width and prefetch feasibility are reduced independently. Coexistence includes
// the current window and the prospective next window's retained allocations.
AdmitResult admit_window(const BlockGroupIterator& it, std::uint64_t cursor,
                         const WindowScheduler& scheduler,
                         const StageDistribution& source, CompressedState& state,
                         const Options& options, std::uint64_t bpg,
                         std::uint64_t capacity_bound, std::uint64_t window_budget,
                         int me, std::uint64_t coexistence_bytes,
                         std::size_t stage_index, bool transactional,
                         std::uint64_t pending_payload = 0, std::uint64_t pending_meta = 0) {
  const std::uint64_t cand_size =
      scheduler.candidate_count(it.group_count() - cursor);
  const WindowSchedule candidate = scheduler.schedule(cursor, cand_size);
  const bool check_transient = window_budget != 0 || kContractChecks;
  const bool check_persistent =
      options.host_memory_budget_mb != 0 || kContractChecks;
  if (!check_transient && !check_persistent) {
    // 正式构建 + 无预算:计划确定性保证候选一致;预取恒可(分支恒一)。
    // 零集体(诊断通信不进正式路径)。
    return AdmitResult{cand_size, true};
  }
  std::uint64_t w = cand_size;
  if (check_transient) {
    const std::vector<std::uint64_t> footprints = transient_footprints(
        it, candidate, source, state, bpg, capacity_bound, me);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  if (check_persistent) {
    const std::vector<std::int64_t> deltas =
        persistent_deltas(it, candidate, source, state, bpg, capacity_bound, me, transactional);
    const std::uint64_t reserved_now = state.storage_statistics().reserved_bytes;
    std::uint64_t pw = w;
    while (pw > 0) {
      std::uint64_t host_only = pending_meta;
      const std::uint64_t envelope = communication::kMessageHeaderSize +
          communication::kEnvelopePrefixSize + compression::kPlanarParamsBytes;
      for (std::uint64_t g = candidate.first_group(); g < candidate.first_group() + pw; ++g) {
        for (std::uint64_t r = 0; r < bpg; ++r) {
          const auto id = it.block_id(g, r);
          const int executor = candidate.executor(g);
          if (executor == me && (transactional || !state.is_held(id)))
            host_only += sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*);
          if (source.holder(id) == me && executor != me) {
            const auto& block = state.read_held(id);
            if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
              host_only += memory::MemoryManager::round_capacity(block.meta.payload_len);
            host_only += block.meta.payload_len + envelope; // Outgoing frame.
          } else if (source.holder(id) != me && executor == me) {
            // Incoming frame and decoded payload coexist until complete().
            host_only += capacity_bound + envelope +
                         memory::MemoryManager::round_capacity(capacity_bound) +
                         sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
          }
        }
      }
      // A publish-order vector may grow with existing entries retained during
      // reallocation. Account its full prospective capacity as Host-only scratch.
      host_only += 2 * (state.held_count() + bpg * pw) * sizeof(BlockId);
      if (persistent_admissible(deltas, reserved_now, pw, options, host_only, pending_payload)) break;
      --pw;
    }
    w = std::min(w, pw);
  }
  // Width uses MIN and prefetch uses AND; packed lexicographic MIN is not
  // a component-wise reduction. Include current and next transient allocations.
  const auto next_footprints = transient_footprints(
      it, candidate.prefix(w), source, state, bpg, capacity_bound, me);
  const auto next_bytes = std::accumulate(next_footprints.begin(), next_footprints.end(),
                                         std::uint64_t{0});
  const bool pf = window_budget == 0 ||
      (coexistence_bytes <= window_budget && next_bytes <= window_budget - coexistence_bytes);
  const auto decided_w = communication::allreduce_min_u64(w);
  const bool decided_pf = communication::allreduce_and(pf);
  if (me == 0) trace_admit(stage_index, cand_size, decided_w);
  return AdmitResult{decided_w, decided_pf};
}

template <bool Stable = false>
compression::StageQuality reduce_quality(const std::vector<compression::BlockQuality>& blocks, std::uint64_t expected_blocks) {
  double sums[9]{};
  compression::CompensatedSum local_moments[5];
  sums[6] = double(blocks.size());
  for (const auto& b : blocks) {
    if constexpr (Stable) {
      local_moments[0].add(b.moments.n);
      local_moments[1].add(b.moments.o);
      local_moments[2].add(b.moments.d_re);
      local_moments[3].add(b.moments.d_im);
      local_moments[4].add(b.moments.e);
    } else {
      sums[0] += b.moments.n;
      sums[1] += b.moments.o;
      sums[2] += b.moments.d_re;
      sums[3] += b.moments.d_im;
      sums[4] += b.moments.e;
    }
    sums[5] += double(b.moments.nonfinite != 0);
    sums[7] += double(b.response_scalars);
    sums[8] += double(b.response_scalars_known);
  }
  if constexpr (Stable) {
    for (std::size_t i = 0; i < 5; ++i) sums[i] = local_moments[i].value();
  }
  communication::allreduce_sum_f64_span(sums, 9);
  if (sums[6] != double(expected_blocks)) throw_protocol("incomplete stage quality summaries");
  const std::complex<double> projection = sums[0] > 0
      ? std::complex<double>(sums[2], sums[3]) / sums[0] : std::complex<double>{};
  double residual = 0.0;
  if constexpr (Stable) {
    compression::CompensatedSum local_residual;
    for (const auto& b : blocks) local_residual.add(compression::corrected_residual(b, projection));
    residual = local_residual.value();
  } else {
    for (const auto& b : blocks) residual += compression::corrected_residual(b, projection);
  }
  residual = communication::allreduce_sum_f64(residual);
  compression::QualityMoments moments;
  moments.n = sums[0]; moments.o = sums[1];
  moments.d_re = sums[2]; moments.d_im = sums[3]; moments.e = sums[4];
  moments.nonfinite = sums[5] != 0;
  auto quality = compression::finish_quality(moments, residual);
  quality.response_scalars = std::uint64_t(sums[7]);
  quality.response_scalars_known = sums[8] == double(expected_blocks);
  return quality;
}

bool root_decision(bool local_accepted, int rank) {
  std::vector<std::byte> message;
  if (rank == 0) message.push_back(local_accepted ? std::byte{1} : std::byte{0});
  communication::broadcast_bytes(message, 0);
  if (message.size() != 1) throw_protocol("invalid compression decision");
  return message[0] == std::byte{1};
}

void predict_next_proposal(compression::ErrorController& controller,
                           const compression::StageQuality& quality,
                           const compression::TrialProposal& accepted,
                           const Options& options, int rank,
                           compression::DynamicLambda* dynamic,
                           bool normalize_response) {
  if (options.fidelity_predictor == FidelityPredictor::kBaseline ||
      controller.complete() || accepted.exact) return;
  double factor = controller.proposal().factor;
  const bool absolute = options.fidelity_proposal == FidelityProposal::kAbsolute;
  if (rank == 0) {
    double predicted = controller.predict_next_factor(
        quality, accepted, absolute,
        options.fidelity_predictor == FidelityPredictor::kCalibrated);
    if (dynamic) predicted = dynamic->propose(accepted.factor, predicted,
        normalize_response ? std::pow(std::sin(quality.alpha), 2)
                           : quality.moments.e / quality.moments.n,
        normalize_response ? 0.0 : quality.log_norm);
    const double relative = controller.proposal().tau * predicted;
    const double epsilon = options.fidelity_abs_error_bound * (predicted / 1.5);
    const bool supported_abs = !absolute ||
        (std::isfinite(epsilon) && epsilon >= std::numeric_limits<float>::min() &&
         epsilon <= double(std::numeric_limits<float>::max()) / 2.0);
    if (predicted > 0.0 && std::isfinite(predicted) && relative > 0.0 &&
        std::isfinite(relative) && supported_abs) factor = predicted;
  }
  std::vector<std::byte> message(sizeof(factor));
  if (rank == 0) std::memcpy(message.data(), &factor, sizeof(factor));
  communication::broadcast_bytes(message, 0);
  if (message.size() != sizeof(factor)) throw_protocol("invalid predicted compression factor");
  std::memcpy(&factor, message.data(), sizeof(factor));
  controller.set_trial_factor(factor);
}

void predict_next_response(compression::ErrorController& controller,
                           const compression::StageQuality& raw,
                           const compression::CompensatedResponse& compensated,
                           const compression::TrialProposal& accepted,
                           const Options& options, int rank,
                           compression::DynamicLambda* raw_dynamic,
                           compression::DynamicLambda* compensated_dynamic,
                           bool dual, bool& next_compensated,
                           CompressionTrialStats& trial,
                           double response_participation, double next_participation_upper) {
  next_compensated = false;
  if (options.fidelity_predictor == FidelityPredictor::kBaseline ||
      controller.complete() || accepted.exact) return;
  // Rank zero publishes both the physical factor and the response that was
  // used to choose it. A projective forecast must never silently become raw.
  std::array<double, 8> values{controller.proposal().factor, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (rank == 0) {
    // The next stage has not run its block scans. Use the full scalar extent
    // as an explicit forecast bound, never the last stage count as new data.
    const double response_scale = response_participation > 0
        ? std::sqrt(next_participation_upper / response_participation) : 1.0;
    if (response_participation == 0) {
      if (raw_dynamic) raw_dynamic->clear_response();
      if (compensated_dynamic) compensated_dynamic->clear_response();
    }
    double raw_factor = controller.predict_next_factor(raw, accepted, true,
        options.fidelity_predictor == FidelityPredictor::kCalibrated, response_scale);
    if (raw_dynamic) raw_factor = raw_dynamic->propose(accepted.factor, raw_factor,
        raw.moments.e / raw.moments.n, raw.log_norm, response_participation);
    raw_factor = compression::supported_absolute_response_factor(
        raw_factor, controller.proposal().tau, options.fidelity_abs_error_bound);
    double compensated_factor = 0.0;
    if (compensated.valid) {
      if (dual) compensated_factor = controller.predict_compensated_factor(
          compensated.quality, accepted, compensated.gain.alpha_roundoff, response_scale);
      if (compensated_factor > 0.0 && compensated_dynamic) {
        compensated_factor = compensated_dynamic->propose(accepted.factor,
            compensated_factor, compensated.energy, 0.0, response_participation);
      } else if (compensated_dynamic) {
        // Keep an independent response anchor even when this stage chooses raw.
        // This is not another proposal or a synthetic norm observation.
        compensated_dynamic->propose(accepted.factor, accepted.factor,
                                     compensated.energy, 0.0, response_participation);
      }
      compensated_factor = compression::supported_absolute_response_factor(
          compensated_factor, controller.proposal().tau, options.fidelity_abs_error_bound);
    }
    const auto choice = compression::select_response_factor(
        raw_factor, compensated_factor, values[0]);
    values = {choice.factor, raw_factor, compensated_factor, choice.compensated ? 1.0 : 0.0,
              0.0, 0.0,
              raw_dynamic ? raw_dynamic->proposal_lambda : 0.0,
              compensated_dynamic ? compensated_dynamic->proposal_lambda : 0.0};
  }
  std::vector<std::byte> message(sizeof(values));
  if (rank == 0) std::memcpy(message.data(), values.data(), sizeof(values));
  communication::broadcast_bytes(message, 0);
  if (message.size() != sizeof(values)) throw_protocol("invalid compensated response proposal");
  std::memcpy(values.data(), message.data(), sizeof(values));
  controller.set_trial_factor(values[0]);
  trial.raw_next_factor = values[1];
  trial.compensated_next_factor = values[2];
  trial.raw_low_response_probe = values[4] != 0.0;
  trial.compensated_low_response_probe = values[5] != 0.0;
  trial.raw_next_lambda = values[6];
  trial.compensated_next_lambda = values[7];
  next_compensated = values[3] != 0.0;
  trial.next_proposal_compensated = next_compensated;
}

void verify_shared_controller(const compression::ErrorController& controller, int rank) {
#if COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN
  std::array<double, 5> values{controller.used_angle(), controller.used_log_norm(),
                              controller.complete() ? 0.0 : controller.proposal().factor,
                              controller.used_log_norm_lower(), controller.used_log_norm_upper()};
#else
  std::array<double, 3> values{controller.used_angle(), controller.used_log_norm(),
                              controller.complete() ? 0.0 : controller.proposal().factor};
#endif
  std::vector<std::byte> message(sizeof(values));
  if (rank == 0) std::memcpy(message.data(), values.data(), sizeof(values));
  communication::broadcast_bytes(message, 0);
  if (message.size() != sizeof(values) ||
      std::memcmp(message.data(), values.data(), sizeof(values)) != 0)
    throw_protocol("compression controller ledger differs from root");
}

}  // namespace

StageDistribution execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                                      const Options& options, ExecutionContext& context,
                                      communication::BlockExchange& exchange,
                                      const WindowScheduler& scheduler) {
  validate_plan_for_execute(plan, state.layout(), options);

  [[maybe_unused]] const auto t0 = profile_now();
  const std::uint32_t b = plan.layout.block_qubits;
  const int R = state.shard_size();
  const int me = state.shard_rank();
  // scheduler 的 rank 域必须与状态分片一致(装配层保证;调度与分布描述
  // 共用 executor 公式,此处核对域大小)。
  if (scheduler.rank_count() != R) {
    throw std::invalid_argument("compqsim: execute_distributed: scheduler rank count (" +
                                std::to_string(scheduler.rank_count()) +
                                ") != state shard size (" + std::to_string(R) + ")");
  }
  const std::uint64_t block_bytes = plan.layout.block_bytes();
  const std::uint64_t capacity_bound =
      std::max(compression::max_encoded_bytes(options.codec, b), block_bytes);
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0
          ? 0
          : options.window_host_budget_mb << 20;
  RunStats& stats = context.stats();
  const std::size_t stage_storage_begin = stats.stage_storage.size();

  // 当前分布:初始轮转;每 Stage 完成后演化为该 Stage 的 executor 分布。
  // Stage 内组不相交 ⇒ 窗口 N+1 的输入源仍是上一 Stage 的分布(未被本
  // Stage 更早窗口触碰),源推导因此静态可靠。
  StageDistribution current = StageDistribution::initial(plan.layout, R);

  const bool controlled = options.codec != compression::kCodecRaw &&
      options.error_control != ErrorControl::kAbsolute;
  const bool stage_norm_supported = COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN != 0 &&
      controlled && options.error_control == ErrorControl::kFidelity &&
      options.codec == compression::kCodecPFPLRaw &&
      options.fidelity_proposal == FidelityProposal::kAbsolute &&
      options.fidelity_search == FidelitySearch::kBaseline &&
      (options.fidelity_layout == FidelityLayout::kInterleaved ||
       (COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN &&
        options.fidelity_layout == FidelityLayout::kPlanar));
  const bool stage_norm_always = stage_norm_supported &&
      COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN == 2;
  compression::ErrorController controller(
      options.error_control == ErrorControl::kRms ? compression::ControlMode::kRms
          : compression::ControlMode::kFidelityModel,
      options.rms_tolerance, options.fidelity_target, plan.stages.size(),
      options.fidelity_search == FidelitySearch::kGentle ||
          options.fidelity_search == FidelitySearch::kCombined, stage_norm_always);

  compression::DynamicLambda dynamic_state;
  dynamic_state.projective_response = stage_norm_always;
  compression::DynamicLambda compensated_dynamic_state;
  compensated_dynamic_state.projective_response = true;
  const bool compensated_response_enabled =
      COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE != 0 &&
      COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN == 1 && stage_norm_supported &&
      (controller.angle_usage_ratio() == .98 ||
       (!COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM && controller.angle_usage_ratio() == 1.0));
  const bool dual_response = compensated_response_enabled &&
      COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE == 2;
  const bool participation_model_enabled = compensated_response_enabled &&
      options.pfpl_dither &&
      (options.pfpl_dither_preserve_zero || options.pfpl_dither_zero_threshold >= 0.0);
  const double full_stage_scalars = 2.0 * double(plan.layout.num_blocks()) *
      double(plan.layout.block_amplitudes());
  const bool invalid_recovery_enabled = compensated_response_enabled &&
      COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY;
  compression::InvalidCandidateRecovery invalid_recovery;
  bool next_response_compensated = false;
  compression::DynamicLambda* dynamic = nullptr;
#if defined(COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA) && COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA
  if (controlled && options.error_control == ErrorControl::kFidelity &&
      options.fidelity_proposal == FidelityProposal::kAbsolute &&
      options.fidelity_predictor == FidelityPredictor::kCalibrated &&
      options.fidelity_search == FidelitySearch::kBaseline) dynamic = &dynamic_state;
#endif

  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    invalid_recovery.begin_stage();
    bool proposed_compensated = next_response_compensated;
    bool force_compensated = false;
    next_response_compensated = false;
    if (state.reconstruction_gain() != 1.0f && !stage_norm_supported) {
      throw std::logic_error("compqsim: a terminal reconstruction gain cannot feed another stage");
    }
    const float input_reconstruction_gain = state.reconstruction_gain();
    const Stage& stage = plan.stages[si];
    const StagePreparation prep = prepare_stage(stage, b);
    BlockGroupIterator it(plan.layout, stage.inner);
    const std::uint64_t bpg = it.blocks_per_group();
    const std::uint64_t group_count = it.group_count();
    // 有效工作集范围 = 当前 Stage 的组规模(Gate/Scale/扫描按此作用)。
    context.set_valid_range(bpg << b);

    bool accepted_stage = false;
    double accepted_max_bound = 0.0;
    std::uint64_t accepted_storage_bytes = 0;
    // Search only the final stage: earlier states and the ordinary first
    // accepted candidate remain intact. Explicit memory budgets conservatively
    // disable the optional third coexisting state in this experimental path.
    const bool search_final = controlled && si + 1 == plan.stages.size() &&
        (options.fidelity_search == FidelitySearch::kFinalSearch ||
         options.fidelity_search == FidelitySearch::kCombined) &&
        options.host_memory_budget_mb == 0 && options.device_memory_budget_mb == 0 &&
        options.window_host_budget_mb == 0;
    // The experimental probe reuses the ordinary calibrated and rescue path.
    // Cap the additional incumbent and restrict this trial to single rank n28.
    const bool probe_tail = controlled && si + 1 == plan.stages.size() &&
        R == 1 && stage_norm_supported && compensated_response_enabled &&
        options.fidelity_search == FidelitySearch::kBaseline &&
        options.host_memory_budget_mb == 0 && options.device_memory_budget_mb == 0 &&
        options.window_host_budget_mb == 0;
    std::unique_ptr<CompressedState> best;
    compression::StageQuality best_quality;
    double best_factor = 0.0, best_bound = 0.0, base_factor = 0.0;
    std::uint64_t best_bytes = 0;
    std::size_t best_trial = 0;
    unsigned search_probe = 0;
    // In ABS mode the factor is proportional to the physical epsilon.
    // A previous real rejection bounds this optional local exploration only.
    double rejected_tail_factor = 0.0;
    while (!accepted_stage) {
    const auto attempt_start = std::chrono::steady_clock::now();
    std::uint64_t local_attempt_storage_bytes = 0;
    compression::TrialProposal proposal;
    double absolute_bound = 0.0;
    std::unique_ptr<CompressedState> candidate;
    if (controlled) {
      proposal = controller.proposal();
      candidate = std::make_unique<CompressedState>(plan.layout, me, R,
                                                    communication::allocate_run_id());
      std::string trial_resource_error;
      try {
        const StageDistribution proposed_distribution(plan.layout, stage.inner, R, scheduler.policy());
        const bool absolute = options.fidelity_proposal == FidelityProposal::kAbsolute;
        if (absolute && !proposal.exact)
          absolute_bound = options.fidelity_abs_error_bound * (proposal.factor / 1.5);
        if (options.pfpl_dither) context.configure_dither_trial(si, proposal.attempt);
        context.configure_trial(absolute ? absolute_bound : .99 * proposal.factor * proposal.tau,
                                proposal.exact,
                                proposed_distribution.held_count(me));
      } catch (const std::exception& error) {
        trial_resource_error = error.what();
      }
      if (!communication::allreduce_and(trial_resource_error.empty())) {
        throw UniformConfigError("stage quality reservation failed: " +
            (trial_resource_error.empty() ? std::string("peer rank resource limit") : trial_resource_error));
      }
    }
    CompressedState& destination = controlled ? *candidate : state;
    const auto native_before = stats.native_compress_calls;
    const auto dither_before = stats.dither;
    const auto native_planes_before = stats.native_planes;
    const auto logical_groups_before = stats.groups;
    const auto comp_before = stats.codec_compress_ms;
    const auto validation_before = stats.codec_validation_ms;
    std::uint64_t cursor = 0;
    // ④有界前瞻:至多一个计算 Group(GroupOperation,推进式)与一个已
    // 准入的下一窗口输入交换(预取)在途。三分支:可容纳 → 提交预取;
    // 暂不可容纳(当前窗口占用) → 完成当前窗口,下一循环重新准入;
    // 静止点单组仍不可容纳 → 协调拒绝(安全点:当前交换已完成、计算
    // 未开始、无在途请求)。所有 rank 按共同窗口序调用集体(打包 MIN
    // 保证分支一致)。
    struct Prefetch {
      bool active = false;                 // 下一窗口已准入且交换已提交
      WindowSchedule window;               // 下一窗口(已缩)
      WindowFlow flow;                     // 其输入流(计数/撤销信息)
      communication::ExchangeOperation op; // 在途交换(可能为空对象)
    } prefetch;

    auto admit_or_throw = [&](std::uint64_t at_cursor) -> WindowSchedule {
      const AdmitResult res =
          admit_window(it, at_cursor, scheduler, current, state, options, bpg,
                       capacity_bound, window_budget, me, 0, si, controlled);
      if (res.w == 0) {
        throw UniformConfigError(
            "window admission: a single group is inadmissible (transient/persistent "
            "demand exceeds every completable path)");
      }
      const std::uint64_t cand_size =
          scheduler.candidate_count(group_count - at_cursor);
      return scheduler.schedule(at_cursor, cand_size).prefix(res.w);
    };

    while (cursor < group_count) {
      // ---- 准入 + 输入交换(预取命中或现在提交)----
      WindowSchedule window;
      WindowFlow flow;
      communication::ExchangeOperation input_op;
      if (prefetch.active) {
        window = prefetch.window;  // 上一轮已准入并提交的下一窗口
        flow = std::move(prefetch.flow);
        input_op = std::move(prefetch.op);
        prefetch.active = false;
      } else {
        window = admit_or_throw(cursor);
        flow = plan_input_flow(it, window, current, state, bpg, me);
        input_op = exchange.begin(std::move(flow.outbound));
      }
      std::vector<compression::CompressedBlock> arrived = input_op.complete();
      if (static_cast<std::uint64_t>(arrived.size()) != flow.expected_arrivals) {
        throw_protocol("input exchange: arrived " + std::to_string(arrived.size()) +
                       " blocks, expected " + std::to_string(flow.expected_arrivals) +
                       " for rank " + std::to_string(me) + "'s groups");
      }
      if constexpr (kContractChecks) {
        // 期望集合:executor==me 的组的块 id 去掉自发输入。
        std::set<BlockId> expected_arrival_ids;
        for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
          if (window.executor(g) == me) {
            for (std::uint64_t r = 0; r < bpg; ++r) {
              const BlockId id = it.block_id(g, r);
              if (flow.local_input_ids.find(id) == flow.local_input_ids.end()) {
                expected_arrival_ids.insert(id);
              }
            }
          }
        }
        verify_expected_block_set(arrived, expected_arrival_ids, "input exchange");
      }
      std::map<BlockId, compression::CompressedBlock> inputs;
      for (auto& block : arrived) {
        inputs.emplace(block.id, std::move(block));
      }

      // ---- ④:下一窗口三分支(先于计算 —— 集体与提交在计算推进间隙
      // 发出,交换由此与当前计算重叠)。----
      const std::uint64_t next_cursor = window.end_group();
      if (next_cursor < group_count) {
        const auto footprints = transient_footprints(
            it, window, current, state, bpg, capacity_bound, me);
        const auto coexistence = std::accumulate(footprints.begin(), footprints.end(),
                                                 std::uint64_t{0});
        std::uint64_t pending_blocks = 0;
        for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g)
          if (window.executor(g) == me) pending_blocks += bpg;
        const std::uint64_t pending_payload = pending_blocks *
            memory::MemoryManager::round_capacity(capacity_bound);
        const std::uint64_t pending_meta = pending_blocks *
            (sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*));
        const AdmitResult next_res =
            admit_window(it, next_cursor, scheduler, current, state, options, bpg,
                         capacity_bound, window_budget, me, coexistence, si, controlled,
                         pending_payload, pending_meta);
        if (next_res.w != 0 && next_res.prefetch_ok) {
          // 分支一(可容纳):提交下一窗口输入交换(与当前计算共存)。
          const std::uint64_t cand_next =
              scheduler.candidate_count(group_count - next_cursor);
          prefetch.window =
              scheduler.schedule(next_cursor, cand_next).prefix(next_res.w);
          prefetch.flow =
              plan_input_flow(it, prefetch.window, current, state, bpg, me);
          prefetch.op = exchange.begin(std::move(prefetch.flow.outbound));
          prefetch.active = true;
        }
        // 分支二(暂不可容纳):不预取,下一循环在窗口完成后重新准入。
      }

      // ---- 组计算(推进式;与预取交换交替推进)→ 本地发布 ----
      std::vector<compression::CompressedBlock> outputs = compute_window_groups(
          stage, si, prep, it, window, options, context, inputs, state, bpg, me, stats,
          prefetch.active ? &prefetch.op : nullptr);
      publish_outputs(destination, options, std::move(outputs), block_bytes, capacity_bound,
                      controlled ? nullptr : &local_attempt_storage_bytes);
      // 撤销:我发出的旧记录(发送已完成 = 最后一次使用)。
      if (!controlled) {
        for (const BlockId id : flow.sent_ids) state.retract(id);
      }
      if constexpr (kProfiling) {
        stats.host_peak_transient_bytes = state.storage_statistics().peak_transient_bytes;
      }

      cursor = window.end_group();
    }

    StageDistribution next_distribution(plan.layout, stage.inner, R, scheduler.policy());
    if constexpr (kContractChecks) {
      verify_stage_distribution(it, next_distribution, destination, bpg, me);
    }
    if (controlled) {
      context.synchronize();
      auto quality_blocks = context.take_trial_quality();
      auto& manager = memory::MemoryManager::instance();
      const std::string quality_key = "trial-quality:" + std::to_string(candidate->storage_set());
      manager.note_external_host_usage(quality_key, quality_blocks.capacity() * sizeof(compression::BlockQuality));
      const auto raw_quality = reduce_quality(quality_blocks, plan.layout.num_blocks());
      const double response_participation = participation_model_enabled &&
          raw_quality.response_scalars_known ? double(raw_quality.response_scalars) : -1.0;
      auto quality = raw_quality;
      auto rejection_quality = raw_quality;
      compression::NormGainQuality norm_gain;
      compression::CompensatedResponse compensated;
      bool norm_gain_active = false;
      const bool raw_accepted = controller.accepts(raw_quality);
      bool locally_accepted = raw_accepted;
      bool corrected_accepted = false;
      bool invalid_compensation_raw_fallback = false;
      const bool response_proposal_compensated = compensated_response_enabled &&
          !proposal.exact && (proposed_compensated || force_compensated);
      const double prior_angle = controller.used_angle();
      const double prior_log_norm = controller.used_log_norm();
      if (compensated_response_enabled && !proposal.exact) {
        const auto amplitudes = plan.layout.num_blocks() * plan.layout.block_amplitudes();
        compensated = compression::make_compensated_response(raw_quality, amplitudes);
        // The ordinary global summaries and prior controller state are common to
        // all ranks, so they agree on the two additional reductions.
        if (probe_tail && raw_quality.valid && !compensated.valid &&
            (response_proposal_compensated || !raw_accepted)) {
          const auto stable_quality = reduce_quality<true>(quality_blocks, plan.layout.num_blocks());
          const auto stable = compression::make_compensated_response(stable_quality, amplitudes);
          if (stable.valid && controller.accepts(stable.quality)) {
            compensated = stable;
          }
        }
      }
      std::vector<compression::BlockQuality>().swap(quality_blocks);
      manager.note_external_host_usage(quality_key, 0);
      if (compensated_response_enabled && !proposal.exact) {
        if (compensated.valid) {
          norm_gain = compensated.gain;
          corrected_accepted = controller.accepts(compensated.quality);
          if (response_proposal_compensated || (!raw_accepted && corrected_accepted)) {
            norm_gain_active = true;
            locally_accepted = corrected_accepted;
            quality = compensated.quality;
            rejection_quality = compensated.quality;
            candidate->set_reconstruction_gain(norm_gain.gain);
          }
        } else if (response_proposal_compensated) {
          // An invalid gain cannot turn a projective proposal into a raw one.
          // Tighten and eventually take the existing exact fallback instead.
          if (invalid_recovery_enabled && compression::can_use_raw_after_invalid_compensation(
                  raw_quality, compensated, response_proposal_compensated)) {
            // Explicitly select the independently measured raw response. Its
            // own acceptance or overshoot model decides the next action.
            invalid_compensation_raw_fallback = true;
            locally_accepted = raw_accepted;
          } else {
            locally_accepted = false;
            quality.valid = rejection_quality.valid = false;
          }
        }
      } else {
#if COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN
      if (stage_norm_supported && !proposal.exact &&
          (stage_norm_always || !locally_accepted)) {
        norm_gain = compression::make_norm_gain_quality(
            raw_quality, plan.layout.num_blocks() * plan.layout.block_amplitudes());
        if (norm_gain.valid) {
          auto corrected = norm_gain.nominal;
          corrected.alpha = std::min(std::acos(0.0), corrected.alpha + norm_gain.alpha_roundoff);
          corrected.norm_interval = true;
          corrected.log_norm_lower = norm_gain.log_norm_lower;
          corrected.log_norm_upper = norm_gain.log_norm_upper;
          const bool corrected_accepted = controller.accepts(corrected);
          if (stage_norm_always || corrected_accepted) {
            norm_gain_active = true;
            locally_accepted = corrected_accepted;
            quality = corrected;
            rejection_quality = corrected;
            candidate->set_reconstruction_gain(norm_gain.gain);
          }
        } else if (stage_norm_always && locally_accepted) {
          throw std::runtime_error("compqsim: normalized candidate lacks valid gain bounds");
        }
      }
#endif
      }
      // Preserve the frozen terminal-only path for builds/policies that do not
      // enable intermediate compensation.
#if defined(COMPQSIM_RESEARCH_FIDELITY_TERMINAL_NORM_GAIN) && COMPQSIM_RESEARCH_FIDELITY_TERMINAL_NORM_GAIN && COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN == 0
      // Rescue only a rejected final candidate. A candidate that already
      // passes keeps its original represented state and incurs no gain work.
      if (!locally_accepted && si + 1 == plan.stages.size() && !proposal.exact &&
          options.error_control == ErrorControl::kFidelity &&
          options.codec == compression::kCodecPFPLRaw &&
          options.fidelity_proposal == FidelityProposal::kAbsolute &&
          options.fidelity_search == FidelitySearch::kBaseline &&
          options.fidelity_layout == FidelityLayout::kInterleaved) {
        norm_gain = compression::make_norm_gain_quality(
            raw_quality, plan.layout.num_blocks() * plan.layout.block_amplitudes());
        if (norm_gain.valid) {
          auto corrected = norm_gain.nominal;
          corrected.alpha = std::min(std::acos(0.0), corrected.alpha + norm_gain.alpha_roundoff);
          auto lower = corrected, upper = corrected;
          lower.log_norm = norm_gain.log_norm_lower;
          upper.log_norm = norm_gain.log_norm_upper;
          const bool lower_accepted = controller.accepts(lower);
          const bool upper_accepted = controller.accepts(upper);
          if (lower_accepted && upper_accepted) {
            norm_gain_active = true;
            locally_accepted = true;
            quality = corrected;
            candidate->set_reconstruction_gain(norm_gain.gain);
          }
          // An unsuccessful rescue leaves raw quality, gain and rejection
          // behavior unchanged, so it cannot alter the existing retry path.
        }
      }
#endif
      bool terminal_h_centered = false;
      float terminal_h_original_gain = norm_gain.gain;
      double terminal_h_model_before = 0.0, terminal_h_model_after = 0.0;
#if COMPQSIM_RESEARCH_FIDELITY_TERMINAL_H_CENTER
      // Re-target only an already feasible final packet which already carries
      // a gain. No codec call, proposal, prefix, payload or future trajectory is
      // changed. This remains a raw-H proposal under the configured angular model.
      if (si + 1 == plan.stages.size() && !proposal.exact && locally_accepted &&
          norm_gain_active && norm_gain.valid &&
          options.error_control == ErrorControl::kFidelity) {
        const auto before = modeled_overlap_interval(controller, quality);
        const auto target = compression::terminal_gain_target(norm_gain.gain, before[0], before[1]);
        if (target.available && target.gain != norm_gain.gain) {
          const auto proposed = compression::make_norm_gain_quality_for_gain(raw_quality,
              plan.layout.num_blocks() * plan.layout.block_amplitudes(), target.gain);
          if (proposed.valid) {
            auto corrected = proposed.nominal;
            corrected.alpha = std::min(std::acos(0.0), corrected.alpha + proposed.alpha_roundoff);
            corrected.norm_interval = true;
            corrected.log_norm_lower = proposed.log_norm_lower;
            corrected.log_norm_upper = proposed.log_norm_upper;
            const auto after = modeled_overlap_interval(controller, corrected);
            const double previous_min = std::min(before[0], 2.0 - before[1]);
            const double proposed_min = std::min(after[0], 2.0 - after[1]);
            if (controller.accepts(corrected) && proposed_min > previous_min) {
              terminal_h_centered = true;
              terminal_h_model_before = previous_min; terminal_h_model_after = proposed_min;
              norm_gain = proposed; quality = corrected;
              candidate->set_reconstruction_gain(proposed.gain);
            }
          }
        }
      }
#endif
      const auto invalid_reason = invalid_recovery_enabled && !proposal.exact
          ? compression::invalid_quality_reason(raw_quality, response_proposal_compensated,
                                                compensated.valid)
          : compression::InvalidQualityReason::kNone;
      if (invalid_reason == compression::InvalidQualityReason::kInputNorm)
        throw_protocol("invalid input norm cannot be repaired by an ABS retry");
      const bool invalid_retry_needed = invalid_recovery_enabled &&
          invalid_reason != compression::InvalidQualityReason::kNone && !invalid_compensation_raw_fallback;
      if (invalid_recovery_enabled && !invalid_retry_needed &&
          !proposal.exact && quality.valid)
        invalid_recovery.observe_valid(absolute_bound);
      const bool accepted = root_decision(locally_accepted, me);
      CompressionTrialStats trial;
      trial.stage = si; trial.attempt = proposal.attempt;
      trial.response_scalars = raw_quality.response_scalars;
      trial.response_scalars_known = raw_quality.response_scalars_known;
      trial.response_participation_active = participation_model_enabled;
      trial.next_participation_upper = participation_model_enabled && si + 1 < plan.stages.size()
          ? full_stage_scalars : 0.0;
      trial.feasible = accepted; trial.exact = proposal.exact;
      trial.search_probe = search_probe;
      trial.tau = proposal.tau; trial.factor = proposal.factor;
      trial.absolute_bound = absolute_bound;
      trial.relative_l2 = quality.relative_l2;
      trial.angle = quality.alpha; trial.log_norm = quality.log_norm;
      trial.unscaled_angle = raw_quality.alpha;
      trial.unscaled_log_norm = raw_quality.log_norm;
      trial.unscaled_relative_l2 = raw_quality.relative_l2;
      trial.terminal_norm_gain_active = norm_gain_active;
      trial.norm_gain_active = norm_gain_active;
      trial.terminal_h_centered = terminal_h_centered;
      trial.terminal_h_original_gain = terminal_h_original_gain;
      trial.terminal_h_model_min_before = terminal_h_model_before;
      trial.terminal_h_model_min_after = terminal_h_model_after;
      trial.input_reconstruction_gain = input_reconstruction_gain;
      trial.reconstruction_gain = candidate->reconstruction_gain();
      trial.compensated_response_active = compensated_response_enabled;
      trial.invalid_recovery_active = invalid_recovery_enabled;
      trial.invalid_quality_reason = static_cast<unsigned>(invalid_reason);
      trial.invalid_compensation_raw_fallback = invalid_compensation_raw_fallback;
      trial.proposal_compensated = response_proposal_compensated;
      trial.forced_compensated = compensated_response_enabled && force_compensated && !proposal.exact;
      trial.compensated_quality_valid = compensated.valid;
      if (compensated.valid) {
        trial.compensated_angle = compensated.quality.alpha;
        trial.compensated_log_norm_lower = compensated.quality.log_norm_lower;
        trial.compensated_log_norm_upper = compensated.quality.log_norm_upper;
        trial.compensated_angle_roundoff = compensated.gain.alpha_roundoff;
        trial.compensated_gain = compensated.gain.gain;
      }
      if (norm_gain_active) {
        trial.norm_gain_alpha_roundoff = norm_gain.alpha_roundoff;
        trial.norm_gain_log_norm_lower = norm_gain.log_norm_lower;
        trial.norm_gain_log_norm_upper = norm_gain.log_norm_upper;
        trial.norm_gain_relative_l2_upper = norm_gain.relative_l2_upper;
      }
      if (dynamic && me == 0) {
        double lower_slack = 0.0, upper_slack = 0.0;
#if COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK
        // Before commit/reject: measure prediction surprise against the actual
        // room left by the previously accepted state at this stage's boundary.
        lower_slack = controller.used_log_norm_lower() +
            2.0 * std::log(std::cos(controller.budget_angle(controller.used_angle()))) - std::log1p(-proposal.delta);
        upper_slack = std::log1p(proposal.delta) - controller.used_log_norm_upper();
#endif
        compression::DynamicLambdaTrace trace;
        if (compensated_response_enabled && proposal.exact) {
          dynamic->clear_response();
          compensated_dynamic_state.clear_response();
          trace = dynamic->observe(proposal.factor, 0.0, 0.0, true,
              lower_slack, upper_slack, si + 2 >= plan.stages.size());
        } else if (compensated_response_enabled) {
          const auto raw_trace = invalid_recovery_enabled && !raw_quality.valid
              ? dynamic->invalidate_response() : dynamic->observe(proposal.factor,
              raw_quality.moments.e / raw_quality.moments.n, raw_quality.log_norm,
              raw_accepted, lower_slack, upper_slack, si + 2 >= plan.stages.size(),
              response_participation);
          const auto compensated_trace = invalid_recovery_enabled && !compensated.valid
              ? compensated_dynamic_state.invalidate_response() : compensated_dynamic_state.observe(proposal.factor,
              compensated.valid ? compensated.energy : 0.0, 0.0,
              compensated.valid && corrected_accepted,
              lower_slack, upper_slack, si + 2 >= plan.stages.size(), response_participation);
          trial.raw_lambda_recalibrated = raw_trace.recalibration_completed;
          trial.compensated_lambda_recalibrated = compensated_trace.recalibration_completed;
          trial.dynamic_response_compensated = !proposal.exact && !invalid_compensation_raw_fallback &&
              (response_proposal_compensated || norm_gain_active ||
               (!raw_accepted && compensated.valid));
          trace = trial.dynamic_response_compensated ? compensated_trace : raw_trace;
        } else {
          const auto& observed = stage_norm_supported && norm_gain_active ? quality : raw_quality;
          trace = dynamic->observe(proposal.factor,
              stage_norm_always ? std::pow(std::sin(quality.alpha), 2)
                                : observed.moments.e / observed.moments.n,
              stage_norm_always ? 0.0 : observed.log_norm, accepted,
              lower_slack, upper_slack, si + 2 >= plan.stages.size());
        }
        trial.dynamic_lambda_active = true;
        trial.dynamic_model_valid = trace.model_valid;
        trial.dynamic_budget_feedback_active = trace.budget_feedback_active;
        trial.dynamic_first_growth = trace.first_growth;
        trial.dynamic_first_growth_capped = trace.first_growth_capped;
        trial.dynamic_update_reason = trace.reason;
        trial.dynamic_a=trace.a; trial.dynamic_p=trace.p;
        trial.dynamic_lambda_proposal=trace.lambda_proposal;
        trial.dynamic_lambda_before=trace.lambda_before;trial.dynamic_lambda_after=trace.lambda_after;
        trial.dynamic_predicted_energy=trace.predicted_energy;
        trial.dynamic_predicted_log_norm=trace.predicted_log_norm;
        trial.dynamic_observed_energy=trace.observed_energy;trial.dynamic_mismatch=trace.mismatch;
        trial.dynamic_energy_log_error=trace.energy_log_error;
        trial.dynamic_norm_budget_error=trace.norm_budget_error;
        trial.dynamic_lower_slack=trace.lower_slack;
        trial.dynamic_upper_slack=trace.upper_slack;
        trial.dynamic_participation_ratio=trace.participation_ratio;
      }
      trial.raw_bytes = plan.layout.num_blocks() * block_bytes;
      std::uint64_t local_bytes = 0;
      double local_max_bound = 0.0;
      candidate->for_each_held([&](BlockId, const compression::CompressedBlock& block) {
        local_bytes += communication::envelope_header_size(block.meta) + block.meta.payload_len;
        if (const auto* planes = std::get_if<compression::PlanarParams>(&block.meta.params))
          for (const auto& plane : planes->planes)
            local_max_bound = std::max(local_max_bound, plane.error_bound);
        if (const auto* stream = std::get_if<compression::HipSZParams>(&block.meta.params))
          local_max_bound = std::max(local_max_bound, stream->error_bound);
        if (const auto* stream = std::get_if<compression::InterleavedParams>(&block.meta.params))
          local_max_bound = std::max(local_max_bound, stream->error_bound);
      });
      std::uint64_t counts[13] = {local_bytes, stats.native_compress_calls - native_before,
          stats.native_planes - native_planes_before,
          stats.dither.ptd1_calls - dither_before.ptd1_calls,
          stats.dither.ptd2_calls - dither_before.ptd2_calls,
          stats.dither.scalar_count - dither_before.scalar_count,
          stats.dither.zero_count - dither_before.zero_count,
          stats.dither.negative_zero_count - dither_before.negative_zero_count};
      for (unsigned b = 0; b < 5; ++b)
        counts[8 + b] = stats.dither.zero_ratio_histogram[b] - dither_before.zero_ratio_histogram[b];
      communication::allreduce_sum_u64_span(counts, 13);
      // The reconstruction gain belongs to the complete state, so count its
      // metadata once after summing block storage across ranks.
      trial.state_metadata_bytes = candidate->state_metadata_bytes();
      trial.stored_bytes = counts[0] + trial.state_metadata_bytes;
      trial.native_compress_calls = counts[1];
      trial.native_planes = counts[2];
      trial.dither.ptd1_calls = counts[3]; trial.dither.ptd2_calls = counts[4];
      trial.dither.scalar_count = counts[5]; trial.dither.zero_count = counts[6];
      trial.dither.negative_zero_count = counts[7];
      for (unsigned b = 0; b < 5; ++b) trial.dither.zero_ratio_histogram[b] = counts[8 + b];
      double times[4] = {std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - attempt_start).count(),
          stats.codec_compress_ms - comp_before, stats.codec_validation_ms - validation_before,
          local_max_bound};
      communication::allreduce_max_f64_span(times, 4);
      trial.wall_ms = times[0]; trial.compression_ms = times[1]; trial.validation_ms = times[2];
      if (probe_tail && search_probe == 0 && !accepted && !proposal.exact &&
          proposal.factor > 0.0 && std::isfinite(proposal.factor) &&
          (rejected_tail_factor == 0.0 || proposal.factor < rejected_tail_factor))
        rejected_tail_factor = proposal.factor;
      const double probe_angle = controller.budget_angle(controller.used_angle() + quality.alpha);
      const double probe_log_lower = controller.used_log_norm_lower() +
          (quality.norm_interval ? quality.log_norm_lower : quality.log_norm);
      const double probe_log_upper = controller.used_log_norm_upper() +
          (quality.norm_interval ? quality.log_norm_upper : quality.log_norm);
      const double probe_lower = probe_tail ? std::exp(probe_log_lower) * std::pow(std::cos(probe_angle), 2) : 0.0;
      const double probe_upper = probe_tail ? std::exp(probe_log_upper) : 0.0;
      const bool room_for_probe = accepted && trial.raw_bytes == (1ULL << 31) &&
          trial.stored_bytes >= .005 * trial.raw_bytes && trial.stored_bytes <= (768ULL << 20) &&
          std::min(probe_lower, 2.0 - probe_upper) >= options.fidelity_target + 2e-5;
      const bool searching = !proposal.exact &&
          ((search_final && (best || (accepted && trial.stored_bytes >= .005 * trial.raw_bytes))) ||
           (probe_tail && (best || room_for_probe)));
      bool continue_search = false;
      if (searching) {
        // Feasibility and packet selection are separate. Never debit the ledger
        // for an unselected probe, and never replay from a lossy candidate.
        if (probe_tail) {
          trial.cumulative_log_norm_lower = probe_log_lower;
          trial.cumulative_log_norm_upper = probe_log_upper;
          trial.certificate_lower = probe_lower;
          trial.certificate_upper = probe_upper;
        } else {
#if defined(COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM) && COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
          // Match the experimental ledger in probe diagnostics; this value is
          // an empirical model score, not a certified lower fidelity bound.
          const double trial_angle = std::hypot(controller.used_angle(), quality.alpha);
#else
          const double trial_angle = controller.used_angle() + quality.alpha;
#endif
          trial.certificate_lower = std::exp(controller.used_log_norm() + quality.log_norm) *
              std::pow(std::cos(controller.budget_angle(trial_angle)), 2);
          trial.certificate_upper = std::exp(controller.used_log_norm() + quality.log_norm);
        }
        if (accepted && (!best || trial.stored_bytes < best_bytes)) {
          if (!best) base_factor = proposal.factor;
          best = std::move(candidate);
          best_quality = quality;
          best_factor = proposal.factor;
          best_bound = times[3];
          best_bytes = trial.stored_bytes;
          best_trial = stats.compression_trials.size();
        }
        stats.compression_trials.push_back(trial);
        double next_factor = base_factor *
            (probe_tail ? 1.18 : (search_probe == 0 ? 2.0 : (accepted ? 3.0 : 1.5)));
        if (probe_tail && rejected_tail_factor > 0.0 && next_factor >= rejected_tail_factor) {
          // Preserve the 1.18x proposal while it stays below a rejection.
          // Otherwise stay within the measured bracket without testing its
          // failed endpoint. No monotonicity assumption enters acceptance.
          next_factor = rejected_tail_factor > base_factor
              ? std::min(next_factor, base_factor + .5 * (rejected_tail_factor - base_factor))
              : base_factor;
        }
        const bool finite_absolute = options.fidelity_proposal != FidelityProposal::kAbsolute ||
            std::isfinite(options.fidelity_abs_error_bound * (next_factor / 1.5));
        continue_search = root_decision(search_probe < (probe_tail ? 1u : 2u) &&
            best_bytes >= .005 * trial.raw_bytes && std::isfinite(next_factor) &&
            next_factor > (probe_tail ? base_factor : 0.0) && finite_absolute, me);
        if (continue_search) {
          ++search_probe;
          controller.set_trial_factor(next_factor);
          stats.groups = logical_groups_before;
        } else {
          controller.set_trial_factor(best_factor);
          // Commit exactly one already-validated candidate, possibly an earlier
          // record. Preserve chronological probe records for auditability.
          std::swap(state, *best);
          current = std::move(next_distribution);
          controller.commit(best_quality);
          communication::session_barrier();
          stats.compression_trials[best_trial].accepted = true;
          accepted_stage = true;
          accepted_max_bound = best_bound;
          accepted_storage_bytes = best_bytes;
          best.reset();
        }
      } else if (accepted) {
        // All native, persist and exchange work is drained. Old source survives
        // the common commit fence and is destroyed only after every rank swaps.
        std::swap(state, *candidate);
        current = std::move(next_distribution);
        controller.commit(quality);
        if (invalid_recovery_enabled) invalid_recovery.accepted(absolute_bound, proposal.exact);
        if (compensated_response_enabled) {
          predict_next_response(controller, raw_quality, compensated, proposal, options, me,
              dynamic, dynamic ? &compensated_dynamic_state : nullptr,
              dual_response, next_response_compensated, trial,
              response_participation, full_stage_scalars);
        } else {
          predict_next_proposal(controller, quality, proposal, options, me, dynamic, stage_norm_always);
        }
        communication::session_barrier();
        accepted_stage = true;
        accepted_max_bound = times[3];
        accepted_storage_bytes = trial.stored_bytes;
        trial.accepted = true;
      } else {
        stats.groups = logical_groups_before;
        if (compensated_response_enabled) {
          if (invalid_compensation_raw_fallback) {
            proposed_compensated = false;
            force_compensated = false;
          }
          bool compensated_retry = false;
          const bool can_retry_compensated = !proposal.exact && compensated.valid &&
              !corrected_accepted && (!raw_accepted || response_proposal_compensated);
          if (can_retry_compensated && me == 0)
            compensated_retry = controller.reject_compensated(
                compensated.quality, compensated.gain.alpha_roundoff);
          compensated_retry = root_decision(compensated_retry, me);
          if (compensated_retry && me != 0 && !controller.reject_compensated(
                  compensated.quality, compensated.gain.alpha_roundoff))
            throw_protocol("compensated rejection differs between ranks");
          if (!compensated_retry) controller.reject(rejection_quality);
          if (invalid_retry_needed) {
            // reject() consumed exactly one lossy attempt; only its parameter
            // fallback changes. No ledger update, extra replay, or state copy.
            const auto recovered = invalid_recovery.recover(absolute_bound,
                options.fidelity_abs_error_bound);
            trial.invalid_recovery_applied = true;
            trial.invalid_recovery_origin = recovered.origin;
            trial.recovery_anchor_absolute_bound = recovered.anchor_absolute_bound;
            trial.recovery_invalid_ceiling = recovered.invalid_ceiling;
            if (!controller.proposal().exact) {
              const double recovered_factor = compression::supported_absolute_response_factor(
                  1.5 * (recovered.absolute_bound / options.fidelity_abs_error_bound),
                  controller.proposal().tau, options.fidelity_abs_error_bound);
              if (recovered_factor > 0.0) {
                controller.set_trial_factor(recovered_factor);
                trial.recovery_next_absolute_bound = recovered.absolute_bound;
              } else {
                controller.require_exact_fallback();
              }
            }
            if (dynamic && me == 0) {
              // Recovery changes the ABS anchor, so discard the stale slopes.
              dynamic->invalidate_response();
              compensated_dynamic_state.invalidate_response();
            }
          }
          force_compensated = force_compensated || compensated_retry;
          std::array<double, 2> retry{controller.proposal().factor,
                                      force_compensated ? 1.0 : 0.0};
          std::vector<std::byte> message(sizeof(retry));
          if (me == 0) std::memcpy(message.data(), retry.data(), sizeof(retry));
          communication::broadcast_bytes(message, 0);
          if (message.size() != sizeof(retry)) throw_protocol("invalid compensated retry");
          std::memcpy(retry.data(), message.data(), sizeof(retry));
          force_compensated = retry[1] != 0.0;
          if (!controller.proposal().exact) controller.set_trial_factor(retry[0]);
          trial.compensated_retry = compensated_retry;
          trial.retry_factor = retry[0];
          if (dynamic && me == 0 && !controller.proposal().exact &&
              !invalid_retry_needed) {
            // Re-anchor both physical response models at this real failed
            // candidate; the controller has already chosen the smaller factor.
            dynamic->propose(proposal.factor, retry[0],
                raw_quality.moments.e / raw_quality.moments.n, raw_quality.log_norm,
                response_participation);
            if (compensated.valid)
              compensated_dynamic_state.propose(proposal.factor, retry[0], compensated.energy, 0.0,
                  response_participation);
          }
        } else {
          controller.reject(rejection_quality);  // Exact failure preserves the ledger.
        }
      }
      if (!searching) {
        trial.cumulative_log_norm_lower = controller.used_log_norm_lower();
        trial.cumulative_log_norm_upper = controller.used_log_norm_upper();
        trial.certificate_lower = std::exp(controller.used_log_norm_lower()) *
                                  std::pow(std::cos(controller.budget_angle(controller.used_angle())), 2);
        trial.certificate_upper = std::exp(controller.used_log_norm_upper());
        if (!stage_norm_supported && norm_gain_active && accepted) {
          // The committed terminal center is only an analytic bookkeeping
          // value. Report the actual accepted multiplication interval, using
          // the pretrial ledger; no later stage consumes this center.
#if defined(COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM) && COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
          const double terminal_angle = std::hypot(prior_angle, quality.alpha);
#else
          const double terminal_angle = prior_angle + quality.alpha;
#endif
          trial.certificate_lower = std::exp(prior_log_norm + norm_gain.log_norm_lower) *
                                    std::pow(std::cos(controller.budget_angle(terminal_angle)), 2);
          trial.certificate_upper = std::exp(prior_log_norm + norm_gain.log_norm_upper);
        }
        stats.compression_trials.push_back(trial);
      }
      verify_shared_controller(controller, me);
      candidate.reset();
      if (!accepted || continue_search) manager.reclaim_idle(true);
    } else {
      current = std::move(next_distribution);
      accepted_stage = true;
      // Every output block was counted once while publishing host metadata.
      // Charge global state metadata on one rank before the deferred sum.
      accepted_storage_bytes = local_attempt_storage_bytes +
          (me == 0 ? state.state_metadata_bytes() : 0);
    }
    }  // Whole-stage attempt, replayed from the unchanged source on rejection.
    stats.stage_storage.push_back(
        {si, plan.layout.num_blocks() * block_bytes, accepted_storage_bytes});
    if constexpr (kProfiling) {
      stats.stages++;
    }
    // 每个 Stage 一轮完整重编码的约定误差界(Raw 轮为零);与统计开关
    // 无关,恒记录(D3 数值契约)。
    stats.encode_round_error_bounds.push_back(
        controlled ? accepted_max_bound :
            (options.codec == compression::kCodecRaw ? 0.0 : options.abs_error_bound));
  }

  // H/RMS reused their existing global candidate counts. ABS/Raw need only one
  // host-only batched reduction at the end, with no new per-stage collective;
  // a singleton already owns the complete count and needs no reduction.
  if (!controlled && R > 1 && stats.stage_storage.size() > stage_storage_begin) {
    std::vector<std::uint64_t> stored_bytes;
    stored_bytes.reserve(stats.stage_storage.size() - stage_storage_begin);
    for (std::size_t i = stage_storage_begin; i < stats.stage_storage.size(); ++i)
      stored_bytes.push_back(stats.stage_storage[i].stored_bytes);
    communication::allreduce_sum_u64_span(stored_bytes.data(), stored_bytes.size());
    for (std::size_t i = 0; i < stored_bytes.size(); ++i)
      stats.stage_storage[stage_storage_begin + i].stored_bytes = stored_bytes[i];
  }

  if constexpr (kProfiling) {
    stats.execute_wall_ms = ms_since(t0);
    // 池统计(本地值;口径见 RunStats 字段注释):执行尾采集,驱动级
    // 组合与 simulate 装配同源。
    auto& manager = memory::MemoryManager::instance();
    const memory::Accounting set_acc = manager.set_accounting(state.storage_set());
    stats.persistent_payload_bytes = set_acc.payload_bytes;
    stats.persistent_reserved_bytes = set_acc.reserved_in_use;
    const memory::Accounting host_all = manager.global_accounting(MemoryTier::kHost);
    stats.pool_idle_retained_bytes = host_all.reserved_idle_retained;
    const memory::Accounting device_all = manager.global_accounting(MemoryTier::kDevice);
    stats.device_resident_bytes = device_all.reserved_in_use;
    stats.device_spill_count = manager.device_spill_count();
    // OOM 恢复计量(进程累计;跨 rank 求和见 reduce_global_stats)。
    const memory::DeviceMeters meters = manager.device_meters(-1);
    stats.oom_events = meters.oom_events;
    stats.oom_recovered = meters.oom_recovered;
    stats.oom_spilled = meters.oom_spilled;
    stats.device_reuse_hits = meters.device_reuse_hits;
    stats.device_pool_peak_bytes = meters.device_retained_peak_bytes;
  }

  // 最终分布(空电路 = 初始轮转分布):交给结果构造,查询按持有者路由。
  return current;
}

}  // namespace compqsim
