#include "runtime/window_driver.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"
#include "runtime/distribution.hpp"
#include "runtime/errors.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_scheduler.hpp"

namespace compqsim {
namespace {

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
                                 communication::kEnvelopePrefixSize + 10;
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
                                            std::uint64_t capacity_bound, int me) {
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
            mine_now ? static_cast<std::int64_t>(state.read_held(id).payload.capacity)
                     : 0;
        delta += static_cast<std::int64_t>(capacity_bound) - held_cap;
      } else if (source.holder(id) == me) {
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
                           const Options& options) {
  std::int64_t running = 0;
  for (std::size_t i = 0; i < prefix_groups; ++i) {
    running += deltas[i];
    if (running < 0) {
      running = 0;  // 撤销释放的容量即时可用
    }
  }
  const std::uint64_t after =
      current_reserved + static_cast<std::uint64_t>(running);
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
        host.reserved_in_use + host.reserved_idle_retained + manager.external_host_bytes();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    host_room = budget > used ? budget - used : 0;
  }
  const std::uint64_t total_room =
      device_room > std::numeric_limits<std::uint64_t>::max() - host_room
          ? std::numeric_limits<std::uint64_t>::max()
          : device_room + host_room;
  return after <= total_room;
}

// ---- 组计算与本地发布(③:executor 即新持有者)----

// 组计算(executor 角色;MPI 请求不进入组计算):输出即本 rank 的持久
// 结果,首选设备驻留(自身路径:下阶段本 rank 消费,D2D 直达)。
std::vector<compression::CompressedBlock> compute_window_groups(
    const Stage& stage, const StagePreparation& prep, const BlockGroupIterator& it,
    const WindowSchedule& window, const Options& options, ExecutionContext& context,
    const std::map<BlockId, compression::CompressedBlock>& inputs,
    const CompressedState& state, std::uint64_t bpg, int me, RunStats& stats) {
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
    const std::vector<bool> device_outputs(static_cast<std::size_t>(bpg), true);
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
    std::vector<compression::CompressedBlock> updated = execute_group(
        stage, prep, it, g, options, context, group_inputs, &device_outputs);
    for (auto& block : updated) {
      outputs.push_back(std::move(block));  // 容量已预留,指针稳定
    }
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
                     std::uint64_t block_bytes, std::uint64_t capacity_bound) {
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

  // 当前分布:初始轮转;每 Stage 完成后演化为该 Stage 的 executor 分布。
  // Stage 内组不相交 ⇒ 窗口 N+1 的输入源仍是上一 Stage 的分布(未被本
  // Stage 更早窗口触碰),源推导因此静态可靠。
  StageDistribution current = StageDistribution::initial(plan.layout, R);

  for (const Stage& stage : plan.stages) {
    const StagePreparation prep = prepare_stage(stage, b);
    BlockGroupIterator it(plan.layout, stage.inner);
    const std::uint64_t bpg = it.blocks_per_group();
    const std::uint64_t group_count = it.group_count();
    // 有效工作集范围 = 当前 Stage 的组规模(Gate/Scale/扫描按此作用)。
    context.set_valid_range(bpg << b);

    std::uint64_t cursor = 0;
    while (cursor < group_count) {
      // ---- 集体窗口准入:候选 = 前至多 R 个组(每 executor ≤1 组)----
      const std::uint64_t cand_size = scheduler.candidate_count(group_count - cursor);
      const WindowSchedule candidate = scheduler.schedule(cursor, cand_size);
      // 瞬态检查:有限窗口预算(或契约构建的内部一致性)时按足迹缩窗;
      // 持久集中检查:执行后占用须有可完成放置路径(设备先行、溢出 Host)
      // ——Host 预算 0 时恒可容纳(不检查,零通信),否则与瞬态同批 MIN。
      // 任一检查启用即做 MIN;w==0 → 一致配置类失败,普通返回(此刻本
      // 窗口尚无在途操作,安全点)。
      const bool check_transient = window_budget != 0 || kContractChecks;
      const bool check_persistent =
          options.host_memory_budget_mb != 0 || kContractChecks;
      std::uint64_t w = cand_size;
      std::uint64_t first_group_demand = 0;
      if (check_transient) {
        const std::vector<std::uint64_t> footprints = transient_footprints(
            it, candidate, current, state, bpg, capacity_bound, me);
        first_group_demand = footprints.empty() ? 0 : footprints.front();
        w = longest_admissible_prefix(footprints, window_budget);
      }
      if (check_persistent) {
        const std::vector<std::int64_t> deltas = persistent_deltas(
            it, candidate, current, state, bpg, capacity_bound, me);
        const std::uint64_t reserved_now = state.storage_statistics().reserved_bytes;
        std::uint64_t pw = w;
        while (pw > 0 && !persistent_admissible(deltas, reserved_now, pw, options)) {
          --pw;
        }
        w = std::min(w, pw);
      }
      if (check_transient || check_persistent) {
        w = communication::allreduce_min_u64(w);
        if (w == 0) {
          throw UniformConfigError(
              "window admission: a single group is inadmissible (transient demand " +
              std::to_string(first_group_demand) +
              " bytes / persistent occupancy exceeds every completable path)");
        }
      }
      // 缩窗 = 候选分配的前缀(executor 分配不变;准入估算与执行一致)。
      const WindowSchedule window = candidate.prefix(w);

      // ---- 输入交换(旧持有者 → executor;自发输入不经线格式)----
      WindowFlow flow = plan_input_flow(it, window, current, state, bpg, me);
      communication::ExchangeOperation input_op = exchange.begin(std::move(flow.outbound));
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

      // ---- 组计算 → executor 本地发布(无回送;发布后撤销旧记录)----
      std::vector<compression::CompressedBlock> outputs = compute_window_groups(
          stage, prep, it, window, options, context, inputs, state, bpg, me, stats);
      publish_outputs(state, options, std::move(outputs), block_bytes, capacity_bound);
      // 撤销:我发出的旧记录(发送已完成 = 最后一次使用)。
      for (const BlockId id : flow.sent_ids) {
        state.retract(id);
      }
      if constexpr (kProfiling) {
        stats.host_peak_transient_bytes = state.storage_statistics().peak_transient_bytes;
      }

      cursor = window.end_group();
    }

    // Stage 完成:分布演化(holder(b) = executor_s(group_s(b)))。
    current = StageDistribution(plan.layout, stage.inner, R, scheduler.policy());
    if constexpr (kContractChecks) {
      verify_stage_distribution(it, current, state, bpg, me);
    }
    if constexpr (kProfiling) {
      stats.stages++;
    }
    // 每个 Stage 一轮完整重编码的约定误差界(Raw 轮为零);与统计开关
    // 无关,恒记录(D3 数值契约)。
    stats.encode_round_error_bounds.push_back(
        options.codec == compression::kCodecRaw ? 0.0 : options.abs_error_bound);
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
  }

  // 最终分布(空电路 = 初始轮转分布):交给结果构造,查询按持有者路由。
  return current;
}

}  // namespace compqsim
