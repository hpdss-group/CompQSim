#include "runtime/window_driver.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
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
#include "codec/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"
#include "runtime/distribution.hpp"
#include "runtime/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/group_stream.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_scheduler.hpp"
#include "spin_backoff.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

// 看门狗:墙钟上限(依赖永不满足的挂死如实失败,不无限自旋;~1s 级
// 门 kernel 合法,不得用自旋计数判停滞)。
constexpr double kStallSeconds = 120.0;

// 停滞检测器:任一路径(主循环/交换等待/排干)统一墙钟口径 —— 有进展
// 即 note,连续无进展超限即失败。
class StallGuard {
 public:
  void note() { last_ = std::chrono::steady_clock::now(); }
  void check() const {
    const auto stalled = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - last_)
                             .count();
    if (stalled > kStallSeconds) {
      throw_protocol("stage execution stalled for " +
                     std::to_string(stalled) +
                     "s (dependency never satisfied)");
    }
  }

 private:
  std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

// 契约构建:窗口级期望集合核对 —— 与两构建一致的块数单计数互补,把
// "缺失/重复/意外块"具体化。期望集合来自调度快照 + 当前分布描述。
void verify_expected_block_set(const std::vector<codec::CompressedBlock>& blocks,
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

// 输入交换的发送意图与流量对价(单计数)。发送意图持有指向本地持有块
// 的非拥有指针:begin() 打包即拷贝(消息缓冲为操作所有);原块的撤销
// 在交换完成后(最后一次使用之后)。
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

// ---- 运行时观察点(仅测试/诊断消费;不进公开 API)----
// COMPQSIM_RUNTIME_TRACE=<file>:事件行追加。未设置时零开销。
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

void trace_zskip(std::size_t stage_index, std::uint64_t group, int rank) {
  char buf[96];
  const int n = std::snprintf(buf, sizeof buf, "ZSKIP stage=%zu group=%llu rank=%d\n",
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

// ---- 逐块发布 + 退休(所有权移动;完成条件分型)----

// 发布侧:PayloadReady 完成的输出逐块安装;替换的旧载荷所有权移出并
// 挂该槽输入来源读取票据退休(设备源 = D2D 读取完成;Host 源/Zero =
// 读取义务在提交时已完成,即时回收)。退休回收在推进循环安全点执行。
class PublishSink final : public GroupStreamSink {
 public:
  PublishSink(CompressedState& state, const Options& options, ExecutionContext& context,
              std::uint64_t block_bytes, std::uint64_t capacity_bound,
              std::size_t stage_index, int me,
              std::vector<std::uint64_t>& completed_groups)
      : state_(state),
        options_(options),
        context_(context),
        block_bytes_(block_bytes),
        capacity_bound_(capacity_bound),
        stage_index_(stage_index),
        me_(me),
        completed_groups_(completed_groups) {}

  void on_output(codec::CompressedBlock&& block, Ticket input_lease) override {
    if (block.meta.is_zero) {
      if constexpr (kContractChecks) {
        if (!codec::zero_certificate_consistent(block.meta) || !block.payload.null()) {
          throw_protocol("zero-certificated output block " + std::to_string(block.id) +
                         " carries a payload");
        }
      }
      retire_or_release(state_.publish(std::move(block)), input_lease);
      return;
    }
    if (block.meta.payload_len > capacity_bound_) {
      throw_protocol("output block " + std::to_string(block.id) +
                     " payload exceeds capacity bound");
    }
    if (block.meta.codec == codec::kCodecRaw && block.meta.payload_len != block_bytes_) {
      throw_protocol("raw output block " + std::to_string(block.id) +
                     " payload length mismatch");
    }
    if constexpr (kContractChecks || kProfiling) {
      state_.note_transient(block.meta.payload_len);
    }
    retire_or_release(state_.publish(std::move(block)), input_lease);
  }

  void on_group_complete(std::uint64_t group) override {
    completed_groups_.push_back(group);
    trace_exec(stage_index_, group, me_);
  }

  // 安全点推进退休回收;返回回收字节数。
  std::uint64_t poll_retired() {
    if (retired_.empty()) {
      return 0;
    }
    auto& manager = memory::MemoryManager::instance();
    std::uint64_t bytes = 0;
    std::size_t write = 0;
    for (std::size_t i = 0; i < retired_.size(); ++i) {
      if (context_.ticket_done(retired_[i].lease)) {
        if (!retired_[i].handle.null()) {
          manager.release_payload(retired_[i].handle);
          bytes += retired_[i].handle.capacity;
        }
        context_.ticket_destroy(retired_[i].lease);
      } else {
        retired_[write++] = retired_[i];
      }
    }
    retired_.resize(write);
    return bytes;
  }

  bool retired_empty() const noexcept { return retired_.empty(); }
  std::uint64_t retired_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& entry : retired_) {
      bytes += entry.handle.capacity;
    }
    return bytes;
  }

 private:
  struct Retired {
    BufferHandle handle;  // 所有权:旧块载荷已移入(块表不再持有)
    Ticket lease;         // 完成条件(设备源 D2D 读取完成)
  };

  void retire_or_release(const BufferHandle old, Ticket lease) {
    if constexpr (kContractChecks) {
      if (old.null() && lease.valid()) {
        // 组输出替换其自身输入(已持有):新插入且携带输入票据 = 身份
        // 错配,契约构建即失败。
        throw_protocol("output publish inserted a new record with an input lease");
      }
    }
    if (lease.valid() && !context_.ticket_done(lease)) {
      if (!old.null()) {
        retired_.push_back(Retired{old, lease});
        return;
      }
      // old 为空 + 票据未完成(新插入,契约构建已拦):仅等待销毁票据。
      retired_.push_back(Retired{BufferHandle{}, lease});
      return;
    }
    if (lease.valid()) {
      context_.ticket_destroy(lease);
    }
    if (!old.null()) {
      memory::MemoryManager::instance().release_payload(old);
    }
  }

  CompressedState& state_;
  const Options& options_;
  ExecutionContext& context_;
  std::uint64_t block_bytes_ = 0;
  std::uint64_t capacity_bound_ = 0;
  std::size_t stage_index_ = 0;
  int me_ = 0;
  std::vector<std::uint64_t>& completed_groups_;
  std::vector<Retired> retired_;
};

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
  state.for_each_held([&held](BlockId id, const codec::CompressedBlock&) {
    held.insert(id);
  });
  if (held != expected) {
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


// ---- ④:窗口准入(单分量 MIN:窗口组数)----

// 返回共同执行的窗口组数(全体 rank 一致;0 = 单组不可容纳,调用方在
// 静止点协调拒绝)。历史:曾以 (w<<1)|pf 打包 MIN 归约,预取可行性位 pf
// 的字典序可能掩盖对端拒绝;该位自引入起 coexistence_bytes 恒传 0
//(pf 恒真,为死位),修复取更简形式 —— 删除 pf 位与参数,预取恒随
// 下一窗口存在而提交(与删除前行为一致:预取与当前计算共存期间瞬态
// 可短暂超出单窗口预算至多一倍,由使用方以 window_host_budget_mb 预留
// 余量),掩蔽缺陷随之不存在。
std::uint64_t admit_window(const BlockGroupIterator& it, std::uint64_t cursor,
                           const WindowScheduler& scheduler,
                           const StageDistribution& source, CompressedState& state,
                           const Options& options, std::uint64_t bpg,
                           std::uint64_t capacity_bound, std::uint64_t window_budget,
                           int me, std::size_t stage_index) {
  const std::uint64_t cand_size =
      scheduler.candidate_count(it.group_count() - cursor);
  const WindowSchedule candidate = scheduler.schedule(cursor, cand_size);
  const bool check_transient = window_budget != 0 || kContractChecks;
  const bool check_persistent =
      options.host_memory_budget_mb != 0 || kContractChecks;
  if (!check_transient && !check_persistent) {
    // 正式构建 + 无预算:计划确定性保证候选一致。零集体(诊断通信
    // 不进正式路径)。
    return cand_size;
  }
  std::uint64_t w = cand_size;
  if (check_transient) {
    const std::vector<std::uint64_t> footprints = transient_footprints(
        it, candidate, source, state, bpg, capacity_bound, me);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  if (check_persistent) {
    const std::vector<std::int64_t> deltas =
        persistent_deltas(it, candidate, source, state, bpg, capacity_bound, me);
    const std::uint64_t reserved_now = state.storage_statistics().reserved_bytes;
    std::uint64_t pw = w;
    while (pw > 0 && !persistent_admissible(deltas, reserved_now, pw, options)) {
      --pw;
    }
    w = std::min(w, pw);
  }
  const std::uint64_t decided = communication::allreduce_min_u64(w);
  if (me == 0) {
    trace_admit(stage_index, cand_size, decided);
  }
  return decided;
}

// 执行模式:S3 逐块交接,任意 rank 数同 Stage 最多两代活跃组(组对可跨
// 相邻窗口,交换完成即门输入;见 GroupStream)。max_active=1 仅为测试
// 构造保留。
constexpr int kMaxActiveGenerations = 2;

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
  if (scheduler.rank_count() != R) {
    throw std::invalid_argument("compqsim: execute_distributed: scheduler rank count (" +
                                std::to_string(scheduler.rank_count()) +
                                ") != state shard size (" + std::to_string(R) + ")");
  }
  const std::uint64_t block_bytes = plan.layout.block_bytes();
  const std::uint64_t capacity_bound =
      std::max(codec::max_encoded_bytes(options.codec, b), block_bytes);
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0
          ? 0
          : options.window_host_budget_mb << 20;
  RunStats& stats = context.stats();
  constexpr int max_active = kMaxActiveGenerations;

  // 当前分布:初始轮转;每 Stage 完成后演化为该 Stage 的 executor 分布。
  StageDistribution current = StageDistribution::initial(plan.layout, R);

  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const Stage& stage = plan.stages[si];
    const StagePreparation prep = prepare_stage(stage, b);
    BlockGroupIterator it(plan.layout, stage.inner);
    const std::uint64_t bpg = it.blocks_per_group();
    const std::uint64_t group_count = it.group_count();
    stats.round_codec_eb_max = 0.0;
    // 有效工作集范围 = 当前 Stage 的组规模(Gate/Scale/扫描按此作用)。
    context.set_valid_range(bpg << b);

    std::vector<std::uint64_t> completed_groups;
    PublishSink sink(state, options, context, block_bytes, capacity_bound, si, me,
                     completed_groups);
    GroupStream stream(stage, prep, it, options, context, state.storage_set(),
                       max_active, sink);

    // ---- 窗口/交换状态 ----
    struct WindowState {
      std::map<BlockId, codec::CompressedBlock> inputs;  // 到达 + 自发查找用
      std::uint64_t next_group = 0;   // 窗口内我方组枚举游标(准入序)
      std::vector<std::uint64_t> my_groups;  // executor == me 的组
      std::uint64_t groups_admitted = 0;
      std::uint64_t groups_done = 0;
      bool all_zero(const std::uint64_t g, const BlockGroupIterator& it,
                    const CompressedState& state) const {
        for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
          const BlockId id = it.block_id(g, r);
          const auto found = inputs.find(id);
          if (found != inputs.end()) {
            if (!found->second.meta.is_zero) {
              return false;
            }
          } else if (!state.read_held(id).meta.is_zero) {
            return false;
          }
        }
        return true;
      }
    };
    std::deque<WindowState> windows;
    std::uint64_t cursor = 0;
    struct Prefetch {
      bool active = false;
      WindowSchedule window;
      WindowFlow flow;
      communication::ExchangeOperation op;
    } prefetch;

    // 拒绝/预算类抛出前先排干活跃组(其预算已准入,可独立完成)——
    // 在飞操作不支持无接管者丢弃,排干后抛出保持合同并保留原始错误。
    // 排干同样受停滞看门狗约束(依赖永不满足 = 如实失败,不无限自旋)。
    StallGuard drain_guard;
    auto drain_stream = [&]() {
      while (!stream.empty()) {
        if (stream.advance()) {
          drain_guard.note();
        }
        if (sink.poll_retired() > 0) {
          drain_guard.note();
        }
        drain_guard.check();
      }
      SpinBackoff backoff;
      while (!sink.retired_empty()) {
        if (sink.poll_retired() > 0) {
          drain_guard.note();
        } else {
          backoff.pause();
        }
        drain_guard.check();
      }
      stream.finish();
    };
    auto admit_or_throw = [&](std::uint64_t at_cursor) -> WindowSchedule {
      const std::uint64_t w =
          admit_window(it, at_cursor, scheduler, current, state, options, bpg,
                       capacity_bound, window_budget, me, si);
      if (w == 0) {
        drain_stream();
        throw UniformConfigError(
            "window admission: a single group is inadmissible (transient/persistent "
            "demand exceeds every completable path)");
      }
      const std::uint64_t cand_size =
          scheduler.candidate_count(group_count - at_cursor);
      return scheduler.schedule(at_cursor, cand_size).prefix(w);
    };

    // 获取一个窗口的输入交换并完成(预取命中或现在提交;等待间隙推进
    // 本地流)。随后执行下一窗口三分支(集体;与既有次序一致)。
    auto obtain_window = [&](void) {
      WindowSchedule window;
      WindowFlow flow;
      communication::ExchangeOperation input_op;
      StallGuard exchange_guard;
      if (prefetch.active) {
        window = std::move(prefetch.window);
        flow = std::move(prefetch.flow);
        input_op = std::move(prefetch.op);
        prefetch.active = false;
        // 等待预取完成的同时推进本地计算(交替推进)。
        SpinBackoff backoff;
        while (!input_op.poll()) {
          if (stream.advance() || sink.poll_retired() > 0) {
            exchange_guard.note();
          }
          backoff.pause();
          exchange_guard.check();
        }
      } else {
        window = admit_or_throw(cursor);
        flow = plan_input_flow(it, window, current, state, bpg, me);
        input_op = exchange.begin(std::move(flow.outbound));
        SpinBackoff backoff;
        while (!input_op.poll()) {
          // 回环即时;多 rank 下等待与本地计算交替推进。
          if (stream.advance() || sink.poll_retired() > 0) {
            exchange_guard.note();
          }
          backoff.pause();
          exchange_guard.check();
        }
      }
      std::vector<codec::CompressedBlock> arrived = input_op.complete();
      if (static_cast<std::uint64_t>(arrived.size()) != flow.expected_arrivals) {
        throw_protocol("input exchange: arrived " + std::to_string(arrived.size()) +
                       " blocks, expected " + std::to_string(flow.expected_arrivals) +
                       " for rank " + std::to_string(me) + "'s groups");
      }
      if constexpr (kContractChecks) {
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
      WindowState ws;
      for (auto& block : arrived) {
        ws.inputs.emplace(block.id, std::move(block));
      }
      for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
        if (window.executor(g) == me) {
          ws.my_groups.push_back(g);
        }
      }
      windows.push_back(std::move(ws));
      // 撤销:我发出的旧记录(发送已打包进操作自有消息缓冲;complete 后
      // 原块最后一次使用已结束 —— 与输入租约分属不同完成条件)。
      for (const BlockId id : flow.sent_ids) {
        state.retract(id);
      }
      // ---- 下一窗口两分支(集体;先于计算,与既有调用次序一致):
      //      预取提交 / 静止点协调拒绝。----
      const std::uint64_t next_cursor = window.end_group();
      if (next_cursor < group_count) {
        const std::uint64_t next_w =
            admit_window(it, next_cursor, scheduler, current, state, options, bpg,
                         capacity_bound, window_budget, me, si);
        if (next_w == 0) {
          drain_stream();
          throw UniformConfigError(
              "window admission: a single group is inadmissible (transient/persistent "
              "demand exceeds every completable path)");
        }
        const std::uint64_t cand_next =
            scheduler.candidate_count(group_count - next_cursor);
        prefetch.window = scheduler.schedule(next_cursor, cand_next).prefix(next_w);
        prefetch.flow = plan_input_flow(it, prefetch.window, current, state, bpg, me);
        prefetch.op = exchange.begin(std::move(prefetch.flow.outbound));
        prefetch.active = true;
      }
      cursor = next_cursor;
    };

    // ---- 主循环:获取窗口 → 准入(组序)→ 六步推进 → 窗口收尾 ----
    StallGuard main_guard;
    while (true) {
      bool progressed = false;

      // A. 获取窗口:无窗口且无预取(首个/回退直取);预取在途且完成。
      if (windows.empty() && !prefetch.active && cursor < group_count) {
        obtain_window();
        progressed = true;
      } else if (prefetch.active && prefetch.op.poll()) {
        obtain_window();  // 命中预取(内部推进等待间隙)
        progressed = true;
      }
      if (progressed) {
        main_guard.note();
      }

      // B. 准入:按组序(最早未消化窗口的未准入组);预算不足 → 退化
      //    (本轮跳过,推进排出前驱结果后重试)。
      bool admission_blocked = false;
      for (auto& ws : windows) {
        if (admission_blocked) {
          break;
        }
        while (ws.groups_admitted < ws.my_groups.size()) {
          const std::uint64_t g = ws.my_groups[ws.groups_admitted];
          if (ws.all_zero(g, it, state)) {
            // 全零输入快速路径:不经工作集(不推进范围占用者);零证书
            // 输出直接发布,仍走正常替换/撤销协议与身份语义。
            const codec::CodecParams requested = codec::make_requested_params(
                options.codec, options.abs_error_bound, options.rel_error_bound);
            const std::uint32_t block_amps =
                static_cast<std::uint32_t>(std::uint64_t{1} << b);
            for (std::uint64_t r = 0; r < bpg; ++r) {
              sink.on_output(
                  codec::make_zero_block(it.block_id(g, r), options.codec, requested,
                                         block_amps),
                  Ticket{});
            }
            trace_exec(si, g, me);
            trace_zskip(si, g, me);
            if constexpr (kProfiling) {
              stats.groups++;
              stats.groups_zero_skipped++;
              stats.blocks_zero_from_skip += bpg;
            }
            ++ws.groups_admitted;
            ++ws.groups_done;
            progressed = true;
            continue;
          }
          std::vector<const codec::CompressedBlock*> group_inputs(
              static_cast<std::size_t>(bpg));
          std::vector<bool> device_outputs(static_cast<std::size_t>(bpg), true);
          for (std::uint64_t r = 0; r < bpg; ++r) {
            const BlockId id = it.block_id(g, r);
            const auto found = ws.inputs.find(id);
            group_inputs[static_cast<std::size_t>(r)] =
                found != ws.inputs.end() ? &found->second : &state.read_held(id);
          }
          if (!stream.try_admit(g, std::move(group_inputs), std::move(device_outputs))) {
            if (stream.empty()) {
              throw UniformConfigError(
                  "group admission: single group exceeds every completable path "
                  "(engine budget increment inadmissible)");
            }
            stats.degraded_admissions++;
            admission_blocked = true;  // 退化:排空前驱结果后重试(组序保持)
            break;
          }
          ++ws.groups_admitted;
          progressed = true;
        }
      }

      // C. 六步推进 + 预取交替 + 退休回收;完成的组经 sink 逐块发布。
      if (stream.advance()) {
        progressed = true;
      }
      if (sink.poll_retired() > 0) {
        progressed = true;
      }
      if (prefetch.active) {
        prefetch.op.poll();  // 交替推进下一窗口传输(重叠证据)
        if constexpr (kProfiling) {
          stats.async_overlap_polls++;
        }
      }

      // D. 组完成回填(发布完毕的组按 id 归入所属窗口)→ 窗口收尾
      //    (全部我方组完成 → Host 预算安全点 + 峰值统计,弹出)。
      for (const std::uint64_t g : completed_groups) {
        for (auto& ws : windows) {
          for (const std::uint64_t mine : ws.my_groups) {
            if (mine == g) {
              ++ws.groups_done;
              break;
            }
          }
        }
      }
      completed_groups.clear();
      bool window_popped = true;
      while (window_popped && !windows.empty()) {
        WindowState& front = windows.front();
        if (front.groups_done < front.my_groups.size()) {
          window_popped = false;
          break;
        }
        try {
          check_host_budget(state, options, 0, 0);
        } catch (...) {
          drain_stream();
          throw;
        }
        if constexpr (kProfiling) {
          stats.host_peak_transient_bytes =
              state.storage_statistics().peak_transient_bytes;
        }
        windows.pop_front();
        progressed = true;
      }

      if (progressed) {
        main_guard.note();
      } else {
        main_guard.check();
      }

      // 终止:全部窗口消化完成(退休在 Stage 末统一排干)。
      if (windows.empty() && cursor >= group_count && !prefetch.active &&
          stream.empty()) {
        break;
      }
    }

    // Stage 末:排干退休(票据随设备进度完成)→ 范围票据销毁。
    {
      StallGuard retired_guard;
      SpinBackoff backoff;
      while (!sink.retired_empty()) {
        if (sink.poll_retired() > 0) {
          retired_guard.note();
        } else {
          backoff.pause();
        }
        retired_guard.check();
      }
    }
    stream.finish();
    if constexpr (kContractChecks) {
      if (context.live_ticket_count() != 0) {
        throw_protocol("stage end: " + std::to_string(context.live_ticket_count()) +
                       " live ticket(s) remain");
      }
    }

    // Stage 完成:分布演化(holder(b) = executor_s(group_s(b)))。
    current = StageDistribution(plan.layout, stage.inner, R, scheduler.policy());
    if constexpr (kContractChecks) {
      verify_stage_distribution(it, current, state, bpg, me);
    }
    if constexpr (kProfiling) {
      stats.stages++;
    }
    // 每个 Stage 一轮完整重编码的约定误差界(D3 数值契约,恒记录)。
    stats.encode_round_error_bounds.push_back(stats.round_codec_eb_max);
  }


  if constexpr (kProfiling) {
    stats.execute_wall_ms = ms_since(t0);
    auto& manager = memory::MemoryManager::instance();
    const memory::Accounting set_acc = manager.set_accounting(state.storage_set());
    stats.persistent_payload_bytes = set_acc.payload_bytes;
    stats.persistent_reserved_bytes = set_acc.reserved_in_use;
    const memory::Accounting host_all = manager.global_accounting(MemoryTier::kHost);
    stats.pool_idle_retained_bytes = host_all.reserved_idle_retained;
    const memory::Accounting device_all = manager.global_accounting(MemoryTier::kDevice);
    stats.device_resident_bytes = device_all.reserved_in_use;
    stats.device_spill_count = manager.device_spill_count();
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
