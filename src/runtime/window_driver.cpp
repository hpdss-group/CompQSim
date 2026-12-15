#include "runtime/window_driver.hpp"
#include "compression/unified_window_budget.hpp"
#include "state/orbit_alias_owner.hpp"
#include "state/orbit_alias_table.hpp"
#include "runtime/native_orbit_schedule.hpp"
#include "runtime/source_retirement.hpp"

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
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"
#include "compression/fidelity_policy.hpp"
#include "compression/native_matrix.hpp"
#include "compression/compression_env.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"
#include "runtime/distribution.hpp"
#include "runtime/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "compression/stage_fidelity.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_scheduler.hpp"


#if COMPQSIM_HAS_HIP
extern "C" void compqsim_final_proof_begin(std::size_t stage, unsigned attempt);
#endif

namespace compqsim {
namespace {

bool supports_certified_compression(const Options& options) {
  return options.codec == compression::kCodecNative;
}

// 每 stage 的执行语义(由 codec 与当期 proposal 一次确定):
// Raw 原地更新;NativeExact 走候选+认证但不做有损编码;NativeLossy 另含预算支出。
enum class StageMode { kRaw, kNativeExact, kNativeLossy };

[[noreturn]] void throw_protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

// Targeted owner fetch: each (owner, requester) pair transfers one copy
// directly from holder to requester through BlockExchange. Every rank derives
// the same request list from the window schedule / alias table, so the
// collective begin() is always matched. Local owners are read in place by the
// caller and never enter this transfer.
std::vector<compression::CompressedBlock> fetch_owner_blocks(
    CompressedState& source_state, const StageDistribution& distribution, int me,
    communication::BlockExchange& exchange,
    const std::vector<std::pair<BlockId, int>>& requests) {
  std::map<int, communication::OutboundBlocks> by_dst;
  std::set<std::pair<BlockId, int>> seen;
  std::uint64_t expected = 0;
  for (const auto& [owner, requester] : requests) {
    if (!seen.insert({owner, requester}).second) continue;
    const int holder = distribution.holder(owner);
    if (holder == me && requester != me) {
      if (!source_state.is_held(owner))
        throw_protocol("alias owner packet is not held by its holder: " +
                       std::to_string(owner));
      if (source_state.read_held(owner).payload.tier == MemoryTier::kDevice)
        source_state.host_materialize(owner);
      by_dst[requester].blocks.push_back(&source_state.read_held(owner));
    } else if (requester == me && holder != me) {
      ++expected;
    }
  }
  std::vector<communication::OutboundBlocks> outbound;
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    outbound.push_back(std::move(out));
  }
  auto operation = exchange.begin(std::move(outbound));
  auto arrived = operation.complete();
  if (arrived.size() != expected)
    throw_protocol("alias owner fetch: arrived " + std::to_string(arrived.size()) +
                   " blocks, expected " + std::to_string(expected));
  return arrived;
}

// Measure the reconstructed alias block D against the current alias working
// set A, using the same moment convention as the native encoder.
compression::BlockQuality alias_block_quality(const StateAmplitude* input,
                                              const StateAmplitude* output,
                                              std::size_t count) {
  compression::BlockQuality quality;
  // Long-double accumulation: strong cancellation in the signed sums and
  // near-zero residuals must not be decided by binary64 rounding here.
  long double n = 0.0L, o = 0.0L, d_re = 0.0L, d_im = 0.0L, e = 0.0L;
  std::uint64_t nonfinite = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const long double ar = input[i].real(), ai = input[i].imag();
    const long double br = output[i].real(), bi = output[i].imag();
    if (!std::isfinite(ar) || !std::isfinite(ai) || !std::isfinite(br) || !std::isfinite(bi)) {
      ++nonfinite;
      continue;
    }
    n += ar * ar + ai * ai;
    o += br * br + bi * bi;
    d_re += ar * br + ai * bi;
    d_im += ar * bi - ai * br;
    const long double re = br - ar, im = bi - ai;
    e += re * re + im * im;
  }
  quality.moments = {double(n), double(o), double(d_re), double(d_im), double(e), nonfinite};
  if (nonfinite) return quality;
  const std::complex<long double> projection = n > 0.0L
      ? std::complex<long double>(d_re, d_im) / n : std::complex<long double>{};
  quality.projection = {double(projection.real()), double(projection.imag())};
  long double residual = 0.0L, overlap_re = 0.0L, overlap_im = 0.0L;
  for (std::size_t i = 0; i < count; ++i) {
    const long double ar = input[i].real(), ai = input[i].imag();
    const long double br = output[i].real(), bi = output[i].imag();
    const long double rr = br - (projection.real() * ar - projection.imag() * ai);
    const long double ri = bi - (projection.real() * ai + projection.imag() * ar);
    residual += rr * rr + ri * ri;
    overlap_re += ar * rr + ai * ri;
    overlap_im += ar * ri - ai * rr;
  }
  quality.residual = double(residual);
  quality.residual_overlap = {double(overlap_re), double(overlap_im)};
  if (!std::isfinite(residual) || !std::isfinite(overlap_re) ||
      !std::isfinite(overlap_im))
    ++quality.moments.nonfinite;
  return quality;
}

// Stage-start global alias table: every Native R>1 stage gathers all
// (alias, owner, transform) records. The collective also runs for an empty
// table so all ranks follow the same protocol.
std::vector<orbit_alias_table::Record> build_alias_table(CompressedState& state) {
  return orbit_alias_table::gather_records(orbit_alias_table::records_of(state));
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
  if constexpr (!kContractChecks) {
    // Both the source distribution and the scheduler assign every block to rank zero.
    if (state.shard_size() == 1) return {};
  }
  WindowFlow flow;
  std::map<int, communication::OutboundBlocks> by_dst;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const int src = source.holder(id);
      if (src == me && executor == me) {
        if constexpr (kContractChecks) flow.local_input_ids.insert(id);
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
                                 communication::kEnvelopePrefixSize + compression::kOrbitAliasParamsBytes;
  std::vector<std::uint64_t> footprints;
  footprints.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    std::uint64_t bytes = 0;
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool held_here = source.holder(id) == me;
      if (held_here) {
        bytes += state.read_held(id).meta.payload_len + envelope;  // 发送(实际)
      }
      if (executor == me) {
        bytes += capacity_bound + envelope;  // 接收(上界)或输出暂存
        if (!held_here) {
          bytes += capacity_bound + envelope;  // 远端输入的接收
        }
      }
    }
    footprints.push_back(bytes);
  }
  return footprints;
}

struct PersistentPrefixCost {
  std::uint64_t payload;
  std::uint64_t host_only;
};

// Snapshot the same per-group charges for every candidate prefix once.
std::vector<PersistentPrefixCost> persistent_prefix_costs(
    const BlockGroupIterator& it, const WindowSchedule& window, const StageDistribution& source,
    const CompressedState& state, std::uint64_t bpg, std::uint64_t capacity_bound, int me,
    bool transactional, std::uint64_t pending_payload, std::uint64_t pending_meta) {
  const auto rounded_capacity = memory::MemoryManager::round_capacity(capacity_bound);
  const std::uint64_t envelope = communication::kMessageHeaderSize +
      communication::kEnvelopePrefixSize + compression::kOrbitAliasParamsBytes;
  std::vector<PersistentPrefixCost> prefixes;
  prefixes.reserve(static_cast<std::size_t>(window.group_count()));
  std::int64_t running = 0;
  std::uint64_t host_only = pending_meta;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const bool execute_here = window.executor(g) == me;
    std::int64_t delta = 0;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool held_here = source.holder(id) == me;
      if (execute_here) {
        const bool replaces_block = !transactional && state.is_held(id);
        const auto held_capacity = replaces_block ? state.read_held(id).payload.capacity : 0;
        delta += static_cast<std::int64_t>(rounded_capacity) - static_cast<std::int64_t>(held_capacity);
        if (!replaces_block)
          host_only += sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*);
        if (!held_here) {
          // The incoming frame and decoded payload coexist until complete().
          host_only += capacity_bound + envelope + rounded_capacity +
                       sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
        }
      } else if (held_here) {
        const auto& block = state.read_held(id);
        if (!transactional)
          delta -= static_cast<std::int64_t>(block.payload.capacity);
        if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
          host_only += memory::MemoryManager::round_capacity(block.meta.payload_len);
        host_only += block.meta.payload_len + envelope;
      }
    }
    // Released capacity can be reused by later groups. Clamp at each group.
    running = std::max(std::int64_t{0}, running + delta);
    prefixes.push_back({static_cast<std::uint64_t>(running) + pending_payload, host_only});
  }
  return prefixes;
}

// 持久集中可容纳性:after ≤ 设备余量 + Host 余量(设备先行、溢出 Host
// 的可完成路径;Host 预算 0 = 不限)。上界在准入时点一次确定。
bool persistent_admissible(const PersistentPrefixCost& cost, const Options& options) {
  auto& manager = memory::MemoryManager::instance();
  std::uint64_t device_room = 0;
  if (manager.has_device_allocator(options.device_id)) {
    device_room =
        manager.device_usage(options.device_id, options.device_memory_budget_mb).room_bytes();
  }
  std::uint64_t host_room = std::numeric_limits<std::uint64_t>::max();
  if (options.host_memory_budget_mb != 0) {
    const std::uint64_t used = manager.host_usage().occupied_bytes();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    host_room = budget > used ? budget - used : 0;
  }
  if (cost.host_only > host_room) return false;
  host_room -= cost.host_only;
  const std::uint64_t total_room =
      device_room > std::numeric_limits<std::uint64_t>::max() - host_room
          ? std::numeric_limits<std::uint64_t>::max()
          : device_room + host_room;
  return cost.payload <= total_room;
}

// ---- 运行时观察点(仅测试/诊断消费;不进公开 API) ----
// COMPQSIM_RUNTIME_TRACE=<file>:事件行追加(每次事件独立 open+单次
// append write+close,行级原子;同一进程内的多个用例可各自启停 ——
// 不缓存 fd,避免先运行的无 trace 用例把 fd=-1 缓存给后续用例)。
// 未设置环境变量时仅一次 getenv 判断,其余零开销:
//   EXEC stage=<i> group=<g> rank=<r>      —— 本 rank 逻辑完成的组
//   ZSKIP stage=<i> group=<g> rank=<r>     —— 全零组跳过设备执行
//   ADMIT stage=<i> candidate=<c> admitted=<w> —— 窗口准入决策(仅 rank 0)
void trace_line(const char* path, const char* line, std::size_t n) {
  const int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd < 0) {
    return;
  }
  (void)::write(fd, line, n);
  (void)::close(fd);
}

void trace_group(const char* event, std::size_t stage_index, std::uint64_t group, int rank) {
  const char* path = std::getenv("COMPQSIM_RUNTIME_TRACE");
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[96];
  const int n = std::snprintf(buf, sizeof buf, "%s stage=%zu group=%llu rank=%d\n",
                              event, stage_index, static_cast<unsigned long long>(group), rank);
  if (n > 0) {
    trace_line(path, buf, static_cast<std::size_t>(n));
  }
}

void trace_admit(std::size_t stage_index, std::uint64_t candidate, std::uint64_t admitted) {
  const char* path = std::getenv("COMPQSIM_RUNTIME_TRACE");
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[112];
  const int n = std::snprintf(buf, sizeof buf,
                              "ADMIT stage=%zu candidate=%llu admitted=%llu\n", stage_index,
                              static_cast<unsigned long long>(candidate),
                              static_cast<unsigned long long>(admitted));
  if (n > 0) {
    trace_line(path, buf, static_cast<std::size_t>(n));
  }
}

// ---- 组计算与本地发布(③:executor 即新持有者)----

// Shared input lookup for the current and prepared successor group.
using WindowInputs = std::map<BlockId, compression::CompressedBlock>;

std::vector<const compression::CompressedBlock*> group_input_blocks(
    const BlockGroupIterator& it, std::uint64_t group, std::uint64_t bpg,
    const WindowInputs& inputs, const CompressedState& state) {
  std::vector<const compression::CompressedBlock*> blocks;
  blocks.reserve(static_cast<std::size_t>(bpg));
  for (std::uint64_t r = 0; r < bpg; ++r) {
    const BlockId id = it.block_id(group, r);
    const auto found = inputs.find(id);
    blocks.push_back(found == inputs.end() ? &state.read_held(id) : &found->second);
  }
  return blocks;
}

bool all_zero_inputs(const std::vector<const compression::CompressedBlock*>& blocks) {
  return std::all_of(blocks.begin(), blocks.end(), [](const auto* block) {
    return block->meta.codec == compression::kCodecZero;
  });
}

// The admitted window is a contiguous prefix of at most one rank cycle.
// Both executor policies rotate by one rank at each subsequent group.
std::optional<std::uint64_t> local_window_group(const WindowSchedule& window, int rank, int ranks) {
  int offset = rank - window.executor(window.first_group());
  if (offset < 0) offset += ranks;
  const auto index = static_cast<std::uint64_t>(offset);
  if (index >= window.group_count()) return std::nullopt;
  return window.first_group() + index;
}

// A window owns at most one group on this rank. Persistence and publication
// remain ordered even when the next admitted window supplies a second bank.
template<class PrepareNext, class PollNext>
std::vector<compression::CompressedBlock> compute_window_group(
    std::size_t stage_index, const PreparedGateGroup& prep,
    const BlockGroupIterator& it, std::optional<std::uint64_t> group, const Options& options,
    ExecutionContext& context, const WindowInputs& inputs,
    const CompressedState& state, std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, RunStats& stats,
    bool allow_zero_skip, GroupOperation* prepared, bool* group_computed,
    PrepareNext&& prepare_next, PollNext&& poll_next) {
  std::vector<compression::CompressedBlock> outputs;
  if (group_computed) *group_computed = false;
  if (group) {
    const auto g = *group;
    auto group_inputs = prepared ? std::vector<const compression::CompressedBlock*>{}
                                 : group_input_blocks(it, g, bpg, inputs, state);
    const bool all_zero = !prepared && allow_zero_skip && all_zero_inputs(group_inputs);
    if (all_zero) {
      outputs.reserve(group_inputs.size());
      // Linear gates preserve an all-zero group. Keep the same Zero packets and
      // quality order as the lossy encoder; exact trials must retain Raw output.
      for (const auto* src : group_inputs) {
        compression::validate_block_meta(src->meta);
        if (src->meta.amplitude_count != it.layout().block_amplitudes() ||
            !src->payload.null()) {
          throw std::invalid_argument("compqsim: zero group block geometry or payload is invalid");
        }
      }
      context.write_zero_quality(g, group_inputs.size());
      for (const auto* src : group_inputs) {
        compression::CompressedBlock block;
        block.id = src->id;
        block.meta = src->meta;
        outputs.push_back(std::move(block));
      }
      poll_next();
      trace_group("ZSKIP", stage_index, g, me);
    } else {
      if (group_computed) *group_computed = true;
      std::optional<GroupOperation> local;
      if (!prepared) {
        local.emplace(prep, it, g, options, context, capacity_bound, std::move(group_inputs), true,
                      state.reconstruction_gain(), 0, &state);
      }
      auto& op = prepared ? *prepared : *local;
      if (prepared && op.gates_prelaunched())
        trace_group("S3_GATE", stage_index, g, me);
      op.start_gates();
      auto* successor = prepare_next(1u - op.workspace_bank());
      while (!op.advance(successor)) poll_next();
      outputs = op.take_outputs();
      if constexpr (kProfiling) {
        stats.blocks_materialized += bpg;
        stats.blocks_encoded += bpg;
      }
    }
    trace_group("EXEC", stage_index, g, me);
    ++stats.attempted_groups;
    if constexpr (kProfiling) {
      stats.groups++;
    }
  }
  return outputs;
}

struct StagePacketTotals {
  std::uint64_t bytes = 0;
  std::uint64_t retained_streams = 0;
  double max_bound = 0.0;

  void add(const compression::BlockMeta& meta) {
    bytes += communication::envelope_header_size(meta) + meta.payload_len;
    // Publication-point stream count from the final (post-alias) metadata.
    retained_streams += compression::retained_native_streams(meta);
    if (const auto* stream = std::get_if<compression::InterleavedParams>(&meta.params))
      max_bound = std::max(max_bound, stream->error_bound);
  }
};

// executor 发布:容量/raw 长度为保留的轻量本地守卫(单比较);新旧载荷
// 共存峰值仅契约/统计构建维护(正式构建不执行 pending 累计)。
void publish_outputs(CompressedState& state, const Options& options,
                     std::vector<compression::CompressedBlock> outputs,
                     std::uint64_t block_bytes, std::uint64_t capacity_bound,
                     StagePacketTotals* totals) {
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
    if (totals) totals->add(block.meta);
    state.publish(std::move(block));  // 发布:替换或安装当前记录
  }
  if constexpr (kContractChecks || kProfiling) {
    state.note_transient(pending_bytes);
  }
  // 提交点安全点:持久量复查(本 rank 持有量判定,失败归执行类 Abort)。
  check_host_budget(options, 0, 0);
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
  WindowSchedule window;      // 集体准入后的共同窗口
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
    return AdmitResult{candidate, true};
  }
  std::uint64_t w = cand_size;
  std::vector<std::uint64_t> footprints;
  if (check_transient) {
    footprints = transient_footprints(
        it, candidate, source, state, bpg, capacity_bound, me);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  if (check_persistent) {
    const auto costs = persistent_prefix_costs(it, candidate.prefix(w), source, state, bpg,
                                               capacity_bound, me, transactional,
                                               pending_payload, pending_meta);
    while (w > 0 && !persistent_admissible(costs[w - 1], options)) --w;
  }
  // Width uses MIN and prefetch uses AND; packed lexicographic MIN is not
  // a component-wise reduction. Include current and next transient allocations.
  bool pf = true;
  if (window_budget != 0) {
    // Persistent admission may shorten w, but the same prefix retains its
    // executors and per-group footprints.
    const auto next_bytes = std::accumulate(footprints.begin(), footprints.begin() + w,
                                           std::uint64_t{0});
    pf = coexistence_bytes <= window_budget && next_bytes <= window_budget - coexistence_bytes;
  }
  const auto decided_w = communication::allreduce_min_u64(w);
  const bool decided_pf = communication::allreduce_and(pf);
  if (me == 0) trace_admit(stage_index, cand_size, decided_w);
  return AdmitResult{candidate.prefix(decided_w), decided_pf};
}

compression::StageQuality reduce_quality(const std::vector<compression::BlockQuality>& blocks, std::uint64_t expected_blocks,
                                         const compression::NumericBound& bound) {
  // Five quality moments, followed by nonfinite and total block counts.
  std::array<double, 7> sums{};
  sums[6] = double(blocks.size());
  for (const auto& b : blocks) {
    sums[0] += b.moments.n;
    sums[1] += b.moments.o;
    sums[2] += b.moments.d_re;
    sums[3] += b.moments.d_im;
    sums[4] += b.moments.e;
    sums[5] += double(b.moments.nonfinite != 0);
  }
  communication::allreduce_sum_f64_span(sums.data(), sums.size());
  if (sums[6] != double(expected_blocks)) throw_protocol("incomplete stage quality summaries");
  const std::complex<double> projection = sums[0] > 0
      ? std::complex<double>(sums[2], sums[3]) / sums[0] : std::complex<double>{};
  double residual = 0.0;
  for (const auto& b : blocks) residual += compression::corrected_residual(b, projection, bound);
  residual = communication::allreduce_sum_f64(residual);
  compression::QualityMoments moments;
  moments.n = sums[0]; moments.o = sums[1];
  moments.d_re = sums[2]; moments.d_im = sums[3]; moments.e = sums[4];
  moments.nonfinite = sums[5] != 0;
  return compression::finish_quality(moments, residual, bound);
}

// Batch C: the natural group order is unchanged. A block is replaced by an
// owner reference only after the owner's encoded packet has been published
// and its reconstructed alias amplitudes have been measured against the
// current working set. The whole group is then re-certified once from its
// saved incoming balance; an owner packet that is itself an alias is rejected.
struct CrossCardAliasPlan {
  bool active = false;
  pauli_orbit::Mask mask;
  std::uint64_t group_xor = 0;
  std::uint64_t block_xor = 0;
  std::uint64_t local_xor = 0;
  const StageDistribution* distribution = nullptr;
};

// Runs one stage's windows through admission, exchange, optional prefetch,
// ordered publication and source retirement.
StagePacketTotals run_window_pipeline(const BlockGroupIterator& it, const PreparedGateGroup& prep,
                         const StageDistribution& current,
                         CompressedState& state, CompressedState& destination,
                         const Options& options, ExecutionContext& context,
                         communication::BlockExchange& exchange,
                         const WindowScheduler& scheduler, std::size_t si,
                         StageMode mode,
                         const pauli_orbit::GroupSchedule* group_order,
                         const CrossCardAliasPlan* cross_card,
                         const std::vector<std::pair<BlockId, BlockId>>* alias_table) {
  // Derive the attempt facts from the objects already passed: the stage loop
  // must not be able to pair a stale copy with a different iterator/state.
  const int me = state.shard_rank();
  const int R = state.shard_size();
  RunStats& stats = context.stats();
  const std::uint64_t bpg = it.blocks_per_group();
  const std::uint64_t group_count = it.group_count();
  const std::uint64_t block_bytes = state.layout().block_bytes();
  const bool controlled = mode != StageMode::kRaw;
  const bool proposal_exact = mode == StageMode::kNativeExact;
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0 ? 0 : options.window_host_budget_mb << 20;
  const std::uint64_t capacity_bound = std::max(
      compression::max_encoded_bytes(options.codec, state.layout().block_qubits),
      block_bytes);
  // A controlled attempt publishes each block once into a fresh candidate.
  // Raw updates the source in place and counts its fixed wire size at commit.
  StagePacketTotals packet_totals;
    // WindowSchedule receives native group IDs. The single-rank visit
    // ordinal advances independently of the mapped physical group number.
    std::optional<SourceRetirement> source_retirement;
    if (controlled) source_retirement.emplace(state, current, me, alias_table);
    const auto group_at = [group_order](std::uint64_t visit) {
      return group_order ? group_order->group_at(visit) : visit;
    };
    std::uint64_t cursor = 0;
    // ④有界前瞻:当前 Group 与一个已准入的下一窗口输入交换在途。
    // 有第二工作集时可提前物化后组;发布仍按窗口顺序。可容纳 → 提交预取;
    // 暂不可容纳(当前窗口占用) → 完成当前窗口,下一循环重新准入;
    // 静止点单组仍不可容纳 → 协调拒绝(安全点:当前交换已完成、计算
    // 未开始、无在途请求)。所有 rank 按共同窗口序调用集体(打包 MIN
    // 保证分支一致)。
    struct Prefetch {
      bool active = false;                 // 下一窗口已准入且交换已提交
      WindowSchedule window;               // 下一窗口(已缩)
      WindowFlow flow;                     // 其输入流(计数/撤销信息)
      communication::ExchangeOperation op; // 在途交换(可能为空对象)
      std::optional<WindowInputs> ready_inputs;
      std::optional<GroupOperation> ready_group;
    } prefetch;
    const bool overlap_groups = R == 1 && controlled && !proposal_exact &&
        context.stage_pipeline_enabled();

    auto admit_or_throw = [&](std::uint64_t at_cursor) -> WindowSchedule {
      const auto group = group_at(at_cursor);
      const AdmitResult res =
          admit_window(it, group, scheduler, current, state, options, bpg,
                       capacity_bound, window_budget, me, 0, si, controlled);
      if (res.window.group_count() == 0) {
        throw UniformConfigError(
            "window admission: a single group is inadmissible (transient/persistent "
            "demand exceeds every completable path)");
      }
      return res.window;
    };

    auto collect_inputs = [&](std::vector<compression::CompressedBlock> arrived,
                              const WindowSchedule& window, const WindowFlow& flow) {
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
      WindowInputs inputs;
      for (auto& block : arrived) {
        inputs.emplace(block.id, std::move(block));
      }
      return inputs;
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
      WindowInputs inputs;
      std::optional<GroupOperation> prepared;
      if (prefetch.ready_inputs) {
        inputs = std::move(*prefetch.ready_inputs);
        if (prefetch.ready_group) prepared.emplace(std::move(*prefetch.ready_group));
        prefetch.ready_group.reset();
        prefetch.ready_inputs.reset();
      } else {
        inputs = collect_inputs(input_op.complete(), window, flow);
      }

      const auto local_group = local_window_group(window, me, R);
      const auto next_cursor = cursor + window.group_count();
      std::vector<compression::CompressedBlock> window_owners;
      if (cross_card && cross_card->active && R > 1 && window.first_group() > 0) {
        std::vector<std::pair<BlockId, int>> requests;
        for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
          if ((g ^ cross_card->group_xor) >= window.first_group()) continue;
          const int requester = window.executor(g);
          for (std::uint64_t slot = 0; slot < bpg; ++slot)
            requests.emplace_back(it.block_id(g, slot) ^ cross_card->block_xor, requester);
        }
        if (!requests.empty())
          window_owners = fetch_owner_blocks(destination, *cross_card->distribution, me,
                                             exchange, requests);
      }
      auto prepare_window = [&] {
        if (next_cursor >= group_count) return;
        const auto next_group = group_at(next_cursor);
        std::uint64_t coexistence = 0, pending_payload = 0, pending_meta = 0;
        if (window_budget != 0 || kContractChecks) {
          const auto footprints = transient_footprints(
              it, window, current, state, bpg, capacity_bound, me);
          coexistence = std::accumulate(footprints.begin(), footprints.end(),
                                       std::uint64_t{0});
        }
        if (options.host_memory_budget_mb != 0 || kContractChecks) {
          const auto pending_blocks = local_group ? bpg : 0;
          pending_payload = pending_blocks *
              memory::MemoryManager::round_capacity(capacity_bound);
          pending_meta = pending_blocks *
              (sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*));
        }
        const AdmitResult next_res =
            admit_window(it, next_group, scheduler, current, state, options, bpg,
                         capacity_bound, window_budget, me, coexistence, si, controlled,
                         pending_payload, pending_meta);
        // A window whose alias candidate needs a current-stage owner must not
        // overlap its input prefetch with that owner's publication. Owner
        // packets are exchanged at window entry after the owner window has
        // completed.
        bool next_needs_owner = false;
        if (cross_card && cross_card->active && R > 1 &&
            next_res.window.first_group() > 0) {
          for (std::uint64_t g = next_res.window.first_group();
               g < next_res.window.end_group(); ++g) {
            if ((g ^ cross_card->group_xor) < next_res.window.first_group()) {
              next_needs_owner = true;
              break;
            }
          }
        }
        if (next_res.window.group_count() != 0 && next_res.prefetch_ok &&
            !next_needs_owner) {
          // 分支一(可容纳):提交下一窗口输入交换(与当前计算共存)。
          prefetch.window = next_res.window;
          prefetch.flow =
              plan_input_flow(it, prefetch.window, current, state, bpg, me);
          prefetch.op = exchange.begin(std::move(prefetch.flow.outbound));
          prefetch.active = true;
        }
        // 分支二(暂不可容纳):不预取,下一循环在窗口完成后重新准入。

      };

      auto prepare_next = [&](unsigned bank) -> GroupOperation* {
        if (!overlap_groups || !prefetch.active) return nullptr;
        const auto& next = prefetch.window;
        const auto group = local_window_group(next, me, R);
        if (!group) return nullptr;
        const auto g = *group;

        if (!prefetch.op.poll()) return nullptr;

        // Use the shared decoder before the current group starts native
        // compression. Publication stays in the original window order.
        prefetch.ready_inputs.emplace(collect_inputs(prefetch.op.complete(), next, prefetch.flow));
        auto blocks = group_input_blocks(it, g, bpg, *prefetch.ready_inputs, state);
        if (all_zero_inputs(blocks)) return nullptr;
        prefetch.ready_group.emplace(prep, it, g, options, context, capacity_bound,
                                    std::move(blocks), true,
                                    state.reconstruction_gain(), bank, &state);
        return &*prefetch.ready_group;
      };
      auto poll_next = [&] {
        if (prefetch.active && !prefetch.ready_inputs) {
          prefetch.op.poll();
          if constexpr (kProfiling) stats.async_overlap_polls++;
        }
      };

      // Every rank participates in admission before computation, including
      // ranks without a local group in a shortened window.
      prepare_window();
      bool group_computed = false;
      std::vector<compression::CompressedBlock> outputs = compute_window_group(
          si, prep, it, local_group, options, context, inputs, state, bpg, capacity_bound,
          me, stats,
          controlled && !proposal_exact, prepared ? &*prepared : nullptr,
          &group_computed, prepare_next, poll_next);
      if (cross_card && cross_card->active && cross_card->distribution && local_group &&
          group_computed) {
        // Unified alias certification for every rank count and owner locality:
        // decode the owner packet, rotate it in one-block buffers, measure the
        // candidate against the true amplitudes in long double, then let the
        // context re-certify the whole group before replacing any packet.
        // Candidates run in ascending slot order, so a slot-0 candidate is
        // measured before slot 0 is reused as the owner scratch slot.
        const auto group = *local_group;
        std::vector<compression::AliasProposal> proposals;
        const auto owner_group = group ^ cross_card->group_xor;
        if (owner_group < window.first_group()) {
          if (outputs.size() != bpg)
            throw_protocol("cross-card alias group output count mismatch");
          const std::uint64_t amps = it.layout().block_amplitudes();
          struct Candidate {
            std::size_t slot;
            BlockId owner_id;
            const compression::CompressedBlock* owner;
            std::uint64_t saved_bytes;
          };
          std::vector<Candidate> candidates;
          for (std::uint64_t slot = 0; slot < bpg; ++slot) {
            const auto& block = outputs[slot];
            if (block.meta.codec == compression::kCodecOrbitAlias) continue;
            const auto previous = communication::envelope_header_size(block.meta) +
                                  block.meta.payload_len;
            constexpr auto alias_size = communication::kEnvelopePrefixSize +
                                        compression::kOrbitAliasParamsBytes;
            if (previous <= alias_size) continue;
            const BlockId owner_id = it.block_id(group, slot) ^ cross_card->block_xor;
            const compression::CompressedBlock* owner = nullptr;
            if (cross_card->distribution->holder(owner_id) == me) {
              if (!destination.is_held(owner_id))
                throw_protocol("alias owner packet is not yet published: " +
                               std::to_string(owner_id));
              owner = &destination.read_held(owner_id);
            } else {
              const auto found = std::find_if(
                  window_owners.begin(), window_owners.end(),
                  [&](const compression::CompressedBlock& packet) {
                    return packet.id == owner_id;
                  });
              if (found == window_owners.end())
                throw_protocol("cross-card alias owner packet missing for block " +
                               std::to_string(owner_id));
              owner = &*found;
            }
            if (owner->meta.codec == compression::kCodecOrbitAlias) continue;
            if (owner->meta.amplitude_count != amps) continue;
            candidates.push_back({static_cast<std::size_t>(slot), owner_id, owner,
                                  previous - alias_size});
          }
          if (!candidates.empty()) {
            std::vector<StateAmplitude> input(amps), owner_amps(amps), reconstructed(amps);
            context.synchronize();
            auto& manager = memory::MemoryManager::instance();
            for (const auto& candidate : candidates) {
              context.read_workspace_range(
                  candidate.slot * amps, reinterpret_cast<std::byte*>(input.data()),
                  amps * sizeof(StateAmplitude));
              const auto& owner = *candidate.owner;
              if (owner.payload.tier == MemoryTier::kDevice && owner.meta.payload_len) {
                context.upload_block_device(0, owner.meta, manager.device_read(owner.payload),
                                            owner.meta.payload_len);
              } else {
                context.upload_block(0, owner.meta,
                                     reinterpret_cast<const std::byte*>(
                                         memory::block_payload_read(owner)),
                                     owner.meta.payload_len);
              }
              context.decode_block(0, owner.meta);
              context.read_workspace_range(
                  0, reinterpret_cast<std::byte*>(owner_amps.data()),
                  amps * sizeof(StateAmplitude));
              for (std::uint64_t j = 0; j < amps; ++j) {
                const std::uint64_t source = j ^ cross_card->local_xor;
                reconstructed[j] = orbit_alias_table::rotate_alias_value(
                    owner_amps[source],
                    (candidate.owner_id << state.layout().block_qubits) | source,
                    cross_card->mask.parity, cross_card->mask.phase);
              }
              auto quality = alias_block_quality(input.data(), reconstructed.data(), amps);
              if (quality.moments.nonfinite != 0) continue;
              compression::AliasProposal proposal;
              proposal.slot = static_cast<std::uint32_t>(candidate.slot);
              proposal.quality = quality;
              proposal.replacement = compression::OrbitAliasParams{
                  candidate.owner_id, cross_card->mask.parity,
                  static_cast<std::uint32_t>(cross_card->local_xor),
                  static_cast<std::uint8_t>(cross_card->mask.phase)};
              proposal.saved_bytes = candidate.saved_bytes;
              proposals.push_back(std::move(proposal));
            }
          }
        }
        const auto accepted =
            context.finalize_cross_card_alias_group(group, outputs, proposals);
        if (accepted > 0) {
          stats.aliases_committed += accepted;
          for (const auto& proposal : proposals)
            if (cross_card->distribution->holder(
                    std::get<compression::OrbitAliasParams>(proposal.replacement).owner) != me)
              ++stats.aliases_cross_rank_committed;
        }
      }
      if (group_order && local_group) {
        const auto count_aliases = [&outputs] {
          std::size_t n = 0;
          for (const auto& block : outputs)
            if (block.meta.codec == compression::kCodecOrbitAlias) ++n;
          return n;
        };
        const auto before = count_aliases();
        context.finalize_orbit_alias_group(*local_group, outputs);
        stats.aliases_committed += count_aliases() - before;
      }
      context.end_group();
      publish_outputs(destination, options, std::move(outputs), block_bytes, capacity_bound,
                      controlled ? &packet_totals : nullptr);
      // 撤销:我发出的旧记录(发送已完成 = 最后一次使用)。
      if (source_retirement) {
        for (auto group = window.first_group(); group < window.end_group(); ++group)
          for (std::uint64_t slot = 0; slot < bpg; ++slot)
            source_retirement->consume(it.block_id(group, slot));
        source_retirement->finish_window(prepared.has_value());
      } else if (!controlled) {
        for (const BlockId id : flow.sent_ids) state.retract(id);
      }
      if constexpr (kProfiling) {
        stats.host_peak_transient_bytes =
            memory::MemoryManager::instance().peak_transient(state.storage_set());
      }

      cursor = next_cursor;
    }
  if (source_retirement) source_retirement->finish_stage(si);
  return packet_totals;
}

}  // namespace

StageDistribution execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                                      const Options& options, ExecutionContext& context,
                                      communication::BlockExchange& exchange,
                                      const WindowScheduler& scheduler,
                                      const std::vector<pauli_orbit::Mask>* orbit_masks,
                                      std::complex<double>* common_phase, StageCaptureFn stage_capture,
                                       void* stage_capture_user) {
  validate_plan_for_execute(plan, state.layout(), options);
  {
    const auto matrix = compression::validate_native_matrix(
        options, plan.layout.num_qubits, plan.config, plan.layout.num_blocks());
    if (!matrix.ok) throw UniformConfigError(matrix.error);
  }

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
  RunStats& stats = context.stats();

  // 当前分布:初始轮转;每 Stage 完成后演化为该 Stage 的 executor 分布。
  // Stage 内组不相交 ⇒ 窗口 N+1 的输入源仍是上一 Stage 的分布(未被本
  // Stage 更早窗口触碰),源推导因此静态可靠。
  StageDistribution current = StageDistribution::initial(plan.layout, R);

  // codec 合约由 Options::validate 保证仅 native/raw,故 native 与"受控"恒等;
  // 循环内每 stage 的确切语义由 StageMode 表达,不再层层派生布尔。
  const bool native_codec = supports_certified_compression(options);
  if (native_codec &&
      (!compression::unified_window::guarded_requested() ||
       !compression::unified_window::affine_requested() ||
       compression::unified_window::mode() != compression::unified_window::Mode::legacy_credit))
    throw std::invalid_argument("native compression requires the guarded window budget configuration");
  const auto strategy = options.fidelity_strategy;
  if (me == 0 && native_codec)
    std::fprintf(stderr,"COMPQSIM_DITHER_GRID mode=shifted recovery=1\n");
  if (me == 0)
    std::fprintf(stderr,"COMPQSIM_ACCOUNTING accumulation=%s\n",
                 strategy == FidelityStrategy::kTriangle ? "triangle" : "rss");
  compression::ErrorController controller(native_codec ? options.fidelity_error_budget : 0.,
                                          plan.stages.size(), strategy);

  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const float input_reconstruction_gain = state.reconstruction_gain();
    const Stage& stage = plan.stages[si];
    const PreparedGateGroup prep(stage, b, common_phase);
    BlockGroupIterator it(plan.layout, stage.inner);
    const auto orbit_mask = orbit_masks ? orbit_masks->at(si) : pauli_orbit::Mask{};
    auto proposal = native_codec ? controller.proposal() : compression::TrialProposal{};
    // Probe the certified stage quote before mode selection. When the
    // envelope cannot be constructed at this budget, run the exact stage
    // instead: delta (the cumulative loss limit) is retained and only tau is
    // zeroed. This is a pure function of the plan, options and the globally
    // reduced controller state, so every rank decides identically without a
    // new collective. Domain violations are deferred into the reservation
    // error path below, preserving the coordinated failure.
    bool exact_fallback = false;
    std::optional<stage_fidelity::StageOffers> stage_offers;
    std::string offers_error;
    if (native_codec && !proposal.exact) {
      try {
        const auto probe_bmax = stage_block_bound(plan.layout, stage.inner, R);
        const auto probe_bound = compression::numeric_bound(b, probe_bmax, R);
        stage_offers = stage_fidelity::make_stage_offers(
            options.fidelity_error_budget, controller, proposal, plan.stages.size(),
            probe_bound);
        if (!stage_offers) {
          exact_fallback = true;
          proposal.exact = true;
          proposal.tau = 0.0;
          if (me == 0)
            std::fprintf(stderr,
                         "STAGE_EXACT_FALLBACK stage=%zu budget=%.17g delta=%.17g: "
                         "certified envelope not constructible\n",
                         si, options.fidelity_error_budget, proposal.delta);
        }
      } catch (const std::exception& error) {
        offers_error = error.what();
      }
    }
    const StageMode mode = !native_codec ? StageMode::kRaw
                                         : (proposal.exact ? StageMode::kNativeExact
                                                           : StageMode::kNativeLossy);
    std::optional<pauli_orbit::GroupSchedule> group_order;
    CrossCardAliasPlan cross_card;
    if (mode != StageMode::kRaw && orbit_mask.known && orbit_mask.flip) {
      const bool last_stage = si + 1 == plan.stages.size();
      pauli_orbit::GroupSchedule candidate(it, orbit_mask.flip);
      const std::uint32_t block_bits = it.layout().block_qubits;
      if ((R == 1 && block_bits == 16) ||
          (R > 1 && last_stage && candidate.group_xor() == 0)) {
        group_order.emplace(candidate);
      } else if (block_bits <= 16 && candidate.group_xor() != 0 &&
                 options.fidelity_layout == FidelityLayout::kInterleaved &&
                 (R > 1 || block_bits < 16)) {
        cross_card.active = true;
        cross_card.mask = orbit_mask;
        cross_card.group_xor = candidate.group_xor();
        cross_card.local_xor = candidate.local_xor();
        cross_card.block_xor = orbit_mask.flip >> b;
      }
    }
    const std::uint64_t bpg = it.blocks_per_group();
    // 有效工作集范围 = 当前 Stage 的组规模(Gate/Scale/扫描按此作用)。
    context.set_valid_range(bpg << b);

    const auto stage_start = std::chrono::steady_clock::now();
    auto next_distribution = StageDistribution(plan.layout, stage.inner, R, scheduler.policy());
    cross_card.distribution = &next_distribution;
    std::vector<std::pair<BlockId, BlockId>> alias_table_refs;
    if (mode != StageMode::kRaw && R > 1) {
      const auto alias_table = build_alias_table(state);
      // The executor of the alias block's group this stage is the rank that
      // will reload it; fetch each remote owner only to that rank.
      std::vector<std::pair<BlockId, int>> requests;
      for (const auto& entry : alias_table) {
        const int executor = next_distribution.holder(entry.alias);
        if (current.holder(entry.owner) == executor) {
          // Locally served read: the executor reloads the owner from the
          // owner holder's source state, so retirement must gate on it.
          alias_table_refs.emplace_back(entry.alias, entry.owner);
        } else {
          // Remote read: discharged by the targeted transfer below.
          requests.emplace_back(entry.owner, executor);
        }
      }
      std::vector<compression::CompressedBlock> owners;
      if (!requests.empty())
        owners = fetch_owner_blocks(state, current, me, exchange, requests);
      context.replace_remote_alias_owners(std::move(owners));
    }
    compression::NumericBound stage_bound;
    std::unique_ptr<CompressedState> candidate;
    if (mode != StageMode::kRaw) {
      candidate = std::make_unique<CompressedState>(plan.layout, me, R,
                                                    communication::allocate_run_id());
      std::string reservation_error;
      try {
        const auto stage_bmax = stage_block_bound(plan.layout, stage.inner, R);
        std::uint64_t max_held = 0;
        for (int rank = 0; rank < R; ++rank)
          max_held = std::max(max_held, next_distribution.held_count(rank));
        if (stage_bmax < max_held)
          throw std::logic_error("stage block bound is below the distribution held_count");
        CompressionStageConfig stage_config;
        stage_config.stage = si;
        stage_config.expected_blocks = stage_bmax;
        stage_config.held_blocks = next_distribution.held_count(me);
        stage_config.blocks_per_group = bpg;
        stage_config.rank_count = R;
        stage_config.exact = proposal.exact;
        stage_config.numeric_bound = compression::numeric_bound(b, stage_bmax, R);
        stage_bound = stage_config.numeric_bound;
        if (!offers_error.empty())
          throw std::logic_error(offers_error);
        if (!proposal.exact) {
          if (!stage_offers)
            throw std::logic_error("guarded stage quote was not probed before reservation");
          stage_config.offer = stage_offers->window;
          stage_config.affine = stage_offers->affine;
          stage_config.energy_lower_bound = std::exp(controller.used_log_norm_lower());
          stage_config.amplitudes = plan.layout.num_blocks() * plan.layout.block_amplitudes();
          const auto& affine = stage_config.affine;
          const auto& offer = stage_config.offer;
          std::fprintf(stderr,"UNIFIED_GUARDED_OFFER stage=%zu direction=%.17Lg slope=%.17Lg target=%.17Lg\n",
                       proposal.stage,affine.direction,affine.slope,affine.target);
          if (me == 0) std::fprintf(stderr,
              "PAIR_OFFER stage=%zu attempt=0 direction=%.17g norm_lo=%.17g norm_hi=%.17g\n",
              si,offer.direction,offer.norm_lo,offer.norm_hi);
        }
        context.begin_compression_stage(stage_config);
        if (!proposal.exact && !context.certified_stage_limits())
          throw std::logic_error("guarded stage was not initialized before window publication");
      } catch (const std::exception& error) {
        reservation_error = error.what();
      }
      if (!communication::allreduce_and(reservation_error.empty())) {
        throw UniformConfigError("stage quality reservation failed: " +
            (reservation_error.empty() ? std::string("peer rank resource limit") : reservation_error));
      }
    }
    CompressedState& destination = mode != StageMode::kRaw ? *candidate : state;
    const auto native_before = stats.native_compress_calls;
    const auto native_planes_before = stats.native_planes;
    const auto comp_before = stats.codec_compress_ms;
    const auto validation_before = stats.codec_validation_ms;
    const auto* attempt_order =
        group_order && mode == StageMode::kNativeLossy ? &*group_order : nullptr;
    if (orbit_masks) {
      context.configure_orbit_group_order(
          attempt_order ? orbit_mask : pauli_orbit::Mask{},
          attempt_order ? attempt_order->group_xor() : 0,
          attempt_order ? attempt_order->slot_xor() : 0,
          attempt_order ? attempt_order->local_xor() : 0);
    }
#if COMPQSIM_HAS_HIP
    const bool final_proof=mode != StageMode::kRaw && R==1 && me==0 && compression::shadow_debit_enabled();
    if (final_proof) compqsim_final_proof_begin(si,0u);
#else
    constexpr bool final_proof = false;
#endif

    if (final_proof) {
      const auto highest_bit = [](std::uint64_t bits) {
        std::uint64_t pivot = 0;
        for (; bits; bits >>= 1) pivot = pivot ? pivot << 1 : 1;
        return pivot;
      };
      std::uint64_t selector = 0;
      if (attempt_order) {
        const auto group_pivot = highest_bit(attempt_order->group_xor());
        const auto slot_pivot = group_pivot ? 0 : highest_bit(attempt_order->slot_xor());
        selector = it.block_id(group_pivot, slot_pivot) ^ it.block_id(0, 0);
      }
      std::fprintf(stderr,"PROOF_PREKEY_ALIAS stage=%zu trial=%u blocks=%zu selector=%llu "
          "block_xor=%llu local_xor=%llu parity=%llu phase=%u\n",
          si,0u,std::size_t(plan.layout.num_blocks()),static_cast<unsigned long long>(selector),
          static_cast<unsigned long long>(selector ? orbit_mask.flip >> b : 0),
          static_cast<unsigned long long>(selector ? attempt_order->local_xor() : 0),
          static_cast<unsigned long long>(selector ? orbit_mask.parity : 0),selector ? orbit_mask.phase : 0u);
    }
    context.configure_cross_card_alias(cross_card.active && mode == StageMode::kNativeLossy);
    const auto packet_totals = run_window_pipeline(
        it, prep, current, state, destination, options, context, exchange, scheduler,
        si, mode, attempt_order,
        cross_card.active && mode == StageMode::kNativeLossy ? &cross_card : nullptr,
        mode != StageMode::kRaw && R > 1 ? &alias_table_refs : nullptr);

    if constexpr (kContractChecks) {
      verify_stage_distribution(it, next_distribution, destination, bpg, me);
    }
    if (mode != StageMode::kRaw) {
      context.synchronize();

      auto quality_blocks = context.take_trial_quality();
      if (final_proof && !quality_blocks.empty()) {
        std::size_t cursor=0;
        for (std::uint64_t g=0;g<it.group_count();++g) {
          for (std::uint64_t slot=0;slot<bpg;++slot) {
            const auto id=it.block_id(g,slot);
            const auto& packet=destination.read_held(id);
            const auto& m=quality_blocks.at(cursor++).moments;
            const auto* alias=std::get_if<compression::OrbitAliasParams>(&packet.meta.params);

            if (alias) std::fprintf(stderr,"PROOF_ALIAS_META stage=%zu trial=%u block=%llu owner=%llu "
                "local_xor=%llu parity=%llu phase=%u\n",si,0u,
                static_cast<unsigned long long>(id),static_cast<unsigned long long>(alias->owner),
                static_cast<unsigned long long>(alias->local_xor),static_cast<unsigned long long>(alias->parity),
                unsigned(alias->phase));
            std::fprintf(stderr,"PROOF_FINAL stage=%zu trial=%u block=%llu kind=%s owner=%llu "
                "n=%.17g q=%.17g e=%.17g bad=%llu bytes=%llu mr=%.17g mi=%.17g\n",si,0u,
                static_cast<unsigned long long>(id),packet.meta.codec.c_str(),
                static_cast<unsigned long long>(alias ? alias->owner : id),m.n,m.o,m.e,
                static_cast<unsigned long long>(m.nonfinite),
                static_cast<unsigned long long>(packet.meta.payload_len),m.d_re,m.d_im);
          }
        }
        if (cursor!=quality_blocks.size()) throw std::logic_error("compqsim: final proof quality order mismatch");
      }
      auto& manager = memory::MemoryManager::instance();
      const std::string quality_key = "trial-quality:" + std::to_string(candidate->storage_set());
      manager.note_external_host_usage(quality_key, quality_blocks.capacity() * sizeof(compression::BlockQuality));
      const auto raw_quality = reduce_quality(quality_blocks, plan.layout.num_blocks(), stage_bound);
      if (me==0 && compression::shadow_debit_enabled())
        std::fprintf(stderr,"SHADOW_STAGE_N stage=%zu attempt=%u input_energy=%.17g\n",
                     si,0u,raw_quality.moments.n);
      std::vector<compression::BlockQuality>().swap(quality_blocks);
      manager.note_external_host_usage(quality_key, 0);

      const auto limits = context.certified_stage_limits();
      const auto assessment = stage_fidelity::assess_stage(
          limits.value_or(stage_fidelity::CertifiedStageLimits{}), controller, proposal, raw_quality,
          plan.layout.num_blocks() * plan.layout.block_amplitudes(), proposal.exact || limits.has_value(),
          mode != StageMode::kRaw && compression::unified_window::stage_gain_requested());
      double audit_gate_log_ratio = 0.0;
      if (compression::norm_audit_enabled()) {
        double energies[2] = {0.0, 0.0};
        context.audit_take_gate_energies(energies[0], energies[1]);
        communication::allreduce_sum_f64_span(energies, 2);
        if (energies[0] > 0.0 && energies[1] > 0.0)
          audit_gate_log_ratio = std::log(energies[1] / energies[0]);
      }
      const auto& quality = assessment.quality;
      const auto gain = assessment.gain;
      if (assessment.use_gain) candidate->set_reconstruction_gain(gain);
      if (assessment.stage_gain) {
        const auto& moments = raw_quality.moments;
        std::fprintf(stderr,"PROOF_STAGE_GAIN stage=%zu raw=%d gain=%.9g n=%.17g q=%.17g e=%.17g "
            "cap=%.17Lg target=%.17Lg packet=%d gain_ok=%d audit=%d\n",si,int(assessment.keep_raw),
            double(gain),moments.n,moments.o,moments.e,assessment.gain_residual_cap,assessment.gain_target,
            int(assessment.packet),int(assessment.certified_gain),int(assessment.audit));
      }
      if (mode != StageMode::kRaw)
        std::fprintf(stderr,"UNIFIED_CERTIFIED_COMMIT stage=%zu exact=%d packet=%d gain=%d audit=%d retire=%d\n",
            si,int(proposal.exact),int(assessment.packet),int(assessment.certified_gain),int(assessment.audit),
            int(mode != StageMode::kRaw));
      if (!assessment.accepted())
        throw_protocol("certified stage proof or final audit failed");

      if (final_proof) std::fprintf(stderr,"PROOF_COMMIT stage=%zu trial=0 accepted=1 gain=%.17g exact=%d "
          "blocks=%zu n=%.17g q=%.17g e=%.17g alpha=%.17g\n",si,
          double(gain),int(proposal.exact),std::size_t(plan.layout.num_blocks()),
          raw_quality.moments.n,raw_quality.moments.o,raw_quality.moments.e,quality.alpha);
      CompressionTrialStats trial;
      trial.stage = si;
      trial.accepted = true;
      trial.feasible = true;
      trial.exact = proposal.exact;
      trial.exact_fallback = exact_fallback;
      trial.tau = proposal.tau;
      trial.relative_l2 = quality.relative_l2;
      trial.angle = quality.alpha;
      trial.log_norm = quality.log_norm;
      trial.unscaled_angle = raw_quality.alpha;
      trial.unscaled_log_norm = raw_quality.log_norm;
      trial.unscaled_relative_l2 = raw_quality.relative_l2;
      trial.input_reconstruction_gain = input_reconstruction_gain;
      trial.reconstruction_gain = gain;
      trial.norm_gain_active = assessment.use_gain;
      if (assessment.use_gain) {
        trial.norm_gain_alpha_roundoff = assessment.gain_quality.alpha_roundoff;
        trial.norm_gain_log_norm_lower = assessment.gain_quality.log_norm_lower;
        trial.norm_gain_log_norm_upper = assessment.gain_quality.log_norm_upper;
        trial.norm_gain_relative_l2_upper = assessment.gain_quality.relative_l2_upper;
      }
      trial.raw_bytes = plan.layout.num_blocks() * block_bytes;
      std::uint64_t counts[4] = {packet_totals.bytes, stats.native_compress_calls - native_before,
          stats.native_planes - native_planes_before, packet_totals.retained_streams};
      communication::allreduce_sum_u64_span(counts, 4);
      trial.state_metadata_bytes = candidate->state_metadata_bytes();
      trial.stored_bytes = counts[0] + trial.state_metadata_bytes;
      trial.native_compress_calls = counts[1];
      trial.native_encode_streams = counts[2];
      trial.native_planes = counts[3];
      if (compression::norm_audit_enabled()) {
        trial.gate_log_norm_ratio = audit_gate_log_ratio;
        trial.codec_log_norm_ratio = trial.log_norm;
      }
      double times[4] = {std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - stage_start).count(),
          stats.codec_compress_ms - comp_before, stats.codec_validation_ms - validation_before,
          packet_totals.max_bound};
      communication::allreduce_max_f64_span(times, 4);
      trial.wall_ms = times[0];
      trial.compression_ms = times[1];
      trial.validation_ms = times[2];

      std::swap(state, *candidate);
      controller.commit(quality);
      communication::session_barrier();
      trial.cumulative_log_norm_lower = controller.used_log_norm_lower();
      trial.cumulative_log_norm_upper = controller.used_log_norm_upper();
      trial.certificate_lower = std::exp(controller.used_log_norm_lower()) *
                                std::pow(std::cos(controller.used_angle()), 2);
      trial.certificate_upper = std::exp(controller.used_log_norm_upper());
      stats.compression_trials.push_back(trial);
      stats.stage_storage.push_back({si, trial.raw_bytes, trial.stored_bytes});
      stats.encode_round_error_bounds.push_back(times[3]);
    } else {
      stats.stage_storage.push_back({si, plan.layout.num_blocks() * block_bytes,
          plan.layout.num_blocks() * (block_bytes + communication::kEnvelopePrefixSize) +
              state.state_metadata_bytes()});
      stats.encode_round_error_bounds.push_back(0.0);
    }
    if (stage_capture) stage_capture(stage_capture_user, si, state);
    current = std::move(next_distribution);
    if constexpr (kProfiling) stats.stages++;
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
