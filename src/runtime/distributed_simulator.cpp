// simulate():公共执行入口的分布式(SPMD 集体)装配。
// 本实现位于 compqsim_dist(COMPQSIM_WITH_MPI=ON);CPU 无 MPI 构建由
// simulate_stub 提供编译期互斥的报错实现。
//
// 集体契约:面向可信 SPMD 调用,各 rank 以相同 circuit/options
// 调用;正式构建不验证该前提(计划指纹/物理唯一性检查仅契约构建执行)。
// 流程:会话检查 → 校验(执行区外,一致)→ [契约]物理唯一性 → 规划
// + [契约]指纹校验 → context 创建 → 分片初始化 → 有界窗口执行
// → 统计归约 → 结果构造(结果身份 run_id 分配,无通信)。
//
// 错误边界(两构建一致):执行区覆盖设备解析到结果构造全程;
// UniformConfigError(可证全体一致的封闭站点)→ 普通重抛(CLI rc=2 经
// invalid_argument 基类保持);其余一切失败(可能单 rank 的分配/HIP/MPI/
// 协议错误)→ 本 rank 诊断 + MPI_Abort(42),不做集体协调恢复。
#include "compqsim/simulator.hpp"

#include <complex>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "build_config.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/execution_session.hpp"
#include "planner/circuit_simplifier.hpp"
#include "planner/planner.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/memory_payload_port.hpp"
#include "runtime/result_parts.hpp"
#include "runtime/distribution.hpp"
#include "core/errors.hpp"
#include "core/fnv1a.hpp"
#include "runtime/plan_digest.hpp"
#include "runtime/runtime.hpp"
#include "runtime/simulate_internal.hpp"
#include "compression/compression_env.hpp"
#include "compression/native_matrix.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_driver.hpp"
#if COMPQSIM_HAS_HIP
#include "runtime/parity_selection.hpp"
#endif

namespace compqsim {
namespace {

// 打包归约:同类型同操作的字段一次 Allreduce。字段布局
// 只在本函数定义(写入与读回成对相邻);RunStats 增删字段时只改这里。
// 仅统计构建(COMPQSIM_ENABLE_PROFILING)在 simulate 集合区调用。
// 归约口径(与 benchmark 语义一致):
//   sum  = 全局总量(载荷/池/计数各 rank 相加有意义);
//   max  = 作业耗时/瞬态峰值(慢 rank 决定墙钟)。
// 归约后 RunStats 不再保留"每 rank"视图;各 rank 峰值细分与同一时刻的
// 全局峰值需要对齐采样,属诊断接口后续项,不得以 sum 冒充。
// One mapping table per reduction kind. Adding a collected field requires one
// table entry instead of a matching array slot and assignment in three places.
constexpr std::uint64_t RunStats::* kSummedStats[] = {
    &RunStats::groups,
    &RunStats::blocks_materialized,
    &RunStats::blocks_encoded,
    &RunStats::encode_calls_raw,
    &RunStats::encode_calls_lossy,
    &RunStats::raw_fallbacks,
    &RunStats::bytes_h2d,
    &RunStats::bytes_d2h,
    &RunStats::persistent_payload_bytes,
    &RunStats::persistent_reserved_bytes,
    &RunStats::pool_idle_retained_bytes,
    &RunStats::device_resident_bytes,
    &RunStats::device_spill_count,
    &RunStats::async_overlap_polls,
    &RunStats::oom_events,
    &RunStats::oom_recovered,
    &RunStats::oom_spilled,
    &RunStats::device_reuse_hits,
};

constexpr std::uint64_t RunStats::* kMaxStats[] = {
    &RunStats::stages,
    &RunStats::host_peak_transient_bytes,
    &RunStats::device_pool_peak_bytes,
};

constexpr double RunStats::* kMaxTimings[] = {
    &RunStats::init_wall_ms,
    &RunStats::execute_wall_ms,
    &RunStats::host_submit_ms,
    &RunStats::device_ms,
};

// Lossy-codec always-collected counters (summed) and codec timings (max).
// Field order in the packed spans is defined by these tables only.
constexpr std::uint64_t RunStats::* kLossySummedStats[] = {
    &RunStats::native_compress_calls,
    &RunStats::native_planes,
    &RunStats::abs_rejections,
    &RunStats::attempted_groups,
    &RunStats::native_batched_encode_streams,
    &RunStats::native_batched_reload_streams,
    &RunStats::native_batched_scan_blocks,
    &RunStats::native_batched_quality_blocks,
    &RunStats::aliases_committed,
    &RunStats::transfer_payload_bytes,
    &RunStats::alias_owner_cache_hits,
};
constexpr std::uint64_t GatePlanHits::* kGatePlanHitFields[] = {
    &GatePlanHits::phase,   &GatePlanHits::permutation, &GatePlanHits::counted,
    &GatePlanHits::axial,   &GatePlanHits::plain,       &GatePlanHits::mapped,
    &GatePlanHits::duo,     &GatePlanHits::perm_mix,    &GatePlanHits::single,
};
constexpr double RunStats::* kLossyMaxTimings[] = {
    &RunStats::codec_compress_ms,
    &RunStats::codec_validation_ms,
    &RunStats::codec_decode_ms,
    &RunStats::codec_prepare_ms,
};

void reduce_global_stats(RunStats& stats) {
  constexpr std::size_t kSumCount = sizeof(kSummedStats) / sizeof(kSummedStats[0]);
  constexpr std::size_t kMaxCount = sizeof(kMaxStats) / sizeof(kMaxStats[0]);
  constexpr std::size_t kTimingCount = sizeof(kMaxTimings) / sizeof(kMaxTimings[0]);
  std::uint64_t sums[kSumCount];
  for (std::size_t i = 0; i < kSumCount; ++i) sums[i] = stats.*(kSummedStats[i]);
  communication::allreduce_sum_u64_span(sums, kSumCount);
  for (std::size_t i = 0; i < kSumCount; ++i) stats.*(kSummedStats[i]) = sums[i];

  std::uint64_t maxima[kMaxCount];
  for (std::size_t i = 0; i < kMaxCount; ++i) maxima[i] = stats.*(kMaxStats[i]);
  communication::allreduce_max_u64_span(maxima, kMaxCount);
  for (std::size_t i = 0; i < kMaxCount; ++i) stats.*(kMaxStats[i]) = maxima[i];

  double timings[kTimingCount];
  for (std::size_t i = 0; i < kTimingCount; ++i) timings[i] = stats.*(kMaxTimings[i]);
  communication::allreduce_max_f64_span(timings, kTimingCount);
  for (std::size_t i = 0; i < kTimingCount; ++i) stats.*(kMaxTimings[i]) = timings[i];
}

}  // namespace

SimulationResult simulate(const Circuit& circuit, const Options& options) {
  // 公共入口 = 内部 SPMD 装配的默认策略委托(executor 轮转)。
  return detail::simulate_spmd(circuit, options, ExecutorPolicy::kRoundRobin);
}

namespace detail {

SimulationResult simulate_spmd(const Circuit& circuit, const Options& options,
                               ExecutorPolicy executor_policy,
                               StageCaptureFn stage_capture, void* stage_capture_user) {
  // 守卫与一致配置校验(可信相同输入下确定性)在执行区之外,普通抛出。
  if (!execution_session_active()) {
    throw_invalid(
        "simulate: execution session not initialized (call initialize_execution_session "
        "first; every rank must do so)");
  }
  const ExecutionSessionInfo info = execution_session_info();
  const int R = info.size;

  // ---- 启动校验(所有 rank、Raw/Native 两路径一致执行)----
  // 任何可能因 rank 不同而失败的本地检查(配置/env/hints/计划/支持矩阵)
  // 都在这里转成结果,不提前抛出;随后用一次 AND 与一次摘要 MIN/MAX 汇总,
  // 避免某个 rank 在集合点之前退出导致其余 rank 挂起。
  compression::CompressionEnvironmentDescription env;
  compression::RuntimeSwitches runtime_switches;
  ExecutionPlan execution_plan;
  std::vector<pauli_orbit::Mask> orbit_masks;
  std::optional<Circuit> simplified_circuit;
  const Circuit* effective_circuit = &circuit;
  int selected_device = -1;
#if COMPQSIM_HAS_HIP
  std::optional<NativePlanLimits> limits;
  bool adaptive_native = false;
#endif
  compression::TemplateHintsParse parsed_hints;
  std::string startup_error;
  std::uint64_t startup_digest = 0;
  const auto check_plan = [&] {
    const compression::NativeMatrixCheck matrix = compression::validate_native_matrix(
        options, effective_circuit->num_qubits, execution_plan.config.block_qubits,
        execution_plan.layout.num_blocks());
    if (!matrix.ok) throw UniformConfigError(matrix.error);
    if (options.codec != "raw")
      orbit_masks = pauli_orbit::stage_masks(*effective_circuit, execution_plan);
    std::vector<std::size_t> stage_cuts;
    stage_cuts.reserve(execution_plan.stages.size());
    for (const auto& stage : execution_plan.stages)
      stage_cuts.push_back(stage.last_op);
    parsed_hints = compression::parse_template_hints(
        options.template_hints_path, circuit.num_qubits, stage_cuts,
        execution_plan.layout.block_qubits);
    if (!parsed_hints.ok) throw UniformConfigError(parsed_hints.error);
#if COMPQSIM_HAS_HIP
    // Explicit memory budgets are validated from the same context estimate the
    // allocator uses, so a budget rejection is a clean collective config error.
    // The adaptive probe also resolves an automatic device. Only a still
    // unbound device uses the configured quota as its admission upper bound.
    if (options.device_memory_budget_mb != 0 || options.host_memory_budget_mb != 0) {
      auto& manager = memory::MemoryManager::instance();
      ContextMemorySnapshot snapshot;
      snapshot.rank_count = static_cast<std::size_t>(R);
      const std::uint64_t device_budget = options.device_memory_budget_mb
          ? (std::uint64_t(options.device_memory_budget_mb) << 20)
          : std::numeric_limits<std::uint64_t>::max();
      const int device = selected_device >= 0 ? selected_device : options.device_id;
      if (device >= 0) {
        const auto occupied = manager.device_occupied_bytes(device) - manager.reclaimable_bytes(device);
        snapshot.device_room_bytes =
            device_budget > occupied ? device_budget - occupied : 0;
      } else {
        snapshot.device_room_bytes = device_budget;
      }
      const std::uint64_t host_budget = options.host_memory_budget_mb
          ? (std::uint64_t(options.host_memory_budget_mb) << 20)
          : std::numeric_limits<std::uint64_t>::max();
      const std::uint64_t host_used = manager.host_usage().occupied_bytes();
      snapshot.host_room_bytes = host_budget > host_used ? host_budget - host_used : 0;
      const ContextMemoryEstimate estimate = estimate_context_memory(
          options, execution_plan, snapshot,
          runtime_switches.norm_audit && options.codec == "native");
      if (estimate.device_bytes > snapshot.device_room_bytes ||
          estimate.host_bytes > snapshot.host_room_bytes)
        throw UniformConfigError(
            "execution context memory demand exceeds the configured budget");
    }
#endif
    // 指纹第一参数故意用原始 circuit(而非化简电路):与下方由化简电路
    // 生成的 execution_plan 一同哈希,原始输入差异在摘要层不可见化简。
    startup_digest = compression::combine_startup_digest(
        compression::combine_startup_digest(
            plan_fingerprint(circuit, execution_plan, options),
            compression::combine_startup_digest(env.digest, parsed_hints.content_hash)),
        admission_participates(options.window_host_budget_mb,
                               options.host_memory_budget_mb, kContractChecks)
            ? 1
            : 0);
  };
  try {
    validate_circuit(circuit);
    env = compression::describe_compression_environment();
    if (!env.ok) throw UniformConfigError(env.error);
    runtime_switches = compression::runtime_switches(env);
    // 复用 Planner 的位宽/配置检查(与原规划入口同一配置错误):公共校验
    // 允许声明远超 63 位的电路,而化简器按位宽分配 O(n) 状态,必须先以
    // 该检查拒绝超宽电路,避免在规划拒绝之前先做大分配。plan() 随后
    // 仍会复检(并解析跨 rank 的默认组宽),此处仅提前同一检查。
    static_cast<void>(resolve_plan_config(options, circuit.num_qubits));
    // 电路语义化简(纯 CPU 确定性预处理,各 rank 同输入必然同输出):
    // 化简保持 ops 长度/位置,执行计划、Alias 与验证统一消费化简电路;
    // 启动摘要仍哈希原始电路 + 由化简电路生成的计划,rank 间原始输入差异
    // 不被化简掩盖。用户显式提供 template hints 时跳过化简:提示文件的
    // stage_cuts 与实际执行计划严格绑定,化简改变的阶段边界不在首版重绑。
    if (options.template_hints_path.empty()) {
      simplified_circuit = simplify_circuit(circuit);
      if (simplified_circuit) effective_circuit = &*simplified_circuit;
    }
#if COMPQSIM_HAS_HIP
    // Explicit hints bind to fixed cuts. Bounded host windows use separate admission.
    adaptive_native =
        effective_circuit->num_qubits > kDefaultGroupQubits &&
        options.block_qubits < 29 && options.block_qubits <= effective_circuit->num_qubits &&
        options.codec == "native" &&
        options.fidelity_layout == FidelityLayout::kInterleaved &&
        options.template_hints_path.empty() && !options.window_host_budget_mb &&
        !options.host_memory_budget_mb;
    if (adaptive_native) {
      Options local = options;
      try {
        local.device_id = resolve_device_id(options.device_id, available_device_count(),
                                            info.local_rank);
        limits = native_plan_limits(local, runtime_switches.norm_audit);
      } catch (const UniformConfigError&) {
        // Pure parameter guards stay coordinated configuration errors and
        // return through startup_error.
        throw;
      } catch (const std::exception& e) {
        // Device-state / local planning failures are execution-class: fail
        // the job with rank diagnostics instead of coordinating them into a
        // UniformConfigError through startup_error.
        std::fprintf(stderr,
                     "[rank %d] compqsim: unrecoverable adaptive planning failure: %s\n",
                     info.rank, e.what());
        std::fflush(stderr);
        communication::session_abort(42);
      }
      limits->topology = communication::session_topology();
      if (info.node_count > 1) {
        limits->exchange_multiplier = 1.;
        limits->inter_node_exchange_multiplier = 4.;
      }
      selected_device = local.device_id;
    }
    if (!adaptive_native)
#endif
    {
      // Fixed-cut paths (small/Planar/bounded) keep the original boundary:
      // plan with the session topology bound into its stage decisions, then
      // the coordinated check_plan. Alias-mode cost selection only runs on
      // the adaptive path above, whose limits model matches its layout.
      execution_plan = plan(*effective_circuit, options, R, {}, 0,
                            communication::session_topology());
      check_plan();
    }
  } catch (const std::exception& e) {
    startup_error = e.what();
  }
  {
    // Reuse the startup MIN: errors sort first by rank, then adaptive
    // capacities by bytes. Standard plans contribute the neutral element.
    // Even mismatched options reach the same collective before digest checks.
    constexpr auto none = std::numeric_limits<std::uint64_t>::max();
    const auto rank = static_cast<std::uint64_t>(info.rank);
    auto vote = startup_error.empty() ? none : rank;
#if COMPQSIM_HAS_HIP
    const auto ranks = static_cast<std::uint64_t>(R);
    if (limits && startup_error.empty()) vote = ranks + std::min(limits->usable, none - ranks - 1);
#endif
    auto first_bad = communication::allreduce_min_u64(vote);
#if COMPQSIM_HAS_HIP
    if (limits && first_bad >= ranks) {
      try {
        limits->usable = first_bad - ranks;
        std::optional<Circuit> reoriented;
        execution_plan = schedule_cost::select_native(
            *effective_circuit, options, R, *limits, reoriented);
        if (reoriented) {
          simplified_circuit = std::move(*reoriented);
          effective_circuit = &*simplified_circuit;
        }
        check_plan();
      } catch (const std::exception& e) {
        startup_error = e.what();
      }
    }
#endif
    const bool valid = startup_error.empty();
    if (!communication::allreduce_and(valid)) {
      // Only an error after negotiating capacity needs a new reporting rank.
      if (first_bad >= static_cast<std::uint64_t>(R))
        first_bad = communication::allreduce_min_u64(valid ? none : rank);
      std::vector<std::byte> message;
      if (!valid)
        message.assign(reinterpret_cast<const std::byte*>(startup_error.data()),
                       reinterpret_cast<const std::byte*>(startup_error.data()) +
                           startup_error.size());
      communication::broadcast_bytes(message, static_cast<int>(first_bad));
      throw UniformConfigError(std::string(reinterpret_cast<const char*>(message.data()),
                                           message.size()));
    }
    const std::uint64_t lo = communication::allreduce_min_u64(startup_digest);
    const std::uint64_t hi = communication::allreduce_max_u64(startup_digest);
    if (lo != hi)
      throw UniformConfigError(
          "startup configuration digest mismatch across ranks (options, environment, "
          "hints file content, circuit, plan and admission participation must be identical)");
  }

  try {
    // ---- 执行区----
    // 设备绑定:一次性解析(-1=auto);纯参数守卫失败 → UniformConfigError,
    // 依赖本地设备状态的失败(可能单 rank)→ std::runtime_error,落入下方
    // 执行失败 Abort(不新增归约)。
    Options effective = options;
    if (selected_device >= 0) {
      effective.device_id = selected_device;
#if COMPQSIM_HAS_HIP
      if (adaptive_native) effective.group_qubits = execution_plan.config.group_qubits;
#endif
    } else {
      effective.device_id = resolve_device_id(options.device_id, available_device_count(),
                                              info.local_rank);
    }

    if constexpr (kContractChecks) {
      // 节点内物理唯一性(契约构建):交换所选设备稳定标识,重复 = AND
      // 协调后一致报错。正式构建不执行 —— 调用者负责正确设备映射。
      std::string physical_error;
      std::uint64_t physical_hash = 0;
      try {
        detail::Fnv1a h;
        const std::string pid = device_physical_id(effective.device_id);
        h.bytes(pid.data(), pid.size());
        physical_hash = h.state;
      } catch (const std::exception& e) {
        physical_error = e.what();
      }
      if (!communication::allreduce_and(physical_error.empty())) {
        throw UniformConfigError(
            "device binding failed: " +
            (physical_error.empty() ? std::string("peer rank failed") : physical_error));
      }
      const std::vector<std::uint64_t> node_ids =
          communication::local_allgather_u64(physical_hash);
      for (std::size_t i = 0; i < node_ids.size(); ++i) {
        if (node_ids[i] == physical_hash && static_cast<int>(i) != info.local_rank) {
          physical_error =
              "device uniqueness violated on this node: local ranks " + std::to_string(i) +
              " and " + std::to_string(info.local_rank) +
              " bound the same physical device (one rank per device)";
          break;
        }
      }
      if (!communication::allreduce_and(physical_error.empty())) {
        throw UniformConfigError(physical_error.empty()
            ? "device uniqueness violated on a peer rank (one rank per device)"
            : physical_error);
      }
    }

    if constexpr (kContractChecks) {
      // executor 策略跨 rank 一致性:策略是 simulate_spmd 的显式输入,
      // 与 circuit/options 同级的 SPMD 前提 —— MIN==MAX 校验(误用 =
      // 协调后一致报错;同时为 dist 测试的策略注入提供传播证据)。
      const std::uint64_t policy_code = static_cast<std::uint64_t>(executor_policy);
      const std::uint64_t policy_min = communication::allreduce_min_u64(policy_code);
      const std::uint64_t policy_max = communication::allreduce_max_u64(policy_code);
      if (policy_min != policy_max) {
        throw UniformConfigError(
            "executor policy mismatch across ranks (all ranks must pass the same policy)");
      }
    }

    // 结果身份提前分配:通过集体前置守卫后、创建状态存储集合前
    //(存储集合以 run_id 划分);失败运行消耗身份,不回收重用。
    const std::uint64_t run_id = communication::allocate_run_id();

    // context 创建:设备资源失败可能只发生在一个 rank(执行类)。
    // 契约构建经 AND 协调后一致报错;正式构建本地失败即时进入 Abort
    //(不假设其余 rank 同点失败;它们由 MPI_Abort 终止)。
    std::unique_ptr<ExecutionContext> context;
    std::string context_error;
    try {
      context = create_execution_context(effective, execution_plan, parsed_hints.recipes,
                                     runtime_switches, static_cast<std::size_t>(R));
    } catch (const std::exception& e) {
      context_error = e.what();
    }
    if constexpr (kContractChecks) {
      if (!communication::allreduce_and(context_error.empty())) {
        throw UniformConfigError(
            "execution context creation failed: " +
            (context_error.empty() ? std::string("peer rank failed") : context_error));
      }
    } else if (!context_error.empty()) {
      throw std::runtime_error("execution context creation failed: " + context_error);
    }

    // 分片状态与初始化(各 owner 本地构造 |0..0> 对应块,零通信)。持久
    // host 预算按本 rank 分片量判定(不保证全体一致)→ 失败走 Abort。
    // 本运行 Host 瞬态峰值自此计量(reset 快照含既存占用,如上一结果仍存活)。
    memory::MemoryManager::instance().reset_host_transient_peak();
    CompressedState state(execution_plan.layout, info.rank, R, run_id);
    initialize_state(state, effective, *context);
    check_host_budget(effective, 0, 0);

    // 有界窗口执行(唯一执行路径;R=1 时交换层走 self fast path)。
    // executor 分配经调度器注入(默认轮转;测试可显式传入其他确定性
    // 策略,SPMD 前提:各 rank 一致)。
    communication::ExchangeConfig exchange_cfg;
    exchange_cfg.packing.max_blocks_per_message = options.aggregate_blocks;
    exchange_cfg.packing.max_message_bytes = options.aggregate_bytes;
    exchange_cfg.message_bound = communication::message_upper_bound(
        options.aggregate_bytes, compression::representation_for_options_codec(options.codec),
        execution_plan.layout.block_qubits);
    exchange_cfg.device_id = effective.device_id;
    exchange_cfg.device_memory_budget_mb = effective.device_memory_budget_mb;
    exchange_cfg.host_memory_budget_mb = effective.host_memory_budget_mb;
    runtime::MemoryPayloadPort payload_port;
    communication::MpiBlockExchange exchange(exchange_cfg, payload_port);

    const WindowScheduler scheduler(R, executor_policy);
    std::complex<double> common_phase{1., 0.};
    StageDistribution final_distribution = execute_distributed(
        execution_plan, state, effective, *context, exchange, scheduler, runtime_switches,
        orbit_masks.empty() ? nullptr : &orbit_masks, &common_phase, stage_capture,
        stage_capture_user);

    // 统计:仅统计构建(COMPQSIM_ENABLE_PROFILING)在集合区
    // 经 reduce_global_stats 打包归约(3 次 Allreduce);未开启时计数/时间
    // 保持未采集标记(不以全零冒充、不退化为本 rank 值)。误差轮次由驱动
    // 按全体一致值逐 Stage 记录,与此开关无关。stats() 事后纯本地读取。
    RunStats merged = context->stats();
    merged.group_qubit_limit = execution_plan.config.group_qubits;
    merged.performance_collected = kProfiling;
    if (compression::is_lossy_representation(
            compression::representation_for_options_codec(effective.codec))) {
      constexpr std::size_t kDirect = sizeof(kLossySummedStats) / sizeof(kLossySummedStats[0]);
      constexpr std::size_t kHits = sizeof(kGatePlanHitFields) / sizeof(kGatePlanHitFields[0]);
      std::uint64_t counts[kDirect + kHits];
      for (std::size_t i = 0; i < kDirect; ++i) counts[i] = merged.*(kLossySummedStats[i]);
      for (std::size_t i = 0; i < kHits; ++i)
        counts[kDirect + i] = merged.gate_plan_hits.*(kGatePlanHitFields[i]);
      communication::allreduce_sum_u64_span(counts, kDirect + kHits);
      for (std::size_t i = 0; i < kDirect; ++i) merged.*(kLossySummedStats[i]) = counts[i];
      for (std::size_t i = 0; i < kHits; ++i)
        merged.gate_plan_hits.*(kGatePlanHitFields[i]) = counts[kDirect + i];
      constexpr std::size_t kTimes = sizeof(kLossyMaxTimings) / sizeof(kLossyMaxTimings[0]);
      double times[kTimes + 2];
      for (std::size_t i = 0; i < kTimes; ++i) times[i] = merged.*(kLossyMaxTimings[i]);
      times[kTimes] = double(merged.native_batch_capacity_blocks);
      times[kTimes + 1] = double(merged.native_max_submitted_batch_blocks);
      communication::allreduce_max_f64_span(times, kTimes + 2);
      for (std::size_t i = 0; i < kTimes; ++i) merged.*(kLossyMaxTimings[i]) = times[i];
      merged.native_batch_capacity_blocks = std::uint64_t(times[kTimes]);
      merged.native_max_submitted_batch_blocks = std::uint64_t(times[kTimes + 1]);
    } else {
      // Raw: attempted_groups 已由流水线在每个窗口发布收尾后按窗口宽度
      // 于全体 rank 相同累加(窗口为组集合的连续划分,各 rank 共享同一
      // 已完成窗口描述),到此已是相同的全局值,不再求和归约;仅
      // gate-plan hits 与 lossy 同样归约。此处已过 execute_distributed,
      // 全体 rank 到达同一集体。
      constexpr std::size_t kHits = sizeof(kGatePlanHitFields) / sizeof(kGatePlanHitFields[0]);
      std::uint64_t hits[kHits];
      for (std::size_t i = 0; i < kHits; ++i)
        hits[i] = merged.gate_plan_hits.*(kGatePlanHitFields[i]);
      communication::allreduce_sum_u64_span(hits, kHits);
      for (std::size_t i = 0; i < kHits; ++i)
        merged.gate_plan_hits.*(kGatePlanHitFields[i]) = hits[i];
    }
    if constexpr (kProfiling) {
      merged.host_peak_transient_bytes =
          memory::MemoryManager::instance().host_transient_peak();
      reduce_global_stats(merged);
    }

    // 结果身份已在前置守卫后分配(run_id,见上);存储集合随 state 创建。
    const double output_phase = common_phase == std::complex<double>(1., 0.)
                                    ? circuit.global_phase
                                    : std::arg(std::polar(1., circuit.global_phase) * common_phase);
    return make_simulation_result(SimulationResultParts{std::move(state),
                                                        std::move(final_distribution),
                                                        output_phase, std::move(merged),
                                                        std::move(effective), run_id});
  } catch (const UniformConfigError&) {
    throw;  // 已协调、全体一致的配置失败:普通异常路径(CLI rc=2 不变)
  } catch (const std::exception& e) {
    // 执行类不可恢复失败(无法保证各 rank 同点):本 rank 诊断 + Abort。
    std::fprintf(stderr,
                 "[rank %d] compqsim: unrecoverable execution failure: %s\n", info.rank,
                 e.what());
    std::fflush(stderr);
    communication::session_abort(42);
  }
}

}  // namespace detail
}  // namespace compqsim
