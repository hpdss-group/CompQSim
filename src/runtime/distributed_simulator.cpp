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
#include "communication/mpi_session.hpp"
#include "communication/rccl_exchange.hpp"
#include "runtime/transport_setup.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/execution_session.hpp"
#include "planner/circuit_simplifier.hpp"
#include "planner/planner.hpp"
#include "planner/product_prior.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/memory_payload_port.hpp"
#include "runtime/result_parts.hpp"
#include "runtime/distribution.hpp"
#include "core/errors.hpp"
#include "core/fnv1a.hpp"
#include "runtime/plan_digest.hpp"
#include "runtime/runtime.hpp"
#include "runtime/simulate_internal.hpp"
#include "core/startup_env.hpp"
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
    &RunStats::successor_prelaunched_groups,
    &RunStats::oom_events,
    &RunStats::oom_recovered,
    &RunStats::oom_spilled,
    &RunStats::device_reuse_hits,
    &RunStats::committed_rounded_bytes,
    &RunStats::committed_fragmentation_bytes,
    &RunStats::host_retiring_bytes,
    &RunStats::host_idle_reclaimable_bytes,
    &RunStats::host_idle_reusable_only_bytes,
    &RunStats::device_idle_reclaimable_bytes,
    &RunStats::device_idle_reusable_only_bytes,
    &RunStats::device_idle_free_failed_bytes,
    &RunStats::device_retiring_bytes,
    &RunStats::host_returned_bytes,
    &RunStats::device_returned_bytes,
};

constexpr std::uint64_t RunStats::* kMaxStats[] = {
    &RunStats::stages,
    &RunStats::host_peak_transient_bytes,
    &RunStats::host_peak_bytes,
    &RunStats::host_committed_peak_bytes,
    &RunStats::device_pool_peak_bytes,
    &RunStats::comm_rounds,
    &RunStats::comm_waves,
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
    &RunStats::transfer_directory_bytes,
    &RunStats::cross_node_directory_bytes,
    &RunStats::transfer_directory_frames,
    &RunStats::bitmap_directory_frames,
    &RunStats::all_zero_directory_frames,
    &RunStats::zero_groups_skipped,
    &RunStats::alias_owner_cache_hits,
    &RunStats::stage_prefetch_stages_started,
    &RunStats::stage_prefetch_packets_sent,
    &RunStats::stage_prefetch_packets_received,
    &RunStats::stage_prefetch_packets_consumed,
    &RunStats::stage_prefetch_duplicates_suppressed,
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

namespace {

void estimate_transport_footprint(const Circuit& circuit, const Options& options, int ranks,
                                  int selected_device, std::uint64_t& fixed_context,
                                  std::uint64_t& min_workspace) {
#if COMPQSIM_HAS_HIP
  const PlanConfig resolved = resolve_plan_config(options, circuit.num_qubits);
  ExecutionPlan minimal;
  minimal.config.block_qubits = resolved.block_qubits;
  minimal.config.group_qubits = resolved.block_qubits;
  minimal.layout = StateLayout(circuit.num_qubits, resolved.block_qubits);
  ContextMemorySnapshot snapshot;
  snapshot.rank_count = static_cast<std::size_t>(ranks);
  Options local_options = options;
  local_options.device_id = selected_device;
  const auto estimate = estimate_context_memory(local_options, minimal, snapshot, false);
  const std::uint64_t workspace_min = std::uint64_t{1} << resolved.block_qubits;
  min_workspace = workspace_min * sizeof(StateAmplitude);
  fixed_context =
      estimate.device_bytes > min_workspace ? estimate.device_bytes - min_workspace : 0;
#else
  (void)circuit;
  (void)options;
  (void)ranks;
  (void)selected_device;
  fixed_context = 0;
  min_workspace = 0;
#endif
}

std::uint64_t verify_startup_consensus(const Circuit& circuit, const Options& options,
                                       const ExecutionSessionInfo& info, int selected_device,
                                       const std::string& startup_error,
                                       const std::string& device_error,
                                       std::uint64_t env_digest) {
  std::string local_error = startup_error.empty() ? device_error : startup_error;
  if (!device_error.empty() && !startup_error.empty()) local_error += "; " + device_error;
  communication::vote_error_or_throw(local_error);
  const bool admission = admission_participates(options.window_host_budget_mb,
                                                options.host_memory_budget_mb,
                                                kContractChecks);
  const std::uint64_t input_fp =
      input_fingerprint(circuit, options, env_digest, admission);
  const std::uint64_t lo = communication::allreduce_min_u64(input_fp);
  const std::uint64_t hi = communication::allreduce_max_u64(input_fp);
  if (lo != hi) {
    throw UniformConfigError(
        "startup configuration digest mismatch across ranks (circuit, environment, "
        "planning options and admission participation must be identical)");
  }
  if (info.size > 1) {
    runtime::verify_device_uniqueness(selected_device, info.local_rank);
  }
  return input_fp;
}

std::uint64_t validate_plan_and_budget(
    const Circuit& effective_circuit, const ExecutionPlan& execution_plan,
    const Options& options, const RuntimeSwitches& runtime_switches,
    int ranks, int selected_device, std::vector<pauli_orbit::Mask>& orbit_masks,
    std::vector<StageProductPrior>& product_priors) {
  const compression::NativeMatrixCheck matrix = compression::validate_native_matrix(
      options, effective_circuit.num_qubits, execution_plan.config.block_qubits,
      execution_plan.layout.num_blocks());
  if (!matrix.ok) throw UniformConfigError(matrix.error);
  if (options.codec != "raw") {
    orbit_masks = pauli_orbit::stage_masks(effective_circuit, execution_plan);
    product_priors = build_stage_product_priors(effective_circuit, execution_plan);
  } else {
    product_priors.clear();
  }
#if COMPQSIM_HAS_HIP
  if (options.device_memory_budget_mb != 0 || options.host_memory_budget_mb != 0) {
    auto& manager = memory::MemoryManager::instance();
    ContextMemorySnapshot snapshot;
    snapshot.rank_count = static_cast<std::size_t>(ranks);
    const std::uint64_t device_budget = options.device_memory_budget_mb
        ? (std::uint64_t(options.device_memory_budget_mb) << 20)
        : std::numeric_limits<std::uint64_t>::max();
    // transport 占用已由 external 账本计入 device_occupied_bytes。
    const auto occupied = manager.device_occupied_bytes(selected_device) -
                          manager.reclaimable_bytes(selected_device);
    snapshot.device_room_bytes =
        device_budget > occupied ? device_budget - occupied : 0;
    const std::uint64_t host_budget = options.host_memory_budget_mb
        ? (std::uint64_t(options.host_memory_budget_mb) << 20)
        : std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t host_used = manager.host_usage().occupied_bytes();
    snapshot.host_room_bytes = host_budget > host_used ? host_budget - host_used : 0;
    const bool norm_audit = runtime_switches.norm_audit && options.codec == "native";
    ContextMemoryEstimate estimate =
        estimate_context_memory(options, execution_plan, snapshot, norm_audit);
    if (options.host_memory_budget_mb != 0 &&
        estimate.device_bytes <= snapshot.device_room_bytes &&
        estimate.host_bytes <= snapshot.host_room_bytes) {
      // 首选上下文是否被闲置 staging 挤窄:与释放后余量对照估算,确实变大才释放。
      const auto* transport = communication::detail::session_bulk_slot().transport.get();
      const std::uint64_t staging = transport != nullptr ? transport->staging_in_use() : 0;
      if (staging > 0 && transport != nullptr && !transport->exclusive_held()) {
        ContextMemorySnapshot relaxed = snapshot;
        const std::uint64_t base = host_used > staging ? host_used - staging : 0;
        relaxed.host_room_bytes = host_budget > base ? host_budget - base : 0;
        const ContextMemoryEstimate relaxed_estimate =
            estimate_context_memory(options, execution_plan, relaxed, norm_audit);
        if ((relaxed_estimate.host_bytes > estimate.host_bytes ||
             relaxed_estimate.device_bytes > estimate.device_bytes) &&
            relaxed_estimate.device_bytes <= relaxed.device_room_bytes &&
            relaxed_estimate.host_bytes <= relaxed.host_room_bytes &&
            runtime::release_idle_staging()) {
          snapshot = relaxed;
          estimate = relaxed_estimate;
        }
      }
    } else if (options.host_memory_budget_mb != 0 &&
               estimate.host_bytes > snapshot.host_room_bytes) {
      // 当前余量连最小上下文都放不下:以待分配需求为压力口径回收再重估。
      if (runtime::reclaim_host_pressure(options, estimate.host_bytes) > 0) {
        const std::uint64_t used_now = manager.host_usage().occupied_bytes();
        snapshot.host_room_bytes = host_budget > used_now ? host_budget - used_now : 0;
        estimate = estimate_context_memory(options, execution_plan, snapshot, norm_audit);
      }
    }
    if (estimate.device_bytes > snapshot.device_room_bytes ||
        estimate.host_bytes > snapshot.host_room_bytes)
      throw UniformConfigError(
          "execution context memory demand exceeds the configured budget");
  }
#else
  (void)runtime_switches;
  (void)ranks;
  (void)selected_device;
#endif
  return plan_structure_fingerprint(execution_plan);
}

void enforce_uniform_startup_ok(const std::string& startup_error, int rank, int ranks,
                                std::uint64_t first_bad) {
  constexpr auto none = std::numeric_limits<std::uint64_t>::max();
  const bool valid = startup_error.empty();
  if (communication::allreduce_and(valid)) return;
  if (first_bad >= static_cast<std::uint64_t>(ranks))
    first_bad = communication::allreduce_min_u64(
        valid ? none : static_cast<std::uint64_t>(rank));
  std::vector<std::byte> message;
  if (!valid)
    message.assign(reinterpret_cast<const std::byte*>(startup_error.data()),
                   reinterpret_cast<const std::byte*>(startup_error.data()) +
                       startup_error.size());
  communication::broadcast_bytes(message, static_cast<int>(first_bad));
  throw UniformConfigError(std::string(reinterpret_cast<const char*>(message.data()),
                                       message.size()));
}

void reduce_run_stats(RunStats& merged, const Options& effective,
                      const ExecutionPlan& execution_plan) {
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
    merged.host_peak_bytes = memory::MemoryManager::instance().host_peak_bytes();
    merged.host_committed_peak_bytes =
        memory::MemoryManager::instance().host_committed_peak_bytes();
    reduce_global_stats(merged);
  }
}

}  // namespace

SimulationResult simulate_spmd(const Circuit& circuit, const Options& options,
                               ExecutorPolicy executor_policy,
                               StageCaptureFn stage_capture, void* stage_capture_user) {
  // C3 线性启动序(共同决策):本地校验 → 设备解析 → pre-comm 门 →
  // 自适应共同化 → ensure transport → 规划(+容量协商/错误汇聚)→ 最终摘要。
  if (!execution_session_active()) {
    throw_invalid(
        "simulate: execution session not initialized (call initialize_execution_session "
        "first; every rank must do so)");
  }
  const ExecutionSessionInfo info = execution_session_info();
  const int R = info.size;

  // ---- 1 本地校验与设备解析(失败记入错误票,不提前抛)----
  StartupEnvironmentDescription env;
  RuntimeSwitches runtime_switches;
  std::optional<Circuit> simplified_circuit;
  const Circuit* effective_circuit = &circuit;
  std::string startup_error;
  bool adaptive_local = false;
  try {
    validate_circuit(circuit);
    env = describe_startup_environment();
    if (!env.ok) throw UniformConfigError(env.error);
    runtime_switches = compqsim::runtime_switches(env);
    static_cast<void>(resolve_plan_config(options, circuit.num_qubits));
    simplified_circuit = simplify_circuit(circuit);
    if (simplified_circuit) effective_circuit = &*simplified_circuit;
#if COMPQSIM_HAS_HIP
    adaptive_local =
        effective_circuit->num_qubits > kDefaultGroupQubits &&
        options.block_qubits < 29 && options.block_qubits <= effective_circuit->num_qubits &&
        options.codec == "native" &&
        options.fidelity_layout == FidelityLayout::kInterleaved &&
        !options.window_host_budget_mb && !options.host_memory_budget_mb;
#endif
  } catch (const std::exception& e) {
    startup_error = e.what();
  }

  int selected_device = -1;
  std::string device_error;
  try {
    selected_device = resolve_device_id(options.device_id, available_device_count(),
                                        info.local_rank);
  } catch (const std::exception& e) {
    device_error = e.what();
  }

  std::uint64_t transport_fixed_context = 0;
  std::uint64_t transport_min_workspace = 0;
  if (R > 1 && startup_error.empty() && device_error.empty()) {
    try {
      estimate_transport_footprint(circuit, options, R, selected_device,
                                   transport_fixed_context, transport_min_workspace);
    } catch (const std::exception& e) {
      startup_error = e.what();
    }
  }

  // ---- 2 pre-comm 门 + 规划模式共同化 + transport 装配 ----
  const std::uint64_t startup_input_fingerprint = verify_startup_consensus(
      circuit, options, info, selected_device, startup_error, device_error, env.digest);

  bool adaptive_native = false;
#if COMPQSIM_HAS_HIP
  adaptive_native = communication::allreduce_and(adaptive_local);
#endif

  if (R > 1) {
    runtime::SessionTransportRequest request;
    request.device_id = selected_device;
    request.device_memory_budget_mb = options.device_memory_budget_mb;
    request.fixed_context_bytes = transport_fixed_context;
    request.min_workspace_bytes = transport_min_workspace;
    runtime::ensure_session_transport(request);
  }

  // ---- 3 规划、容量协商与最终启动摘要校验 ----
  ExecutionPlan execution_plan;
  std::vector<pauli_orbit::Mask> orbit_masks;
  std::vector<StageProductPrior> product_priors;
  std::uint64_t structure_digest = 0;
  const auto check_plan = [&] {
    structure_digest = validate_plan_and_budget(
        *effective_circuit, execution_plan, options, runtime_switches,
        R, selected_device, orbit_masks, product_priors);
  };
#if COMPQSIM_HAS_HIP
  std::optional<NativePlanLimits> limits;
  if (adaptive_native) {
    try {
      Options local = options;
      local.device_id = selected_device;
      limits = native_plan_limits(local, runtime_switches.norm_audit);
      limits->topology = communication::session_topology();
      if (info.node_count > 1) {
        limits->exchange_multiplier = 1.;
        limits->inter_node_exchange_multiplier = 4.;
      }
    } catch (const std::exception& e) {
      startup_error = e.what();
    }
  } else
#endif
  {
    try {
      execution_plan = plan(*effective_circuit, options, R, {}, 0,
                            communication::session_topology());
      check_plan();
    } catch (const std::exception& e) {
      startup_error = e.what();
    }
  }

  {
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
        auto selected = schedule_cost::select_native(
            *effective_circuit, options, R, *limits);
        execution_plan = std::move(selected.plan);
        if (selected.reordered) {
          simplified_circuit = std::move(*selected.reordered);
          effective_circuit = &*simplified_circuit;
        }
        check_plan();
      } catch (const std::exception& e) {
        startup_error = e.what();
      }
    }
#endif
    enforce_uniform_startup_ok(startup_error, info.rank, R, first_bad);
  }

  {
    const std::uint64_t startup_digest =
        startup_digest_of(startup_input_fingerprint, structure_digest);
    const std::uint64_t lo = communication::allreduce_min_u64(startup_digest);
    const std::uint64_t hi = communication::allreduce_max_u64(startup_digest);
    if (lo != hi)
      throw UniformConfigError(
          "startup configuration digest mismatch across ranks (options, environment, "
          "hints file content, circuit, plan and admission participation must be identical)");
  }

  // ---- 4 执行区与结果归约 ----
  try {
    Options effective = options;
    effective.device_id = selected_device;
#if COMPQSIM_HAS_HIP
    if (adaptive_native) effective.group_qubits = execution_plan.config.group_qubits;
#endif

    if constexpr (kContractChecks) {
      const std::uint64_t policy_code = static_cast<std::uint64_t>(executor_policy);
      const std::uint64_t policy_min = communication::allreduce_min_u64(policy_code);
      const std::uint64_t policy_max = communication::allreduce_max_u64(policy_code);
      if (policy_min != policy_max) {
        throw UniformConfigError(
            "executor policy mismatch across ranks (all ranks must pass the same policy)");
      }
    }

    const std::uint64_t run_id = communication::allocate_run_id();

    std::unique_ptr<ExecutionContext> context;
    std::string context_error;
    try {
      context = create_execution_context(effective, execution_plan, product_priors,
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

    memory::MemoryManager::instance().reset_host_transient_peak();
    CompressedState state(execution_plan.layout, info.rank, R, run_id);
    const HostPressureReclaim reclaim_fn = runtime::reclaim_host_pressure;
    // Only the standard native input can be generated by its first readers.
    // Leave explicit memory budgets on their original admission path.
    const bool native_codec = effective.codec == "native";
    std::optional<StageDistribution> seed;
    if (R > 1 && native_codec && !execution_plan.stages.empty() &&
        communication::allreduce_and(!effective.host_memory_budget_mb &&
                                    !effective.window_host_budget_mb &&
                                    !effective.device_memory_budget_mb)) {
      auto schedule = execution_plan.stage_decisions.front().schedule;
      schedule.shift = executor_policy == ExecutorPolicy::kRoundRobinShifted ? 1 : 0;
      seed.emplace(execution_plan.layout, execution_plan.stages.front().inner, schedule);
    }
    {
      // Single coordinated initialization admission: each rank commits its
      // actual device placement and prices the Host remainder once before
      // publication. The reduction is unconditional so participation never
      // diverges across ranks.
      auto init_plan = prepare_initialization(state, effective, &reclaim_fn,
                                              seed ? &*seed : nullptr);
      if (!communication::allreduce_and(init_plan.admitted)) {
        throw UniformConfigError("initialization host budget exceeded");
      }
      initialize_state(state, effective, *context, std::move(init_plan),
                       seed ? &*seed : nullptr);
    }
    if (!seed) seed.emplace(StageDistribution::initial(execution_plan.layout, R));
    runtime::reclaim_host_pressure(effective);
    check_host_budget(effective, 0, 0);

    communication::RcclExchangeConfig exchange_cfg;
    exchange_cfg.device_id = effective.device_id;
    exchange_cfg.device_memory_budget_mb = effective.device_memory_budget_mb;
    exchange_cfg.host_memory_budget_mb = effective.host_memory_budget_mb;
    runtime::MemoryPayloadPort payload_port;
    communication::RcclBlockExchange exchange(
        R > 1 ? communication::detail::session_bulk_slot().transport.get() : nullptr, &payload_port,
        exchange_cfg);

    const WindowScheduler scheduler(R, executor_policy);
    std::complex<double> common_phase{1., 0.};
    StageDistribution final_distribution = execute_distributed(
        execution_plan, state, effective, *context, exchange, scheduler, runtime_switches,
        orbit_masks.empty() ? nullptr : &orbit_masks, &common_phase, stage_capture,
        stage_capture_user, std::move(seed));

    RunStats merged = context->stats();
    if (native_codec) {
      const auto& directories = exchange.directory_stats();
      merged.transfer_directory_bytes = directories.bytes;
      merged.cross_node_directory_bytes = directories.cross_node_bytes;
      merged.transfer_directory_frames = directories.frames;
      merged.bitmap_directory_frames = directories.bitmap_frames;
      merged.all_zero_directory_frames = directories.all_zero_frames;
    }
    reduce_run_stats(merged, effective, execution_plan);

    const double output_phase = common_phase == std::complex<double>(1., 0.)
                                    ? circuit.global_phase
                                    : std::arg(std::polar(1., circuit.global_phase) * common_phase);
    return make_simulation_result(SimulationResultParts{
        std::move(state), std::move(final_distribution), output_phase, std::move(merged),
        std::move(effective), run_id, selected_device, transport_fixed_context,
        transport_min_workspace});
  } catch (const UniformConfigError&) {
    throw;  // 已协调、全体一致的配置失败:普通异常路径(CLI rc=2 不变)
  } catch (const std::exception& e) {
    std::fprintf(stderr,
                 "[rank %d] compqsim: unrecoverable execution failure: %s\n", info.rank,
                 e.what());
    std::fflush(stderr);
    communication::session_abort(42);
  }
}

}  // namespace detail
}  // namespace compqsim
