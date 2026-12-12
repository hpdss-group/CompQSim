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
#include <memory>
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
#include "compression/unified_window_budget.hpp"
#include "planner/planner.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/distribution.hpp"
#include "runtime/errors.hpp"
#include "runtime/fnv1a.hpp"
#include "runtime/plan_digest.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"
#include "runtime/simulate_internal.hpp"
#include "runtime/window_driver.hpp"

#include <cstdlib>

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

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

[[maybe_unused]] void reduce_global_stats(RunStats& stats) {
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
                               ExecutorPolicy executor_policy) {
  // 守卫与一致配置校验(可信相同输入下确定性)在执行区之外,普通抛出。
  if (!execution_session_active()) {
    throw_invalid(
        "simulate: execution session not initialized (call initialize_execution_session "
        "first; every rank must do so)");
  }
  options.validate();
  validate_circuit(circuit);
  compression::unified_window::validate_mode();
  const ExecutionSessionInfo info = execution_session_info();
  const int R = info.size;

  try {
    // ---- 执行区----
    // 设备绑定:一次性解析(-1=auto);纯参数守卫失败 → UniformConfigError,
    // 依赖本地设备状态的失败(可能单 rank)→ std::runtime_error,落入下方
    // 执行失败 Abort(不新增归约)。
    const int device_count = available_device_count();
    Options effective = options;
    effective.device_id =
        resolve_device_id(options.device_id, device_count, info.local_rank);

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

    // 规划(确定性纯函数,各 rank 独立重复);配置不可行 → UniformConfigError。
    const ExecutionPlan execution_plan = plan(circuit, effective);

    if constexpr (kContractChecks) {
      // 计划指纹(契约构建):MIN==MAX 校验,不一致 = 协调后一致报错。
      // 正式构建不执行 —— 相同 circuit/options 是调用前提。
      const std::uint64_t fingerprint =
          plan_fingerprint(circuit, execution_plan, effective);
      const std::uint64_t fp_min = communication::allreduce_min_u64(fingerprint);
      const std::uint64_t fp_max = communication::allreduce_max_u64(fingerprint);
      if (fp_min != fp_max) {
        throw UniformConfigError(
            "plan fingerprint mismatch across ranks (circuits/options must be identical)");
      }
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
      context = create_execution_context(effective, execution_plan);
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
        options.aggregate_bytes, options.codec, execution_plan.layout.block_qubits);
    exchange_cfg.receive_budget = 0;  // 接收总量由窗口准入(集体)约束
    communication::MpiBlockExchange exchange(exchange_cfg);

    const WindowScheduler scheduler(R, executor_policy);
    std::vector<pauli_orbit::Mask> orbit_masks;
    const auto* orbit_order = std::getenv("COMPQSIM_ORBIT_GROUP_ORDER");
    if (orbit_order && orbit_order[0] == '1' && orbit_order[1] == '\0' &&
        R == 1 && effective.codec != compression::kCodecRaw &&
        execution_plan.layout.num_qubits <= 28) {
      orbit_masks = pauli_orbit::stage_masks(circuit, execution_plan);
    }
    std::complex<double> common_phase{1., 0.};
    StageDistribution final_distribution = execute_distributed(
        execution_plan, state, effective, *context, exchange, scheduler,
        orbit_masks.empty() ? nullptr : &orbit_masks, &common_phase);

    // 统计:仅统计构建(COMPQSIM_ENABLE_PROFILING)在集合区
    // 经 reduce_global_stats 打包归约(3 次 Allreduce);未开启时计数/时间
    // 保持未采集标记(不以全零冒充、不退化为本 rank 值)。误差轮次由驱动
    // 按全体一致值逐 Stage 记录,与此开关无关。stats() 事后纯本地读取。
    RunStats merged = context->stats();
    merged.performance_collected = kProfiling;
    if (compression::is_lossy_codec(effective.codec)) {
      std::uint64_t counts[] = {merged.native_compress_calls, merged.native_planes,
          merged.abs_rejections, merged.attempted_groups, merged.native_batched_encode_streams,
          merged.native_batched_reload_streams, merged.native_batched_scan_blocks,
          merged.native_batched_quality_blocks};
      communication::allreduce_sum_u64_span(counts, sizeof(counts) / sizeof(counts[0]));
      merged.native_compress_calls = counts[0]; merged.native_planes = counts[1];
      merged.abs_rejections = counts[2]; merged.attempted_groups = counts[3];
      merged.native_batched_encode_streams = counts[4]; merged.native_batched_reload_streams = counts[5];
      merged.native_batched_scan_blocks = counts[6]; merged.native_batched_quality_blocks = counts[7];
      double times[] = {merged.codec_compress_ms, merged.codec_validation_ms,
                        merged.codec_decode_ms, merged.codec_prepare_ms,
                        double(merged.native_batch_capacity_blocks),
                        double(merged.native_max_submitted_batch_blocks)};
      communication::allreduce_max_f64_span(times, sizeof(times) / sizeof(times[0]));
      merged.codec_compress_ms = times[0]; merged.codec_validation_ms = times[1];
      merged.codec_decode_ms = times[2]; merged.codec_prepare_ms = times[3];
      merged.native_batch_capacity_blocks = std::uint64_t(times[4]);
      merged.native_max_submitted_batch_blocks = std::uint64_t(times[5]);
    } else {
      // Raw executes every planned group exactly once. Compute the global
      // count without adding collectives to its unbudgeted execution path.
      merged.attempted_groups = 0;
      for (const auto& stage : execution_plan.stages)
        merged.attempted_groups += BlockGroupIterator(execution_plan.layout, stage.inner).group_count();
    }
    if constexpr (kProfiling) {
      reduce_global_stats(merged);
    }

    // 结果身份已在前置守卫后分配(run_id,见上);存储集合随 state 创建。
    const double output_phase = common_phase == std::complex<double>(1., 0.)
                                    ? circuit.global_phase
                                    : std::arg(std::polar(1., circuit.global_phase) * common_phase);
    return make_simulation_result(std::move(state), std::move(final_distribution),
                                  output_phase, merged, effective, run_id);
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
