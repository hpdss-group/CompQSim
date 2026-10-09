// simulate():公共执行入口的分布式(SPMD 集体)装配,ADR 0008。
// 本实现位于 compqsim_dist(COMPQSIM_WITH_MPI=ON);CPU 无 MPI 构建由
// simulate_stub 提供编译期互斥的报错实现。
//
// 集体契约:所有 rank 以相同的 circuit/options 调用(计划指纹 Allreduce
// 校验,不一致 = 协调后普通报错)。流程:
//   会话检查 → 校验 → 设备绑定(一次性解析 -1=auto)→ 节点内物理唯一性
//   → 规划 + 指纹校验 → 容量集体协调 → 分片初始化 → 有界窗口执行
//   → 结果构造(结果身份 run_id 集体分配)。
// 错误分类:启动期检查(指纹/绑定/唯一性/容量/窗口预算)= 协调后普通
// 异常路径(CLI 0/1/2 契约不变);执行中的协议类错误 = 诊断 + MPI_Abort。
#include "compqsim/simulator.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/execution_session.hpp"
#include "planner/planner.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/plan_digest.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_driver.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

// 稳定哈希(与 plan_digest 同族):物理标识字符串 → u64。
std::uint64_t fnv1a(const std::string& s) {
  std::uint64_t h = 0xCBF29CE484222325ULL;
  for (const char c : s) {
    h ^= static_cast<std::uint8_t>(c);
    h *= 0x100000001B3ULL;
  }
  return h;
}

}  // namespace

SimulationResult simulate(const Circuit& circuit, const Options& options) {
  if (!execution_session_active()) {
    throw_invalid(
        "simulate: execution session not initialized (call initialize_execution_session "
        "first; every rank must do so)");
  }
  options.validate();
  validate_circuit(circuit);
  const ExecutionSessionInfo info = execution_session_info();
  const int R = info.size;

  // 设备绑定:一次性解析(-1=auto),解析结果进入执行与查询上下文。
  const int device_count = available_device_count();
  Options effective = options;
  effective.device_id = resolve_device_id(options.device_id, device_count, info.local_rank);

  // 节点内物理唯一性:交换所选设备稳定标识,重复 = 协调后普通报错。
  {
    std::string physical_error;
    std::uint64_t physical_hash = 0;
    try {
      physical_hash = fnv1a(device_physical_id(effective.device_id));
    } catch (const std::exception& e) {
      physical_error = e.what();
    }
    if (!communication::allreduce_and(physical_error.empty())) {
      throw_invalid("device binding failed: " +
                    (physical_error.empty() ? std::string("peer rank failed") : physical_error));
    }
    const std::vector<std::uint64_t> node_ids =
        communication::local_allgather_u64(physical_hash);
    for (std::size_t i = 0; i < node_ids.size(); ++i) {
      if (node_ids[i] == physical_hash && static_cast<int>(i) != info.local_rank) {
        throw_invalid("device uniqueness violated on this node: local ranks " +
                      std::to_string(i) + " and " + std::to_string(info.local_rank) +
                      " bound the same physical device (one rank per device)");
      }
    }
  }

  // 规划(确定性纯函数,各 rank 独立重复) + 指纹校验。
  const ExecutionPlan execution_plan = plan(circuit, effective);
  const std::uint64_t fingerprint = plan_fingerprint(circuit, execution_plan, effective);
  const std::uint64_t fp_min = communication::allreduce_min_u64(fingerprint);
  const std::uint64_t fp_max = communication::allreduce_max_u64(fingerprint);
  if (fp_min != fp_max) {
    throw_invalid(
        "plan fingerprint mismatch across ranks (circuits/options must be identical)");
  }

  // 容量类错误不假设各 rank 同步检出:本地判定 → 集体 AND 协调。
  std::unique_ptr<ExecutionContext> context;
  std::string context_error;
  try {
    context = create_execution_context(effective, execution_plan);
  } catch (const std::exception& e) {
    context_error = e.what();
  }
  if (!communication::allreduce_and(context_error.empty())) {
    throw_invalid("execution context creation failed: " +
                  (context_error.empty() ? std::string("peer rank failed") : context_error));
  }

  // 分片状态与初始化(各 owner 本地构造 |0..0> 对应块,零通信)。
  CompressedState state(execution_plan.layout, info.rank, R);
  initialize_state(state, effective, *context);
  check_host_budget(state, effective, 0, 0);  // 持久载荷一次性检查(本地安全点)

  // 有界窗口执行(唯一执行路径;R=1 时交换层走 self fast path)。
  communication::ExchangeConfig exchange_cfg;
  exchange_cfg.packing.max_blocks_per_message = options.aggregate_blocks;
  exchange_cfg.packing.max_message_bytes = options.aggregate_bytes;
  exchange_cfg.message_bound = communication::message_upper_bound(
      options.aggregate_bytes, options.codec, execution_plan.layout.block_qubits);
  exchange_cfg.receive_budget = 0;  // 接收总量由窗口准入(集体)约束
  communication::MpiBlockExchange exchange(exchange_cfg);

  try {
    execute_distributed(execution_plan, state, effective, *context, exchange);
  } catch (const std::invalid_argument&) {
    throw;  // 协调性配置不可行:普通异常路径(各 rank 一致)
  } catch (const std::exception& e) {
    // 协议类不可恢复错误:rank 前缀诊断 + MPI_Abort(ADR 0008 §10)。
    std::fprintf(stderr, "[rank %d] compqsim: unrecoverable execution failure: %s\n",
                 info.rank, e.what());
    std::fflush(stderr);
    communication::session_abort(42);
  }

  // 统计在集合区归约并缓存(ADR 0008 §9):计数求和、时间取 max、
  // stages/误差轮次由驱动按全体一致值逐 Stage 记录(构造上相同)。
  // stats() 事后纯本地读取 —— root 单独出报告不触发隐式集合。
  RunStats merged = context->stats();
  {
    merged.stages = communication::allreduce_max_u64(merged.stages);
    merged.groups = communication::allreduce_sum_u64(merged.groups);
    merged.blocks_materialized = communication::allreduce_sum_u64(merged.blocks_materialized);
    merged.blocks_encoded = communication::allreduce_sum_u64(merged.blocks_encoded);
    merged.encode_calls_raw = communication::allreduce_sum_u64(merged.encode_calls_raw);
    merged.encode_calls_hipsz = communication::allreduce_sum_u64(merged.encode_calls_hipsz);
    merged.raw_fallbacks = communication::allreduce_sum_u64(merged.raw_fallbacks);
    merged.bytes_h2d = communication::allreduce_sum_u64(merged.bytes_h2d);
    merged.bytes_d2h = communication::allreduce_sum_u64(merged.bytes_d2h);
    merged.host_peak_transient_bytes =
        communication::allreduce_max_u64(merged.host_peak_transient_bytes);
    merged.init_wall_ms = communication::allreduce_max_f64(merged.init_wall_ms);
    merged.execute_wall_ms = communication::allreduce_max_f64(merged.execute_wall_ms);
    merged.host_submit_ms = communication::allreduce_max_f64(merged.host_submit_ms);
    merged.device_ms = communication::allreduce_max_f64(merged.device_ms);
  }

  // 结果身份:会话内随每次集体 simulate 集体递增(查询 digest 的成分)。
  const std::uint64_t run_id = communication::allocate_run_id();
  return make_simulation_result(std::move(state), circuit.global_phase, merged,
                               effective, run_id);
}

}  // namespace compqsim
