// 块组模拟端到端基准:四组对照(稠密 / 窄工作集 Raw / 宽工作集 Raw /
// 宽工作集 hipSZ),报告三时间(端到端墙钟、Host 提交、设备事件)——
// 压缩器内部存在同步,局部耗时不可相加。
// 本程序不注册为 ctest,不含绝对值断言。
//
// 可选第 4 参数 <queries>(默认 0):每模式在 simulate 后追加查询计时
//(单次冷查询 / 同块热循环 / 批量合并),多 rank 报告最慢 rank
//(归约在计时区间之外)。端到端墙钟由本程序自行测量,不依赖 RunStats,
// 不得以统计构建(Profiling)的数字冒充 Release 性能。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include <compqsim/result.hpp>
#include <compqsim/simulator.hpp>

// 静态归档链接契约:compqsim_hip.a 先于 compqsim.a 被扫描,
// 本 TU 若不引用任何 compqsim_hip 符号,工厂实现所在成员不会被提取。
// 内部基准显式引用工厂符号;纯公共头消费者不受此约束影响。
#include "backend/execution_context.hpp"
#include "communication/mpi_session.hpp"

namespace {
volatile bool kForceLinkNever = false;
// 强制提取工厂实现成员(-O3 会消除不可达/无副作用引用;volatile 分支保底)。
void force_backend_link() {
  if (kForceLinkNever) {
    compqsim::Options options;
    compqsim::ExecutionPlan plan;
    static_cast<void>(compqsim::create_execution_context(options, plan));
  }
}
}  // namespace

namespace {

// 分层长程电路:H 层 + 种子化长程 CX 对(驱动跨块 Stage 与重编码)。
compqsim::Circuit layered_circuit(std::size_t n, unsigned layers, unsigned seed) {
  compqsim::CircuitBuilder builder(n);
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<std::uint32_t> qubit(0, static_cast<unsigned>(n) - 1);
  std::uniform_int_distribution<int> kind(0, 2);
  for (unsigned layer = 0; layer < layers; ++layer) {
    for (std::uint32_t q = 0; q < n; ++q) {
      builder.h(q);
    }
    for (std::size_t pair = 0; pair < n / 2; ++pair) {
      std::uint32_t a = qubit(rng);
      std::uint32_t b2 = qubit(rng);
      if (a == b2) {
        continue;
      }
      switch (kind(rng)) {
        case 0:
          builder.cnot(a, b2);
          break;
        case 1:
          builder.cz(a, b2);
          break;
        default:
          builder.rz(0.7, a);
          builder.t(b2);
          break;
      }
    }
  }
  return builder.build();
}

struct Mode {
  const char* name;
  std::size_t b;
  std::size_t g;
  const char* codec;
  double eb;
};

// 查询计时(第 4 参数 K>0 时启用):
//   cold  单次冷查询 —— norm() 为流式解码、不经单块缓存,simulate 后的
//         首个单块查询必为冷(解码 + 取块归约),恰测一次;
//   warm  同块热循环 —— 计时区间外显式预热目标块,K 次全部缓存命中;
//   batch K 个索引一次 amplitudes() 调用(按块合并,每块一次取块归约)。
// 索引构造在计时区间外;多 rank 的最慢值经归约取得,归约本身也在计时
// 区间外。
struct QueryTimings {
  double cold_ms = 0.0;
  double warm_ms = 0.0;
  double batch_ms = 0.0;
  double sink = 0.0;
};

QueryTimings time_queries(compqsim::SimulationResult& result, std::size_t n,
                          std::size_t b, unsigned k) {
  QueryTimings t;
  const std::uint64_t block_amps = std::uint64_t{1} << b;
  const std::uint64_t num_blocks = std::uint64_t{1} << (n - b);
  std::vector<std::uint64_t> batch_idx(k);
  for (unsigned i = 0; i < k; ++i) {
    batch_idx[i] = ((i * 7ULL) % num_blocks) * block_amps + (i % block_amps);
  }
  const std::uint64_t probe = block_amps - 1;  // 冷/热目标:块 0 内索引
  auto t0 = std::chrono::steady_clock::now();
  const std::complex<double> cold = result.amplitude(probe);
  auto t1 = std::chrono::steady_clock::now();
  t.sink += std::abs(cold);
  result.amplitude(probe);  // 显式预热目标块(计时区间外)
  auto t2 = std::chrono::steady_clock::now();
  for (unsigned i = 0; i < k; ++i) {
    const auto a = result.amplitude(probe);
    t.sink -= std::abs(a) * 1e-30;  // 防优化;量级不影响计时口径
  }
  auto t3 = std::chrono::steady_clock::now();
  const auto batch = result.amplitudes(batch_idx);
  auto t4 = std::chrono::steady_clock::now();
  t.sink += static_cast<double>(batch.size()) * 1e-30;
  t.cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  t.warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  t.batch_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
  return t;
}

void run_mode(const Mode& mode, std::size_t n, unsigned layers, unsigned seed,
              unsigned queries) {
  const compqsim::Circuit circuit = layered_circuit(n, layers, seed);
  compqsim::Options options;
  options.block_qubits = mode.b;
  options.group_qubits = mode.g;
  options.codec = mode.codec;
  options.abs_error_bound = mode.eb;
  // 测量注入(默认关闭,行为不变):预算/模式过滤经环境变量,便于 offload
  // 工况与大 qubit 负载的 A/B(基线与当前代码打同款补丁)。
  if (const char* env = std::getenv("COMPQSIM_BENCH_DEVICE_MB")) {
    options.device_memory_budget_mb =
        static_cast<std::size_t>(std::atoi(env));
  }
  if (const char* env = std::getenv("COMPQSIM_BENCH_HOST_MB")) {
    options.host_memory_budget_mb = static_cast<std::size_t>(std::atoi(env));
  }
  if (const char* env = std::getenv("COMPQSIM_BENCH_WINDOW_MB")) {
    options.window_host_budget_mb = static_cast<std::size_t>(std::atoi(env));
  }

  const auto t0 = std::chrono::steady_clock::now();
  compqsim::SimulationResult result = compqsim::simulate(circuit, options);
  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
          .count();
  const double norm = result.norm();  // 触发全量查询,兼作正确性自检
  const auto& stats = result.stats();

  std::printf("%-14s n=%2zu layers=%u stages=%llu groups=%llu blocks=%llu "
              "h2d=%.1fMiB d2h=%.1fMiB payload=%.2fMiB raw_would_be=%.2fMiB "
              "fallbacks=%llu norm=%.6f | wall=%.1fms host=%.1fms device=%.1fms\n",
              mode.name, n, layers, (unsigned long long)stats.stages,
              (unsigned long long)stats.groups,
              (unsigned long long)stats.blocks_materialized,
              stats.bytes_h2d / 1048576.0, stats.bytes_d2h / 1048576.0,
              0.0 /* payload 由查询侧统计 */,
              (std::uint64_t{1} << n) * 16 / 1048576.0,
              (unsigned long long)stats.raw_fallbacks, norm, wall_ms,
              stats.host_submit_ms, stats.device_ms);

  if (queries > 0) {
    const QueryTimings local = time_queries(result, n, mode.b, queries);
    // 最慢 rank:归约在计时区间之外,仅用于汇总输出。
    const double cold = compqsim::communication::allreduce_max_f64(local.cold_ms);
    const double warm = compqsim::communication::allreduce_max_f64(local.warm_ms);
    const double batch = compqsim::communication::allreduce_max_f64(local.batch_ms);
    const compqsim::ExecutionSessionInfo info = compqsim::execution_session_info();
    if (info.rank == 0) {
      std::printf("%-14s queries: k=%u cold=%.3fms(single) warm=%.2fms(%.1fus/q) "
                  "batch=%.2fms(%.1fus/q) [slowest rank]\n",
                  mode.name, queries, cold, warm, warm * 1000.0 / queries,
                  batch, batch * 1000.0 / queries);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  force_backend_link();
  // simulate() 为 SPMD 集体:基准以 singleton(np=1)运行;
  // 多 rank 经 mpirun 启动本程序亦可(每 rank 输出各自视角)。
  int& argc_ref = argc;
  char**& argv_ref = argv;
  compqsim::initialize_execution_session(argc_ref, argv_ref);
  const std::size_t n = argc > 1 ? static_cast<std::size_t>(std::atoi(argv[1])) : 20;
  const unsigned layers = argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 8;
  const unsigned seed = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 20261009;
  const unsigned queries = argc > 4 ? static_cast<unsigned>(std::atoi(argv[4])) : 0;

  const Mode modes[] = {
      {"dense", n, n, "raw", 0.0},          // 完整稠密(单块)
      {"raw-narrow", 12, 14, "raw", 0.0},   // 窄工作集:频繁分段重编码
      {"raw-wide", 12, 16, "raw", 0.0},     // 宽工作集:段合并
      {"hipsz-wide", 12, 16, "hipsz", 1e-6},
  };
  // 模式过滤(逗号分隔;空 = 全跑)。大 qubit 时跳过 dense(单块工作集
  // 装不下),只跑分块模式。
  std::vector<std::string> only;
  if (const char* env = std::getenv("COMPQSIM_BENCH_MODES")) {
    std::string list(env);
    std::string token;
    for (const char c : list) {
      if (c == ',') { only.push_back(token); token.clear(); } else { token += c; }
    }
    if (!token.empty()) only.push_back(token);
  }
  for (const Mode& mode : modes) {
    if (!only.empty() &&
        std::find(only.begin(), only.end(), mode.name) == only.end()) {
      continue;
    }
    try {
      run_mode(mode, n, layers, seed, queries);
    } catch (const std::exception& error) {
      std::printf("%-14s FAILED: %s\n", mode.name, error.what());
      compqsim::finalize_execution_session();
      return 1;
    }
  }
  compqsim::finalize_execution_session();
  return 0;
}
