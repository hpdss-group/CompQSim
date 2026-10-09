// 块组模拟端到端基准:四组对照(稠密 / 窄工作集 Raw / 宽工作集 Raw /
// 宽工作集 hipSZ),报告三时间(端到端墙钟、Host 提交、设备事件)——
// 压缩器内部存在同步,局部耗时不可相加。测量协议见 README.md;
// 本程序不注册为 ctest,不含绝对值断言。
#include <chrono>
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

// 静态归档链接契约(ADR 0005):compqsim_hip.a 先于 compqsim.a 被扫描,
// 本 TU 若不引用任何 compqsim_hip 符号,工厂实现所在成员不会被提取。
// 内部基准显式引用工厂符号;纯公共头消费者见 ADR 0005 的链接注意事项。
#include "backend/execution_context.hpp"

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

void run_mode(const Mode& mode, std::size_t n, unsigned layers, unsigned seed) {
  const compqsim::Circuit circuit = layered_circuit(n, layers, seed);
  compqsim::Options options;
  options.block_qubits = mode.b;
  options.group_qubits = mode.g;
  options.codec = mode.codec;
  options.abs_error_bound = mode.eb;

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
}

}  // namespace

int main(int argc, char** argv) {
  force_backend_link();
  // simulate() 为 SPMD 集体(ADR 0008):基准以 singleton(np=1)运行;
  // 多 rank 经 mpirun 启动本程序亦可(每 rank 输出各自视角)。
  int& argc_ref = argc;
  char**& argv_ref = argv;
  compqsim::initialize_execution_session(argc_ref, argv_ref);
  const std::size_t n = argc > 1 ? static_cast<std::size_t>(std::atoi(argv[1])) : 20;
  const unsigned layers = argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 8;
  const unsigned seed = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 20261009;

  const Mode modes[] = {
      {"dense", n, n, "raw", 0.0},          // 完整稠密(单块)
      {"raw-narrow", 12, 14, "raw", 0.0},   // 窄工作集:频繁分段重编码
      {"raw-wide", 12, 16, "raw", 0.0},     // 宽工作集:段合并
      {"hipsz-wide", 12, 16, "hipsz", 1e-6},
  };
  for (const Mode& mode : modes) {
    try {
      run_mode(mode, n, layers, seed);
    } catch (const std::exception& error) {
      std::printf("%-14s FAILED: %s\n", mode.name, error.what());
      compqsim::finalize_execution_session();
      return 1;
    }
  }
  compqsim::finalize_execution_session();
  return 0;
}
