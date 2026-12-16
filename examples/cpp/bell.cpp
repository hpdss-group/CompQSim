// 示例:程序化构造 Bell 电路,经分布式执行引擎模拟并查询
// 振幅。simulate() 为 SPMD 集体调用 —— main 先初始化执行会话;不经
// mpirun 直接运行 = singleton(np=1),经 mpirun -np R 运行为一卡一 rank。
#include <cmath>
#include <cstdio>

#include "compqsim/circuit.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);

  const compqsim::Circuit circuit =
      compqsim::CircuitBuilder(2).h(0).cnot(0, 1).build();

  compqsim::Options options;  // device auto
  options.codec = "raw";  // 基础 HIP+MPI 示例不要求可选压缩库。
  options.validate();

  // 结果生命周期不得跨 finalize_execution_session(公共契约):查询在
  // 作用域内完成,result 先于会话关闭析构。
  bool ok = true;
  {
    auto result = compqsim::simulate(circuit, options);

    if (info.rank == 0) {
    std::printf("bell state: |00> = %.6f |11> = %.6f (norm %.6f)\n",
                result.amplitude(0).real(), result.amplitude(3).real(), result.norm());
    std::printf("expectation |00|+|11| = %.6f %.6f\n", result.probability(0),
                result.probability(3));
    const double want = 0.7071067811865476;
    if (std::abs(result.amplitude(0).real() - want) > 1e-6 ||
        std::abs(result.amplitude(3).real() - want) > 1e-6 ||
        std::abs(result.probability(0) - 0.5) > 1e-6 ||
        std::abs(result.probability(3) - 0.5) > 1e-6) {
      std::fprintf(stderr, "bell: amplitudes/probabilities deviate from analytic values\n");
      ok = false;
    }
    const auto& stats = result.stats();
    if (stats.performance_collected) {
      std::printf("stats: groups=%llu blocks=%llu\n",
                  static_cast<unsigned long long>(stats.groups),
                  static_cast<unsigned long long>(stats.blocks_encoded));
    } else {
      std::printf("stats: not collected (requires COMPQSIM_ENABLE_PROFILING)\n");
    }
    }
  }
  compqsim::finalize_execution_session();
  return ok ? 0 : 1;
}
