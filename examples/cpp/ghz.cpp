// 示例:程序化构造 4-qubit GHZ 电路,经分布式执行引擎模拟
// 并查询 Pauli-Z 期望与振幅。simulate() 为 SPMD 集体调用 —— main 先初始
// 化执行会话;不经 mpirun 直接运行 = singleton(np=1)。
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

  compqsim::CircuitBuilder builder(4);
  builder.h(0);
  for (std::uint32_t q = 0; q + 1 < 4; ++q) {
    builder.cnot(q, q + 1);
  }
  const compqsim::Circuit circuit = builder.build();

  compqsim::Options options;
  options.codec = "raw";  // 基础 HIP+MPI 示例不要求可选压缩库。
  options.validate();
  // 结果生命周期不得跨 finalize_execution_session(公共契约)。
  bool ok = true;
  {
    auto result = compqsim::simulate(circuit, options);

    // Collective queries (amplitude/norm/z_expectation): every rank must
    // issue the same calls in the same order; each statement below is a
    // separate call so argument evaluation order and short-circuiting
    // cannot skip or reorder a collective. Only printing is rank-0-only.
    const auto amp0 = result.amplitude(0);
    const auto amp15 = result.amplitude(15);
    const double norm = result.norm();
    // GHZ 的 ZZ 串期望 = 1(两支路同号)。
    const double zz01 = result.z_expectation({0, 1});
    const double zz03 = result.z_expectation({0, 3});
    const double want = 0.7071067811865476;
    const bool values_ok = std::abs(amp0.real() - want) <= 1e-6 &&
                           std::abs(amp15.real() - want) <= 1e-6 &&
                           std::abs(norm - 1.0) <= 1e-6 &&
                           std::abs(zz01 - 1.0) <= 1e-6 && std::abs(zz03 - 1.0) <= 1e-6;
    if (!values_ok) ok = false;
    if (info.rank == 0) {
      std::printf("ghz state: |0000> = %.6f |1111> = %.6f (norm %.6f)\n", amp0.real(),
                  amp15.real(), norm);
      std::printf("<Z0Z1> = %.6f  <Z0Z3> = %.6f\n", zz01, zz03);
      if (!values_ok) {
        std::fprintf(stderr, "ghz: amplitudes/expectations deviate from analytic values\n");
      }
    }
  }
  compqsim::finalize_execution_session();
  return ok ? 0 : 1;
}
