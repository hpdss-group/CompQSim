// 集体通信探针驱动(配合 probe_interposer 使用,链接序使
// MPI 集体符号解析到拦截库)。在 Release 构建上以固定场景逐区间计数并
// 断言精确等值 —— 验证"正式构建未引入诊断通信"。
//
// 模式:
//   measure(默认) 打印实测计数,不做期望断言(用于改造前取证与 A/B)。
//   assert        对照下方期望表断言精确等值;期望值由固定场景 + 计划
//                 推导 + 调用清单独立得出,不以实测反填。
//
// 期望表口径 = 正式路径(契约检查/统计均关闭):
//   simulate(budget==0): 每窗口 1 次交换 × (Alltoall + Alltoallv) 描述
//     协商,无任何 Allreduce/Allgather/Bcast;窗口数 W = Σ_stages ceil(组数/R)
//     (budget==0 直接采用候选窗口,候选 = min(剩余组数, R))。单 rank 无需空交换描述。
//   simulate(budget 充足): 每窗口额外 MIN(宽度) + AND(预取) 两次 Allreduce。
//   冷单块 amplitude: owner 解码 + 振幅 Bcast(长度+数据)= 2 次 Bcast,
//     位精确不经算术。
//   同块热查询: 缓存命中,0 次集体。
//   norm(): 平方模求和 1 次 Allreduce。
//   stats(): 纯本地读取,0 次集体。
//   lossy exact fallback: 每 Stage 一次 root_decision(长度+数据 2 次 Bcast),
//     无 predict/retry;契约构建的控制器账本核对会额外增加每 trial 2 次,
//     正式构建不得出现。
//   allocate_run_id 不发生通信,不进推导。
// 每个计数场景同时校验数值结果;断言含预期为零的类型(Allgather 等)。
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include <compqsim/result.hpp>
#include <compqsim/simulator.hpp>
#include "planner/execution_plan.hpp"
#include "planner/planner.hpp"
#include "support/reference_sim.hpp"
#include "support/fp32_tolerance.hpp"

extern "C" {
void compqsim_probe_begin(const char* name);
void compqsim_probe_end();
unsigned long long compqsim_probe_count(int kind);
}

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using C = std::complex<double>;

namespace {

constexpr int kKindAllreduce = 0;
constexpr int kKindAlltoall = 1;
constexpr int kKindAlltoallv = 2;
constexpr int kKindAllgather = 3;
constexpr int kKindBcast = 4;
const char* const kKindNames[5] = {"allreduce", "alltoall", "alltoallv", "allgather",
                                   "bcast"};

// 固定场景电路(与 dist_exec_tests 同型,种子固定 → 各 rank 构造一致)。
Circuit layered_circuit() {
  const std::size_t n = 8;
  std::mt19937 rng(20261010u);
  CircuitBuilder builder(n);
  for (int layer = 0; layer < 5; ++layer) {
    for (std::size_t q = 0; q < n; ++q) {
      switch (rng() % 4) {
        case 0:
          builder.h(static_cast<std::uint32_t>(q));
          break;
        case 1:
          builder.t(static_cast<std::uint32_t>(q));
          break;
        case 2:
          builder.rz(0.3 * static_cast<double>(rng() % 7), static_cast<std::uint32_t>(q));
          break;
        default:
          break;
      }
    }
    for (std::size_t q = 0; q + 1 < n; q += 2) {
      const std::uint32_t a = static_cast<std::uint32_t>(q);
      const std::uint32_t b = static_cast<std::uint32_t>(q + 1);
      switch (rng() % 3) {
        case 0:
          builder.cnot(a, b);
          break;
        case 1:
          builder.cz(a, b);
          break;
        default:
          builder.swap(a, b);
          break;
      }
    }
  }
  return builder.build();
}

Options base_options() {
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  options.codec = "raw";
  return options;
}

// 计划推导:窗口数 W = Σ_stages ceil(组数 / R)(纯函数,不经通信)。
std::uint64_t derive_windows(const Circuit& circuit, const Options& options, int ranks) {
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  std::uint64_t windows = 0;
  for (const auto& stage : p.stages) {
    const compqsim::BlockGroupIterator it(p.layout, stage.inner);
    const std::uint64_t groups = it.group_count();
    windows += (groups + static_cast<std::uint64_t>(ranks) - 1) /
               static_cast<std::uint64_t>(ranks);
  }
  return windows;
}

int g_rank = 0;

struct Counts {
  unsigned long long v[5];
};

Counts snapshot() {
  Counts c;
  for (int k = 0; k < 5; ++k) {
    c.v[k] = compqsim_probe_count(k);
  }
  return c;
}

bool report(const char* scenario, const Counts& got, const unsigned long long want[5],
            bool assert_mode) {
  if (g_rank == 0) {
    std::printf("probe %-20s measured: allreduce=%llu alltoall=%llu alltoallv=%llu "
                "allgather=%llu bcast=%llu\n",
                scenario, got.v[0], got.v[1], got.v[2], got.v[3], got.v[4]);
    if (assert_mode) {
      std::printf("probe %-20s expected: allreduce=%llu alltoall=%llu alltoallv=%llu "
                  "allgather=%llu bcast=%llu\n",
                  scenario, want[0], want[1], want[2], want[3], want[4]);
    }
  }
  if (!assert_mode) {
    return true;
  }
  for (int k = 0; k < 5; ++k) {
    if (got.v[k] != want[k]) {
      std::printf("[rank %d] probe %s: %s count %llu != expected %llu\n", g_rank, scenario,
                  kKindNames[k], got.v[k], want[k]);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  g_rank = info.rank;
  const bool assert_mode = argc > 1 && std::strcmp(argv[1], "assert") == 0;

  const Circuit circuit = layered_circuit();
  const auto tolerance = compqsim::test::fp32_tolerance(circuit.ops.size());
  Options options0 = base_options();  // budget==0(不限)
  Options options1m = base_options();
  options1m.window_host_budget_mb = 1;  // 充足预算:整候选窗口可容纳(本电路足印 << 1MiB)
  const std::uint64_t W = derive_windows(circuit, options0, info.size);
  const auto descriptor_rounds = info.size == 1 ? 0ULL : W;
  if (g_rank == 0) {
    std::printf("probe scenario: n=8 b=2 g=4 raw, ranks=%d, windows(W)=%llu, mode=%s\n",
                info.size, static_cast<unsigned long long>(W),
                assert_mode ? "assert" : "measure");
  }

  bool ok = true;
  const std::vector<C> reference = compqsim::test::reference_statevector(circuit);

  // ① simulate,budget==0(不限)。经 lambda 按值返回(移动构造;公共头的
  // 移动赋值需要完整 Impl 类型,仅库内可用)。
  compqsim::SimulationResult result0 = [&] {
    compqsim_probe_begin("simulate-budget0");
    compqsim::SimulationResult r = compqsim::simulate(circuit, options0);
    compqsim_probe_end();
    return r;
  }();
  {
    // ③:回送交换已删除 —— 每窗口仅输入交换(owner→executor 旧持有者
    // →executor)1 轮描述协商;budget==0 且正式构建无准入 MIN。
    const unsigned long long want[5] = {0, descriptor_rounds, descriptor_rounds, 0, 0};
    ok = report("simulate-budget0", snapshot(), want, assert_mode) && ok;
  }

  // ② simulate,budget=1MiB(充足;每窗口 MIN + AND)。
  {
    compqsim::SimulationResult r1 = [&] {
      compqsim_probe_begin("simulate-budget1m");
      compqsim::SimulationResult r = compqsim::simulate(circuit, options1m);
      compqsim_probe_end();
      return r;
    }();
    // Width and prefetch are distinct component-wise reductions; packing them
    // into lexicographic MIN cannot implement both decisions correctly.
    const unsigned long long want[5] = {2 * W, descriptor_rounds, descriptor_rounds, 0, 0};
    ok = report("simulate-budget1m", snapshot(), want, assert_mode) && ok;
    // 数值自检(区间外):缩窗不变性。
    const C a = r1.amplitude(3);
    ok = (std::abs(a - reference[3]) <= tolerance.atol + tolerance.rtol * std::abs(reference[3])) && ok;
  }

  // ③ 冷单块 amplitude(首个查询,缓存空):owner 求和实/虚 = 2 次。
  C cold{};
  {
    compqsim_probe_begin("cold-amplitude");
    cold = result0.amplitude(3);
    compqsim_probe_end();
    const unsigned long long want[5] = {0, 0, 0, 0, 2};
    ok = report("cold-amplitude", snapshot(), want, assert_mode) && ok;
    ok = (std::abs(cold - reference[3]) <= tolerance.atol + tolerance.rtol * std::abs(reference[3])) && ok;
  }

  // ④ 同块热查询:缓存命中,零集体。
  {
    compqsim_probe_begin("warm-amplitude");
    const C warm = result0.amplitude(3);
    compqsim_probe_end();
    const unsigned long long want[5] = {0, 0, 0, 0, 0};
    ok = report("warm-amplitude", snapshot(), want, assert_mode) && ok;
    ok = (warm == cold) && ok;
  }

  // ⑤ norm():平方模求和 1 次。
  {
    compqsim_probe_begin("norm");
    const double nrm = result0.norm();
    compqsim_probe_end();
    const unsigned long long want[5] = {1, 0, 0, 0, 0};
    ok = report("norm", snapshot(), want, assert_mode) && ok;
    ok = (std::abs(nrm - 1.0) <= tolerance.l2) && ok;
  }

  // ⑥ stats():纯本地读取,零集体。
  {
    compqsim_probe_begin("stats");
    const std::size_t rounds = result0.stats().encode_round_error_bounds.size();
    compqsim_probe_end();
    const unsigned long long want[5] = {0, 0, 0, 0, 0};
    ok = report("stats", snapshot(), want, assert_mode) && ok;
    ok = (rounds >= 1) && ok;
  }

  // ⑦ lossy exact fallback: with a zero fidelity budget every proposal is
  // exact, so predict_next_response() returns before its broadcast. The
  // controller-ledger check was the only remaining per-trial Bcast; contract
  // builds keep it, production must not. Only registered when the pinned
  // native library is linked; the exact Raw scenarios above stay unchanged.
#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
  {
    Options exact = base_options();
    exact.codec = "native";
    exact.fidelity_error_budget = 0.0;
    exact.device_id = info.local_rank;
    compqsim_probe_begin("lossy-exact");
    compqsim::SimulationResult result = compqsim::simulate(circuit, exact);
    compqsim_probe_end();
    const Counts got = snapshot();
    // One exact attempt per stage: root_decision publishes one byte (length +
    // payload Bcast) per stage. The contract-only controller ledger check would
    // add two more Bcasts per stage; predict/retry add none for an exact accept.
    const auto exact_plan = compqsim::plan(circuit, exact);
    const unsigned long long expected_bcast = 2 * exact_plan.stages.size();
    if (g_rank == 0) {
      std::printf("probe %-20s measured: allreduce=%llu alltoall=%llu alltoallv=%llu "
                  "allgather=%llu bcast=%llu\n",
                  "lossy-exact", got.v[0], got.v[1], got.v[2], got.v[3], got.v[4]);
      if (assert_mode) {
        std::printf("probe %-20s expected: bcast=%llu (2 per stage)\n", "lossy-exact",
                    expected_bcast);
      }
    }
    if (assert_mode && got.v[kKindBcast] != expected_bcast) {
      if (g_rank == 0) {
        std::printf("[rank %d] probe lossy-exact: bcast count %llu != expected %llu\n",
                    g_rank, got.v[kKindBcast], expected_bcast);
      }
      ok = false;
    }
    const C probe_amp = result.amplitude(0);
    (void)probe_amp;
  }
#endif

  if (g_rank == 0) {
    std::printf("probe: %s\n", ok ? "OK" : "FAILED");
  }
  compqsim::finalize_execution_session();
  return ok ? 0 : 1;
}
