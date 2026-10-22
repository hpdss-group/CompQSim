// 零跳过定向回归(Zero 状态 + 全零组快速路径;HIP 设备测试,singleton)。
//
// 覆盖矩阵(计划 Step 4):
//   B1 全零输入组整组跳过(raw/hipszp):三重 oracle(独立参考解释器 +
//        稠密 HIP)+ ZSKIP trace 证明快速路径确实被取用;
//   B2 零+非零混合组:零输入经 memset 物化(统计口径),数值正确;
//   B3 阶段重组:不同 b/g 切分一致(raw 紧容差;hipszp 误差预算内),
//        零块与非零伙伴重新同组时回到常规路径;
//   B4 归零后复活:幅度迁走→迁回,证书随发布更新,无永久免算标记;
//   B5 相位敏感守护:非零组绝不跳过(t/rz/s 相位门使错误跳过必然失败);
//   B6 重复运行逐位确定(raw/hipszp);
//   B7 零证书块查询位型:解码语义恰为 +0.0(无 -0.0);
//   B8 编码守护零证书输出(hipszp):混合组输出恰零 → 零证书 → 下游复活。
// 统计恒等式仅在 PROFILING 构建(输入槽位守恒/输出守恒)。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "hip/support/hip_diff_helpers.hpp"
#include "planner/planner.hpp"  // B1 断言:从同一 plan 的 stage 几何推导期望
#include "hip/support/runtime_options.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using C = std::complex<double>;

namespace {

std::size_t count_trace_tag(const std::string &path, const char *tag) {
  std::ifstream in(path);
  std::size_t count = 0;
  std::string line;
  while (std::getline(in, line)) {
    if (line.compare(0, std::strlen(tag), tag) == 0) {
      ++count;
    }
  }
  return count;
}

// 在 COMPQSIM_RUNTIME_TRACE 下运行 simulate,返回 {结果, ZSKIP 行数,
// EXEC 行数, ZSKIP 站点 (stage,group)};trace 文件用后即删。快速路径
// 取用证明不依赖统计构建。
struct TracedRun {
  compqsim::SimulationResult result;
  std::size_t zskip_events = 0;
  std::size_t exec_events = 0;
  std::vector<std::pair<std::size_t, std::uint64_t>> zskip_sites;
};

// RAII:异常路径同样解除环境变量并清理 trace 文件。
struct TraceEnvGuard {
  std::string path;
  explicit TraceEnvGuard(std::string p) : path(std::move(p)) {
    ::setenv("COMPQSIM_RUNTIME_TRACE", path.c_str(), 1);
  }
  ~TraceEnvGuard() {
    ::unsetenv("COMPQSIM_RUNTIME_TRACE");
    ::remove(path.c_str());
  }
};

TracedRun run_traced(const Circuit &circuit, const Options &options) {
  const std::string path = "/tmp/compqsim_zskip_trace_" + std::to_string(::getpid()) + "_" +
                           std::to_string(reinterpret_cast<std::uintptr_t>(&options)) + ".log";
  ::remove(path.c_str());
  TraceEnvGuard guard(path);
  // 直接初始化(不经默认构造 —— Impl 不完整类型限制)。
  compqsim::SimulationResult result = compqsim::simulate(circuit, options);
  std::size_t zskip = 0;
  std::size_t exec = 0;
  std::vector<std::pair<std::size_t, std::uint64_t>> zskip_sites;
  {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
      if (line.compare(0, 6, "ZSKIP ") == 0) {
        ++zskip;
        unsigned long long stage = 0;
        unsigned long long group = 0;
        if (std::sscanf(line.c_str(), "ZSKIP stage=%llu group=%llu", &stage, &group) == 2) {
          zskip_sites.emplace_back(static_cast<std::size_t>(stage),
                                   static_cast<std::uint64_t>(group));
        }
      } else if (line.compare(0, 5, "EXEC ") == 0) {
        ++exec;
      }
    }
  }
  return TracedRun{std::move(result), zskip, exec, std::move(zskip_sites)};
}

bool all_zero_bits_plus(const std::vector<C> &amps) {
  for (const C &a : amps) {
    if (a.real() != 0.0 || a.imag() != 0.0 || std::signbit(a.real()) || std::signbit(a.imag())) {
      return false;
    }
  }
  return true;
}

} // namespace

// ---- B1:全零输入组整组跳过(raw)----
TEST_CASE("zero-skip: all-zero-input groups skip and match reference (raw)", "[runtime][zero]") {
  // n=8,b=2,g=4:16 块、4 组;幅度只在组 0/1(块 0 与 4),组 2、3
  //(块 8-15)全零输入 → 整组跳过。t/rz 相位门使"错误跳过非零组"必然
  // 在对照中失败。
  CircuitBuilder builder(8);
  builder.h(0).cnot(0, 4).t(2).rz(0.6, 7);
  const Circuit circuit = builder.build();
  const Options options = compqsim::test::runtime_options(2, 4);

  // 与生产同一确定性纯函数:跳过组的 bpg 从 plan 的 stage 几何取
  //(2^|inner| 随 planner 分段变化,不再恒等于 2^(g-b))。
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  TracedRun run = run_traced(circuit, options);
  REQUIRE(run.zskip_events >= 2); // 全零输入组被跳过(路径确实被取用)
  REQUIRE(run.exec_events > run.zskip_events);

  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  compqsim::test::require_amplitudes_close(compqsim::test::all_amplitudes(run.result, 8), want);
  compqsim::test::require_amplitudes_close(compqsim::test::all_amplitudes(run.result, 8),
                                           compqsim::test::dense_hip(circuit));
  CHECK(std::abs(run.result.norm() - 1.0) < 1e-10);

#if COMPQSIM_PROFILING
  const auto &stats = run.result.stats();
  CHECK(stats.groups_zero_skipped == run.zskip_events); // 本地 == 全局(np=1)
  // 每个跳过组贡献所在 stage 的 bpg = 2^|inner|,期望和按 ZSKIP 站点
  // 从同一 plan 精确推导(planner 分段演进不破坏该恒等式)。
  std::uint64_t expected_skip_blocks = 0;
  for (const auto &site : run.zskip_sites) {
    expected_skip_blocks += std::uint64_t{1} << p.stages.at(site.first).inner.size();
  }
  CHECK(stats.blocks_zero_from_skip == expected_skip_blocks);
#endif
}

#if COMPQSIM_TESTS_WITH_HIPSZP
// ---- B1:全零输入组整组跳过(hipszp,大块 engage)----
TEST_CASE("zero-skip: all-zero-input groups skip within error budget (hipszp)",
          "[runtime][zero][hipszp]") {
  CircuitBuilder builder(12);
  builder.h(0).cnot(0, 9).t(3);
  const Circuit circuit = builder.build();
  const Options options = compqsim::test::runtime_options(8, 10, "hipszp", 1e-6);

  TracedRun run = run_traced(circuit, options);
  REQUIRE(run.zskip_events >= 1);

  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = compqsim::test::all_amplitudes(run.result, 12);
  const double bound = compqsim::test::encode_error_l2_bound(
      run.result.stats().encode_round_error_bounds, std::uint64_t{1} << 12);
  CHECK(compqsim::test::l2_error(got, want) <= bound + compqsim::test::kBoundFp);
  CHECK(std::abs(run.result.norm() - 1.0) <= bound + compqsim::test::kBoundFp);
}
#endif

// ---- B2:零+非零混合组(memset 物化)----
TEST_CASE("zero-skip: mixed groups materialize certified-zero inputs via memset",
          "[runtime][zero]") {
  // n=6,b=2,g=4:组 0(块 0-3)含非零块 0/2 与证书零块 1/3;组 1-3 全零
  // 输入 → 跳过。混合组必须正常计算(zero 输入 memset +0.0)。
  CircuitBuilder builder(6);
  builder.h(0).cnot(0, 3).t(1);
  const Circuit circuit = builder.build();
  const Options options = compqsim::test::runtime_options(2, 4);

  TracedRun run = run_traced(circuit, options);
  REQUIRE(run.zskip_events >= 3); // 组 1、2、3(块 4-15)

  compqsim::test::require_amplitudes_close(compqsim::test::all_amplitudes(run.result, 6),
                                           compqsim::test::reference_statevector(circuit));
#if COMPQSIM_PROFILING
  const auto &stats = run.result.stats();
  CHECK(stats.zero_input_memsets >= 1); // 混合组的证书零输入经 memset 物化
  // 精确次数随 planner 分段形状变化(当前单 stage inner={3} → bpg=2,
  // 计算组恰 1 个零证书伙伴;旧两 stage 形状下为 2)。断言核心是路径
  // 覆盖与下方守恒恒等式,不钉死分段形状。
  // 混合组照常物化(含 memset 槽位),输出不得因零输入而跳过编码。
  CHECK(stats.blocks_encoded + stats.blocks_zero_from_guard == stats.blocks_materialized);
#endif
}

// ---- B3:阶段重组(不同 b/g 切分一致;零与非零伙伴重新同组)----
TEST_CASE("zero-skip: different block/group splits agree (raw tight, hipszp budget)",
          "[runtime][zero]") {
  CircuitBuilder builder(6);
  builder.h(0).cnot(0, 5).t(2).swap(1, 4).cz(3, 5).h(5);
  const Circuit circuit = builder.build();
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);

  for (const auto &[b, g] :
       std::vector<std::pair<std::size_t, std::size_t>>{{1, 3}, {2, 4}, {3, 5}}) {
    const Options options = compqsim::test::runtime_options(b, g);
    TracedRun run = run_traced(circuit, options);
    compqsim::test::require_amplitudes_close(compqsim::test::all_amplitudes(run.result, 6), want);
  }

#if COMPQSIM_TESTS_WITH_HIPSZP
  const Options hip = compqsim::test::runtime_options(3, 5, "hipszp", 1e-6);
  TracedRun run = run_traced(circuit, hip);
  const double bound = compqsim::test::encode_error_l2_bound(
      run.result.stats().encode_round_error_bounds, std::uint64_t{1} << 6);
  CHECK(compqsim::test::l2_error(compqsim::test::all_amplitudes(run.result, 6), want) <=
        bound + compqsim::test::kBoundFp);
#endif
}

// ---- B4:归零后复活(证书动态更新,无永久免算)----
TEST_CASE("zero-skip: amplitude leaves and returns to zeroed blocks (revival)", "[runtime][zero]") {
  // h(0) 后 cnot(0,4) 把幅度搬出块 0,x(5).x(5) 与之同段融合(planner
  // 容量内不分段):模板内互逆,终态与分步执行一致。数值 oracle 保证
  // 融合模板与零证书输入的交互正确;跨 stage 的证书复活编排由 B8
  //(分段电路)承载。
  CircuitBuilder builder(6);
  builder.h(0).cnot(0, 4).x(5).x(5);
  const Circuit circuit = builder.build();
  const Options options = compqsim::test::runtime_options(2, 4);

  TracedRun run = run_traced(circuit, options);
  compqsim::test::require_amplitudes_close(compqsim::test::all_amplitudes(run.result, 6),
                                           compqsim::test::reference_statevector(circuit));
  CHECK(std::abs(run.result.norm() - 1.0) < 1e-10);
}

#if COMPQSIM_TESTS_WITH_HIPSZP
// ---- B8:编码守护零证书输出的产生与下游复活(hipszp)----
TEST_CASE("zero-skip: guard-certified zero outputs revive in later stages (hipszp)",
          "[runtime][zero][hipszp]") {
  // n=6,b=3,g=5(内位容量 2):mixing 位 {3,4,5} 超容量 → 强制分段:
  // 段1 [h(0).x(3).cnot(0,4)] inner={3,4};段2 [cnot(0,5).x(3)] inner={3,5}。
  // 编排:段1 幅度迁出块 0(→块 1/3)→ 块 0/2 守护证书;段2 块 0(证书
  // 零)+ 块 1(非零)同组计算 → 幅度回到块 0(证书复活,块 1 归零再获
  // 证书)。若存在"永久免算"标记,块 0 的幅度将丢失。注意:planner 在
  // 容量内会融合同段门(如 x(5).x(5)),跨段复活必须用超容量电路。
  CircuitBuilder builder(6);
  builder.h(0).x(3).cnot(0, 4).cnot(0, 5).x(3);
  const Circuit circuit = builder.build();
  const Options options = compqsim::test::runtime_options(3, 5, "hipszp", 1e-6);

  TracedRun run = run_traced(circuit, options);
  REQUIRE(run.zskip_events >= 1); // 段1 的全零输入组(q5=1)
#if COMPQSIM_PROFILING
  // 段1 块 0/2 + 段2 块 1/3/4/5 等守护零证书输出(幅值迁走/线性映射保持零)。
  CHECK(run.result.stats().blocks_zero_from_guard >= 2);
#endif
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = compqsim::test::all_amplitudes(run.result, 6);
  const double bound = compqsim::test::encode_error_l2_bound(
      run.result.stats().encode_round_error_bounds, std::uint64_t{1} << 6);
  CHECK(compqsim::test::l2_error(got, want) <= bound + compqsim::test::kBoundFp);
  // 复活幅度确实回到块 0(若守护证书被误当作永久跳过,幅度丢失 → 范数塌缩)。
  CHECK(std::abs(run.result.norm() - 1.0) <= bound + compqsim::test::kBoundFp);
}
#endif

// ---- B5:相位敏感守护(非零组绝不跳过)----
TEST_CASE("zero-skip: phase-sensitive guard - nonzero groups are never skipped",
          "[runtime][zero]") {
  // 相位门密集作用于非零幅度(t/s/tdg/rz + 受控相位);若任何非零组被
  // 误跳过,其相位/幅度立即偏离参考(1e-12 级紧容差)。
  CircuitBuilder builder(6);
  builder.h(0).t(0).s(1).cnot(0, 3).tdg(2).rz(0.3, 2).cz(0, 5).h(5).t(5);
  const Circuit circuit = builder.build();
  const Options options = compqsim::test::runtime_options(2, 4);

  TracedRun run = run_traced(circuit, options);
  compqsim::test::require_amplitudes_close(compqsim::test::all_amplitudes(run.result, 6),
                                           compqsim::test::reference_statevector(circuit));
  // 大多数组仍应被跳过(幅度稀疏)—— 守护与收益并存。
  REQUIRE(run.zskip_events >= 1);
}

// ---- B6 + B7:重复运行逐位确定;零证书查询位型恰为 +0.0 ----
TEST_CASE("zero-skip: determinism across repeated runs and +0.0 zero-certificate decode",
          "[runtime][zero]") {
  CircuitBuilder builder(8);
  builder.h(0).cnot(0, 4).t(2).rz(0.6, 7);
  const Circuit circuit = builder.build();

  const auto run_once = [&](const std::string &codec, double eb) {
    return compqsim::simulate(circuit, compqsim::test::runtime_options(2, 4, codec, eb));
  };

  // raw:两次运行振幅逐位一致(memcmp 位级)。
  {
    auto a = run_once("raw", 0.0);
    auto b = run_once("raw", 0.0);
    const std::vector<C> va = compqsim::test::all_amplitudes(a, 8);
    const std::vector<C> vb = compqsim::test::all_amplitudes(b, 8);
    REQUIRE(va.size() == vb.size());
    CHECK(std::memcmp(va.data(), vb.data(), va.size() * sizeof(C)) == 0);
    // 零证书块(块 8-15)查询位型恰为 +0.0(解码语义;无 -0.0)。
    std::vector<C> zeros;
    for (std::uint64_t i = 128; i < 256; ++i) { // 块 8-15 的振幅
      zeros.push_back(a.amplitude(i));
    }
    REQUIRE(zeros.size() == 128);
    CHECK(all_zero_bits_plus(zeros));
    // 范数与 Z 期望不受零证书表示影响。
    CHECK(std::abs(a.norm() - 1.0) < 1e-10);
  }

#if COMPQSIM_TESTS_WITH_HIPSZP
  // hipszp:两次运行同样逐位确定(确定性契约)。
  {
    auto a = run_once("hipszp", 1e-6);
    auto b = run_once("hipszp", 1e-6);
    const std::vector<C> va = compqsim::test::all_amplitudes(a, 8);
    const std::vector<C> vb = compqsim::test::all_amplitudes(b, 8);
    REQUIRE(va.size() == vb.size());
    CHECK(std::memcmp(va.data(), vb.data(), va.size() * sizeof(C)) == 0);
    CHECK(std::abs(a.norm() - 1.0) < 1e-6);
  }
#endif
}
