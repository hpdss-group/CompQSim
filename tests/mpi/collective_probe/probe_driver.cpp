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
//     协商;窗口本身无 Allreduce/Allgather/Bcast;窗口数 W = Σ_stages ceil(组数/R)
//     (budget==0 直接采用候选窗口,候选 = min(剩余组数, R))。单 rank 无需空交换描述。
//     simulate 固定开销 5 次 Allreduce = 启动校验 4 次(MIN/AND/MIN/MAX)
//     + Raw 门命中计数打包 SUM 1 次(每构建都做,见 distributed_simulator)。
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

#include <mpi.h>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include <compqsim/result.hpp>
#include <compqsim/simulator.hpp>
#include "planner/execution_plan.hpp"
#include "planner/planner.hpp"
#include "runtime/errors.hpp"
#include "support/reference_sim.hpp"
#include "support/fp32_tolerance.hpp"

extern "C" {
void compqsim_probe_begin(const char* name);
void compqsim_probe_end();
unsigned long long compqsim_probe_count(int kind);
int compqsim_probe_sequence_length();
int compqsim_probe_entry(int i, int* kind, int* op_code, int* datatype_size,
                         int* count, int* root);
int compqsim_probe_alltoallv_peer(int i, int peer, int* send_count, int* recv_count);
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
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options, compqsim::execution_session_info().size);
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

struct SeqEntry {
  int kind = 0;
  int op = 0;
  int tsize = 0;
  int count = 0;
  int root = -1;
  bool operator==(const SeqEntry& o) const {
    return kind == o.kind && op == o.op && tsize == o.tsize && count == o.count &&
           root == o.root;
  }
};

std::vector<SeqEntry> local_sequence() {
  std::vector<SeqEntry> seq;
  const int n = compqsim_probe_sequence_length();
  seq.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    SeqEntry e;
    if (compqsim_probe_entry(i, &e.kind, &e.op, &e.tsize, &e.count, &e.root) != 0) {
      seq.push_back(e);
    }
  }
  return seq;
}

// 全序签名跨 rank 核对(仅 assert 模式;驱动层 MPI_Gatherv/Gather 在探针区间
// 外执行,不计入签名):标量字段序列必须全 rank 逐条相等;Alltoallv 计数按
// peer 配对(a 发往 b 的计数 == b 收到来自 a 的计数)。
bool sequences_match(const std::vector<SeqEntry>& a, const std::vector<SeqEntry>& b) {
  return a == b;
}

// 金标准期望顺序(np=2 固定场景,由代码推导而非实测反填):
// 启动 MIN/AND/MIN/MAX + 每窗口交换(预算档另加 MIN/AND 在交换前)
// + Raw 门命中打包 SUM;冷查询两段 Bcast;native-invalid 为启动失败广播。
std::vector<SeqEntry> expected_sequence(const char* scenario, std::uint64_t windows) {
  const auto E = [](int kind, int op, int tsize, int count, int root = -1) {
    SeqEntry e;
    e.kind = kind; e.op = op; e.tsize = tsize; e.count = count; e.root = root;
    return e;
  };
  std::vector<SeqEntry> exp;
  const auto startup4 = [&] {
    exp.push_back(E(0, 1, 8, 1)); exp.push_back(E(0, 4, 4, 1));
    exp.push_back(E(0, 1, 8, 1)); exp.push_back(E(0, 2, 8, 1));
  };
  const auto exchange_round = [&] {
    exp.push_back(E(1, 0, 4, 1)); exp.push_back(E(2, 0, 4, 0));
  };
  const std::string s(scenario);
  if (s == "simulate-budget0" || s == "raw-exact") {
    startup4();
    for (std::uint64_t i = 0; i < windows; ++i) exchange_round();
    exp.push_back(E(0, 3, 8, 9));
  } else if (s == "simulate-budget1m") {
    startup4();
    for (std::uint64_t i = 0; i < windows; ++i) {
      exp.push_back(E(0, 1, 8, 1)); exp.push_back(E(0, 4, 4, 1));
      exchange_round();
    }
    exp.push_back(E(0, 3, 8, 9));
  } else if (s == "cold-amplitude") {
    exp.push_back(E(4, 0, 8, 1, 0));
    exp.push_back(E(4, 0, 1, 32, 0));
  } else if (s == "norm") {
    exp.push_back(E(0, 3, 8, 1));
  } else if (s == "native-invalid") {
    exp.push_back(E(0, 1, 8, 1)); exp.push_back(E(0, 4, 4, 1));
    const std::string msg =
        "compqsim: native compression requires fidelity_error_budget in (0,1); "
        "use codec=raw for exact storage";
    exp.push_back(E(4, 0, 8, 1, 0));
    exp.push_back(E(4, 0, 1, static_cast<int>(msg.size()), 0));
  }
  return exp;
}

bool check_sequence(const char* scenario, bool assert_mode, int ranks,
                    std::uint64_t windows) {
  if (g_rank == 0 && std::getenv("COMPQSIM_PROBE_DUMP") != nullptr) {
    const std::vector<SeqEntry> seq = local_sequence();
    std::printf("probe-seq %s (%zu entries):\n", scenario, seq.size());
    for (std::size_t i = 0; i < seq.size(); ++i) {
      std::printf("  [%zu] kind=%d op=%d tsize=%d count=%d root=%d\n", i, seq[i].kind,
                  seq[i].op, seq[i].tsize, seq[i].count, seq[i].root);
    }
  }
  if (!assert_mode || ranks <= 1) return true;
  const std::vector<SeqEntry> local = local_sequence();

  int local_len = static_cast<int>(local.size());
  std::vector<int> lens(static_cast<std::size_t>(ranks), 0);
  MPI_Allgather(&local_len, 1, MPI_INT, lens.data(), 1, MPI_INT, MPI_COMM_WORLD);
  std::vector<int> flat_local;
  flat_local.reserve(local.size() * 5);
  for (const SeqEntry& e : local) {
    flat_local.push_back(e.kind);
    flat_local.push_back(e.op);
    flat_local.push_back(e.tsize);
    flat_local.push_back(e.count);
    flat_local.push_back(e.root);
  }
  std::vector<int> counts5(static_cast<std::size_t>(ranks));
  std::vector<int> displs(static_cast<std::size_t>(ranks));
  int total = 0;
  for (int r = 0; r < ranks; ++r) {
    counts5[static_cast<std::size_t>(r)] = lens[static_cast<std::size_t>(r)] * 5;
    displs[static_cast<std::size_t>(r)] = total * 5;
    total += lens[static_cast<std::size_t>(r)];
  }
  std::vector<int> flat_all;
  if (g_rank == 0) flat_all.assign(static_cast<std::size_t>(total) * 5, 0);
  MPI_Gatherv(flat_local.data(), static_cast<int>(flat_local.size()), MPI_INT,
              g_rank == 0 ? flat_all.data() : nullptr, counts5.data(), displs.data(),
              MPI_INT, 0, MPI_COMM_WORLD);
  int seq_ok = 1;
  if (g_rank == 0) {
    const auto rebuild = [&](int rank) {
      std::vector<SeqEntry> seq;
      const int off = displs[static_cast<std::size_t>(rank)];
      const int len = lens[static_cast<std::size_t>(rank)];
      seq.reserve(static_cast<std::size_t>(len));
      for (int i = 0; i < len; ++i) {
        SeqEntry e;
        e.kind = flat_all[static_cast<std::size_t>(off + i * 5 + 0)];
        e.op = flat_all[static_cast<std::size_t>(off + i * 5 + 1)];
        e.tsize = flat_all[static_cast<std::size_t>(off + i * 5 + 2)];
        e.count = flat_all[static_cast<std::size_t>(off + i * 5 + 3)];
        e.root = flat_all[static_cast<std::size_t>(off + i * 5 + 4)];
        seq.push_back(e);
      }
      return seq;
    };
    const std::vector<SeqEntry> base = rebuild(0);
    for (int r = 1; r < ranks; ++r) {
      if (!sequences_match(base, rebuild(r))) {
        std::printf("[rank 0] probe %s: sequence mismatch rank %d vs rank 0\n", scenario,
                    r);
        seq_ok = 0;
      }
    }
  }

  // Alltoallv 逐 peer 配对:先全体一致条目数,再定长 Gather 到 root 配对。
  int local_v = 0;
  for (const SeqEntry& e : local) {
    if (e.kind == kKindAlltoallv) ++local_v;
  }
  std::vector<int> vcounts(static_cast<std::size_t>(ranks), 0);
  MPI_Allgather(&local_v, 1, MPI_INT, vcounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int pair_ok = 1;
  for (int r = 0; r < ranks; ++r) {
    if (vcounts[static_cast<std::size_t>(r)] != local_v) pair_ok = 0;
  }
  std::vector<int> all_peer_ok_v(1, pair_ok);
  int all_v_same = 0;
  MPI_Allreduce(&all_peer_ok_v[0], &all_v_same, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  pair_ok = all_v_same;
  if (pair_ok) {
    std::vector<int> flat_peer;
    flat_peer.reserve(static_cast<std::size_t>(local_v) * 2 * static_cast<std::size_t>(ranks));
    for (int i = 0; i < local_len; ++i) {
      if (local[static_cast<std::size_t>(i)].kind != kKindAlltoallv) continue;
      for (int p = 0; p < ranks; ++p) {
        int s = -1, recv = -1;
        if (compqsim_probe_alltoallv_peer(i, p, &s, &recv) == 0) pair_ok = 0;
        flat_peer.push_back(s);
        flat_peer.push_back(recv);
      }
    }
    const int per_rank = static_cast<int>(flat_peer.size());
    std::vector<int> gathered;
    if (g_rank == 0) gathered.assign(static_cast<std::size_t>(per_rank) * ranks, 0);
    MPI_Gather(flat_peer.data(), per_rank, MPI_INT, g_rank == 0 ? gathered.data() : nullptr,
               per_rank, MPI_INT, 0, MPI_COMM_WORLD);
    if (g_rank == 0 && pair_ok) {
      const int stride = 2 * ranks;  // 每条目:send[ranks] + recv[ranks] 交错存放为 (s,r) 对
      for (int t = 0; t < local_v && pair_ok; ++t) {
        for (int a = 0; a < ranks && pair_ok; ++a) {
          for (int b = 0; b < ranks; ++b) {
            const int send_ab =
                gathered[static_cast<std::size_t>(a * per_rank + t * stride + 2 * b)];
            const int recv_ba =
                gathered[static_cast<std::size_t>(b * per_rank + t * stride + 2 * a + 1)];
            if (send_ab != recv_ba) {
              std::printf("[rank 0] probe %s: alltoallv pairing mismatch entry %d %d->%d "
                          "send=%d recv=%d\n",
                          scenario, t, a, b, send_ab, recv_ba);
              pair_ok = 0;
              break;
            }
          }
        }
      }
    }
    int gathered_ok = pair_ok;
    MPI_Allreduce(&gathered_ok, &pair_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  }
  const int golden_local =
      (ranks == 2 && sequences_match(local, expected_sequence(scenario, windows))) ? 1 : 0;
  int golden_all = 1;
  if (ranks == 2) {
    int in = golden_local;
    MPI_Allreduce(&in, &golden_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if (!golden_all && g_rank == 0) {
      std::printf("[rank 0] probe %s: sequence != golden expected sequence\n", scenario);
    }
  }
  int verdict = (seq_ok != 0 && pair_ok != 0 && golden_all != 0) ? 1 : 0;
  MPI_Bcast(&verdict, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return verdict != 0;
}

// 记录层负例:在本地序列上交换一对相邻异算子 Allreduce(不发出任何错序
// collective),比较器必须检出不一致——证明顺序签名真的区分 MIN/AND 序。
bool record_swap_negative_test(const std::vector<SeqEntry>& expected) {
  const std::vector<SeqEntry> seq = local_sequence();
  if (!sequences_match(seq, expected)) return false;
  for (std::size_t i = 0; i + 1 < seq.size(); ++i) {
    if (seq[i].kind == kKindAllreduce && seq[i + 1].kind == kKindAllreduce &&
        seq[i].op != seq[i + 1].op) {
      std::vector<SeqEntry> swapped = seq;
      std::swap(swapped[i], swapped[i + 1]);
      return !sequences_match(swapped, expected);
    }
  }
  return false;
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
    const unsigned long long want[5] = {5, descriptor_rounds, descriptor_rounds, 0, 0};
    ok = report("simulate-budget0", snapshot(), want, assert_mode) && ok;
    ok = check_sequence("simulate-budget0", assert_mode, info.size, W) && ok;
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
    const unsigned long long want[5] = {5 + 2 * W, descriptor_rounds, descriptor_rounds, 0, 0};
    ok = report("simulate-budget1m", snapshot(), want, assert_mode) && ok;
    ok = check_sequence("simulate-budget1m", assert_mode, info.size, W) && ok;
    if (assert_mode && !record_swap_negative_test(expected_sequence("simulate-budget1m", W))) {
      if (g_rank == 0)
        std::printf("probe simulate-budget1m: record-swap negative test failed\n");
      ok = false;
    }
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
    ok = check_sequence("cold-amplitude", assert_mode, info.size, W) && ok;
    ok = (std::abs(cold - reference[3]) <= tolerance.atol + tolerance.rtol * std::abs(reference[3])) && ok;
  }

  // ④ 同块热查询:缓存命中,零集体。
  {
    compqsim_probe_begin("warm-amplitude");
    const C warm = result0.amplitude(3);
    compqsim_probe_end();
    const unsigned long long want[5] = {0, 0, 0, 0, 0};
    ok = report("warm-amplitude", snapshot(), want, assert_mode) && ok;
    ok = check_sequence("warm-amplitude", assert_mode, info.size, W) && ok;
    ok = (warm == cold) && ok;
  }

  // ⑤ norm():平方模求和 1 次。
  {
    compqsim_probe_begin("norm");
    const double nrm = result0.norm();
    compqsim_probe_end();
    const unsigned long long want[5] = {1, 0, 0, 0, 0};
    ok = report("norm", snapshot(), want, assert_mode) && ok;
    ok = check_sequence("norm", assert_mode, info.size, W) && ok;
    ok = (std::abs(nrm - 1.0) <= tolerance.l2) && ok;
  }

  // ⑥ stats():纯本地读取,零集体。
  {
    compqsim_probe_begin("stats");
    const std::size_t rounds = result0.stats().encode_round_error_bounds.size();
    compqsim_probe_end();
    const unsigned long long want[5] = {0, 0, 0, 0, 0};
    ok = report("stats", snapshot(), want, assert_mode) && ok;
    ok = check_sequence("stats", assert_mode, info.size, W) && ok;
    ok = (rounds >= 1) && ok;
  }

  // ⑦ lossy exact fallback: with a zero fidelity budget every proposal is
  // exact, so predict_next_response() returns before its broadcast. The
  // controller-ledger check was the only remaining per-trial Bcast; contract
  // builds keep it, production must not. Only registered when the pinned
  // native library is linked; the exact Raw scenarios above stay unchanged.
#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
  // Raw exact path remains broadcast-free (no lossy root decision).
  {
    Options exact = base_options();
    exact.fidelity_error_budget = 0.0;
    exact.device_id = info.local_rank;
    compqsim_probe_begin("raw-exact");
    compqsim::SimulationResult result = compqsim::simulate(circuit, exact);
    compqsim_probe_end();
    const unsigned long long want[5] = {5, descriptor_rounds, descriptor_rounds, 0, 0};
    ok = report("raw-exact", snapshot(), want, assert_mode) && ok;
    ok = check_sequence("raw-exact", assert_mode, info.size, W) && ok;
    const C probe_amp = result.amplitude(0);
    (void)probe_amp;
  }
  // Zero-budget Native is a configuration error on every rank and must not
  // deadlock; the startup protocol broadcasts the first invalid reason.
  {
    Options invalid = base_options();
    invalid.codec = "native";
    invalid.fidelity_error_budget = 0.0;
    bool rejected = false;
    compqsim_probe_begin("native-invalid");
    try {
      auto result = compqsim::simulate(circuit, invalid);
      (void)result;
    } catch (const compqsim::UniformConfigError&) {
      rejected = true;
    }
    compqsim_probe_end();
    if (!rejected) {
      if (g_rank == 0)
        std::printf("probe native-invalid: expected UniformConfigError\n");
      ok = false;
    }
    ok = check_sequence("native-invalid", assert_mode, info.size, W) && ok;
  }
#endif

  if (g_rank == 0) {
    std::printf("probe: %s\n", ok ? "OK" : "FAILED");
  }
  compqsim::finalize_execution_session();
  return ok ? 0 : 1;
}
