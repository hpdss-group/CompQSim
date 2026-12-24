// WindowScheduler/WindowSchedule 契约测试(纯逻辑,无 MPI/HIP):
//   1. 确定性:同输入同输出;
//   2. 每窗口每 executor 至多一组(轮转与 shifted 同为窗口内排列);
//   3. 全体窗口合并恰执行每组一次(访问序连续推进);
//   4. 准入缩窗 = 候选前缀:任意前缀长度下 executor 分配不变;
//   5. candidate_count 上限 = R 且不跨配对相位边界;
//   6. 配对调度:访问序为置换、代表/配对同 executor、per-rank 代表紧跟配对。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <set>
#include <vector>

#include "runtime/window_scheduler.hpp"

using compqsim::ExecutorPolicy;
using compqsim::StageSchedule;
using compqsim::WindowSchedule;
using compqsim::WindowScheduler;
using compqsim::ordinary_stage_schedule;

namespace {

StageSchedule ordinary(std::uint64_t groups, int ranks, ExecutorPolicy policy) {
  return ordinary_stage_schedule(groups, ranks, policy);
}

bool is_permutation_within_window(const WindowSchedule& window, int rank_count) {
  std::set<int> seen;
  for (std::uint64_t i = 0; i < window.group_count(); ++i) {
    const int e = window.executor_at(i);
    if (e < 0 || e >= rank_count || !seen.insert(e).second) {
      return false;  // 越界或窗口内重复
    }
  }
  return true;
}

}  // namespace

TEST_CASE("scheduler rejects non-positive rank counts", "[scheduler]") {
  CHECK_THROWS_AS(WindowScheduler(0), std::invalid_argument);
  CHECK_THROWS_AS(WindowScheduler(-1), std::invalid_argument);
  CHECK_NOTHROW(WindowScheduler(1));
}

TEST_CASE("scheduler candidate count is capped at rank count", "[scheduler]") {
  const WindowScheduler s(4);
  const auto sched = ordinary(100, 4, ExecutorPolicy::kRoundRobin);
  CHECK(s.candidate_count(sched, 0) == 4);
  CHECK(s.candidate_count(sched, 99) == 1);
  CHECK(s.candidate_count(sched, 100) == 0);
  CHECK(s.policy() == ExecutorPolicy::kRoundRobin);
}

TEST_CASE("round robin assignment is a per-window permutation", "[scheduler]") {
  const WindowScheduler s(5, ExecutorPolicy::kRoundRobin);
  const auto sched = ordinary(40, 5, ExecutorPolicy::kRoundRobin);
  for (std::uint64_t cursor = 0; cursor < 40; cursor += 5) {
    const WindowSchedule w = s.schedule(sched, cursor, s.candidate_count(sched, cursor));
    CHECK(is_permutation_within_window(w, 5));
    for (std::uint64_t i = 0; i < w.group_count(); ++i) {
      CHECK(w.group_at(i) == cursor + i);
      CHECK(w.executor_at(i) == static_cast<int>((cursor + i) % 5));
    }
  }
}

TEST_CASE("shifted policy is also a permutation and differs from default", "[scheduler]") {
  const WindowScheduler def(4, ExecutorPolicy::kRoundRobin);
  const WindowScheduler alt(4, ExecutorPolicy::kRoundRobinShifted);
  const auto sched_def = ordinary(40, 4, ExecutorPolicy::kRoundRobin);
  const auto sched_alt = ordinary(40, 4, ExecutorPolicy::kRoundRobinShifted);
  const WindowSchedule wa = alt.schedule(sched_alt, 0, 4);
  const WindowSchedule wd = def.schedule(sched_def, 0, 4);
  CHECK(is_permutation_within_window(wa, 4));
  bool any_differs = false;
  for (std::uint64_t g = 0; g < 4; ++g) {
    any_differs = any_differs || wa.executor(g) != wd.executor(g);
    CHECK(wa.executor(g) == static_cast<int>((g + 1) % 4));
  }
  CHECK(any_differs);
}

TEST_CASE("every group executes exactly once across consecutive windows", "[scheduler]") {
  const WindowScheduler s(3, ExecutorPolicy::kRoundRobinShifted);
  const auto sched = ordinary(11, 3, ExecutorPolicy::kRoundRobinShifted);
  std::vector<int> executions(11, -1);
  std::uint64_t cursor = 0;
  while (cursor < 11) {
    const WindowSchedule w = s.schedule(sched, cursor, s.candidate_count(sched, cursor));
    for (std::uint64_t i = 0; i < w.group_count(); ++i) {
      const auto g = w.group_at(i);
      CHECK(executions[static_cast<std::size_t>(g)] == -1);  // 恰一次
      executions[static_cast<std::size_t>(g)] = w.executor(g);
    }
    cursor = w.visit_end();
    CHECK(cursor <= 11);
  }
  CHECK(cursor == 11);
}

TEST_CASE("shrinking to a prefix never changes executor assignment", "[scheduler]") {
  for (const ExecutorPolicy policy :
       {ExecutorPolicy::kRoundRobin, ExecutorPolicy::kRoundRobinShifted}) {
    const WindowScheduler s(6, policy);
    const auto sched = ordinary(40, 6, policy);
    const WindowSchedule cand = s.schedule(sched, 7, 6);  // 任意起点
    CHECK(is_permutation_within_window(cand, 6));
    for (std::uint64_t shrink = 0; shrink <= 6; ++shrink) {
      const WindowSchedule pre = cand.prefix(shrink);
      CHECK(pre.visit_begin() == cand.visit_begin());
      CHECK(pre.group_count() == shrink);
      for (std::uint64_t i = 0; i < pre.group_count(); ++i) {
        CHECK(pre.executor_at(i) == cand.executor_at(i));  // 前缀不改变分配
        CHECK(pre.group_at(i) == cand.group_at(i));
      }
    }
    // 钳制:越界前缀取满宽。
    CHECK(cand.prefix(99).group_count() == 6);
  }
}

TEST_CASE("zero-width and caller-trusted width semantics", "[scheduler]") {
  const WindowScheduler s(3);
  const auto sched = ordinary(40, 3, ExecutorPolicy::kRoundRobin);
  // 空窗:schedule(cursor, 0) 合法(驱动保证 w ≥ 1;空窗本身无害)。
  const WindowSchedule empty = s.schedule(sched, 5, 0);
  CHECK(empty.visit_begin() == 5);
  CHECK(empty.group_count() == 0);
  CHECK(empty.visit_end() == 5);
  // schedule 不钳制 w(契约:w ≤ candidate_count 是调用方纪律;钳制只
  // 存在于 prefix()。显式钉住该差异,防止未来"顺手"加钳制改变语义)。
  CHECK(s.schedule(sched, 0, 100).group_count() == 100);
}

TEST_CASE("scheduler is deterministic for identical inputs", "[scheduler]") {
  const WindowScheduler a(8);
  const WindowScheduler b(8);
  const auto sched = ordinary(40, 8, ExecutorPolicy::kRoundRobin);
  for (std::uint64_t cursor = 0; cursor < 24; cursor += 3) {
    const WindowSchedule wa = a.schedule(sched, cursor, 2);
    const WindowSchedule wb = b.schedule(sched, cursor, 2);
    CHECK(wa.visit_begin() == wb.visit_begin());
    CHECK(wa.group_count() == wb.group_count());
    for (std::uint64_t i = 0; i < wa.group_count(); ++i) {
      CHECK(wa.executor_at(i) == wb.executor_at(i));
    }
  }
}

TEST_CASE("pair schedule visit order pairs representatives with mates on one rank",
          "[scheduler][alias]") {
  // 8 组、group_xor=7、R=4:窗口依次为 {0,1,2,3} 与 {7,6,5,4}(pair 序
  // 的配对组在窗内按 pair 排列 7,6,5,4——executor 按 pair);每 rank 的
  // 子序列为代表紧跟其配对,候选宽永不跨相位边界。
  StageSchedule sched;
  sched.group_count = 8;
  sched.group_xor = 7;
  sched.pivot = 4;
  sched.ranks = 4;
  sched.pair = true;
  const WindowScheduler s(4);
  std::vector<std::uint64_t> visited;
  std::vector<std::vector<std::uint64_t>> per_rank(4);
  std::uint64_t cursor = 0;
  while (cursor < 8) {
    const auto cand = s.candidate_count(sched, cursor);
    CHECK(cand >= 1);
    CHECK(cand <= sched.phase_remaining(cursor));
    const WindowSchedule w = s.schedule(sched, cursor, cand);
    CHECK(is_permutation_within_window(w, 4));
    for (std::uint64_t i = 0; i < w.group_count(); ++i) {
      visited.push_back(w.group_at(i));
      per_rank[static_cast<std::size_t>(w.executor_at(i))].push_back(w.group_at(i));
      // 同窗不含同一 pair 的两端(相位边界)。
      for (std::uint64_t j = i + 1; j < w.group_count(); ++j)
        CHECK((w.group_at(i) ^ w.group_at(j)) != 7);
    }
    cursor = w.visit_end();
  }
  CHECK(visited.size() == 8);
  CHECK(std::set<std::uint64_t>(visited.begin(), visited.end()).size() == 8);
  for (const auto& seq : per_rank) {
    REQUIRE(seq.size() == 2);
    CHECK((seq[0] ^ seq[1]) == 7);  // 代表紧跟其配对
    CHECK_FALSE(seq[0] & 4);        // 先代表(pivot 位 0)后配对
  }
  // 缩窗不跨相位:代表窗缩 2 后下一窗仍是其余代表组,随后再配对窗。
  const WindowSchedule shrunk = s.schedule(sched, 0, 2).prefix(2);
  CHECK(shrunk.group_count() == 2);
  const WindowSchedule next = s.schedule(sched, shrunk.visit_end(),
                                         s.candidate_count(sched, shrunk.visit_end()));
  CHECK(next.group_count() == 2);
  CHECK_FALSE(next.group_at(0) & 4);
  CHECK_FALSE(next.group_at(1) & 4);
}
