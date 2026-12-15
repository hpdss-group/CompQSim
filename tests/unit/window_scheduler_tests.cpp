// WindowScheduler/WindowSchedule 契约测试(纯逻辑,无 MPI/HIP):
//   1. 确定性:同输入同输出;
//   2. 每窗口每 executor 至多一组(轮转与 shifted 同为窗口内排列);
//   3. 全体窗口合并恰执行每组一次(连续推进);
//   4. 准入缩窗 = 候选分配前缀:任意前缀长度下 executor 分配不变
//      (准入内存估算与实际执行一致的核心不变式);
//   5. candidate_count 上限 = R。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <set>
#include <vector>

#include "runtime/window_scheduler.hpp"

using compqsim::ExecutorPolicy;
using compqsim::WindowSchedule;
using compqsim::WindowScheduler;

namespace {

bool is_permutation_within_window(const WindowSchedule& window, int rank_count) {
  std::set<int> seen;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int e = window.executor(g);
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
  CHECK(s.candidate_count(0) == 0);
  CHECK(s.candidate_count(1) == 1);
  CHECK(s.candidate_count(4) == 4);
  CHECK(s.candidate_count(100) == 4);
  CHECK(s.policy() == ExecutorPolicy::kRoundRobin);
}

TEST_CASE("round robin assignment is a per-window permutation", "[scheduler]") {
  const WindowScheduler s(5, ExecutorPolicy::kRoundRobin);
  for (std::uint64_t cursor = 0; cursor < 40; cursor += 5) {
    const WindowSchedule w = s.schedule(cursor, s.candidate_count(40 - cursor));
    CHECK(is_permutation_within_window(w, 5));
    for (std::uint64_t g = w.first_group(); g < w.end_group(); ++g) {
      CHECK(w.executor(g) == static_cast<int>(g % 5));
    }
  }
}

TEST_CASE("shifted policy is also a permutation and differs from default", "[scheduler]") {
  const WindowScheduler def(4, ExecutorPolicy::kRoundRobin);
  const WindowScheduler alt(4, ExecutorPolicy::kRoundRobinShifted);
  const WindowSchedule wa = alt.schedule(0, 4);
  const WindowSchedule wd = def.schedule(0, 4);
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
  const std::uint64_t total = 11;
  std::vector<int> executions(static_cast<std::size_t>(total), -1);
  std::uint64_t cursor = 0;
  while (cursor < total) {
    const WindowSchedule w = s.schedule(cursor, s.candidate_count(total - cursor));
    CHECK(w.first_group() == cursor);
    for (std::uint64_t g = w.first_group(); g < w.end_group(); ++g) {
      CHECK(executions[static_cast<std::size_t>(g)] == -1);  // 恰一次
      executions[static_cast<std::size_t>(g)] = w.executor(g);
    }
    cursor = w.end_group();
    CHECK(cursor <= total);
  }
  CHECK(cursor == total);
}

TEST_CASE("shrinking to a prefix never changes executor assignment", "[scheduler]") {
  for (const ExecutorPolicy policy :
       {ExecutorPolicy::kRoundRobin, ExecutorPolicy::kRoundRobinShifted}) {
    const WindowScheduler s(6, policy);
    const WindowSchedule cand = s.schedule(7, 6);  // 任意起点
    CHECK(is_permutation_within_window(cand, 6));
    for (std::uint64_t shrink = 0; shrink <= 6; ++shrink) {
      const WindowSchedule pre = cand.prefix(shrink);
      CHECK(pre.first_group() == cand.first_group());
      CHECK(pre.group_count() == shrink);
      for (std::uint64_t g = pre.first_group(); g < pre.end_group(); ++g) {
        CHECK(pre.executor(g) == cand.executor(g));  // 前缀不改变分配
      }
    }
    // 钳制:越界前缀取满宽。
    CHECK(cand.prefix(99).group_count() == 6);
  }
}

TEST_CASE("zero-width and caller-trusted width semantics", "[scheduler]") {
  const WindowScheduler s(3);
  // 空窗:schedule(cursor, 0) 合法(驱动保证 w ≥ 1;空窗本身无害)。
  const WindowSchedule empty = s.schedule(5, 0);
  CHECK(empty.first_group() == 5);
  CHECK(empty.group_count() == 0);
  CHECK(empty.end_group() == 5);
  // schedule 不钳制 w(契约:w ≤ candidate_count 是调用方纪律;钳制只
  // 存在于 prefix()。显式钉住该差异,防止未来"顺手"加钳制改变语义)。
  CHECK(s.schedule(0, 100).group_count() == 100);
}

TEST_CASE("scheduler is deterministic for identical inputs", "[scheduler]") {
  const WindowScheduler a(8);
  const WindowScheduler b(8);
  for (std::uint64_t cursor = 0; cursor < 24; cursor += 3) {
    const WindowSchedule wa = a.schedule(cursor, 2);
    const WindowSchedule wb = b.schedule(cursor, 2);
    CHECK(wa.first_group() == wb.first_group());
    CHECK(wa.group_count() == wb.group_count());
    for (std::uint64_t g = wa.first_group(); g < wa.end_group(); ++g) {
      CHECK(wa.executor(g) == wb.executor(g));
    }
  }
}
