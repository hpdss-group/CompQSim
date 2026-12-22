// poll_until_ready 纯逻辑回归:立即成功/多次 InProgress→成功/错误/超时。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

#include "core/rccl_async_wait.hpp"

using compqsim::bulk::AsyncWaitStatus;
using compqsim::bulk::poll_until_ready;

TEST_CASE("poll_until_ready immediate success", "[rccl][async-wait]") {
  int polls = 0;
  std::uint64_t slept = 0;
  const auto st = poll_until_ready(
      [&] {
        ++polls;
        return AsyncWaitStatus::kSuccess;
      },
      100, 2, [&](std::uint64_t ms) { slept += ms; });
  CHECK(st == AsyncWaitStatus::kSuccess);
  CHECK(polls == 1);
  CHECK(slept == 0);
}

TEST_CASE("poll_until_ready in-progress then success", "[rccl][async-wait]") {
  std::vector<AsyncWaitStatus> script{AsyncWaitStatus::kInProgress,
                                      AsyncWaitStatus::kInProgress,
                                      AsyncWaitStatus::kSuccess};
  std::size_t idx = 0;
  std::uint64_t slept = 0;
  const auto st = poll_until_ready([&] { return script[idx++]; }, 100, 2,
                                   [&](std::uint64_t ms) { slept += ms; });
  CHECK(st == AsyncWaitStatus::kSuccess);
  CHECK(idx == 3);
  CHECK(slept == 4);
}

TEST_CASE("poll_until_ready error is terminal", "[rccl][async-wait]") {
  std::vector<AsyncWaitStatus> script{AsyncWaitStatus::kInProgress,
                                      AsyncWaitStatus::kError,
                                      AsyncWaitStatus::kSuccess};
  std::size_t idx = 0;
  const auto st = poll_until_ready([&] { return script[idx++]; }, 100, 2,
                                   [](std::uint64_t) {});
  CHECK(st == AsyncWaitStatus::kError);
  CHECK(idx == 2);
}

TEST_CASE("poll_until_ready timeout after exact budget", "[rccl][async-wait]") {
  int polls = 0;
  std::uint64_t slept = 0;
  const auto st = poll_until_ready(
      [&] {
        ++polls;
        return AsyncWaitStatus::kInProgress;
      },
      5, 2, [&](std::uint64_t ms) { slept += ms; });
  CHECK(st == AsyncWaitStatus::kTimeout);
  CHECK(slept == 5);
  CHECK(polls == 4);  // t=0,2,4 后再探(累计 5)即超时

  const auto st0 = poll_until_ready(
      [] { return AsyncWaitStatus::kInProgress; }, 0, 2, [](std::uint64_t) {});
  CHECK(st0 == AsyncWaitStatus::kTimeout);
}
