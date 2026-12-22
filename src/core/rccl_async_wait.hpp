// poll_until_ready: 非阻塞 RCCL 操作的确定性轮询原语(纯头,无 HIP/RCCL 依赖)。
// poll_fn 返回状态, sleep_fn(ms) 推进时钟;超时由累计睡眠量决定(确定性,便于单测)。
#pragma once

#include <cstdint>

namespace compqsim {
namespace bulk {

enum class AsyncWaitStatus { kSuccess, kInProgress, kError, kTimeout };

template <typename PollFn, typename SleepFn>
AsyncWaitStatus poll_until_ready(PollFn&& poll, std::uint64_t timeout_ms,
                                 std::uint64_t poll_interval_ms, SleepFn&& sleep) {
  const std::uint64_t step = poll_interval_ms == 0 ? 1 : poll_interval_ms;
  std::uint64_t elapsed = 0;
  for (;;) {
    const AsyncWaitStatus status = poll();
    if (status != AsyncWaitStatus::kInProgress) return status;
    if (elapsed >= timeout_ms) return AsyncWaitStatus::kTimeout;
    const std::uint64_t n = step < timeout_ms - elapsed ? step : timeout_ms - elapsed;
    sleep(n);
    elapsed += n;
  }
}

}  // namespace bulk
}  // namespace compqsim
