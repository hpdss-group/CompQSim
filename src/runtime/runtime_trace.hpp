// 运行时观察点(仅测试/诊断消费;不进公开 API)。
// COMPQSIM_RUNTIME_TRACE=<file>:事件行追加(每次事件独立 open+单次
// append write+close,行级原子;路径在 execute_distributed 入口解析
// 一次并透传,同一进程内的多个用例可各自在 simulate 前启停)。
// 未启用 trace 时(path == nullptr)零开销,且不在窗口内重复 getenv。
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>

namespace compqsim {

inline void trace_line(const char* path, const char* line, std::size_t n) {
  const int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd < 0) {
    return;
  }
  const ssize_t ignored = ::write(fd, line, n);  // 诊断观察点:写失败不影响执行
  (void)ignored;
  (void)::close(fd);
}

inline void trace_group(const char* event, std::size_t stage_index, std::uint64_t group, int rank,
                        const char* path) {
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[96];
  const int n = std::snprintf(buf, sizeof buf, "%s stage=%zu group=%llu rank=%d\n",
                              event, stage_index, static_cast<unsigned long long>(group), rank);
  if (n > 0) {
    const std::size_t len = static_cast<std::size_t>(n) < sizeof(buf)
                                ? static_cast<std::size_t>(n)
                                : sizeof(buf) - 1;
    trace_line(path, buf, len);
  }
}

inline void trace_admit(std::size_t stage_index, std::uint64_t candidate, std::uint64_t admitted,
                        const char* path) {
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[112];
  const int n = std::snprintf(buf, sizeof buf,
                              "ADMIT stage=%zu candidate=%llu admitted=%llu\n", stage_index,
                              static_cast<unsigned long long>(candidate),
                              static_cast<unsigned long long>(admitted));
  if (n > 0) {
    const std::size_t len = static_cast<std::size_t>(n) < sizeof(buf)
                                ? static_cast<std::size_t>(n)
                                : sizeof(buf) - 1;
    trace_line(path, buf, len);
  }
}

}  // namespace compqsim
