#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <utility>

#include "memory/memory_manager.hpp"

namespace compqsim::memory {

// 测试专用访问器:定义位于测试目录,生产头文件仅保留前置声明与友元。
struct MemoryManagerTestAccess {
  static void force_generation(MemoryManager& mgr, const BufferHandle& handle,
                               std::uint64_t generation) {
    mgr.debug_force_generation(handle, generation);
  }
  static void fail_external_device_ledger_allocation(MemoryManager& mgr, int step) {
    mgr.debug_fail_external_device_ledger_allocation_for_test(step);
  }
  static void install_clock(
      MemoryManager& mgr,
      std::function<std::chrono::steady_clock::time_point()> clock) {
    mgr.install_clock_for_test(std::move(clock));
  }
};

}  // namespace compqsim::memory
