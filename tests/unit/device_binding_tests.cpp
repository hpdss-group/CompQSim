// 设备绑定纯函数三分支(ADR 0008 §3):显式覆盖、单可见设备、local rank。
// 节点内物理唯一性检查在驱动层(真实多 rank 测试),不在本函数范围。
#include <catch2/catch_test_macros.hpp>

#include <stdexcept>

#include "runtime/device_binding.hpp"

using compqsim::resolve_device_id;

TEST_CASE("explicit device override is validated against the visible count", "[binding]") {
  CHECK(resolve_device_id(3, 8, 5) == 3);
  CHECK(resolve_device_id(0, 1, 7) == 0);
  CHECK_THROWS_AS(resolve_device_id(8, 8, 0), std::invalid_argument);
  CHECK_THROWS_AS(resolve_device_id(-2, 8, 0), std::invalid_argument);  // 仅 -1 为 auto
}

TEST_CASE("single visible device maps every local rank to device 0", "[binding]") {
  // “每进程一张可见卡”的调度器隔离:local rank 无论多少都取设备 0
  // (物理唯一性由驱动层的节点内检查保证)。
  CHECK(resolve_device_id(-1, 1, 0) == 0);
  CHECK(resolve_device_id(-1, 1, 5) == 0);
}

TEST_CASE("auto mode binds to the local rank and rejects overflow", "[binding]") {
  CHECK(resolve_device_id(-1, 8, 0) == 0);
  CHECK(resolve_device_id(-1, 8, 7) == 7);
  CHECK(resolve_device_id(-1, 2, 1) == 1);
  CHECK_THROWS_AS(resolve_device_id(-1, 8, 8), std::invalid_argument);
  CHECK_THROWS_AS(resolve_device_id(-1, 0, 0), std::invalid_argument);  // 无可见设备
  CHECK_THROWS_AS(resolve_device_id(-1, 4, -1), std::invalid_argument);
}
