// backend_info 与统一异常边界的 CPU 安全契约测试(HIP-free 断言)。
// backend_info 此前零覆盖;UniformConfigError 分类此前只被间接经过
//(device_binding_tests 只断言基类)。设备探测本身(真实卡可见性)由
// hip_smoke 组件档承载,本文件不断言设备在场。
#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <string>
#include <vector>

#include "backend/backend_info.hpp"
#include "backend/execution_context.hpp"
#include "planner/planner.hpp"
#include "runtime/device_binding.hpp"
#include "core/errors.hpp"

namespace backend = compqsim::backend;

TEST_CASE("hip_support_compiled matches the build flag", "[backend]") {
#if COMPQSIM_TESTS_HAS_HIP
  CHECK(backend::hip_support_compiled());
#else
  CHECK_FALSE(backend::hip_support_compiled());
#endif
}

TEST_CASE("query_devices returns well-formed entries without throwing", "[backend]") {
  const std::vector<backend::DeviceInfo> devices = backend::query_devices();
#if COMPQSIM_TESTS_HAS_HIP
  // HIP 构建查询失败契约 = 空列表(不抛);非空时条目必须良构。
  for (std::size_t i = 0; i < devices.size(); ++i) {
    CHECK(!devices[i].name.empty());
    for (std::size_t j = 0; j < i; ++j) {
      CHECK(devices[j].index != devices[i].index);  // 索引唯一
    }
  }
#else
  // CPU 构建固定单条宿主设备。
  REQUIRE(devices.size() == 1);
  CHECK(devices[0].index == 0);
  CHECK(devices[0].name == "host (cpu backend)");
#endif
}

TEST_CASE("UniformConfigError is the guard/config exception channel", "[errors]") {
  // 分类学:守卫/配置类失败走 invalid_argument 通道(CLI rc=2 依赖此基类)。
  SECTION("type hierarchy preserves the CLI exit-code channel") {
    CHECK_THROWS_AS([] { throw compqsim::UniformConfigError("demo"); }(),
                    std::invalid_argument);
  }
  SECTION("message carries the compqsim prefix and the payload") {
    const compqsim::UniformConfigError err("demo payload");
    const std::string what = err.what();
    CHECK(what.rfind("compqsim: ", 0) == 0);
    CHECK(what.find("demo payload") != std::string::npos);
  }
  SECTION("closed sites throw UniformConfigError, not just the base") {
    // resolve_plan_config:纯参数守卫(封闭站点)。
    compqsim::Options bad;
    bad.block_qubits = 1;
    CHECK_THROWS_AS(compqsim::resolve_plan_config(bad, 0), compqsim::UniformConfigError);
    // resolve_device_id:auto 模式 local_rank 非法(纯参数守卫)。
    CHECK_THROWS_AS(compqsim::resolve_device_id(-1, 4, -1),
                    compqsim::UniformConfigError);
  }
}

TEST_CASE("executable device count excludes the CPU host display entry",
          "[backend][binding]") {
#if COMPQSIM_TESTS_HAS_HIP
  CHECK(compqsim::available_device_count() >= 0);
#else
  // CPU builds keep query_devices()'s single host display entry but expose no
  // executable device ordinals.
  CHECK(compqsim::available_device_count() == 0);
#endif
}
