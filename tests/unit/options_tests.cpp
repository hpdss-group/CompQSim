// Options 契约测试(HIP-free)。backend 字段已删除(生产路径唯一 = HIP +
// MPI 分布式引擎,ADR 0008);device_id 默认 -1 = auto(进入执行/查询
// 上下文前一次性解析,见 runtime/device_binding.hpp);通信打包阈值与
// 窗口预算为纯性能参数(不进计划指纹)。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#include <compqsim/options.hpp>

using compqsim::Options;

TEST_CASE("options defaults are valid", "[options]") {
  Options options;
  REQUIRE(options.device_id == -1);  // auto:可见设备数/local rank 规则解析
  REQUIRE(options.block_qubits == 0);
  REQUIRE(options.group_qubits == 0);
  REQUIRE(options.codec == "raw");
  REQUIRE(options.abs_error_bound == 0.0);
  REQUIRE(options.aggregate_blocks == 8);
  REQUIRE(options.aggregate_bytes == (std::uint64_t{4} << 20));
  REQUIRE(options.window_host_budget_mb == 0);
  REQUIRE_NOTHROW(options.validate());
}

TEST_CASE("options validates device id sentinel range", "[options]") {
  Options auto_mode;
  auto_mode.device_id = -1;
  REQUIRE_NOTHROW(auto_mode.validate());

  Options explicit_mode;
  explicit_mode.device_id = 3;
  REQUIRE_NOTHROW(explicit_mode.validate());

  Options too_negative;
  too_negative.device_id = -2;
  CHECK_THROWS_AS(too_negative.validate(), std::invalid_argument);
}

TEST_CASE("options validates communication thresholds", "[options]") {
  Options zero_blocks;
  zero_blocks.aggregate_blocks = 0;
  CHECK_THROWS_AS(zero_blocks.validate(), std::invalid_argument);

  Options huge_blocks;
  huge_blocks.aggregate_blocks = 70000;  // > u16 count 字段
  CHECK_THROWS_AS(huge_blocks.validate(), std::invalid_argument);

  Options tiny_bytes;
  tiny_bytes.aggregate_bytes = 16;  // 小于消息头+信封
  CHECK_THROWS_AS(tiny_bytes.validate(), std::invalid_argument);

  Options fine;
  fine.aggregate_bytes = 4096;
  REQUIRE_NOTHROW(fine.validate());
}

TEST_CASE("options validates block and group widths", "[options]") {
  Options ok;
  ok.block_qubits = 4;
  ok.group_qubits = 12;
  REQUIRE_NOTHROW(ok.validate());

  Options zero_means_default;
  REQUIRE_NOTHROW(zero_means_default.validate());

  Options too_wide;
  too_wide.block_qubits = 64;
  CHECK_THROWS_AS(too_wide.validate(), std::invalid_argument);

  Options group_too_wide;
  group_too_wide.group_qubits = 64;
  CHECK_THROWS_AS(group_too_wide.validate(), std::invalid_argument);

  Options block_above_group;
  block_above_group.block_qubits = 8;
  block_above_group.group_qubits = 4;
  CHECK_THROWS_AS(block_above_group.validate(), std::invalid_argument);
}

TEST_CASE("options validates codec and error bound", "[options]") {
  Options bad_codec;
  bad_codec.codec = "cuda";
  CHECK_THROWS_AS(bad_codec.validate(), std::invalid_argument);

  Options hipsz;
  hipsz.codec = "hipsz";
  hipsz.abs_error_bound = 1e-6;
  REQUIRE_NOTHROW(hipsz.validate());

  Options zero_bound;
  zero_bound.codec = "hipsz";
  CHECK_THROWS_AS(zero_bound.validate(), std::invalid_argument);

  Options nan_bound;
  nan_bound.codec = "hipsz";
  nan_bound.abs_error_bound = std::nan("");
  CHECK_THROWS_AS(nan_bound.validate(), std::invalid_argument);

  Options raw_with_bound;
  raw_with_bound.abs_error_bound = 1e-6;
  CHECK_THROWS_AS(raw_with_bound.validate(), std::invalid_argument);
}

TEST_CASE("options validates memory budgets", "[options]") {
  Options ok;
  ok.device_memory_budget_mb = 1024;
  ok.host_memory_budget_mb = 512;
  REQUIRE_NOTHROW(ok.validate());

  Options overflow;
  overflow.device_memory_budget_mb = std::numeric_limits<std::size_t>::max();
  CHECK_THROWS_AS(overflow.validate(), std::invalid_argument);
}
