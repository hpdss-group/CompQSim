// Options 契约测试(HIP-free)。backend 字段已删除(生产路径唯一 = HIP +
// MPI 分布式引擎);device_id 默认 -1 = auto(进入执行/查询
// 上下文前一次性解析,见 runtime/device_binding.hpp);通信打包阈值与
// 窗口预算为纯性能参数(不进计划指纹)。
#include <catch2/catch_test_macros.hpp>


#include <limits>
#include <stdexcept>

#include <compqsim/options.hpp>

#include "core/cli_values.hpp"

using compqsim::Options;

TEST_CASE("options defaults are valid", "[options]") {
  Options options;
  CHECK(options.device_id == -1);
  CHECK(options.codec == "native");
  CHECK(options.fidelity_strategy == compqsim::FidelityStrategy::kTriangle);
  CHECK(options.fidelity_layout == compqsim::FidelityLayout::kInterleaved);
  CHECK(options.fidelity_error_budget == .001);
  CHECK(options.fidelity_target() == 1.0 - .001);
  static_assert(noexcept(options.fidelity_target()));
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

  Options max_bytes;
  max_bytes.aggregate_bytes = 0xFFFFFFFFull;
  REQUIRE_NOTHROW(max_bytes.validate());

  Options huge_bytes;
  huge_bytes.aggregate_bytes = 0x100000000ull;  // > u32 payload length 字段
  CHECK_THROWS_AS(huge_bytes.validate(), std::invalid_argument);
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

TEST_CASE("options rejects retired codecs and keeps internal Raw", "[options]") {
  for (const auto* codec : {"hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec", "cuda", "zero"}) {
    Options options;
    options.codec = codec;
    CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  }
  Options exact;
  exact.codec = "raw";
  CHECK_NOTHROW(exact.validate());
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

TEST_CASE("options has exactly four strategy and layout combinations", "[options][fidelity]") {
  for (const auto strategy : {compqsim::FidelityStrategy::kTriangle, compqsim::FidelityStrategy::kRss}) {
    for (const auto layout : {compqsim::FidelityLayout::kInterleaved, compqsim::FidelityLayout::kPlanar}) {
      Options options;
      options.fidelity_strategy = strategy;
      options.fidelity_layout = layout;
      CHECK_NOTHROW(options.validate());
    }
  }
  Options strategy;
  strategy.fidelity_strategy = static_cast<compqsim::FidelityStrategy>(99);
  CHECK_THROWS_AS(strategy.validate(), std::invalid_argument);
  Options layout;
  layout.fidelity_layout = static_cast<compqsim::FidelityLayout>(99);
  CHECK_THROWS_AS(layout.validate(), std::invalid_argument);
}

TEST_CASE("one fidelity budget derives H without a second parameter", "[options][fidelity]") {
  Options options;
  options.fidelity_error_budget = .002;
  CHECK(options.fidelity_target() == 1.0 - .002);
  CHECK_NOTHROW(options.validate());
  options.fidelity_error_budget = 0.0;
  CHECK(options.fidelity_target() == 1.0);
  CHECK_NOTHROW(options.validate());
  options.fidelity_error_budget = 1e-20;
  CHECK(options.fidelity_target() == 1.0);  // 正预算不可表示为 H<1
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  for (const auto budget : {-1.0, 1.0, 1.001, std::nan(""), std::numeric_limits<double>::infinity()}) {
    options.fidelity_error_budget = budget;
    CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  }
}

TEST_CASE("cli numeric parsers reject leading whitespace and unsigned signs", "[cli][parsing]") {
  namespace cli = compqsim::cli_parse;
  unsigned long long uvalue = 0;
  for (const char* text : {" -1", " 123", "\t7", "+123", "-1", "-0", "", "12x", "1 2"}) {
    CAPTURE(text);
    CHECK_FALSE(cli::try_parse_unsigned(text, uvalue));
  }
  CHECK(cli::try_parse_unsigned("123", uvalue));
  CHECK(uvalue == 123);
  CHECK(cli::try_parse_unsigned("0", uvalue));
  CHECK(uvalue == 0);

  long long svalue = 0;
  for (const char* text : {" -1", "\t-2", "", "12x", "--1"}) {
    CAPTURE(text);
    CHECK_FALSE(cli::try_parse_signed(text, svalue));
  }
  CHECK(cli::try_parse_signed("-1", svalue));
  CHECK(svalue == -1);
  CHECK(cli::try_parse_signed("+7", svalue));
  CHECK(svalue == 7);

  double dvalue = 0.0;
  for (const char* text : {" 1.5", "\t0.5", "", "nan", "inf", "1.5x"}) {
    CAPTURE(text);
    CHECK_FALSE(cli::try_parse_finite_number(text, dvalue));
  }
  CHECK(cli::try_parse_finite_number("-1.5", dvalue));
  CHECK(dvalue == -1.5);
  CHECK(cli::try_parse_finite_number(".001", dvalue));
  CHECK(dvalue == .001);
}
