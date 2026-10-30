// Options 契约测试(HIP-free)。backend 字段已删除(生产路径唯一 = HIP +
// MPI 分布式引擎);device_id 默认 -1 = auto(进入执行/查询
// 上下文前一次性解析,见 runtime/device_binding.hpp);通信打包阈值与
// 窗口预算为纯性能参数(不进计划指纹)。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#include <compqsim/options.hpp>

using compqsim::Options;

TEST_CASE("options defaults are valid", "[options]") {
  // 只钉外部承诺的默认语义(auto 设备、pfpl_raw/H 控制、零 ABS 参数、默认可
  // 通过校验);内部调参默认(block/group/聚合/预算)是实现自由,不逐项
  // 钉板 —— 它们的行为契约由各自的使用方测试覆盖。
  Options options;
  REQUIRE(options.device_id == -1);  // auto:可见设备数/local rank 规则解析
  REQUIRE(options.codec == "pfpl_raw");
  REQUIRE(options.error_control == compqsim::ErrorControl::kFidelity);
  REQUIRE(options.fidelity_target == 0.999);
  REQUIRE(options.fidelity_search == compqsim::FidelitySearch::kBaseline);
  REQUIRE(options.fidelity_proposal == compqsim::FidelityProposal::kPlaneRms);
  REQUIRE(options.fidelity_layout == compqsim::FidelityLayout::kPlanar);
  REQUIRE(options.fidelity_predictor == compqsim::FidelityPredictor::kBaseline);
  REQUIRE(options.fidelity_abs_error_bound == 0.0);
  REQUIRE(options.abs_error_bound == 0.0);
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
  hipsz.error_control = compqsim::ErrorControl::kAbsolute;
  hipsz.abs_error_bound = 1e-6;
  REQUIRE_NOTHROW(hipsz.validate());

  Options zero_bound;
  zero_bound.codec = "hipsz";
  zero_bound.error_control = compqsim::ErrorControl::kAbsolute;
  CHECK_THROWS_AS(zero_bound.validate(), std::invalid_argument);

  Options nan_bound;
  nan_bound.codec = "hipsz";
  nan_bound.error_control = compqsim::ErrorControl::kAbsolute;
  nan_bound.abs_error_bound = std::nan("");
  CHECK_THROWS_AS(nan_bound.validate(), std::invalid_argument);

  Options raw_with_bound;
  raw_with_bound.codec = "raw";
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

TEST_CASE("all lossy codecs expose independent ABS RMS and fidelity controls", "[options]") {
  for (const auto* codec : {"hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec"}) {
    Options options;
    options.codec = codec;
    options.error_control = compqsim::ErrorControl::kAbsolute;
    options.abs_error_bound = 1e-6;
    CHECK_NOTHROW(options.validate());
    for (const auto mode : {compqsim::ErrorControl::kRms, compqsim::ErrorControl::kFidelity}) {
      options.error_control = mode;
      CHECK_THROWS_AS(options.validate(), std::invalid_argument);  // explicit ABS conflicts
      options.abs_error_bound = 0.0;
      CHECK_NOTHROW(options.validate());
      options.abs_error_bound = 1e-6;
    }
  }
  Options bad;
  bad.error_control = static_cast<compqsim::ErrorControl>(99);
  CHECK_THROWS_AS(bad.validate(), std::invalid_argument);
  for (const double value : {0.0, -1.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
    Options rms;
    rms.rms_tolerance = value;
    CHECK_THROWS_AS(rms.validate(), std::invalid_argument);
    Options fidelity;
    fidelity.fidelity_target = value;
    CHECK_THROWS_AS(fidelity.validate(), std::invalid_argument);
  }
  Options impossible;
  impossible.fidelity_target = 1.001;
  CHECK_THROWS_AS(impossible.validate(), std::invalid_argument);
}

TEST_CASE("fidelity search requires a known policy and lossy fidelity control", "[options][fidelity-search]") {
  for (const auto policy : {compqsim::FidelitySearch::kGentle,
                            compqsim::FidelitySearch::kFinalSearch,
                            compqsim::FidelitySearch::kCombined}) {
    Options options;
    options.fidelity_search = policy;
    CHECK_NOTHROW(options.validate());
    Options raw = options;
    raw.codec = "raw";
    CHECK_THROWS_AS(raw.validate(), std::invalid_argument);
    Options rms = options;
    rms.error_control = compqsim::ErrorControl::kRms;
    CHECK_THROWS_AS(rms.validate(), std::invalid_argument);
    Options absolute = options;
    absolute.error_control = compqsim::ErrorControl::kAbsolute;
    absolute.abs_error_bound = 1e-6;
    CHECK_THROWS_AS(absolute.validate(), std::invalid_argument);
  }
  Options unknown;
  unknown.fidelity_search = static_cast<compqsim::FidelitySearch>(99);
  CHECK_THROWS_AS(unknown.validate(), std::invalid_argument);
}

TEST_CASE("absolute fidelity proposals require a separate finite positive bound and H control",
          "[options][fidelity-absolute]") {
  Options absolute;
  absolute.fidelity_proposal = compqsim::FidelityProposal::kAbsolute;
  absolute.fidelity_abs_error_bound = 1e-6;
  for (const auto* codec : {"hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec"}) {
    absolute.codec = codec;
    CHECK_NOTHROW(absolute.validate());
  }
  absolute.codec = "pfpl_raw";
  for (const double value : {0.0, -1.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
    Options invalid = absolute;
    invalid.fidelity_abs_error_bound = value;
    CHECK_THROWS_AS(invalid.validate(), std::invalid_argument);
  }
  Options wrong_control = absolute;
  wrong_control.error_control = compqsim::ErrorControl::kRms;
  CHECK_THROWS_AS(wrong_control.validate(), std::invalid_argument);
  wrong_control.error_control = compqsim::ErrorControl::kAbsolute;
  wrong_control.abs_error_bound = 1e-6;
  CHECK_THROWS_AS(wrong_control.validate(), std::invalid_argument);
  Options raw = absolute;
  raw.codec = "raw";
  CHECK_THROWS_AS(raw.validate(), std::invalid_argument);
  Options wrong_bound = absolute;
  wrong_bound.abs_error_bound = 1e-6;
  CHECK_THROWS_AS(wrong_bound.validate(), std::invalid_argument);
  Options unused_bound;
  unused_bound.fidelity_abs_error_bound = 1e-6;
  CHECK_THROWS_AS(unused_bound.validate(), std::invalid_argument);
  Options unknown;
  unknown.fidelity_proposal = static_cast<compqsim::FidelityProposal>(99);
  CHECK_THROWS_AS(unknown.validate(), std::invalid_argument);
  absolute.fidelity_target = 1.0;  // Exact fallback remains a valid H request.
  CHECK_NOTHROW(absolute.validate());
}

TEST_CASE("hipSZ layout selection preserves both ABS paths", "[options][hipsz-layout]") {
  Options options;
  options.codec = "hipsz";
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.abs_error_bound = 1e-6;
  CHECK(options.hipsz_layout == compqsim::HipSZLayout::kInterleaved);
  CHECK_NOTHROW(options.validate());
  options.hipsz_layout = compqsim::HipSZLayout::kPlanar;
  CHECK_NOTHROW(options.validate());
  options.hipsz_layout = static_cast<compqsim::HipSZLayout>(99);
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("interleaved fidelity layout requires a lossy H configuration", "[options][fidelity-aos]") {
  for (const auto* codec : {"hipsz", "pfpl", "pfpl_raw", "pfpl_xor", "pcodec"}) {
    Options options;
    options.codec = codec;
    options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
    CHECK_NOTHROW(options.validate());
    options.fidelity_proposal = compqsim::FidelityProposal::kAbsolute;
    options.fidelity_abs_error_bound = 1e-6;
    CHECK_NOTHROW(options.validate());
  }
  Options invalid;
  invalid.fidelity_layout = static_cast<compqsim::FidelityLayout>(99);
  CHECK_THROWS_AS(invalid.validate(), std::invalid_argument);
  invalid.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  invalid.codec = "raw";
  CHECK_THROWS_AS(invalid.validate(), std::invalid_argument);
  invalid.codec = "pfpl_raw";
  invalid.error_control = compqsim::ErrorControl::kRms;
  CHECK_THROWS_AS(invalid.validate(), std::invalid_argument);
  invalid.error_control = compqsim::ErrorControl::kAbsolute;
  invalid.abs_error_bound = 1e-6;
  CHECK_THROWS_AS(invalid.validate(), std::invalid_argument);
}

TEST_CASE("fidelity feedback accepts both proposals and rejects incompatible controls", "[options][fidelity-prediction]") {
  Options options;
  options.fidelity_predictor = compqsim::FidelityPredictor::kFeedback;
  CHECK_NOTHROW(options.validate());
  options.fidelity_proposal = compqsim::FidelityProposal::kAbsolute;
  options.fidelity_abs_error_bound = 1e-6;
  CHECK_NOTHROW(options.validate());
  options = Options{};
  options.fidelity_predictor = static_cast<compqsim::FidelityPredictor>(99);
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.fidelity_predictor = compqsim::FidelityPredictor::kFeedback;
  options.codec = "raw";
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.codec = "pfpl_raw";
  options.error_control = compqsim::ErrorControl::kRms;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.abs_error_bound = 1e-6;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("calibrated prediction requires a lossy H codec with ABS proposals", "[options][fidelity-prediction]") {
  Options options;
  options.fidelity_predictor = compqsim::FidelityPredictor::kCalibrated;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.fidelity_proposal = compqsim::FidelityProposal::kAbsolute;
  options.fidelity_abs_error_bound = 1e-6;
  CHECK_NOTHROW(options.validate());
  options.codec = "raw";
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.codec = "pfpl_raw";
  options.error_control = compqsim::ErrorControl::kRms;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("subtractive dither is opt in and restricted to PFPLraw interleaved H", "[options][dither]") {
  compqsim::Options options;
  REQUIRE_FALSE(options.pfpl_dither);
  REQUIRE_FALSE(options.pfpl_dither_preserve_zero);
  options.pfpl_dither_preserve_zero = true;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.pfpl_dither = true;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  CHECK_NOTHROW(options.validate());
  for (const auto* codec : {"pfpl", "pfpl_xor", "pcodec", "hipsz", "raw"}) {
    auto incompatible = options;
    incompatible.codec = codec;
    CHECK_THROWS_AS(incompatible.validate(), std::invalid_argument);
  }
  options.error_control = compqsim::ErrorControl::kRms;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("zero ratio selection is opt in with a finite fraction", "[options][dither-ratio]") {
  compqsim::Options options;
  REQUIRE(options.pfpl_dither_zero_threshold == -1.0);
  options.pfpl_dither_zero_threshold = .01;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  options.pfpl_dither = true;
  options.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  for (double threshold : {-1.0, 0.0, .01, .1, 1.0}) {
    options.pfpl_dither_zero_threshold = threshold;
    CHECK_NOTHROW(options.validate());
  }
  for (double threshold : {-2.0, -.1, 1.01, std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
    options.pfpl_dither_zero_threshold = threshold;
    CHECK_THROWS_AS(options.validate(), std::invalid_argument);
  }
  options.pfpl_dither_zero_threshold = .1;
  options.pfpl_dither_preserve_zero = true;
  CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}
