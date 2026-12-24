// 批宽选择的纯主机回归(batch_width_selection.hpp 已脱离 HIP 头):
// 几何上限、折半回退(2 不跳过)、串行宽度 0 与单块选择 1。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>

#include "backend/hip/session/batch_width_selection.hpp"
#include "compression/native_batch_limits.hpp"

namespace cp = compqsim::context_planning;
namespace {

bool fits_all(std::size_t) { return true; }
bool fits_none(std::size_t) { return false; }

}  // namespace

TEST_CASE("batch width: non-lossy or zero fidelity budget selects serial width",
          "[batch-width]") {
  CHECK(cp::select_batch_width_for(false, 1.0, 4096, 1u << 20, fits_all) == 0);
  CHECK(cp::select_batch_width_for(true, 0.0, 4096, 1u << 20, fits_all) == 0);
}

TEST_CASE("batch width: planner cap still respects geometry and admission", "[batch-width]") {
  constexpr std::uint64_t block = 1u << 16;
  constexpr auto ws = 64 * block;
  CHECK(cp::select_batch_width_for(true, 1.0, block, ws, fits_all, 0) ==
        compqsim::compression::kNativeBatchBlocks);
  CHECK(cp::select_batch_width_for(true, 1.0, block, ws, fits_all, 8) == 8);
  CHECK(cp::select_batch_width_for(true, 1.0, block, 4 * block, fits_all, 8) == 4);
  const auto fits_four = [](std::size_t width) { return width <= 4; };
  CHECK(cp::select_batch_width_for(true, 1.0, block, ws, fits_four, 8) == 4);
  CHECK(cp::select_batch_width_for(true, 1.0, block, ws, fits_none, 8) == 0);
}

TEST_CASE("batch width: geometry limit caps the logical width", "[batch-width]") {
  // ws 恰容 3 块(block 4096 幅):上限 3,全放行取 3。
  CHECK(cp::select_batch_width_for(true, 1.0, 4096, 3 * 4096, fits_all) == 3);
  // 上限 3 但仅 2 可用:不得返回 3,回退为 2。
  const auto fits_two = [](std::size_t w) { return w <= 2; };
  CHECK(cp::select_batch_width_for(true, 1.0, 4096, 3 * 4096, fits_two) == 2);
  // ws 不足一块:上限 0 → 仍试探 fits(1)(历史语义:单块工作集选择 1)。
  CHECK(cp::select_batch_width_for(true, 1.0, 4096, 2048, fits_all) == 1);
  // 全拒绝:串行 0。
  CHECK(cp::select_batch_width_for(true, 1.0, 4096, 3 * 4096, fits_none) == 0);
}

TEST_CASE("batch width: halving fallback never skips width 2", "[batch-width]") {
  // 上限 64(kNativeBatchBlocks,chunk_count=1);仅 width<=5 放行 → 折半序列
  // 64,32,16,8,4 命中 4。
  const auto fits_small = [](std::size_t w) { return w <= 5; };
  CHECK(cp::select_batch_width_for(true, 1.0, 4096, std::uint64_t{1} << 24, fits_small) == 4);
  // 仅 width<=3 放行 → 序列到 2 不命中,试探 1 命中。
  const auto fits_tiny = [](std::size_t w) { return w <= 1; };
  CHECK(cp::select_batch_width_for(true, 1.0, 4096, std::uint64_t{1} << 24, fits_tiny) == 1);
  // 仅 width==2 放行:折半 64→…→4→2 命中(2 不被跳过)。
  const auto fits_two = [](std::size_t w) { return w == 2; };
  CHECK(cp::select_batch_width_for(true, 1.0, 4096, std::uint64_t{1} << 24, fits_two) == 2);
}

TEST_CASE("batch width: oversized single block batches one logical block per window",
          "[batch-width]") {
  // block 幅面 > kNativeBatchBlocks * 2^16:chunk_count 超上限 → width 1 路径。
  const std::uint64_t huge_block = (std::uint64_t{compqsim::compression::kNativeBatchBlocks} + 1)
                                   << 16;
  CHECK(cp::select_batch_width_for(true, 1.0, huge_block, huge_block, fits_all) == 1);
  CHECK(cp::select_batch_width_for(true, 1.0, huge_block, huge_block, fits_none) == 0);

  // Multi-subpacket geometry: a b=17 block has two 2^16 subpackets, so the
  // logical batch width cap is kNativeBatchBlocks / 2 = 32 (not 64).
  const std::uint64_t n17 = std::uint64_t{1} << 17;
  CHECK(cp::select_batch_width_for(true, 1.0, n17, n17 * 64, fits_all) == 32);
  CHECK(cp::select_batch_width_for(true, 1.0, n17, n17 * 3, fits_all) == 3);
  CHECK(cp::select_batch_width_for(true, 1.0, n17, n17, fits_all) == 1);
}
