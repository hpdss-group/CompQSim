// StateLayout / BlockGroupIterator 契约测试(HIP-free)。
// 覆盖:构造校验、拆分/拼接互逆(n≤10 穷举)、块/组枚举不重不漏、
// 非连续 Inner 组覆盖全空间且组间不相交、局部映射双射与越界拒绝。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/layout.hpp"

using compqsim::BlockGroupIterator;
using compqsim::StateLayout;
using compqsim::block_of;
using compqsim::global_index;
using compqsim::local_of;
using compqsim::ws_local_bit;

TEST_CASE("layout construction validates inputs", "[layout]") {
  REQUIRE_NOTHROW(StateLayout(4, 2));
  CHECK_THROWS_AS(StateLayout(0, 1), std::invalid_argument);
  CHECK_THROWS_AS(StateLayout(64, 2), std::invalid_argument);
  CHECK_THROWS_AS(StateLayout(4, 0), std::invalid_argument);
  CHECK_THROWS_AS(StateLayout(4, 5), std::invalid_argument);
  CHECK_THROWS_AS(StateLayout(60, 60), std::invalid_argument);  // 块字节溢出防护

  const StateLayout layout(4, 2);
  CHECK(layout.num_blocks() == 4);
  CHECK(layout.block_amplitudes() == 4);
  CHECK(layout.block_bytes() == 32);
  CHECK(StateLayout(4, 2) == StateLayout(4, 2));
  CHECK(StateLayout(4, 2) != StateLayout(4, 3));
}

TEST_CASE("split and join are inverse for all n<=10", "[layout]") {
  for (std::size_t n = 1; n <= 10; ++n) {
    for (std::uint32_t b = 1; b <= n; ++b) {
      const StateLayout layout(n, b);
      const std::uint64_t total = std::uint64_t{1} << n;
      for (std::uint64_t i = 0; i < total; ++i) {
        const auto blk = block_of(i, layout);
        const auto loc = local_of(i, layout);
        REQUIRE(global_index(blk, loc, layout) == i);
      }
    }
  }
}

TEST_CASE("index helpers reject out of range", "[layout]") {
  const StateLayout layout(4, 2);
  CHECK_THROWS_AS(block_of(16, layout), std::invalid_argument);
  CHECK_THROWS_AS(local_of(16, layout), std::invalid_argument);
  CHECK_THROWS_AS(global_index(4, 0, layout), std::invalid_argument);
  CHECK_THROWS_AS(global_index(0, 4, layout), std::invalid_argument);
}

TEST_CASE("group enumeration covers every block exactly once", "[layout]") {
  struct Case {
    std::size_t n;
    std::uint32_t b;
    std::vector<std::uint32_t> inner;
  };
  const std::vector<Case> cases = {
      {6, 2, {}},  {6, 2, {3}},      {6, 2, {3, 5}}, {8, 3, {4, 6, 7}},
      {5, 5, {}},  {4, 1, {1, 2, 3}},
  };
  for (const auto& c : cases) {
    const StateLayout layout(c.n, c.b);
    BlockGroupIterator it(layout, c.inner);
    CHECK(it.group_count() * it.blocks_per_group() == layout.num_blocks());
    std::vector<char> seen(layout.num_blocks(), 0);
    for (std::uint64_t g = 0; g < it.group_count(); ++g) {
      for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
        const auto id = it.block_id(g, r);
        REQUIRE(id < layout.num_blocks());
        CHECK(seen[id] == 0);
        seen[id] = 1;
        CHECK(it.ws_offset(r) == (r << c.b));
      }
    }
    for (std::uint64_t id = 0; id < layout.num_blocks(); ++id) {
      CHECK(seen[id] == 1);
    }
  }
}

TEST_CASE("non-contiguous inner groups partition the amplitude space", "[layout]") {
  // n=6, b=2, inner={3,5}:工作集覆盖位 {0,1,3,5},Outer = {2,4}。
  const StateLayout layout(6, 2);
  BlockGroupIterator it(layout, {3, 5});
  REQUIRE(it.group_count() == 4);
  REQUIRE(it.blocks_per_group() == 4);

  const std::uint64_t kUnassigned = ~std::uint64_t{0};
  std::vector<std::uint64_t> owner(std::uint64_t{1} << 6, kUnassigned);
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
      const auto id = it.block_id(g, r);
      for (std::uint32_t loc = 0; loc < layout.block_amplitudes(); ++loc) {
        const auto gi = global_index(id, loc, layout);
        REQUIRE(owner[gi] == kUnassigned);  // 组间不相交
        owner[gi] = g;
        // 组内 Outer 位(2、4)取值恒等于组编号对应位
        CHECK(((gi >> 2) & 1) == it.outer_value(g, 2));
        CHECK(((gi >> 4) & 1) == it.outer_value(g, 4));
      }
    }
  }
  for (const auto o : owner) {
    CHECK(o != kUnassigned);  // 覆盖无遗漏
  }
}

TEST_CASE("ws_local_bit maps block and inner bits", "[layout]") {
  const StateLayout layout(6, 2);
  BlockGroupIterator it(layout, {3, 5});
  CHECK(it.ws_local_bit(0) == 0);
  CHECK(it.ws_local_bit(1) == 1);
  CHECK(it.ws_local_bit(3) == 2);
  CHECK(it.ws_local_bit(5) == 3);
  CHECK_THROWS_AS(it.ws_local_bit(2), std::invalid_argument);  // Outer 位
  CHECK_THROWS_AS(it.ws_local_bit(6), std::invalid_argument);  // 越界
  CHECK(ws_local_bit({3, 5}, 2, 3) == 2);
  CHECK(ws_local_bit({3, 5}, 2, 0) == 0);
  CHECK_THROWS_AS(ws_local_bit({3, 5}, 2, 4), std::invalid_argument);
}

TEST_CASE("iterator validates inner sets and lookups", "[layout]") {
  const StateLayout layout(6, 2);
  CHECK_NOTHROW(BlockGroupIterator(layout, {}));
  CHECK_THROWS_AS(BlockGroupIterator(layout, {1}), std::invalid_argument);     // < b
  CHECK_THROWS_AS(BlockGroupIterator(layout, {6}), std::invalid_argument);     // >= n
  CHECK_THROWS_AS(BlockGroupIterator(layout, {3, 3}), std::invalid_argument);  // 重复
  CHECK_THROWS_AS(BlockGroupIterator(layout, {5, 3}), std::invalid_argument);  // 非升序

  BlockGroupIterator it(layout, {3});
  CHECK(it.group_count() == 8);
  CHECK(it.blocks_per_group() == 2);
  CHECK_NOTHROW(it.block_id(4, 0));
  CHECK_THROWS_AS(it.block_id(8, 0), std::invalid_argument);
  CHECK_THROWS_AS(it.block_id(0, 2), std::invalid_argument);
  CHECK_THROWS_AS(it.ws_offset(2), std::invalid_argument);
  CHECK_THROWS_AS(it.outer_value(0, 3), std::invalid_argument);  // inner 非 outer
  CHECK_THROWS_AS(it.outer_bit_position(1), std::invalid_argument);
  CHECK(it.outer_bit_position(2) == 0);
  CHECK(it.outer_bit_position(4) == 1);
}

TEST_CASE("32-qubit layout keeps block and global indices exact", "[layout]") {
  const StateLayout layout(32, 16);
  CHECK(layout.num_blocks() == 65536);
  CHECK(layout.block_amplitudes() == 65536);
  for (const std::uint64_t index :
       {std::uint64_t{0}, std::uint64_t{1} << 31,
        (std::uint64_t{1} << 32) - 1}) {
    const compqsim::BlockId block = compqsim::block_of(index, layout);
    const std::uint32_t local = compqsim::local_of(index, layout);
    CHECK(block < layout.num_blocks());
    CHECK(local < layout.block_amplitudes());
    CHECK(compqsim::global_index(block, local, layout) == index);
  }
  const StateLayout wide(30, 16);
  CHECK(wide.num_blocks() == 16384);
  CHECK(compqsim::global_index(wide.num_blocks() - 1, 65535, wide) ==
        (std::uint64_t{1} << 30) - 1);
}
