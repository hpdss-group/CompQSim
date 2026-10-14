// 全索引向量 [0, 2^n) 唯一定义(CPU 安全,无 HIP 头;原三份具名+一份内联合一)。
#pragma once

#include <cstdint>
#include <vector>

namespace compqsim::test {

inline std::vector<std::uint64_t> all_indices(std::size_t n) {
  const std::uint64_t dim = std::uint64_t{1} << n;
  std::vector<std::uint64_t> indices(static_cast<std::size_t>(dim));
  for (std::uint64_t i = 0; i < dim; ++i) {
    indices[static_cast<std::size_t>(i)] = i;
  }
  return indices;
}

}  // namespace compqsim::test
