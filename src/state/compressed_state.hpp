// CompressedState：压缩态的组织与访问边界。
//
// 一个状态 = 2^n 振幅按压缩块组织。第一阶段只声明组织与访问边界；
// 状态初始化（|0..0>）与块存取在第二阶段实现。
#pragma once

#include <cstddef>
#include <vector>

#include "core/block.hpp"

namespace compqsim {

class CompressedState {
 public:
  std::size_t num_qubits() const noexcept { return num_qubits_; }
  const std::vector<CompressedBlock>& blocks() const noexcept { return blocks_; }

 private:
  // 构造与修改入口随第二阶段的初始化/写回机制一并提供。
  std::size_t num_qubits_ = 0;
  std::vector<CompressedBlock> blocks_;
};

}  // namespace compqsim
