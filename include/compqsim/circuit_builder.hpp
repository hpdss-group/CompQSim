// CircuitBuilder：程序化构造 Circuit 的薄前端入口（实现在 src/frontend/）。
//
// 第一阶段提供构造 Bell/GHZ 所需的最小门集与基本越界检查；
// 完整门集、参数校验与 SWAP 分解在第二阶段完善。
#pragma once

#include <cstddef>
#include <cstdint>

#include "compqsim/circuit.hpp"

namespace compqsim {

class CircuitBuilder {
 public:
  explicit CircuitBuilder(std::size_t num_qubits);

  CircuitBuilder& h(std::uint32_t qubit);
  CircuitBuilder& x(std::uint32_t qubit);
  CircuitBuilder& cnot(std::uint32_t control, std::uint32_t target);

  // build() 不消耗 builder，可重复调用获得相同内容的 Circuit。
  Circuit build() const;

 private:
  void check_qubit_(std::uint32_t qubit) const;

  Circuit circuit_;
};

}  // namespace compqsim
