// CircuitBuilder：程序化构造 Circuit 的薄前端入口（实现在 src/frontend/）。
//
// 覆盖 17 门规范集、barrier 与末尾测量；校验、末尾测量限制、barrier
// 规范化与 readout 追加统一由 src/frontend/circuit_append.hpp 的共享追加
// 函数实现，本类只做命名转发（门与方法对应表见
// docs/decisions/0001-frontend-circuit-contract.md）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compqsim/circuit.hpp"

namespace compqsim {

class CircuitBuilder {
 public:
  explicit CircuitBuilder(std::size_t num_qubits, std::size_t num_clbits = 0);

  CircuitBuilder& id(std::uint32_t qubit);
  CircuitBuilder& x(std::uint32_t qubit);
  CircuitBuilder& y(std::uint32_t qubit);
  CircuitBuilder& z(std::uint32_t qubit);
  CircuitBuilder& h(std::uint32_t qubit);
  CircuitBuilder& s(std::uint32_t qubit);
  CircuitBuilder& sdg(std::uint32_t qubit);
  CircuitBuilder& t(std::uint32_t qubit);
  CircuitBuilder& tdg(std::uint32_t qubit);
  CircuitBuilder& rx(double theta, std::uint32_t qubit);
  CircuitBuilder& ry(double theta, std::uint32_t qubit);
  CircuitBuilder& rz(double theta, std::uint32_t qubit);
  CircuitBuilder& p(double lambda, std::uint32_t qubit);
  CircuitBuilder& u3(double theta, double phi, double lambda, std::uint32_t qubit);
  CircuitBuilder& cnot(std::uint32_t control, std::uint32_t target);
  CircuitBuilder& cz(std::uint32_t control, std::uint32_t target);
  CircuitBuilder& swap(std::uint32_t a, std::uint32_t b);
  CircuitBuilder& barrier(std::vector<std::uint32_t> qubits);
  CircuitBuilder& measure(std::uint32_t qubit, std::uint32_t clbit);

  // build() 不消耗 builder，可重复调用获得相同内容的 Circuit；
  // 返回前运行公共校验 validate_circuit。
  Circuit build() const;

 private:
  CircuitBuilder& append_single_(GateType type, std::uint32_t qubit);
  CircuitBuilder& append_rotation_(GateType type, double theta, std::uint32_t qubit);
  CircuitBuilder& append_two_(GateType type, std::uint32_t a, std::uint32_t b);

  Circuit circuit_;
};

}  // namespace compqsim
