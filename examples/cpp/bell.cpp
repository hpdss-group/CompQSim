// 示例：程序化构造 Bell 电路并打印记录的操作。
// 第一阶段只构造与展示 Circuit，不执行量子计算（simulate 尚未实现）。
#include <cstdio>

#include "compqsim/circuit.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"

namespace {

const char* gate_name(compqsim::GateType type) {
  using T = compqsim::GateType;
  switch (type) {
    case T::X: return "X";
    case T::Y: return "Y";
    case T::Z: return "Z";
    case T::H: return "H";
    case T::S: return "S";
    case T::T: return "T";
    case T::RX: return "RX";
    case T::RY: return "RY";
    case T::RZ: return "RZ";
    case T::CX: return "CX";
    case T::CZ: return "CZ";
    case T::SWAP: return "SWAP";
  }
  return "?";
}

}  // namespace

int main() {
  const compqsim::Circuit circuit =
      compqsim::CircuitBuilder(2).h(0).cnot(0, 1).build();

  std::printf("bell circuit: %zu qubits, %zu ops\n", circuit.num_qubits, circuit.ops.size());
  for (const auto& op : circuit.ops) {
    std::printf("  %s", gate_name(op.type));
    for (const auto q : op.qubits) {
      std::printf(" q%u", q);
    }
    std::printf("\n");
  }

  compqsim::Options options;  // defaults: cpu backend, device 0
  options.validate();
  std::printf("options: backend=%s device_id=%d\n", options.backend.c_str(), options.device_id);
  std::printf("note: simulate() is not implemented in stage 1; circuit is recorded only\n");
  return 0;
}
