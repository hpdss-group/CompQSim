// 示例：程序化构造 4-qubit GHZ 电路并打印记录的操作。
// 第一阶段只构造与展示 Circuit，不执行量子计算（simulate 尚未实现）。
#include <cstdio>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"

int main() {
  compqsim::CircuitBuilder builder(4);
  builder.h(0);
  for (std::uint32_t q = 0; q + 1 < 4; ++q) {
    builder.cnot(q, q + 1);
  }
  const compqsim::Circuit circuit = builder.build();

  std::printf("ghz circuit: %zu qubits, %zu ops\n", circuit.num_qubits, circuit.ops.size());
  for (const auto& op : circuit.ops) {
    std::printf("  op on %zu qubit(s)\n", op.qubits.size());
  }

  compqsim::Options options;
  options.backend = "hip";  // 仅演示配置设置；hip 后端执行在第二阶段提供
  options.device_id = 0;
  options.validate();
  std::printf("options: backend=%s device_id=%d (validated)\n", options.backend.c_str(),
              options.device_id);
  std::printf("note: simulate() is not implemented in stage 1; circuit is recorded only\n");
  return 0;
}
