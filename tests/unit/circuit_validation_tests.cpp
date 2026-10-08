// validate_circuit 的公共契约测试：正常路径与每条非法分支成对覆盖，
// 覆盖 Builder/QASM 之外的第三个入口——用户直接构造的 Circuit。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_validation.hpp>

using compqsim::Barrier;
using compqsim::Circuit;
using compqsim::GateOp;
using compqsim::GateType;
using compqsim::Readout;
using compqsim::validate_circuit;

namespace {

// 2^32：位编号 uint32_t 可表示的数量上限。
constexpr std::size_t kMaxBits = std::size_t{1} << 32;

Circuit valid_full_circuit() {
  Circuit circuit;
  circuit.num_qubits = 3;
  circuit.num_clbits = 2;
  circuit.global_phase = 0.5;
  GateOp rx;
  rx.type = GateType::RX;
  rx.qubits = {1};
  rx.params[0] = 0.25;
  circuit.ops.push_back(rx);
  GateOp cx;
  cx.type = GateType::CX;
  cx.qubits = {2, 0};
  circuit.ops.push_back(cx);
  Barrier barrier;
  barrier.before_op_index = 1;
  barrier.qubits = {0, 1, 2};
  circuit.barriers.push_back(barrier);
  Barrier tail;
  tail.before_op_index = 2;
  tail.qubits = {2};
  circuit.barriers.push_back(tail);
  circuit.readout.push_back(Readout{0, 0});
  circuit.readout.push_back(Readout{0, 1});  // 同一 qubit 读到多个经典位
  return circuit;
}

}  // namespace

TEST_CASE("default-constructed circuit is valid", "[circuit][validation]") {
  REQUIRE_NOTHROW(validate_circuit(Circuit{}));
}

TEST_CASE("fully populated circuit passes validation", "[circuit][validation]") {
  REQUIRE_NOTHROW(validate_circuit(valid_full_circuit()));
}

TEST_CASE("validation rejects unknown gate type", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 1;
  GateOp op;
  op.type = static_cast<GateType>(99);
  op.qubits = {0};
  circuit.ops.push_back(op);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects wrong gate arity", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 2;
  GateOp op;
  op.type = GateType::H;
  op.qubits = {0, 1};
  circuit.ops.push_back(op);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects equal two-qubit operands", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 2;
  GateOp op;
  op.type = GateType::CX;
  op.qubits = {1, 1};
  circuit.ops.push_back(op);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects out-of-range qubit", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 2;
  GateOp op;
  op.type = GateType::X;
  op.qubits = {2};
  circuit.ops.push_back(op);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects non-finite parameters", "[circuit][validation]") {
  const double bad[] = {std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity()};
  for (const double value : bad) {
    Circuit circuit;
    circuit.num_qubits = 1;
    GateOp op;
    op.type = GateType::RZ;
    op.qubits = {0};
    op.params[0] = value;
    circuit.ops.push_back(op);
    REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
  }
}

TEST_CASE("validation rejects nonzero unused parameter slot", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 1;
  GateOp op;
  op.type = GateType::H;
  op.qubits = {0};
  op.params[2] = 0.5;  // H 没有参数，未用槽必须保持 0
  circuit.ops.push_back(op);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects non-finite global phase", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 1;
  circuit.global_phase = std::numeric_limits<double>::infinity();
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("qubit and clbit counts at the 2^32 boundary", "[circuit][validation]") {
  Circuit exact;
  exact.num_qubits = kMaxBits;  // 编号 0..2^32-1 均可表示，恰好合法
  REQUIRE_NOTHROW(validate_circuit(exact));

  Circuit over_qubits;
  over_qubits.num_qubits = kMaxBits + 1;
  REQUIRE_THROWS_AS(validate_circuit(over_qubits), std::invalid_argument);

  Circuit exact_clbits;
  exact_clbits.num_clbits = kMaxBits;
  REQUIRE_NOTHROW(validate_circuit(exact_clbits));

  Circuit over_clbits;
  over_clbits.num_clbits = kMaxBits + 1;
  REQUIRE_THROWS_AS(validate_circuit(over_clbits), std::invalid_argument);
}

TEST_CASE("validation rejects barrier beyond ops end", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 1;
  Barrier barrier;
  barrier.before_op_index = 1;  // ops 为空，只有 0 合法
  barrier.qubits = {0};
  circuit.barriers.push_back(barrier);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects unordered barriers", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 1;
  Barrier first;
  first.before_op_index = 1;
  first.qubits = {0};
  Barrier second;
  second.before_op_index = 0;  // 逆序
  second.qubits = {0};
  circuit.barriers.push_back(first);
  circuit.barriers.push_back(second);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects barrier without qubits", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 1;
  Barrier barrier;
  barrier.before_op_index = 0;
  circuit.barriers.push_back(barrier);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects non-canonical barrier qubits", "[circuit][validation]") {
  const std::vector<std::vector<std::uint32_t>> bad_sets = {{1, 1}, {2, 1}};
  for (const auto& qubits : bad_sets) {
    Circuit circuit;
    circuit.num_qubits = 3;
    Barrier barrier;
    barrier.before_op_index = 0;
    barrier.qubits = qubits;
    circuit.barriers.push_back(barrier);
    REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
  }
}

TEST_CASE("validation rejects barrier qubit out of range", "[circuit][validation]") {
  Circuit circuit;
  circuit.num_qubits = 2;
  Barrier barrier;
  barrier.before_op_index = 0;
  barrier.qubits = {2};
  circuit.barriers.push_back(barrier);
  REQUIRE_THROWS_AS(validate_circuit(circuit), std::invalid_argument);
}

TEST_CASE("validation rejects out-of-range readout indices", "[circuit][validation]") {
  Circuit bad_qubit = valid_full_circuit();
  bad_qubit.readout.push_back(Readout{3, 0});
  REQUIRE_THROWS_AS(validate_circuit(bad_qubit), std::invalid_argument);

  Circuit bad_clbit = valid_full_circuit();
  bad_clbit.readout.push_back(Readout{0, 2});
  REQUIRE_THROWS_AS(validate_circuit(bad_clbit), std::invalid_argument);
}
