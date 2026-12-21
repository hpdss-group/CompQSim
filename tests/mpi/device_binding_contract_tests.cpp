// Real MPI coordination regression; backend boundaries are CPU-only test doubles.
// 设备唯一性是独立集体操作(verify_device_uniqueness):CPU+MPI 测重复/唯一
// 两种绑定;唯一分支在 HIP-less 下于 transport 创建门被一致拒绝(无假传输),
// 执行上下文工厂永不被调用。
#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <string>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/simulator.hpp>
#include "backend/execution_context.hpp"
#include "communication/mpi_session.hpp"
#include "core/errors.hpp"
#include "runtime/transport_setup.hpp"

namespace {
bool duplicate_devices = true;
int context_requests = 0;
}  // namespace

namespace compqsim {
// Defining the complete backend-stub boundary here keeps the CPU stub object
// out of the static link. Production code needs no test hook or HIP runtime.
int available_device_count() { return execution_session_info().local_size; }

std::string device_physical_id(int device_id) {
  if (duplicate_devices && device_id < 2) return "test-device-A";
  return "test-device-" + std::to_string(device_id);
}

std::unique_ptr<ExecutionContext> create_execution_context(
    const Options&, const ExecutionPlan&,
    const std::vector<StageProductPrior>&,
    const compression::RuntimeSwitches&, std::size_t) {
  ++context_requests;
  throw std::runtime_error("device-binding-test-context-reached");
}

std::unique_ptr<QueryContext> create_query_context(const Options&,
                                                   const StateLayout&) {
  throw std::runtime_error("unexpected query context in device binding test");
}
}  // namespace compqsim

TEST_CASE("device conflicts reject every rank before context creation",
          "[mpi][device-binding]") {
  const auto info = compqsim::execution_session_info();
  REQUIRE(info.size == 3);
  REQUIRE(info.local_size == 3);

  compqsim::Options options;
  options.codec = "raw";
  options.block_qubits = 1;
  options.group_qubits = 2;
  const auto circuit = compqsim::CircuitBuilder(3).h(0).build();

  for (bool duplicate : {true, false}) {
    duplicate_devices = duplicate;
    // 独立集体操作:重复绑定全体拒绝;唯一绑定全体通过(无设备资源创建)。
    bool verify_rejected = false;
    try {
      compqsim::runtime::verify_device_uniqueness(info.local_rank, info.local_rank);
    } catch (const compqsim::UniformConfigError& e) {
      verify_rejected = std::string(e.what()).find("device uniqueness violated") !=
                        std::string::npos;
    }
    CHECK(compqsim::communication::allreduce_and(verify_rejected == duplicate));
    CHECK(context_requests == 0);

    // simulate 入口同样在任何执行上下文创建之前一致拒绝:
    // 重复 → 唯一性违反;唯一(HIP-less)→ RCCL 创建门拒绝(无假传输)。
    const std::string needle = duplicate ? "device uniqueness violated" : "RCCL";
    bool coordinated = false;
    try {
      (void)compqsim::simulate(circuit, options);
    } catch (const compqsim::UniformConfigError& e) {
      coordinated = std::string(e.what()).find(needle) != std::string::npos;
    }
    CHECK(compqsim::communication::allreduce_and(coordinated));
    CHECK(context_requests == 0);
    compqsim::communication::session_barrier();
  }
}
