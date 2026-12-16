// Real MPI coordination regression; backend boundaries are CPU-only test doubles.
#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <string>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/simulator.hpp>
#include "backend/execution_context.hpp"
#include "communication/mpi_session.hpp"
#include "core/errors.hpp"

namespace {
bool duplicate_devices = true;
int context_requests = 0;
constexpr const char* kContextReached = "device-binding-test-context-reached";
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
    const std::vector<compression::TemplateHintRecipe>&,
    const compression::RuntimeSwitches&, std::size_t,
    const std::vector<pauli_orbit::Mask>*) {
  ++context_requests;
  throw std::runtime_error(kContextReached);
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

  // A,A,B must reject even the nonconflicting third rank; the same session
  // with unique IDs must then reach the factory without creating a GPU context.
  for (bool duplicate : {true, false}) {
    duplicate_devices = duplicate;
    const std::string expected = duplicate ? "device uniqueness violated" : kContextReached;
    bool coordinated = false;
    try {
      (void)compqsim::simulate(circuit, options);
    } catch (const compqsim::UniformConfigError& e) {
      coordinated = std::string(e.what()).find(expected) != std::string::npos;
    }
    CHECK(compqsim::communication::allreduce_and(coordinated));
    CHECK(context_requests == (duplicate ? 0 : 1));
    compqsim::communication::session_barrier();
  }
}
