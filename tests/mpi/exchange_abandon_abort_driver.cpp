// Contract-build multi-rank exchange abandonment regression (np=2):
// rank 0 abandons an empty round before the collective readiness
// confirmation while rank 1 completes it. Contract builds must fail the
// job instead of hanging rank 1 in complete().
#include <cstdio>

#include <compqsim/execution_session.hpp>
#include "communication/mpi_exchange.hpp"
#include "runtime/memory_payload_port.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  if (info.size != 2) {
    std::fprintf(stderr, "exchange abandon abort driver requires np=2\n");
    return 2;
  }
  compqsim::communication::ExchangeConfig cfg;
  compqsim::runtime::MemoryPayloadPort payload_port;
  compqsim::communication::MpiBlockExchange exchange(cfg, payload_port);
  if (info.rank == 0) {
    {
      auto op = exchange.begin({});
      (void)op;
    }
    std::fprintf(stderr, "[rank 0] did not abort on abandoned empty round\n");
    return 1;
  }
  const auto received = exchange.begin({}).complete();
  if (!received.empty()) {
    std::fprintf(stderr, "[rank 1] empty round delivered unexpected blocks\n");
    return 1;
  }
  compqsim::finalize_execution_session();
  return 0;
}
