// Query Host-budget rejection driver(独立可执行,验收脚本调用)。
//
// 构造一个查询前通过预算、但单块振幅缓存会把 Host 占用推过预算的 Host Raw
// 结果。正确实现必须在分配缓存前拒绝,并以与查询执行段一致的边界
// (本 rank 诊断 + session_abort(42))终止;旧实现会先分配再登记,查询
// 成功返回。预期:作业非零退出,stderr 含预算拒绝标记,且不出现查询
// 成功返回的行。
#include <cstdio>
#include <utility>

#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include "communication/mpi_session.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"

using namespace compqsim;

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  if (info.size != 1) {
    std::fprintf(stderr, "[rank %d] QUERY-BUDGET-DRIVER requires np=1\n", info.rank);
    return 2;
  }

  compqsim::Options options;
  options.codec = "raw";
  options.block_qubits = 18;
  options.host_memory_budget_mb = 3;

  const compqsim::StateLayout layout(18, 18);
  const std::uint64_t run_id = compqsim::communication::allocate_run_id();
  compqsim::CompressedState state(layout, info.rank, info.size, run_id);

  compression::BlockMeta meta;
  meta.codec = compression::kCodecRaw;
  meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
  auto block = compqsim::memory::make_block(0, meta, std::byte{0}, layout.block_bytes());
  auto* values = reinterpret_cast<compqsim::StateAmplitude*>(
      compqsim::memory::MemoryManager::instance().host_write(block.payload,
                                                            layout.block_bytes()));
  values[0] = {1.0f, 0.0f};
  state.publish(std::move(block));

  // The persistent state fits the budget; the cache that a query would retain
  // does not. This is the exact boundary the query admission must reject.
  compqsim::check_host_budget(options, 0, 0);

  compqsim::SimulationResult result = compqsim::make_simulation_result(
      std::move(state), compqsim::StageDistribution::initial(layout, info.size),
      0.0, compqsim::RunStats{}, options, run_id);

  std::fprintf(stderr,
               "[rank %d] QUERY-BUDGET-DRIVER query needs an unadmitted cache\n",
               info.rank);
  const compqsim::Amplitude amplitude = result.amplitude(0);
  std::fprintf(stderr,
               "[rank %d] QUERY-BUDGET-DRIVER query unexpectedly returned (%g,%g)\n",
               info.rank, amplitude.real(), amplitude.imag());
  return 1;
}
