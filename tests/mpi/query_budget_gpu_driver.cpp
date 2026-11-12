// Device Raw / native query-budget driver(独立可执行,验收脚本调用)。
//
// Both cases build a result whose persistent state fits host_memory_budget_mb
// but whose first amplitude query would retain a full block cache and exceed
// it. Admission must reject before allocating the cache and abort at the query
// execution boundary; returning a value is a failure.
//
// mode:
//   device-raw  one Device-tier Raw block
//   native      one pfpl_raw block encoded through the query context
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include "backend/execution_context.hpp"
#include "communication/mpi_session.hpp"
#include "compression/block_format.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"

using namespace compqsim;

namespace {

compression::BlockMeta raw_meta(const StateLayout& layout) {
  compression::BlockMeta meta;
  meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
  return meta;
}

compression::CompressedBlock encode_native_block(const Options& options,
                                                 const StateLayout& layout) {
  Options encoder_options = options;
  encoder_options.host_memory_budget_mb = 0;
  std::vector<StateAmplitude> source(layout.block_amplitudes());
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = {float(int(i % 9) - 4) / 64.0f, float(int(i % 7) - 3) / 128.0f};
  }
  auto encoder = create_query_context(encoder_options, layout);
  const auto meta = raw_meta(layout);
  encoder->configure_trial(1.0 / 1024, false, 1);
  encoder->upload_block(0, meta, reinterpret_cast<const std::byte*>(source.data()),
                        meta.payload_len);
  const EncodedResult encoded = encoder->encode_block(0, layout.block_qubits);
  if (encoded.meta.codec != compression::kCodecPFPLRaw) {
    std::fprintf(stderr, "QUERY-BUDGET-GPU-DRIVER native encode fell back to %s\n",
                 encoded.meta.codec.c_str());
    return {};
  }
  compression::CompressedBlock block;
  block.id = 0;
  block.meta = encoded.meta;
  block.payload = memory::MemoryManager::instance().allocate_payload(encoded.length);
  encoder->persist(encoded,
                   memory::MemoryManager::instance().host_write(block.payload, encoded.length),
                   encoded.length);
  encoder->synchronize();
  return block;
}

}  // namespace

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const ExecutionSessionInfo info =
      initialize_execution_session(argc_ref, argv_ref);
  if (info.size != 1) {
    std::fprintf(stderr, "[rank %d] QUERY-BUDGET-GPU-DRIVER requires np=1\n", info.rank);
    return 2;
  }
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <device-raw|native>\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  if (mode != "device-raw" && mode != "native") {
    std::fprintf(stderr, "QUERY-BUDGET-GPU-DRIVER unknown mode %s\n", mode.c_str());
    return 2;
  }

  Options options;
  options.device_id = 0;
  options.block_qubits = 19;
  options.host_memory_budget_mb = 3;

  const StateLayout layout(19, 19);
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);

  if (mode == "device-raw") {
    auto& manager = memory::MemoryManager::instance();
    manager.attach_device_allocator(0, memory::create_device_allocator(0));
    compression::CompressedBlock block;
    block.id = 0;
    block.meta = raw_meta(layout);
    block.meta.codec = compression::kCodecRaw;
    block.payload = manager.allocate_payload(layout.block_bytes(), MemoryTier::kDevice, 0);
    std::vector<StateAmplitude> source(layout.block_amplitudes(), StateAmplitude(0.0f, 0.0f));
    source[0] = {1.0f, 0.0f};
    manager.device_allocator(0)->copy_h2d(
        source.data(), manager.device_write(block.payload, layout.block_bytes()),
        layout.block_bytes());
    state.publish(std::move(block));
  } else {
    options.codec = "pfpl_raw";
    options.validate();
    state.publish(encode_native_block(options, layout));
  }

  // The persistent state fits; the query block cache (2 MiB) does not.
  check_host_budget(options, 0, 0);
  SimulationResult result = make_simulation_result(
      std::move(state), StageDistribution::initial(layout, info.size), 0.0,
      RunStats{}, options, run_id);

  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-GPU-DRIVER mode=%s query needs an "
                       "unadmitted cache\n", info.rank, mode.c_str());
  const Amplitude amplitude = result.amplitude(0);
  std::fprintf(stderr,
               "[rank %d] QUERY-BUDGET-GPU-DRIVER query unexpectedly returned (%g,%g)\n",
               info.rank, amplitude.real(), amplitude.imag());
  return 1;
}
