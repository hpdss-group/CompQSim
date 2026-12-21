// Device Raw / native query-budget driver(独立可执行,验收脚本调用)。
//
// Both cases build a result whose persistent state fits host_memory_budget_mb
// but whose first amplitude query would retain a full block cache and exceed
// it. Admission must reject before allocating the cache and abort at the query
// execution boundary; returning a value is a failure.
//
// mode:
//   device-raw  one Device-tier Raw block
//   native      native and Raw Host blocks admitted before a native query
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/planar_device_buffer.hpp"
#include "communication/mpi_session.hpp"
#include "compression/block_format.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"
#include "runtime/result_parts.hpp"
using compqsim::detail::SimulationResultParts;
using compqsim::detail::make_simulation_result;
#include "runtime/runtime.hpp"

using namespace compqsim;

namespace {

using compqsim::test::raw_meta;

compression::CompressedBlock encode_native_block(const Options& options,
                                                 const StateLayout& layout) {
  std::vector<StateAmplitude> source(layout.block_amplitudes());
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = {float(int(i % 9) - 4) / 64.0f, float(int(i % 7) - 3) / 128.0f};
  }
  namespace hip = backend::hip;
  hip::checked(hipSetDevice(options.device_id), "select fixture device");
  hip::DeviceBuffer device;
  device.allocate(layout.block_bytes());
  hip::checked(hipMemcpy(device.data, source.data(), layout.block_bytes(), hipMemcpyHostToDevice),
               "upload native fixture");
  hip::PlanarCodec encoder(layout.block_amplitudes(), nullptr, WorkspaceLayout::kAoS,
                           compqsim::compression::Representation::kQuantized, 2);
  const hip::ConstComplexView input{static_cast<const float2*>(device.data), nullptr, nullptr};
  hip::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;
  encoder.prepare_budget_encode_batch({input}, budget, nullptr, nullptr);
  const auto encoded = encoder.encode_prepared(0);
  if (encoded.meta.representation != compqsim::compression::Representation::kQuantized)
    throw std::runtime_error(std::string{"query-budget native fixture was encoded as "} +
                             compression::representation_name(encoded.meta.representation));
  compression::CompressedBlock block;
  block.id = 0;
  block.meta = encoded.meta;
  auto& manager = memory::MemoryManager::instance();
  block.payload = manager.allocate_payload(encoded.meta.payload_len);
  hip::checked(hipMemcpy(manager.host_write(block.payload, encoded.meta.payload_len),
                         encoded.device_payload, encoded.meta.payload_len, hipMemcpyDeviceToHost),
               "read native fixture packet");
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
  options.block_qubits = mode == "native" ? 16 : 19;
  options.host_memory_budget_mb = 3;

  const StateLayout layout(19, options.block_qubits);
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);

  if (mode == "device-raw") {
    auto& manager = memory::MemoryManager::instance();
    manager.attach_device_allocator(0, memory::create_device_allocator(0));
    compression::CompressedBlock block;
    block.id = 0;
    block.meta = raw_meta(layout);
    block.meta.representation = compqsim::compression::Representation::kRaw;
    block.payload = manager.allocate_payload(layout.block_bytes(), MemoryTier::kDevice, 0);
    std::vector<StateAmplitude> source(layout.block_amplitudes(), StateAmplitude(0.0f, 0.0f));
    source[0] = {1.0f, 0.0f};
    manager.device_allocator(0)->copy_h2d(
        source.data(), manager.device_write(block.payload, layout.block_bytes()),
        layout.block_bytes());
    state.publish(std::move(block));
  } else {
    options.codec = "native";
    options.validate();
    state.publish(encode_native_block(options, layout));
    // Five Raw blocks leave 512 KiB in the 3 MiB budget before accounting
    // for the native packet. Decoding that native block then needs 512 KiB.
    const auto meta = raw_meta(layout);
    const std::vector<StateAmplitude> raw(layout.block_amplitudes(), {1.f, 0.f});
    for (BlockId id = 1; id <= 5; ++id)
      state.publish(memory::make_block(id, meta, raw.data(), meta.payload_len));
    for (BlockId id = 6; id < layout.num_blocks(); ++id) {
      compression::CompressedBlock zero;
      zero.id = id;
      zero.meta = meta;
      zero.meta.representation = compqsim::compression::Representation::kZero;
      zero.meta.payload_len = 0;
      zero.meta.params = compression::ZeroParams{};
      state.publish(std::move(zero));
    }
  }

  // The persistent state fits and the decoded block cache exceeds the quota.
  check_host_budget(options, 0, 0);
  SimulationResult result = make_simulation_result(SimulationResultParts{
      std::move(state), StageDistribution::initial(layout, info.size), 0.0,
      RunStats{}, options, run_id, options.device_id});

  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-GPU-DRIVER mode=%s query needs an "
                       "unadmitted cache\n", info.rank, mode.c_str());
  const Amplitude amplitude = result.amplitude(0);
  std::fprintf(stderr,
               "[rank %d] QUERY-BUDGET-GPU-DRIVER query unexpectedly returned (%g,%g)\n",
               info.rank, amplitude.real(), amplitude.imag());
  return 1;
}
