// Admission-boundary regression: the persistent window admission must not
// reserve for the retired publish-order vector. The internal admit_window()
// lives in window_driver.cpp, so this single driver includes that translation
// unit directly and links the runtime pieces it needs (but not compqsim_dist,
// which owns the other copy of execute_distributed).
//
// Scenario: eight already-held 16-byte Raw blocks; all real host usage is
// registered, leaving exactly 64 bytes of room. The retired vector would have
// added 2 * (8 + 1) * sizeof(BlockId) = 144 bytes and rejected the single-group
// window. The window must be admitted.
#include <cstdio>
#include <vector>

#include "compqsim/execution_session.hpp"

// The included driver also defines the public execute_distributed symbol,
// which compqsim_dist owns. Rename only that definition so linking the real
// runtime for session/collective symbols does not create a duplicate.
#define execute_distributed compqsim_window_admission_probe_execute
#include "runtime/window_driver.cpp"
#undef execute_distributed

using namespace compqsim;

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const ExecutionSessionInfo info = initialize_execution_session(argc_ref, argv_ref);
  if (info.size != 1) {
    std::fprintf(stderr, "window-admission-probe requires np=1\n");
    return 2;
  }
  {
    Options options;
    options.codec = compression::kCodecRaw;
    options.host_memory_budget_mb = 1;
    const StateLayout layout(4, 1);  // 8 blocks of 2 amplitudes (16 bytes)
    const std::uint64_t run_id = communication::allocate_run_id();
    CompressedState state(layout, info.rank, info.size, run_id);
    for (BlockId id = 0; id < layout.num_blocks(); ++id) {
      compression::BlockMeta meta;
      meta.codec = compression::kCodecRaw;
      meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
      meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
      auto block = memory::make_block(id, meta, std::byte{0}, layout.block_bytes());
      if (id == 0) {
        reinterpret_cast<StateAmplitude*>(
            memory::MemoryManager::instance().host_write(block.payload,
                                                         layout.block_bytes()))[0] = {1.0f, 0.0f};
      }
      state.publish(std::move(block));
    }
    auto& manager = memory::MemoryManager::instance();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    const std::uint64_t occupied = manager.host_usage().occupied_bytes();
    if (occupied + 64 >= budget) {
      std::fprintf(stderr, "window-admission-probe: state occupies too much host memory\n");
      return 3;
    }
    std::vector<std::byte> external(budget - occupied - 64);
    manager.note_external_host_usage("probe:window-admission", external.size());
    check_host_budget(options, 0, 0);

    const StageDistribution source = StageDistribution::initial(layout, info.size);
    BlockGroupIterator it(layout, {});
    WindowScheduler scheduler(info.size);
    const AdmitResult admitted =
        admit_window(it, 0, scheduler, source, state, options, it.blocks_per_group(),
                     layout.block_bytes(), 0, info.rank, 0, 0, false);
    manager.note_external_host_usage("probe:window-admission", 0);
    std::fprintf(stderr,
                 "window-admission held=%llu room=64 admitted=%llu\n",
                 static_cast<unsigned long long>(state.held_count()),
                 static_cast<unsigned long long>(admitted.window.group_count()));
    if (admitted.window.group_count() == 0) {
      std::fprintf(stderr, "window-admission: rejected a window that fits\n");
      return 1;
    }
  }
  finalize_execution_session();
  return 0;
}
