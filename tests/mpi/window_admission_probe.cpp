// Admission-boundary regression: the persistent window admission must not
// reserve for the retired publish-order vector. admit_window() is declared
// in runtime/window_driver.hpp and linked from compqsim_dist.
//
// Scenario: eight already-held 16-byte Raw blocks; all real host usage is
// registered, leaving exactly the four new output payload slots (4 * 64 B)
// of the single-group window. The old output blocks remain live until publish,
// so the peak is new-payload-only (old capacity is already occupied); a retired
// publish-order vector would have added extra bytes and rejected the window.
#include <cstdio>
#include <vector>

#include "compqsim/execution_session.hpp"
#include "communication/mpi_session.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_driver.hpp"
#include "support/block_fixture.hpp"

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
      const auto meta = test::raw_meta(layout);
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
    const BlockGroupIterator it(layout, {2});
    const std::uint64_t new_payload_room =
        it.blocks_per_group() * memory::MemoryManager::round_capacity(layout.block_bytes());
    if (occupied + new_payload_room >= budget) {
      std::fprintf(stderr, "window-admission-probe: state occupies too much host memory\n");
      return 3;
    }
    std::vector<std::byte> external(budget - occupied - new_payload_room);
    manager.note_external_host_usage("probe:window-admission", external.size());
    check_host_budget(options, 0, 0);

    const StageDistribution source = StageDistribution::initial(layout, info.size);
    WindowScheduler scheduler(info.size);
    const AdmitResult admitted =
        admit_window(it, 0, scheduler, source, state, options, it.blocks_per_group(),
                     layout.block_bytes(), 0, info.rank, 0, 0, false);
    manager.note_external_host_usage("probe:window-admission", 0);
    std::fprintf(stderr,
                 "window-admission held=%llu room=%llu admitted=%llu\n",
                 static_cast<unsigned long long>(state.held_count()),
                 static_cast<unsigned long long>(new_payload_room),
                 static_cast<unsigned long long>(admitted.window.group_count()));
    if (admitted.window.group_count() == 0) {
      std::fprintf(stderr, "window-admission: rejected a window that fits\n");
      return 1;
    }
  }
  // Cross-card owner coexistence: owner-fetch bytes of the admitted window
  // must be charged in transient footprints. With a budget that exactly
  // fits the first group without owner fetches, the same admission with an
  // active cross-card plan must shrink to zero, while footprints grow.
  {
    Options options;
    options.codec = compression::kCodecRaw;
    options.window_host_budget_mb = 1;  // 参与准入集体(字节预算经参数注入)
    const StateLayout layout(6, 2);  // 16 blocks; iterator inner={2} -> bpg=2, 8 groups
    const std::uint64_t run_id = communication::allocate_run_id();
    CompressedState state(layout, info.rank, info.size, run_id);
    for (BlockId id = 0; id < layout.num_blocks(); ++id) {
      const auto meta = test::raw_meta(layout);
      state.publish(memory::make_block(id, meta, std::byte{0}, layout.block_bytes()));
    }
    const StageDistribution source2 = StageDistribution::initial(layout, 2);
    BlockGroupIterator it(layout, {2});
    // 本地 owner 路径(np=1):三块候选工作区整窗计一次(3*4*8=96B)。
    WindowScheduler scheduler2(1);
    const WindowSchedule window = scheduler2.schedule(1, 2);  // first_group=1 (owner fetches apply)
    CrossCardAliasPlan cross;
    cross.active = true;
    cross.group_xor = 1;
    cross.block_xor = it.blocks_per_group();
    cross.distribution = &source2;
    const std::uint64_t cap = layout.block_bytes();
    const auto fp_without = transient_footprints(it, window, source2, state, &state,
                                                 it.blocks_per_group(), cap, 0, nullptr, true);
    const auto fp_with = transient_footprints(it, window, source2, state, &state,
                                              it.blocks_per_group(), cap, 0, &cross, true);
    if (!(fp_with[0] > fp_without[0])) {
      std::fprintf(stderr,
                   "window-admission-probe: cross-card owner bytes not charged "
                   "(without=%llu with=%llu)\n",
                   static_cast<unsigned long long>(fp_without[0]),
                   static_cast<unsigned long long>(fp_with[0]));
      return 1;
    }
    const std::uint64_t tight_budget = fp_without[0];
    std::fprintf(stderr,
                 "window-admission cross-card footprints: without=[%llu,%llu] with=[%llu,%llu]\n",
                 static_cast<unsigned long long>(fp_without[0]),
                 static_cast<unsigned long long>(fp_without[1]),
                 static_cast<unsigned long long>(fp_with[0]),
                 static_cast<unsigned long long>(fp_with[1]));
    const AdmitResult without_cross =
        admit_window(it, 1, scheduler2, source2, state, options, it.blocks_per_group(),
                     cap, tight_budget, 0, 0, 0, false, 0, 0, nullptr, nullptr, &state, true);
    const AdmitResult with_cross =
        admit_window(it, 1, scheduler2, source2, state, options, it.blocks_per_group(),
                     cap, tight_budget, 0, 0, 0, false, 0, 0, nullptr, &cross, &state, true);
    std::fprintf(stderr, "window-admission cross-card: admitted without=%llu with=%llu\n",
                 static_cast<unsigned long long>(without_cross.window.group_count()),
                 static_cast<unsigned long long>(with_cross.window.group_count()));
    if (without_cross.window.group_count() == 0 || with_cross.window.group_count() != 0) {
      std::fprintf(stderr, "window-admission-probe: cross-card tight-budget admission mismatch\n");
      return 1;
    }
  }
  finalize_execution_session();
  return 0;
}
