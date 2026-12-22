// Query-budget boundary regression drivers. Each mode exercises an allocation
// path whose peak must be modeled exactly: the pre-fix code both over-reserved
// (aborting although the real peak fit) and under-counted (returning while the
// real peak exceeded the budget).
//
//   batch            (np=1): interleaved, ordered and sparse grouping fit 1 MiB
//   batch-over-budget(np=1): the unaccounted grouping vector used to let this
//                            query return beyond the budget; it must abort in
//                            the amplitudes execution section
//   cache-reuse      (np=2): non-holder broadcast reuses retained capacity
//   empty-rank       (np=2): a rank with no local block does not reserve dense
//                            scratch for norm()/z_expectation()
//   alias-index      (np=1/2): remote-alias index settles by actual capacity
//                            (record vector included), two results coexist and
//                            die in reverse order, remote amplitude resolves
//   alias-index-over-budget (np=2): the pre-build reservation must reject
//                            under a full budget and leave no accounting behind
//
// Success modes return 0 only when every query returns the expected value.
#include <cmath>
#include <deque>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include "backend/execution_context.hpp"
#include "runtime/device_binding.hpp"
#include "communication/mpi_session.hpp"
#include "runtime/transport_setup.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"
#include "support/fault_transport.hpp"
#include "runtime/result_parts.hpp"
#include "communication/rccl_exchange.hpp"
#include "runtime/memory_payload_port.hpp"
using compqsim::detail::SimulationResultParts;
using compqsim::detail::make_simulation_result;
#include "state/orbit_alias_table.hpp"
#include "runtime/runtime.hpp"

using namespace compqsim;

namespace {

using compqsim::test::raw_meta;

void publish_raw(CompressedState& state, BlockId id, const StateLayout& layout,
                 std::uint64_t first_amplitude) {
  auto block = memory::make_block(id, raw_meta(layout), std::byte{0}, layout.block_bytes());
  auto* values = reinterpret_cast<StateAmplitude*>(
      memory::MemoryManager::instance().host_write(block.payload, layout.block_bytes()));
  if (first_amplitude < layout.block_amplitudes()) {
    values[first_amplitude] = StateAmplitude(1.0f, 0.0f);
  }
  state.publish(std::move(block));
}

int resolved_device(const ExecutionSessionInfo& info) {
  const int visible = available_device_count();
  return visible > 0 ? resolve_device_id(-1, visible, info.local_rank) : -1;
}

int run_batch(const ExecutionSessionInfo& info) {
  if (info.size != 1) return 2;
  const StateLayout layout(11, 8);  // 8 Raw blocks of 256 amplitudes
  Options options;
  options.codec = "raw";
  options.host_memory_budget_mb = 1;
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    publish_raw(state, id, layout, id == 0 ? 0 : layout.block_amplitudes());
  }
  auto result = make_simulation_result(SimulationResultParts{
      std::move(state), StageDistribution::initial(layout, info.size), 0.0, RunStats{},
      options, run_id});
  check_host_budget(options, 0, 0);

  // Cover every block with duplicates and a deterministic non-sorted order.
  std::vector<std::uint64_t> indices(40000);
  for (std::size_t i = 0; i < indices.size(); ++i) {
    indices[i] = ((i % layout.num_blocks()) << layout.block_qubits) |
                 ((i * 37) % layout.block_amplitudes());
  }
  const std::vector<std::complex<double>> values = result.amplitudes(indices);
  if (values.size() != indices.size()) return 3;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const bool hits_origin = indices[i] == 0;
    const double expected = hits_origin ? 1.0 : 0.0;
    if (std::abs(values[i] - expected) > 1e-6) {
      std::fprintf(stderr, "[rank %d] batch index %zu (%llu) = %g, expected %g\n",
                   info.rank, i, static_cast<unsigned long long>(indices[i]),
                   values[i].real(), expected);
      return 4;
    }
  }
  // Ordered request: one index per block in ascending block order, so the
  // query skips the position array entirely.
  std::vector<std::uint64_t> ordered;
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    ordered.push_back((id << layout.block_qubits) |
                      ((id * 7) % layout.block_amplitudes()));
  }
  const auto ordered_values = result.amplitudes(ordered);
  for (std::size_t i = 0; i < ordered_values.size(); ++i) {
    const double expected = i == 0 ? 1.0 : 0.0;
    if (std::abs(ordered_values[i] - expected) > 1e-6) {
      std::fprintf(stderr, "[rank %d] ordered index %zu = %g, expected %g\n",
                   info.rank, i, ordered_values[i].real(), expected);
      return 5;
    }
  }
  // Descending blocks with fewer requests than blocks: too sparse for the
  // per-block counter table, so this exercises the sorted-position fallback.
  const std::vector<std::uint64_t> sparse = {
      (layout.num_blocks() - 1) << layout.block_qubits, 0};
  const auto sparse_values = result.amplitudes(sparse);
  if (std::abs(sparse_values[0]) > 1e-6 || std::abs(sparse_values[1] - 1.0) > 1e-6) {
    std::fprintf(stderr, "[rank %d] sparse = %g,%g expected 0,1\n", info.rank,
                 sparse_values[0].real(), sparse_values[1].real());
    return 6;
  }
  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-SUCCESS mode=batch returned=%zu\n",
               info.rank, values.size());
  return 0;
}

int run_batch_over_budget(const ExecutionSessionInfo& info) {
  if (info.size != 1) return 2;
  const StateLayout layout(11, 8);
  Options options;
  options.codec = "raw";
  options.host_memory_budget_mb = 1;
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    publish_raw(state, id, layout, id == 0 ? 0 : layout.block_amplitudes());
  }
  auto result = make_simulation_result(SimulationResultParts{
      std::move(state), StageDistribution::initial(layout, info.size), 0.0, RunStats{},
      options, run_id});
  check_host_budget(options, 0, 0);

  // 44,000 requests need 1,056,000 bytes for output + positions alone; the
  // pre-fix lease admitted only the 704,000-byte output and silently grew the
  // unaccounted position vector past the 1 MiB budget.
  std::vector<std::uint64_t> indices(44000);
  for (std::size_t i = 0; i < indices.size(); ++i) {
    indices[i] = ((i % layout.num_blocks()) << layout.block_qubits) |
                 ((i * 37) % layout.block_amplitudes());
  }
  static_cast<void>(result.amplitudes(indices));
  std::fprintf(stderr, "[rank %d] BATCH-OVER-BUDGET query unexpectedly returned\n",
               info.rank);
  return 1;
}

int run_cache_reuse(const ExecutionSessionInfo& info) {
  if (info.size != 2) return 2;
  auto& manager = memory::MemoryManager::instance();
  std::vector<std::byte> other_result;
  if (info.rank == 0) {
    other_result.resize(1536 << 10);
    manager.note_external_host_usage("probe:other-result", other_result.capacity());
  }
  const StateLayout layout(18, 17);  // two 1 MiB blocks
  Options options;
  options.codec = "raw";
  // RCCL 查询 staging 另计 pinned 分片(≤1MiB 块分片):峰值 = 状态 1MiB +
  // other-result 1.5MiB + 缓存 1MiB + staging 1MiB = 4.5MiB;预算 5MiB 仍可
  // 区分"非复用多留整块"(5.5MiB 超限)的旧缺陷。
  options.host_memory_budget_mb = 5;
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);
  publish_raw(state, info.rank, layout,
              info.rank == 0 ? 0 : layout.block_amplitudes());
  auto result = make_simulation_result(SimulationResultParts{
      std::move(state), StageDistribution::initial(layout, info.size), 0.0, RunStats{},
      options, run_id, resolved_device(info)});
  check_host_budget(options, 0, 0);

  const Amplitude first = result.amplitude(0);
  if (first != Amplitude(1.0, 0.0)) {
    std::fprintf(stderr, "[rank %d] cache-reuse first=%g\n", info.rank, first.real());
    return 3;
  }
  // Block 1 is held by rank 1; rank 0 only needs the retained broadcast
  // capacity. The pre-fix path reserved a full new block on rank 0.
  const Amplitude second = result.amplitude(layout.block_amplitudes());
  if (std::abs(second.real()) > 1e-6 || std::abs(second.imag()) > 1e-6) {
    std::fprintf(stderr, "[rank %d] cache-reuse second=%g,%g\n", info.rank,
                 second.real(), second.imag());
    return 4;
  }
  manager.note_external_host_usage("probe:other-result", 0);
  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-SUCCESS mode=cache-reuse\n", info.rank);
  return 0;
}

int run_empty_rank(const ExecutionSessionInfo& info) {
  if (info.size != 2) return 2;
  const StateLayout layout(19, 19);  // one 4 MiB block on rank 0
  Options options;
  options.codec = "raw";
  // Different local budgets: rank 0 must decode the block, rank 1 has no block.
  options.host_memory_budget_mb = info.rank == 0 ? 16 : 1;
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);
  if (info.rank == 0) publish_raw(state, 0, layout, 0);
  auto result = make_simulation_result(SimulationResultParts{
      std::move(state), StageDistribution::initial(layout, info.size), 0.0, RunStats{},
      options, run_id, resolved_device(info)});
  check_host_budget(options, 0, 0);

  const double norm = result.norm();
  if (std::abs(norm - 1.0) > 1e-5) {
    std::fprintf(stderr, "[rank %d] empty-rank norm=%g\n", info.rank, norm);
    return 3;
  }
  // Same lazy admission covers z_expectation: both ranks must traverse without
  // reserving a dense block when the local shard is empty.
  const double z = result.z_expectation({0});
  if (std::abs(z - 1.0) > 1e-5) {
    std::fprintf(stderr, "[rank %d] empty-rank z=%g\n", info.rank, z);
    return 4;
  }
  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-SUCCESS mode=empty-rank norm=%g z=%g\n",
               info.rank, norm, z);
  return 0;
}

int run_staging_pollution(const ExecutionSessionInfo& info) {
  if (info.size != 2) return 2;
  const StateLayout layout(18, 17);  // two 1MiB blocks (2MiB amplitudes)
  const int dev = resolved_device(info);
  if (dev < 0) return 2;
  auto& manager = memory::MemoryManager::instance();
  // 无预算大 Host 块交换在会话 transport 留下闲置 pinned staging。
  {
    compqsim::runtime::SessionTransportRequest req;
    req.device_id = dev;
    compqsim::runtime::ensure_session_transport(req);
    auto* transport = communication::detail::session_bulk_slot().transport.get();
    if (transport == nullptr) return 3;
    static compqsim::runtime::MemoryPayloadPort port;
    compqsim::communication::RcclExchangeConfig ecfg;
    ecfg.device_id = dev;
    compqsim::communication::RcclBlockExchange exchange(transport, &port, ecfg);
    std::deque<compression::CompressedBlock> storage;
    const std::uint32_t len = std::uint32_t{4} << 20;
    storage.push_back(memory::make_block(900 + info.rank, raw_meta(len / 8, len), std::byte{0xAB}, len));
    compqsim::communication::OutboundBlocks out;
    out.dst = (info.rank + 1) % info.size;
    out.blocks = {&storage.back()};
    auto received = exchange.begin({out}).complete();
    if (received.size() != 1 || received[0].meta.payload_len != len) return 4;
    // 源/落点句柄随作用域结束脱离使用者但仍由池租约计入 occupied(+8MiB),
    // 下方预算按 staging+状态+该占用+scratch 的真实峰值推导。
  }
  manager.reclaim_idle(false);
  const auto* transport = communication::detail::session_bulk_slot().transport.get();
  const std::uint64_t staging = transport != nullptr ? transport->staging_in_use() : 0;
  if (staging < (std::uint64_t{4} << 20)) {
    std::fprintf(stderr, "[rank %d] staging-pollution setup: idle staging=%llu\n", info.rank,
                 (unsigned long long)staging);
    return 5;
  }
  // 紧预算结果 A:入口 occupied ≈ 状态1MiB+staging 未超限,但 norm 的 2MiB
  // 解码 scratch 预约后超限——须在预约安装后释放闲置 staging,而非入口检查。
  Options options;
  options.codec = "raw";
  options.host_memory_budget_mb = (staging >> 20) + 2;
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);
  publish_raw(state, info.rank, layout, info.rank == 0 ? 0 : layout.block_amplitudes());
  auto result_a = make_simulation_result(SimulationResultParts{
      std::move(state), StageDistribution::initial(layout, info.size), 0.0, RunStats{},
      options, run_id, dev});
  const double norm = result_a.norm();
  if (std::abs(norm - 1.0) > 1e-5) {
    std::fprintf(stderr, "[rank %d] staging-pollution norm=%g\n", info.rank, norm);
    return 6;
  }
  if (result_a.amplitude(0) != Amplitude(1.0, 0.0)) return 7;
  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-SUCCESS mode=staging-pollution\n", info.rank);
  return 0;
}

// Cache pollution regression: query block A (cached), fetch block B fails
// collectively in staging preparation (UniformConfigError), then re-query
// block A. The failed fetch mutates `cache` in place on every rank
// (holder overwrites, non-holder clears) before the broadcast; without
// invalidating cached_block first, the re-query hits the dirty cache and
// silently returns block B / zeros. Fault injection makes the failure
// deterministic on all ranks at once.
int run_cache_pollution(const ExecutionSessionInfo& info) {
  if (info.size != 2) return 2;
  const int dev = resolved_device(info);
  if (dev < 0) return 2;
  compqsim::runtime::SessionTransportRequest req;
  req.device_id = dev;
  compqsim::runtime::ensure_session_transport(req);
  auto& slot = communication::detail::session_bulk_slot();
  if (!slot.transport) return 3;
  const int world = slot.world_size;
  const int slot_dev = slot.device_id;
  const std::uint64_t phys = slot.physical_hash;
  const std::uint64_t tile = slot.tile_bytes;
  auto* raw = slot.transport.release();  // leaked into the wrapper below (test seam)
  auto wrapper = std::make_unique<compqsim::test::FaultTransport>(raw);
  auto* fault = wrapper.get();
  slot.install(std::move(wrapper), world, slot_dev, phys, tile, [dev] {
    memory::MemoryManager::instance().note_external_device_usage(dev, "rccl:transport", 0);
  });
  const StateLayout layout(18, 17);  // two 1MiB blocks
  Options options;
  options.codec = "raw";
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);
  publish_raw(state, info.rank, layout, info.rank == 0 ? 0 : layout.block_amplitudes());
  auto result = make_simulation_result(SimulationResultParts{
      std::move(state), StageDistribution::initial(layout, info.size), 0.0, RunStats{},
      options, run_id, dev});
  if (result.amplitude(0) != Amplitude(1.0, 0.0)) return 4;  // caches block 0
  fault->fail_staging_alloc = true;
  bool threw = false;
  try {
    (void)result.amplitude(std::uint64_t{1} << 17);  // block 1 fetch must fail
  } catch (const UniformConfigError&) {
    threw = true;
  }
  fault->fail_staging_alloc = false;
  if (!threw) return 5;
  if (result.amplitude(0) != Amplitude(1.0, 0.0)) return 6;  // dirty-cache hit would fail here
  if (result.amplitude(std::uint64_t{1} << 17) != Amplitude(0.0, 0.0)) return 7;
  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-SUCCESS mode=cache-pollution\n", info.rank);
  return 0;
}

SimulationResult make_alias_result(const ExecutionSessionInfo& info) {
  const StateLayout layout(5, 2);  // 8 blocks, 4 amplitudes each
  Options options;
  options.codec = "native";
  options.host_memory_budget_mb = 1;
  const std::uint64_t run_id = communication::allocate_run_id();
  CompressedState state(layout, info.rank, info.size, run_id);
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    if (static_cast<int>(id % static_cast<BlockId>(info.size)) != info.rank) continue;
    if (id == 0 || (info.size == 2 && id == 1)) {
      publish_raw(state, id, layout, 0);  // owner block, amplitude 0 = 1
      continue;
    }
    compression::CompressedBlock block;
    block.id = id;
    block.meta.representation = compqsim::compression::Representation::kAlias;
    block.meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
    block.meta.payload_len = 0;
    const BlockId owner = info.size == 2 ? static_cast<BlockId>(id % 2 == 0 ? 1 : 0) : 0;
    block.meta.params = compression::OrbitAliasParams{owner, 0, 0, 0};
    state.publish(std::move(block));
  }
  return make_simulation_result(SimulationResultParts{std::move(state),
                                StageDistribution::initial(layout, info.size), 0.0,
                                RunStats{}, options, run_id, resolved_device(info)});
}

int run_alias_index(const ExecutionSessionInfo& info) {
  if (info.size != 1 && info.size != 2) return 2;
  auto& manager = memory::MemoryManager::instance();
  const std::uint64_t baseline = manager.external_host_bytes();
  std::uint64_t index_bytes = 0;
  {
    auto result = make_alias_result(info);
    index_bytes = manager.external_host_bytes() - baseline;
    if (info.size == 2) {
      // Three remote records per rank (3 aliases referencing this rank's
      // local owner: owner 0 on rank 0, owner 1 on rank 1). Lower bound
      // from the per-owner accounting formula: record capacities + owner
      // bucket array (>= count buckets) + the single-owner position vector.
      constexpr std::uint64_t count = 3;
      const std::uint64_t minimum =
          count * sizeof(orbit_alias_table::Record) + count * sizeof(void*) +
          (sizeof(BlockId) + sizeof(std::vector<std::size_t>) + 32) +
          count * sizeof(std::size_t);
      if (index_bytes < minimum) {
        std::fprintf(stderr, "[rank %d] alias-index bytes %llu < minimum %llu\n", info.rank,
                     static_cast<unsigned long long>(index_bytes),
                     static_cast<unsigned long long>(minimum));
        return 3;
      }
      // Remote alias block 2 resolves through owner block 1 (amp 0 = 1).
      const Amplitude amp = result.amplitude(2 * 4);
      if (std::abs(amp.real() - 1.0) > 1e-6 || std::abs(amp.imag()) > 1e-6) {
        std::fprintf(stderr, "[rank %d] alias-index amp=%g+%g\n", info.rank, amp.real(), amp.imag());
        return 4;
      }
    } else if (index_bytes != 0) {
      std::fprintf(stderr, "[rank %d] single-rank index bytes %llu != 0\n", info.rank,
                   static_cast<unsigned long long>(index_bytes));
      return 3;
    }
  }
  // 结果所有 vs 会话所有:结果销毁后索引与查询缓存必须归零,但查询触发的
  // session transport staging 仍由会话持有并须准确计入账本(审阅 P2-3)。
  const auto* session_transport =
      info.size > 1 ? communication::detail::session_bulk_slot().transport.get() : nullptr;
  const std::uint64_t session_staging =
      session_transport != nullptr ? session_transport->staging_in_use() : 0;
  const std::uint64_t session_bytes = manager.external_host_bytes();
  if (session_bytes != baseline + session_staging) {
    std::fprintf(stderr,
                 "[rank %d] alias-index after destruction external=%llu expected=%llu "
                 "(staging=%llu)\n",
                 info.rank, static_cast<unsigned long long>(session_bytes),
                 static_cast<unsigned long long>(baseline + session_staging),
                 static_cast<unsigned long long>(session_staging));
    return 5;
  }
  // Two results alive at once, destroyed in reverse order: each settlement
  // is registered (and cleared) exactly once per result.
  {
    auto first = make_alias_result(info);
    const std::uint64_t one = manager.external_host_bytes() - session_bytes;
    if (one != index_bytes) return 6;
    {
      auto second = make_alias_result(info);
      if (manager.external_host_bytes() != session_bytes + 2 * one) return 7;
    }
    if (manager.external_host_bytes() != session_bytes + one) return 8;
  }
  if (manager.external_host_bytes() != session_bytes) return 9;
  // 会话释放后账本回到基线(仅 R>1:本会话曾安装查询 transport)。
  if (info.size > 1 && session_transport != nullptr) {
    compqsim::runtime::release_session_transport();
    if (manager.external_host_bytes() != baseline) return 10;
  }
  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-SUCCESS mode=alias-index bytes=%llu\n",
               info.rank, static_cast<unsigned long long>(index_bytes));
  return 0;
}

int run_alias_index_over_budget(const ExecutionSessionInfo& info) {
  if (info.size != 2) return 2;
  auto& manager = memory::MemoryManager::instance();
  constexpr std::uint64_t pad = std::uint64_t{1} << 20;
  manager.note_external_host_usage("probe:alias-pad", pad);
  bool rejected = false;
  try {
    auto result = make_alias_result(info);
    static_cast<void>(result);
  } catch (const std::invalid_argument& e) {
    rejected = std::string(e.what()).find("host memory budget exceeded") != std::string::npos;
  }
  const std::uint64_t remaining = manager.external_host_bytes();
  const bool sets_empty = manager.sets_empty();
  manager.note_external_host_usage("probe:alias-pad", 0);
  if (!rejected) return 3;
  if (remaining != pad) return 4;  // reservation cleared on the failure path
  if (!sets_empty) return 5;       // failed construction destroyed its state set
  std::fprintf(stderr, "[rank %d] QUERY-BUDGET-SUCCESS mode=alias-index-over-budget\n", info.rank);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const ExecutionSessionInfo info = initialize_execution_session(argc_ref, argv_ref);
  const std::string mode = argc > 1 ? argv[1] : "";
  int rc = 2;
  if (mode == "batch") {
    rc = run_batch(info);
  } else if (mode == "batch-over-budget") {
    rc = run_batch_over_budget(info);
  } else if (mode == "cache-reuse") {
    rc = run_cache_reuse(info);
  } else if (mode == "empty-rank") {
    rc = run_empty_rank(info);
  } else if (mode == "staging-pollution") {
    rc = run_staging_pollution(info);
  } else if (mode == "cache-pollution") {
    rc = run_cache_pollution(info);
  } else if (mode == "alias-index") {
    rc = run_alias_index(info);
  } else if (mode == "alias-index-over-budget") {
    rc = run_alias_index_over_budget(info);
  } else {
    std::fprintf(stderr,
                 "usage: %s <batch|batch-over-budget|cache-reuse|empty-rank|alias-index|"
                 "alias-index-over-budget|staging-pollution|cache-pollution>\n",
                 argv[0]);
  }
  finalize_execution_session();
  return rc;
}
