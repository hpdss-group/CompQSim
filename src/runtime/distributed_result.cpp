// SimulationResult 实现(分布式;本文件位于 compqsim_dist)。
// 结果拥有最终编码状态的本 rank 分片,按需解码查询;查询为文档化集体
// 调用(各 rank 参数一致,SPMD 程序序保证配对)——
//   norm()/z_expectation():owned 块部分和 → Allreduce → 聚合一次;
//   amplitude(s)/probability():owner 解码本块 → 振幅 Bcast 全体取回
//     (位精确:不经求和算术,-0.0 等位模式与 np 无关;单块解码缓存,
//     顺序流式时每块只广播一次);
//   global_phase 恰乘一次(概率与 Z 期望不受相位影响,不走乘相位路径)。
// 查询与结果生命周期不得跨 finalize_execution_session(debug 断言)。
#include "compqsim/options.hpp"
#include "core/errors.hpp"
#include "compqsim/result.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/reload_block.hpp"
#include "build_config.hpp"
#include "communication/mpi_session.hpp"
#include "compression/envelope_format.hpp"
#include "compqsim/execution_session.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/distribution.hpp"
#include "core/fnv1a.hpp"
#include "runtime/runtime.hpp"
#include "state/compressed_state.hpp"
#include "state/orbit_alias_owner.hpp"
#include "runtime/orbit_alias_exchange.hpp"
#include "state/orbit_alias_table.hpp"

namespace compqsim {
namespace {

void require_session(const char* where) {
  if (!execution_session_active()) {
    throw_invalid(std::string(where) +
                  ": result query outside an active execution session (lifecycle must "
                  "not cross finalize_execution_session)");
  }
}

// 查询执行段失败(解码/取块归约/分配/HIP/MPI):
// 本 rank 诊断 + Abort。守卫类失败(参数/生命周期/契约)在进入执行段前
// 已普通抛出;正确调用下其他 rank 由 Abort 终止,不承诺可恢复。
[[noreturn]] void abort_execution(const char* where, const std::exception& e) {
  std::fprintf(stderr, "compqsim: unrecoverable query failure in %s: %s\n", where, e.what());
  std::fflush(stderr);
  communication::session_abort(42);
}

// 查询参数摘要(契约检查,正式构建不执行):
// digest = FNV-1a(查询类型标签, run_id, 参数)。区分 amplitude(0) 与
// probability(0),发现各 rank 查询不同次模拟的结果;Allreduce MIN==MAX
// 校验(集体调用序由 SPMD 程序序保证)。
using detail::Fnv1a;

// Query allocations use the same Host budget as persistent storage. A lease
// is installed before allocation so nested admissions (the lazily created
// query context) and concurrent external accounting see the peak, and it is
// released on scope exit even if decoding or the collective throws.
class HostQueryLease {
 public:
  HostQueryLease(std::string key, std::uint64_t bytes)
      : key_(std::move(key)), active_(bytes != 0) {
    if (active_) {
      memory::MemoryManager::instance().note_external_host_usage(key_, bytes);
    }
  }
  HostQueryLease(const HostQueryLease&) = delete;
  HostQueryLease& operator=(const HostQueryLease&) = delete;
  ~HostQueryLease() {
    if (active_) memory::MemoryManager::instance().note_external_host_usage(key_, 0);
  }

 private:
  std::string key_;
  bool active_ = false;
};

// 校验各 rank 的查询一致(类型/run_id/参数);不一致 = 不可恢复错误。
void verify_query_consistent(const char* tag, std::uint64_t run_id,
                             std::uint64_t args_state) {
  Fnv1a digest;
  for (const char c : std::string(tag)) digest.byte(static_cast<std::uint8_t>(c));
  digest.byte(0);
  digest.u64(run_id);
  digest.u64(args_state);
  const std::uint64_t local = digest.state;
  const std::uint64_t lo = communication::allreduce_min_u64(local);
  const std::uint64_t hi = communication::allreduce_max_u64(local);
  if (lo != hi) {
    throw_protocol(std::string(tag) +
                   ": query digest mismatch across ranks (queries must use identical "
                   "type, result identity and arguments)");
  }
}

// 解码单个块为稠密振幅(按块自身元数据分派;不依赖全局 Options)。
// 有损块经查询上下文设备解码(延迟创建,结果自有,绝不借用已销毁
// Runtime 的缓冲或流)。
std::vector<StateAmplitude> decode_block(const compression::CompressedBlock& block,
                                    const StateLayout& layout, const Options& options,
                                    std::unique_ptr<QueryContext>& query_context,
                                    const compression::OrbitAliasParams* alias = nullptr) {
  compression::validate_block_meta(block.meta);
  if (block.meta.codec == compression::kCodecZero) {
    return std::vector<StateAmplitude>(block.meta.amplitude_count, {0.0f, 0.0f});
  }
  if (block.meta.codec == compression::kCodecRaw && !alias) {
    std::vector<StateAmplitude> amps(block.meta.amplitude_count, StateAmplitude(0.0f, 0.0f));
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(block.meta.amplitude_count) * sizeof(StateAmplitude);
    if (block.payload.tier == MemoryTier::kDevice) {
      // 设备驻留 Raw 块:经查询上下文取回(恒等上传直达工作集)。
      if (!query_context) {
        query_context = create_query_context(options, layout);
      }
      query_context->upload_block_device(
          0, block.meta,
          memory::MemoryManager::instance().device_read(block.payload), bytes);
      query_context->read_workspace(reinterpret_cast<std::byte*>(amps.data()), bytes);
      query_context->synchronize();
      return amps;
    }
    std::memcpy(amps.data(), memory::block_payload_read(block), bytes);
    return amps;
  }
  if (!query_context) {
    query_context = create_query_context(options, layout);
  }
  submit_block_reload(*query_context, 0, block);
  if (alias) query_context->apply_orbit_alias(0,*alias);
  std::vector<StateAmplitude> amps(block.meta.amplitude_count, StateAmplitude(0.0f, 0.0f));
  query_context->read_workspace(reinterpret_cast<std::byte*>(amps.data()),
                                static_cast<std::uint64_t>(block.meta.amplitude_count) * sizeof(StateAmplitude));
  query_context->synchronize();
  return amps;
}

// A retained gain changes the represented FP32 state itself. Apply it once
// after every codec's decode, before promotion, phase or any observable. The
// unit-gain path preserves the original decoded bit patterns without arithmetic.
std::vector<StateAmplitude> decode_state_block(
    const compression::CompressedBlock& block, const CompressedState& state,
    const Options& options, std::unique_ptr<QueryContext>& query_context) {
  const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params);
  const auto& decoded = alias ? orbit_alias_owner(block,state) : block;
  auto amps = decode_block(decoded, state.layout(), options, query_context, alias);
  const float gain = state.reconstruction_gain();
  if (gain != 1.0f) {
    for (StateAmplitude& amp : amps) {
      amp = StateAmplitude(amp.real() * gain, amp.imag() * gain);
    }
  }
  return amps;
}

}  // namespace

struct SimulationResult::Impl {
  ~Impl() {
    memory::MemoryManager::instance().note_external_host_usage(cache_key(), 0);
    memory::MemoryManager::instance().note_external_host_usage(index_key(), 0);
    if (index_reservation_active_) {
      // Construction failed after the reservation but before settlement:
      // clear the reservation exactly once here (the success path clears
      // the flag at settlement, so this never double-clears).
      memory::MemoryManager::instance().note_external_host_usage(
          reservation_key("index"), 0);
    }
  }

  CompressedState state;
  StageDistribution distribution;  // 最终分布(空电路 = 初始轮转)
  double global_phase = 0.0;
  RunStats stats;
  Options options;  // 查询上下文延迟创建所需(device_id 已解析)
  std::uint64_t run_id = 0;
  std::unique_ptr<QueryContext> query_context;
  // 单块解码缓存:同块连续查询不重复解码/广播。缓存填充为集体操作,
  // 各 rank 顺序流式时调用序一致 —— 命中即全员命中(集体调用序保证)。
  BlockId cached_block = ~BlockId{0};
  std::vector<StateAmplitude> cache;
  std::vector<orbit_alias_table::Record> remote_aliases;
  // 只读索引(remote_aliases 填充完成后构建,查询期不变):alias->下标
  // 与 owner->下标序列(保持 remote_aliases 原序,z_expectation 逐
  // owner 累加次序亦不变)。此前逐块全表扫描为 O(B·A) 元数据匹配。
  std::unordered_map<BlockId, std::size_t> remote_alias_by_id;
  std::unordered_map<BlockId, std::vector<std::size_t>> remote_aliases_by_owner;
  const orbit_alias_table::Record* remote_alias(BlockId id) const {
    const auto found = remote_alias_by_id.find(id);
    return found == remote_alias_by_id.end() ? nullptr : &remote_aliases[found->second];
  }
  const std::vector<std::size_t>& remote_alias_positions(BlockId owner) const {
    static const std::vector<std::size_t> kEmpty;
    const auto found = remote_aliases_by_owner.find(owner);
    return found == remote_aliases_by_owner.end() ? kEmpty : found->second;
  }
  std::string cache_key() const { return "querycache:" + std::to_string(run_id); }
  std::string index_key() const { return "queryindex:" + std::to_string(run_id); }
  bool index_reservation_active_ = false;
  // 索引占用计账:远程记录向量容量 + 桶数组 + 条目 + 每 owner 序列向量
  // 容量(节点管理开销按条目粗略上界计入);空索引不计费。
  std::uint64_t index_host_bytes() const {
    if (remote_aliases.empty()) return 0;
    std::uint64_t bytes =
        remote_aliases.capacity() * sizeof(orbit_alias_table::Record) +
        (remote_alias_by_id.bucket_count() + remote_aliases_by_owner.bucket_count()) *
            sizeof(void*);
    bytes += remote_alias_by_id.size() * (sizeof(BlockId) + sizeof(std::size_t) + 32);
    for (const auto& [owner, positions] : remote_aliases_by_owner) {
      static_cast<void>(owner);
      bytes += sizeof(BlockId) + sizeof(std::vector<std::size_t>) + 32 +
               positions.capacity() * sizeof(std::size_t);
    }
    return bytes;
  }
  // Conservative upper bound for index_host_bytes() at `count` remote
  // records, used for the pre-build reservation: bucket arrays after
  // reserve(count) stay below 2*count+16 buckets in libstdc++, distinct
  // owners are at most count, and per-owner position capacities grow
  // geometrically (< 2x their sizes, plus slack).
  static std::uint64_t index_host_bytes_upper_bound(std::size_t count) {
    if (count == 0) return 0;
    const std::uint64_t n = count;
    const std::uint64_t buckets = 2 * n + 16;
    return n * sizeof(orbit_alias_table::Record) +
           2 * buckets * sizeof(void*) +
           n * (sizeof(BlockId) + sizeof(std::size_t) + 32) +
           n * (sizeof(BlockId) + sizeof(std::vector<std::size_t>) + 32) +
           (2 * n + 16) * sizeof(std::size_t);
  }
  void build_remote_index() {
    if (!remote_aliases.empty()) {
      remote_alias_by_id.reserve(remote_aliases.size());
      remote_aliases_by_owner.reserve(remote_aliases.size());
      for (std::size_t i = 0; i < remote_aliases.size(); ++i) {
        remote_alias_by_id.emplace(remote_aliases[i].alias, i);
        remote_aliases_by_owner[remote_aliases[i].owner].push_back(i);
      }
      memory::MemoryManager::instance().note_external_host_usage(index_key(),
                                                                 index_host_bytes());
    }
    if (index_reservation_active_) {
      // Settlement handover: the long-term index registration above and the
      // reservation release happen together; actual index bytes are by
      // construction within the reserved upper bound.
      memory::MemoryManager::instance().note_external_host_usage(
          reservation_key("index"), 0);
      index_reservation_active_ = false;
    }
  }
  // Queries are serial SPMD calls on one result: leases with the same tag never
  // overlap, so result identity + tag is a sufficient external-accounting key.
  // Concurrent or re-entrant queries would need an explicit concurrency
  // contract before reusing this scheme.
  std::string reservation_key(const char* tag) {
    return "queryreserve:" + std::to_string(run_id) + ":" + tag;
  }
  std::uint64_t block_host_bytes() const {
    return state.layout().block_amplitudes() * sizeof(StateAmplitude);
  }

  // 当前持有者(最终分布;Bcast root 与本地解码判定)。
  int holder_of(BlockId id) const { return distribution.holder(id); }

  // 完整性:持有数 == 分布期望(调用守卫;集合级一致由驱动的发布/撤销
  // 不变量与 Stage 末契约核对保证)。
  bool held_complete() const {
    return state.held_count() == distribution.held_count(state.shard_rank());
  }

  // 集体取块:owner 本地解码,振幅字节经 Bcast 全体取回 —— 位精确,
  // 不经求和算术(-0.0 等位模式与 np 无关)。缓存命中零通信;顺序流式
  // 时每块只广播一次。
  const std::vector<StateAmplitude>& block_amplitudes(BlockId id) {
    if (cached_block == id) {
      return cache;
    }
    const std::uint64_t needed = block_host_bytes();
    std::optional<HostQueryLease> reservation;
    if (const orbit_alias_table::Record* remote = remote_alias(id)) {
      const auto& layout = state.layout();
      // 预约峰值 = owner 临时块 + 缓存容量扩容部分(已有容量已由缓存账
      // 记账,不重复计;冷启动时 owner 与新缓存并存,共两块)。持有者直
      // 接接收解码返回值,不再预分配后替换的向量。
      const std::uint64_t cached_bytes = cache.capacity() * sizeof(StateAmplitude);
      const std::uint64_t cache_growth = cached_bytes < needed ? needed - cached_bytes : 0;
      reservation.emplace(reservation_key("cache"), needed + cache_growth);
      check_host_budget(options, 0, 0);
      const auto owner_holder = holder_of(remote->owner);
      std::vector<StateAmplitude> owner_amps;
      if (owner_holder == state.shard_rank()) {
        owner_amps = decode_block(state.read_held(remote->owner), layout, options,
                                  query_context);
      }
      communication::broadcast_amplitudes(owner_amps, owner_holder);
      cache.resize(static_cast<std::size_t>(layout.block_amplitudes()));
      const float gain = state.reconstruction_gain();
      for (std::uint64_t j = 0; j < layout.block_amplitudes(); ++j) {
        const std::uint64_t i = j ^ remote->local_xor;
        const auto rotated = orbit_alias_table::rotate_alias_value(
            owner_amps[i], (remote->owner << layout.block_qubits) | i,
            remote->parity, remote->phase);
        cache[j] = {rotated.real() * gain, rotated.imag() * gain};
      }
      // Every rank derived the identical cache from the broadcast owner
      // amplitudes; a second broadcast would only repeat the same bytes.
      cached_block = id;
      // 与普通分支共用缓存登记点:按实际 capacity 记账至结果销毁
      // (此前远端首次查询漏记,后续预算判定低估占用)。
      memory::MemoryManager::instance().note_external_host_usage(
          cache_key(), cache.capacity() * sizeof(StateAmplitude));
      return cache;
    }
    if (state.is_held(id)) {
      // The decoded vector coexists with the retained cache until the move
      // assignment releases the old storage; the old capacity is already
      // charged, so only the new vector is admitted.
      reservation.emplace(reservation_key("cache"), needed);
      check_host_budget(options, 0, 0);
      cache = decode_state_block(state.read_held(id), state, options, query_context);
    } else {
      // A broadcast reuses retained capacity; admit only a real growth and
      // reserve exactly so the resulting capacity is known.
      cache.clear();
      if (cache.capacity() * sizeof(StateAmplitude) < needed) {
        reservation.emplace(reservation_key("cache"), needed);
        check_host_budget(options, 0, 0);
        cache.reserve(needed / sizeof(StateAmplitude));
      }
    }
    communication::broadcast_amplitudes(cache, holder_of(id));
    cached_block = id;
    // Host 查询缓存进同一账本(单块振幅缓存,按实际 capacity 计账)。
    memory::MemoryManager::instance().note_external_host_usage(
        cache_key(), cache.capacity() * sizeof(StateAmplitude));
    return cache;
  }
};

SimulationResult::SimulationResult() = default;
SimulationResult::SimulationResult(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

SimulationResult::~SimulationResult() = default;
SimulationResult::SimulationResult(SimulationResult&&) noexcept = default;
SimulationResult& SimulationResult::operator=(SimulationResult&&) noexcept = default;

SimulationResult make_simulation_result(CompressedState&& state,
                                        StageDistribution final_distribution,
                                        double global_phase, const RunStats& stats,
                                        const Options& options, std::uint64_t run_id) {
  auto impl = std::make_unique<SimulationResult::Impl>();
  impl->state = std::move(state);
  impl->distribution = std::move(final_distribution);
  impl->global_phase = global_phase;
  impl->stats = stats;
  impl->options = options;
  impl->run_id = run_id;
  if (options.codec != compression::kCodecRaw) {
    const auto local = orbit_alias_table::records_of(impl->state);
    const auto all = impl->state.shard_size() > 1
        ? gather_orbit_alias_records(local) : local;
    std::size_t remote_count = 0;
    for (const auto& alias : all) {
      if (impl->distribution.holder(alias.alias) != impl->distribution.holder(alias.owner))
        ++remote_count;
    }
    // Reserve the construction peak before the long-term structures grow:
    // the local/all temporaries coexist with the remote vector and the
    // index maps until this scope exits. Settlement by actual capacity
    // happens in build_remote_index (same handover point); a budget
    // failure here throws invalid_argument into simulate()'s existing
    // execution-failure Abort boundary -- no new budget negotiation.
    const std::uint64_t reservation =
        (local.capacity() + all.capacity()) * sizeof(orbit_alias_table::Record) +
        SimulationResult::Impl::index_host_bytes_upper_bound(remote_count);
    if (reservation != 0) {
      memory::MemoryManager::instance().note_external_host_usage(
          impl->reservation_key("index"), reservation);
      impl->index_reservation_active_ = true;
      check_host_budget(options, 0, 0);
    }
    impl->remote_aliases.reserve(remote_count);
    for (const auto& alias : all) {
      if (impl->distribution.holder(alias.alias) != impl->distribution.holder(alias.owner))
        impl->remote_aliases.push_back(alias);
    }
  }
  impl->build_remote_index();
  return SimulationResult(std::move(impl));
}

std::size_t SimulationResult::num_qubits() const {
  return impl_ ? impl_->state.layout().num_qubits : 0;
}

std::complex<double> SimulationResult::amplitude(std::uint64_t index) {
  if (!impl_ || !impl_->held_complete()) {
    throw_invalid("amplitude: result has no complete state");
  }
  require_session("amplitude");
  if constexpr (kContractChecks) {
    Fnv1a args;
    args.u64(index);
    verify_query_consistent("amplitude", impl_->run_id, args.state);
  }
  const StateLayout& layout = impl_->state.layout();
  const std::uint64_t dim = std::uint64_t{1} << layout.num_qubits;
  if (index >= dim) {
    throw_invalid("amplitude: index " + std::to_string(index) + " out of range");
  }
  try {
    const std::vector<StateAmplitude>& amps = impl_->block_amplitudes(block_of(index, layout));
    const Amplitude amp = promote(amps[local_of(index, layout)]);
    // global_phase 恰乘一次(概率与 Z 期望不受影响,不走此路径)。
    return amp * std::polar(1.0, impl_->global_phase);
  } catch (const std::exception& e) {
    abort_execution("amplitude", e);
  }
}

std::vector<std::complex<double>> SimulationResult::amplitudes(
    const std::vector<std::uint64_t>& indices) {
  if (!impl_ || !impl_->held_complete()) {
    throw_invalid("amplitudes: result has no complete state");
  }
  require_session("amplitudes");
  if constexpr (kContractChecks) {
    Fnv1a args;
    args.u32(static_cast<std::uint32_t>(indices.size()));
    for (const std::uint64_t index : indices) {
      args.u64(index);
    }
    verify_query_consistent("amplitudes", impl_->run_id, args.state);
  }
  const StateLayout& layout = impl_->state.layout();
  const std::uint64_t dim = std::uint64_t{1} << layout.num_qubits;
  // 越界校验先于任何分配(守卫类,普通抛出);分组与输出向量的分配属执行段
  // —— 单 rank 失败走 Abort,其余 rank 不再进入取块归约等待(分组按 BlockId
  // 升序推进,保证各 rank 集体调用序一致)。
  for (const std::uint64_t index : indices) {
    if (index >= dim) {
      throw_invalid("amplitudes: index " + std::to_string(index) + " out of range");
    }
  }
  try {
    // The indices are already range-checked, so the block id is a plain shift.
    // Requests that already arrive in ascending block order need neither a
    // position array nor a sort; unordered requests use a counting pass when
    // one counter per block is no larger than the request, and only fall back
    // to sorting the position index when the block table is sparse.
    const std::uint32_t block_qubits = layout.block_qubits;
    const auto block_at = [&indices, block_qubits](std::size_t i) -> BlockId {
      return indices[i] >> block_qubits;
    };
    bool ordered = true;
    for (std::size_t i = 1; i < indices.size(); ++i) {
      if (block_at(i) < block_at(i - 1)) {
        ordered = false;
        break;
      }
    }
    const std::uint64_t block_count = layout.num_blocks();
    const bool counting = !ordered && block_count <= indices.size();
    // Query-owned heap, exactly: output vector plus (for unordered requests)
    // one position index; counting also owns one offset per block. The lease
    // admits this peak before any allocation, and each branch allocates only
    // these vectors.
    const std::uint64_t query_bytes =
        indices.size() * sizeof(std::complex<double>) +
        (ordered ? 0
                 : indices.size() * sizeof(std::size_t) +
                       (counting ? block_count * sizeof(std::size_t) : 0));
    HostQueryLease out_lease(impl_->reservation_key("amplitudes"), query_bytes);
    check_host_budget(impl_->options, 0, 0);
    std::vector<std::complex<double>> out(indices.size());
    const std::complex<double> phase = std::polar(1.0, impl_->global_phase);
    if (ordered) {
      std::size_t at = 0;
      while (at < indices.size()) {
        const BlockId block_id = block_at(at);
        std::size_t end = at + 1;
        while (end < indices.size() && block_at(end) == block_id) ++end;
        const std::vector<StateAmplitude>& amps = impl_->block_amplitudes(block_id);
        for (; at < end; ++at) {
          out[at] = promote(amps[local_of(indices[at], layout)]) * phase;
        }
      }
    } else if (counting) {
      std::vector<std::size_t> offsets(block_count, 0);
      for (std::size_t i = 0; i < indices.size(); ++i) ++offsets[block_at(i)];
      std::size_t running = 0;
      for (std::size_t block = 0; block < offsets.size(); ++block) {
        const std::size_t frequency = offsets[block];
        offsets[block] = running;
        running += frequency;
      }
      std::vector<std::size_t> order(indices.size());
      for (std::size_t i = 0; i < indices.size(); ++i) {
        order[offsets[block_at(i)]++] = i;
      }
      // After placement offsets[b] is the end of block b; its start is the end
      // of the previous block (zero for the first block).
      for (std::size_t block = 0; block < offsets.size(); ++block) {
        const std::size_t begin = block == 0 ? 0 : offsets[block - 1];
        const std::size_t end = offsets[block];
        if (begin == end) continue;
        const std::vector<StateAmplitude>& amps =
            impl_->block_amplitudes(static_cast<BlockId>(block));
        for (std::size_t at = begin; at < end; ++at) {
          const std::size_t pos = order[at];
          out[pos] = promote(amps[local_of(indices[pos], layout)]) * phase;
        }
      }
    } else {
      std::vector<std::size_t> order(indices.size());
      for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return block_at(a) < block_at(b);
      });
      std::size_t at = 0;
      while (at < order.size()) {
        const BlockId block_id = block_at(order[at]);
        std::size_t end = at + 1;
        while (end < order.size() && block_at(order[end]) == block_id) ++end;
        const std::vector<StateAmplitude>& amps = impl_->block_amplitudes(block_id);
        for (; at < end; ++at) {
          const std::size_t pos = order[at];
          out[pos] = promote(amps[local_of(indices[pos], layout)]) * phase;
        }
      }
    }
    return out;
  } catch (const std::exception& e) {
    abort_execution("amplitudes", e);
  }
}

double SimulationResult::probability(std::uint64_t index) {
  if (!impl_ || !impl_->held_complete()) {
    throw_invalid("probability: result has no complete state");
  }
  require_session("probability");
  if constexpr (kContractChecks) {
    Fnv1a args;
    args.u64(index);
    verify_query_consistent("probability", impl_->run_id, args.state);
  }
  const StateLayout& layout = impl_->state.layout();
  const std::uint64_t dim = std::uint64_t{1} << layout.num_qubits;
  if (index >= dim) {
    throw_invalid("probability: index " + std::to_string(index) + " out of range");
  }
  try {
    // 概率不受 global_phase 影响:直接取块(不经相位乘法路径)。
    const std::vector<StateAmplitude>& amps = impl_->block_amplitudes(block_of(index, layout));
    return std::norm(promote(amps[local_of(index, layout)]));
  } catch (const std::exception& e) {
    abort_execution("probability", e);
  }
}

double SimulationResult::norm() {
  if (!impl_ || !impl_->held_complete()) {
    throw_invalid("norm: result has no complete state");
  }
  require_session("norm");
  if constexpr (kContractChecks) {
    Fnv1a args;  // 无参数:digest 仍覆盖类型与结果身份
    verify_query_consistent("norm", impl_->run_id, args.state);
  }
  try {
    // 流式:只遍历本 rank 当前持有的块(每块全局恰被一个持有者归约 ——
    // 发布/撤销不变量保证;不经单块缓存)。空分片和 Zero 快速路径不解码,
    // 因此不预约稠密缓冲;首个确需解码的块才取得一个可复用租约。
    std::optional<HostQueryLease> scratch;
    double partial = 0.0;
    impl_->state.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
      if (impl_->remote_alias(id)) return;  // The owner holder accounts for it below.
      if (block.meta.codec == compression::kCodecZero) {
        compression::validate_block_meta(block.meta);
        return;
      }
      if (!scratch) {
        scratch.emplace(impl_->reservation_key("norm"), impl_->block_host_bytes());
        check_host_budget(impl_->options, 0, 0);
      }
      double block_norm = 0.0;
      for (const Amplitude amp : decode_state_block(block, impl_->state, impl_->options,
                                                   impl_->query_context)) {
        block_norm += std::norm(amp);
      }
      // A remote alias has the same norm as its owner under the unitary orbit
      // transform, so the owner holder adds one copy per referencing alias.
      partial += block_norm * (1.0 + double(impl_->remote_alias_positions(id).size()));
    });
    // 先全局汇总平方模,再开方一次(不汇总各 rank 已开根值)。
    return std::sqrt(communication::allreduce_sum_f64(partial));
  } catch (const std::exception& e) {
    abort_execution("norm", e);
  }
}

double SimulationResult::z_expectation(const std::vector<std::uint32_t>& qubits) {
  if (!impl_ || !impl_->held_complete()) {
    throw_invalid("z_expectation: result has no complete state");
  }
  require_session("z_expectation");
  const StateLayout& layout = impl_->state.layout();
  const std::uint32_t b = layout.block_qubits;
  // 契约 digest 必须在本地参数校验之前(与 amplitude 等查询一致):各 rank
  // 参数不一致时全体先在集体校验处协同失败,否则某 rank 本地抛出、其余
  // rank 阻塞在 Allreduce 上。
  if constexpr (kContractChecks) {
    Fnv1a args;
    args.u32(static_cast<std::uint32_t>(qubits.size()));
    for (const std::uint32_t q : qubits) {
      args.u32(q);
    }
    verify_query_consistent("z_expectation", impl_->run_id, args.state);
  }
  std::uint64_t mask = 0;
  for (const std::uint32_t q : qubits) {
    if (static_cast<std::size_t>(q) >= layout.num_qubits) {
      throw_invalid("z_expectation: qubit " + std::to_string(q) + " out of range");
    }
    if (mask & (std::uint64_t{1} << q)) {
      throw_invalid("z_expectation: qubits must be distinct");
    }
    mask |= std::uint64_t{1} << q;
  }
  const std::uint64_t low_mask = mask & ((std::uint64_t{1} << b) - 1);

  try {
    std::optional<HostQueryLease> scratch;
    double partial = 0.0;
    // 流式:只遍历本 rank 当前持有的块(每块全局恰一次)。块内低位变化、
    // 高位恒定:块基址贡献固定符号因子(mask & base 天然只剩高位)。
    impl_->state.for_each_held([&](BlockId id, const compression::CompressedBlock& blk) {
      if (impl_->remote_alias(id)) return;  // The owner holder accounts for it below.
      if (blk.meta.codec == compression::kCodecZero) {
        compression::validate_block_meta(blk.meta);
        return;
      }
      if (!scratch) {
        scratch.emplace(impl_->reservation_key("z_expectation"), impl_->block_host_bytes());
        check_host_budget(impl_->options, 0, 0);
      }
      const std::uint64_t base = id << b;
      const bool high_parity_odd = __builtin_parityll(mask & base) != 0;
      const double block_sign = high_parity_odd ? -1.0 : 1.0;
      const std::vector<StateAmplitude> amps =
          decode_state_block(blk, impl_->state, impl_->options, impl_->query_context);
      for (std::uint64_t j = 0; j < amps.size(); ++j) {
        const double factor =
            block_sign * ((__builtin_parityll(low_mask & j) != 0) ? -1.0 : 1.0);
        partial += factor * std::norm(promote(amps[j]));
      }
      // Remote aliases owned by this block preserve each amplitude magnitude;
      // only the local index and block-sign factors change. 索引按原序
      // 给出该 owner 的别名下标,累加次序与此前全表过滤一致。
      for (const std::size_t position : impl_->remote_alias_positions(id)) {
        const orbit_alias_table::Record& alias = impl_->remote_aliases[position];
        for (std::uint64_t i = 0; i < amps.size(); ++i) {
          const std::uint64_t j = i ^ alias.local_xor;
          const std::uint64_t alias_index = (alias.alias << b) | j;
          const double factor =
              (__builtin_parityll(mask & alias_index) != 0) ? -1.0 : 1.0;
          partial += factor * std::norm(promote(amps[i]));
        }
      }
    });
    return communication::allreduce_sum_f64(partial);
  } catch (const std::exception& e) {
    abort_execution("z_expectation", e);
  }
}

const RunStats& SimulationResult::stats() const {
  if (!impl_) throw_invalid("stats: result has no complete state");
  return impl_->stats;
}

StorageSummary SimulationResult::storage_summary() const {
  if (!impl_ || !impl_->held_complete()) {
    throw_invalid("storage_summary: result has no complete state");
  }
  require_session("storage_summary");
  if constexpr (kContractChecks) {
    Fnv1a args;
    verify_query_consistent("storage_summary", impl_->run_id, args.state);
  }
  const StateLayout& layout = impl_->state.layout();
  const auto max = std::numeric_limits<std::uint64_t>::max();
  // Include the largest codec envelope (alias parameters are the widest).
  // Establish a global bound before the sum so even the collective cannot wrap
  // uint64.
  constexpr auto max_header = compression::kEnvelopePrefixSize +
      compression::kOrbitAliasParamsBytes;
  if (layout.block_bytes() > max - max_header ||
      layout.num_blocks() > max / (layout.block_bytes() + max_header)) {
    throw_invalid("storage_summary: state byte count exceeds uint64 range");
  }
  try {
    std::uint64_t counts[10]{};
    const auto add = [max](std::uint64_t& dst, std::uint64_t value) {
      if (value > max - dst) throw std::overflow_error("storage summary overflow");
      dst += value;
    };
    impl_->state.for_each_held([&](BlockId, const compression::CompressedBlock& block) {
      const auto& meta = block.meta;
      compression::validate_block_meta(meta);
      if (meta.amplitude_count != layout.block_amplitudes()) {
        throw_invalid("storage_summary: block geometry differs from result layout");
      }
      add(counts[0], std::uint64_t(meta.amplitude_count) * sizeof(StateAmplitude));
      add(counts[1], meta.payload_len);
      add(counts[2], compression::envelope_header_size(meta) + std::uint64_t(meta.payload_len));
      add(counts[3], 1);
      if (meta.codec == compression::kCodecRaw) add(counts[4], 1);
      else if (meta.codec == compression::kCodecZero) add(counts[5], 1);
      else if (meta.codec == compression::kCodecNative) add(counts[6], 1);
      else if (meta.codec == compression::kCodecTemplate) add(counts[7], 1);
      else if (compression::is_real_projection_codec(meta.codec)) add(counts[8], 1);
      else if (meta.codec == compression::kCodecOrbitAlias) add(counts[9], 1);
      else throw_invalid("storage_summary: unknown block codec");
    });
    communication::allreduce_sum_u64_span(counts, 10);
    if (counts[3] != layout.num_blocks() ||
        counts[0] != layout.num_blocks() * layout.block_bytes()) {
      throw_protocol("storage_summary: incomplete global state");
    }
    // Global reconstruction metadata is counted once after the block sum,
    // even though all ranks retain the same scalar. This describes the logical
    // complete-state representation; there is no whole-state export format.
    const auto metadata_bytes = impl_->state.state_metadata_bytes();
    add(counts[2], metadata_bytes);
    return {counts[0], counts[1], counts[2], counts[3], counts[4],
            counts[5], counts[6], counts[7], counts[8], counts[9],
            metadata_bytes, impl_->state.reconstruction_gain()};
  } catch (const std::exception& e) {
    abort_execution("storage_summary", e);
  }
}

}  // namespace compqsim
