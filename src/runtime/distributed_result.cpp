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
#include <functional>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/query_context.hpp"
#include "backend/reload_block.hpp"
#include "build_config.hpp"
#include "communication/mpi_session.hpp"
#include "compression/envelope_format.hpp"
#include "compqsim/execution_session.hpp"
#include "core/layout.hpp"
#include "memory/host_lease.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/distribution.hpp"
#include "core/fnv1a.hpp"
#include "runtime/runtime.hpp"
#include "state/compressed_state.hpp"
#include "state/orbit_alias_owner.hpp"
#include "runtime/orbit_alias_exchange.hpp"
#include "runtime/result_parts.hpp"
#include "runtime/transport_setup.hpp"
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

template <typename Fn>
auto run_collective_query(const char* where, Fn&& fn) -> decltype(fn()) {
  try {
    return fn();
  } catch (const UniformConfigError&) {
    throw;
  } catch (const std::exception& e) {
    abort_execution(where, e);
  }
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

// Decode at block granularity but transfer only the requested AoS range.
// Apply an alias on the device before slicing: XOR need not preserve order.
std::vector<StateAmplitude> decode_block(
    const compression::CompressedBlock& block, const StateLayout& layout, const Options& options,
    std::unique_ptr<QueryContext>& query_context,
    const compression::OrbitAliasParams* alias = nullptr,
    std::uint64_t first = 0, std::uint64_t count = 0) {
  compression::validate_block_meta(block.meta);
  if (!count) count = block.meta.amplitude_count;
  if (first > block.meta.amplitude_count || count > block.meta.amplitude_count - first)
    throw_invalid("query range exceeds block");
  std::vector<StateAmplitude> amps(count);
  const auto bytes = count * sizeof(StateAmplitude);
  if (block.meta.representation == compqsim::compression::Representation::kZero) return amps;
  if (block.meta.representation == compqsim::compression::Representation::kRaw && !alias &&
      block.payload.tier != MemoryTier::kDevice) {
    std::memcpy(amps.data(), memory::block_payload_read(block) + first * sizeof(StateAmplitude), bytes);
    return amps;
  }
  if (!query_context) query_context = create_query_context(options, layout);
  submit_block_reload(*query_context, 0, block);
  if (alias) query_context->apply_orbit_alias(0, *alias);
  query_context->read_workspace_range(first, reinterpret_cast<std::byte*>(amps.data()), bytes);
  query_context->synchronize();
  return amps;
}

// A retained gain changes the represented FP32 state itself. Apply it once
// after every codec's decode, before promotion, phase or any observable. The
// unit-gain path preserves the original decoded bit patterns without arithmetic.
std::vector<StateAmplitude> decode_state_block(
    const compression::CompressedBlock& block, const CompressedState& state,
    const Options& options, std::unique_ptr<QueryContext>& query_context,
    std::uint64_t first = 0, std::uint64_t count = 0) {
  const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params);
  const auto& decoded = alias ? orbit_alias_owner(block,state) : block;
  auto amps = decode_block(decoded, state.layout(), options, query_context, alias, first, count);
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
    // 未结算的索引预约由 index_reservation_ 成员析构清零(恰好一次)。
  }

  CompressedState state;
  StageDistribution distribution;  // 最终分布(空电路 = 初始轮转)
  double global_phase = 0.0;
  RunStats stats;
  Options options;  // 查询上下文延迟创建所需(device_id 已解析)
  std::uint64_t run_id = 0;
  // 查询 transport(C7/P0-1):result 绑定安装代次(generation 全体一致:
  // 每次集体安装/销毁递增),代次命中免集体,失配全体一致 ensure 重建。
  // 结果对象只保存代次与设备身份,不保存 transport 裸指针。
  int device_id = -1;
  std::uint64_t transport_fixed_context_bytes = 0;
  std::uint64_t transport_min_workspace_bytes = 0;
  std::uint64_t bound_generation_ = 0;

  bulk::DeviceBulkTransport* ensure_query_transport() {
    if (state.shard_size() <= 1) return nullptr;
    auto* transport = communication::detail::session_bulk_slot().transport.get();
    if (transport != nullptr &&
        communication::detail::session_bulk_slot().generation == bound_generation_) {
      return transport;  // 同代次 ⟹ 同一集体安装,全体同步命中
    }
    runtime::SessionTransportRequest request;
    request.device_id = device_id;
    request.device_memory_budget_mb = options.device_memory_budget_mb;
    request.fixed_context_bytes = transport_fixed_context_bytes;
    request.min_workspace_bytes = transport_min_workspace_bytes;
    runtime::ensure_session_transport(request);  // 集体:全体同条件进入
    bound_generation_ = communication::detail::session_bulk_slot().generation;
    return communication::detail::session_bulk_slot().transport.get();
  }

  // 跨结果查询防污染:本次预约(HostLease)已安装后统一走安全点压力回收
  // (零集体;无预算或未超限时零动作),再行预算校验。必须在 lease 之后
  // 调用:仅在查询入口检查会漏掉"入口未超限、加 lease 后超限"的场景。
  void check_query_host_budget() {
    if (state.shard_size() > 1) runtime::reclaim_host_pressure(options);
    check_host_budget(options, 0, 0);
  }

  // 查询 staging 预分配:与交换同一防下溢净余量口径
  // (max_total = 预算 - (occupied - in_use));分配在广播前完成,
  // 失败经 AND 票全体一致拒绝(不单 rank 挂起)。
  void prepare_query_staging(bulk::DeviceBulkTransport* transport, std::uint64_t bytes) {
    const std::uint64_t want = std::min(bytes, transport->tile_bytes());
    auto& manager = memory::MemoryManager::instance();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    // 会话 transport 的 staging 必已登记:容量超过总占用是账本不变量
    // 破坏,按致命错误由查询执行段 abort,不伪装成容量不足。容量拒绝
    // (含 granted==0)经 AND 票全体一致拒绝,其余异常原样上抛致命处理。
    const auto prep = bulk::prepare_staging_with_reclaim(
        *transport, want, budget,
        [&manager] { return manager.host_usage().occupied_bytes(); },
        [&manager] { return manager.reclaim_idle(false); }, true);
    if (prep == bulk::StagingPrepResult::kInvariantViolated) {
      throw std::runtime_error(
          "compqsim: pinned staging exceeds host ledger (invariant violated)");
    }
    if (!communication::allreduce_and(prep == bulk::StagingPrepResult::kOk)) {
      throw UniformConfigError("query pinned staging allocation failed");
    }
  }

  // 分块广播(C7):长度由调用方显式给出,删除 8B 长度广播;根侧免回拷。
  void broadcast_amplitudes_tiled(std::vector<StateAmplitude>& amps, int root,
                                  std::uint64_t count) {
    if (count == 0 || state.shard_size() <= 1) return;
    auto* transport = ensure_query_transport();
    bulk::ExclusiveTransportLease lease(*transport);
    prepare_query_staging(transport, count * sizeof(StateAmplitude));
    transport->query_broadcast(root, amps.data(), count * sizeof(StateAmplitude));
  }

  // 稀疏批量 ncclMax 归约(C7):每位恰一持有者,其余补零;保持位模式。
  void allreduce_max_u64_tiled(std::uint64_t* values, std::size_t count) {
    if (count == 0 || state.shard_size() <= 1) return;
    auto* transport = ensure_query_transport();
    bulk::ExclusiveTransportLease lease(*transport);
    prepare_query_staging(transport, count * sizeof(std::uint64_t));
    transport->query_allreduce_max_u64(values, count);
  }
  std::unique_ptr<QueryContext> query_context;
  // 单块解码缓存:同块连续查询不重复解码/广播。缓存填充为集体操作,
  // 各 rank 顺序流式时调用序一致 —— 命中即全员命中(集体调用序保证)。
  BlockId cached_block = ~BlockId{0};
  std::vector<StateAmplitude> cache;
  // 本 rank 只存 owner 由本 rank 持有的别名记录(构造时按
  // holder(owner) 路由到此);按 alias 的跨 rank 解析走
  // resolve_remote_alias 的集体查找,不再建全表索引。
  std::vector<orbit_alias_table::Record> remote_aliases;
  bool has_remote_aliases = false;
  // 只读索引(remote_aliases 填充完成后构建,查询期不变):
  // owner->下标序列(保持 remote_aliases 原序,z_expectation 逐
  // owner 累加次序亦不变)。此前逐块全表扫描为 O(B·A) 元数据匹配。
  std::unordered_map<BlockId, std::vector<std::size_t>> remote_aliases_by_owner;
  // 集体解析:先本地线性查找(仅命中 owner 本 rank 持有的记录);
  // 未命中再以归约定位持有者 rank 并广播其记录字节。全体 rank 对
  // 同一 id 的调用序由 SPMD 查询序一致保证;无远端记录时零 MPI。
  std::optional<orbit_alias_table::Record> resolve_remote_alias(BlockId id) const {
    if (!has_remote_aliases) return std::nullopt;
    const orbit_alias_table::Record* local_hit = nullptr;
    const auto it = std::lower_bound(
        remote_aliases.begin(), remote_aliases.end(), id,
        [](const orbit_alias_table::Record& rec, BlockId target) {
          return rec.alias < target;
        });
    if (it != remote_aliases.end() && it->alias == id) local_hit = &*it;
    if (state.shard_size() <= 1) {
      return local_hit ? std::optional<orbit_alias_table::Record>(*local_hit)
                       : std::nullopt;
    }
    const int rank = execution_session_info().rank;
    const std::uint64_t encoded = communication::allreduce_max_u64(
        local_hit ? static_cast<std::uint64_t>(rank + 1) : 0ULL);
    if (encoded == 0ULL) return std::nullopt;
    const int holder_rank = static_cast<int>(encoded - 1ULL);
    std::vector<std::byte> bytes;
    if (rank == holder_rank) {
      bytes = orbit_alias_table::serialize({*local_hit});
    }
    communication::broadcast_bytes(bytes, holder_rank);
    auto parsed = orbit_alias_table::parse(bytes.data(), bytes.size());
    if (parsed.empty()) return std::nullopt;
    return parsed.front();
  }
  const std::vector<std::size_t>& remote_alias_positions(BlockId owner) const {
    static const std::vector<std::size_t> kEmpty;
    const auto found = remote_aliases_by_owner.find(owner);
    return found == remote_aliases_by_owner.end() ? kEmpty : found->second;
  }
  // Keys are materialized once at construction (make_simulation_result);
  // teardown paths reuse the stored strings and never allocate a key.
  const std::string& cache_key() const { return cache_key_; }
  const std::string& index_key() const { return index_key_; }
  std::string cache_key_;
  std::string index_key_;
  std::optional<memory::HostLease> index_reservation_;  // 未结算索引预约(析构/结算自动清零)
  // 索引占用计账:远程记录向量容量 + 桶数组 + 条目 + 每 owner 序列向量
  // 容量(节点管理开销按条目粗略上界计入);空索引不计费。
  std::uint64_t index_host_bytes() const {
    if (remote_aliases.empty()) return 0;
    std::uint64_t bytes =
        remote_aliases.capacity() * sizeof(orbit_alias_table::Record) +
        remote_aliases_by_owner.bucket_count() * sizeof(void*);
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
           buckets * sizeof(void*) +
           n * (sizeof(BlockId) + sizeof(std::vector<std::size_t>) + 32) +
           (2 * n + 16) * sizeof(std::size_t);
  }
  void build_remote_index() {
    if (!remote_aliases.empty()) {
      remote_aliases_by_owner.reserve(remote_aliases.size());
      for (std::size_t i = 0; i < remote_aliases.size(); ++i) {
        remote_aliases_by_owner[remote_aliases[i].owner].push_back(i);
      }
      memory::MemoryManager::instance().note_external_host_usage(index_key(),
                                                                 index_host_bytes());
    }
    // Settlement handover: the long-term index registration above and the
    // reservation release happen together; actual index bytes are by
    // construction within the reserved upper bound.
    index_reservation_.reset();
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

  // norm 与 Z 期望共享的本地块访问:只遍历本 rank 当前持有、需要稠密
  // 解码的块(远端 alias 由 owner 持有者计入;Zero 只验元数据)。空分片
  // 与全零分片不预约,首个确需解码的块才取得可复用租约。访问顺序由
  // for_each_held 决定,调用方保持各自的局部累加次序。
  template <typename Fn>
  void for_each_decoded_block(const char* tag, Fn&& visit) {
    std::optional<memory::HostLease> scratch;
    state.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
      // 远端别名块本身不计入:其副本由 owner 持有者在下方按 owner 索引计入;
      // 同 rank 本地 alias 仍由持有者直接解码。
      if (block.meta.representation == compression::Representation::kAlias) {
        const auto& params = std::get<compression::OrbitAliasParams>(block.meta.params);
        if (distribution.holder(params.owner) != state.shard_rank()) return;
      }
      if (block.meta.representation == compqsim::compression::Representation::kZero) {
        compression::validate_block_meta(block.meta);
        return;
      }
      if (!scratch) {
        scratch.emplace(reservation_key(tag), block_host_bytes());
        check_query_host_budget();
      }
      visit(id, decode_state_block(block, state, options, query_context));
    });
  }

  // 当前持有者(最终分布;Bcast root 与本地解码判定)。
  int holder_of(BlockId id) const { return distribution.holder(id); }

  // 完整性:持有数 == 分布期望(调用守卫;集合级一致由驱动的发布/撤销
  // 不变量与 Stage 末契约核对保证)。
  bool held_complete() const {
    return state.held_count() == distribution.held_count(state.shard_rank());
  }

  // 集体取区间:owner 本地解码,所需振幅字节经 Bcast 全体取回 —— 位精确,
  // 不经求和算术(-0.0 等位模式与 np 无关)。缓存命中零通信;顺序流式
  // 时每块只广播一次。
  // The pointer starts at the requested offset, even on a cache hit.
  const StateAmplitude* block_amplitudes(
      BlockId id, std::uint64_t first = 0, std::uint64_t count = 0,
      const std::optional<orbit_alias_table::Record>* resolved = nullptr) {
    if (!count) count = state.layout().block_amplitudes();
    if (cached_block == id) return cache.data() + first;
    // Ledger guard: any exit from the miss path (including a collective
    // UniformConfigError from staging preparation) re-registers the cache
    // by its actual capacity, so the ledger cannot drift from `cache`.
    // cached_block is invalidated before cache is mutated (below), so a
    // failed fetch of a new block can never be mistaken for a hit on the
    // previously cached block with polluted/cleared contents.
    struct CacheLedgerGuard {
      Impl* self;
      // noexcept by construction: this runs during stack unwinding, and
      // the first-ever miss may need a fresh map node for cache_key();
      // an allocation failure there must not std::terminate the process
      // (ledger drift on that catastrophic path is preferable).
      ~CacheLedgerGuard() {
        try {
          memory::MemoryManager::instance().note_external_host_usage(
              self->cache_key(), self->cache.capacity() * sizeof(StateAmplitude));
        } catch (...) {
        }
      }
    } ledger_guard{this};
    std::optional<memory::HostLease> reservation;
    std::optional<orbit_alias_table::Record> remote_storage;
    const std::optional<orbit_alias_table::Record>* remote_ptr = resolved;
    if (!remote_ptr) {
      remote_storage = resolve_remote_alias(id);
      remote_ptr = &remote_storage;
    }
    if (remote_ptr->has_value()) {
      const orbit_alias_table::Record& remote = **remote_ptr;
      const auto needed = block_host_bytes();
      const auto& layout = state.layout();
      // 预约峰值 = owner 临时块 + 缓存容量扩容部分(已有容量已由缓存账
      // 记账,不重复计;冷启动时 owner 与新缓存并存,共两块)。持有者直
      // 接接收解码返回值,不再预分配后替换的向量。
      const std::uint64_t cached_bytes = cache.capacity() * sizeof(StateAmplitude);
      const std::uint64_t cache_growth = cached_bytes < needed ? needed - cached_bytes : 0;
      reservation.emplace(reservation_key("cache"), needed + cache_growth);
      check_query_host_budget();
      const auto owner_holder = holder_of(remote.owner);
      std::vector<StateAmplitude> owner_amps;
      if (owner_holder == state.shard_rank()) {
        owner_amps = decode_block(state.read_held(remote.owner), layout, options,
                                  query_context);
      }
      owner_amps.resize(static_cast<std::size_t>(layout.block_amplitudes()));
      broadcast_amplitudes_tiled(owner_amps, owner_holder, layout.block_amplitudes());
      cached_block = ~BlockId{0};  // invalidate before mutating cache (see guard)
      cache.resize(static_cast<std::size_t>(layout.block_amplitudes()));
      const float gain = state.reconstruction_gain();
      for (std::uint64_t j = 0; j < layout.block_amplitudes(); ++j) {
        const std::uint64_t i = j ^ remote.local_xor;
        const auto rotated = orbit_alias_table::rotate_alias_value(
            owner_amps[i], (remote.owner << layout.block_qubits) | i,
            remote.parity, remote.phase);
        cache[j] = gain == 1.0f ? rotated
                                : StateAmplitude{rotated.real() * gain,
                                                 rotated.imag() * gain};
      }
      // Every rank derived the identical cache from the broadcast owner
      // amplitudes; a second broadcast would only repeat the same bytes.
      cached_block = id;
      return cache.data() + first;
    }
    const auto needed = count * sizeof(StateAmplitude);
    if (state.is_held(id)) {
      // The decoded vector coexists with the retained cache until the move
      // assignment releases the old storage; the old capacity is already
      // charged, so only the new vector is admitted.
      reservation.emplace(reservation_key("cache"), needed);
      check_query_host_budget();
      cache = decode_state_block(state.read_held(id), state, options, query_context, first, count);
      cached_block = ~BlockId{0};  // invalidate before the broadcast below
    } else {
      // A broadcast reuses retained capacity. Admit only a real growth and
      // reserve exactly so the resulting capacity is known.
      cached_block = ~BlockId{0};  // invalidate before mutating cache
      cache.clear();
      if (cache.capacity() * sizeof(StateAmplitude) < needed) {
        reservation.emplace(reservation_key("cache"), needed);
        check_query_host_budget();
        cache.reserve(needed / sizeof(StateAmplitude));
      }
    }
    cache.resize(static_cast<std::size_t>(count));
    broadcast_amplitudes_tiled(cache, holder_of(id), count);
    // Only a complete block may be reused by a subsequent query.
    cached_block = count == state.layout().block_amplitudes() ? id : ~BlockId{0};
    return cache.data();
  }

  // Sparse intermediate-block query under MPI: decode on the holder rank only,
  // extract only the requested local indices, and broadcast k amplitudes instead
  // of broadcasting a full block or dense [lo, hi] span.
  // local_at(t) 经调用方已有的位置索引直接取第 t 个查询的块内下标,
  // 不物化中间 locals 数组(查询峰值账本无此项、分配点唯一)。
  std::vector<StateAmplitude> sparse_block_amplitudes(
      BlockId id, std::size_t k, const std::function<std::uint32_t(std::size_t)>& local_at,
      std::uint32_t lo, std::uint64_t span,
      const std::optional<orbit_alias_table::Record>* resolved = nullptr) {
    const std::uint64_t picked_bytes = k * sizeof(StateAmplitude);
    std::optional<orbit_alias_table::Record> remote_storage;
    const std::optional<orbit_alias_table::Record>* remote_ptr = resolved;
    if (!remote_ptr) {
      remote_storage = resolve_remote_alias(id);
      remote_ptr = &remote_storage;
    }
    if (remote_ptr->has_value()) {
      const orbit_alias_table::Record& remote = **remote_ptr;
      const auto& layout = state.layout();
      const int owner_holder = holder_of(remote.owner);
      const bool is_owner = owner_holder == state.shard_rank();
      memory::HostLease reservation(
          reservation_key("cache"),
          (is_owner ? block_host_bytes() : std::uint64_t{0}) + picked_bytes);
      check_query_host_budget();
      std::vector<StateAmplitude> picked;
      if (is_owner) {
        const auto owner_amps = decode_block(state.read_held(remote.owner), layout,
                                             options, query_context);
        picked.resize(k);
        const float gain = state.reconstruction_gain();
        for (std::size_t t = 0; t < k; ++t) {
          const std::uint64_t j = local_at(t);
          const std::uint64_t i = j ^ remote.local_xor;
          const auto rotated = orbit_alias_table::rotate_alias_value(
              owner_amps[i], (remote.owner << layout.block_qubits) | i,
              remote.parity, remote.phase);
          picked[t] = gain == 1.0f ? rotated
                                   : StateAmplitude{rotated.real() * gain,
                                                    rotated.imag() * gain};
        }
      } else {
        picked.reserve(k);
      }
      picked.resize(k);
      broadcast_amplitudes_tiled(picked, owner_holder, k);
      return picked;
    }
    const int holder = holder_of(id);
    const bool is_holder = state.is_held(id);
    memory::HostLease reservation(
        reservation_key("cache"),
        (is_holder ? span * sizeof(StateAmplitude) : std::uint64_t{0}) + picked_bytes);
    check_query_host_budget();
    std::vector<StateAmplitude> picked;
    if (is_holder) {
      const auto decoded = decode_state_block(state.read_held(id), state, options,
                                              query_context, lo, span);
      picked.resize(k);
      for (std::size_t t = 0; t < k; ++t) {
        picked[t] = decoded[local_at(t) - lo];
      }
    } else {
      picked.reserve(k);
    }
    picked.resize(k);
    broadcast_amplitudes_tiled(picked, holder, k);
    return picked;
  }
};

SimulationResult::SimulationResult() = default;
SimulationResult::SimulationResult(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

SimulationResult::~SimulationResult() = default;
SimulationResult::SimulationResult(SimulationResult&&) noexcept = default;
SimulationResult& SimulationResult::operator=(SimulationResult&&) noexcept = default;

namespace detail {

SimulationResult make_simulation_result(SimulationResultParts&& parts) {
  auto impl = std::make_unique<SimulationResult::Impl>();
  impl->state = std::move(parts.state);
  impl->distribution = std::move(parts.distribution);
  impl->global_phase = parts.global_phase;
  impl->stats = std::move(parts.stats);
  impl->options = std::move(parts.options);
  impl->run_id = parts.run_id;
  impl->cache_key_ = "querycache:" + std::to_string(parts.run_id);
  impl->index_key_ = "queryindex:" + std::to_string(parts.run_id);
  impl->device_id = parts.device_id;
  impl->transport_fixed_context_bytes = parts.transport_fixed_context_bytes;
  impl->transport_min_workspace_bytes = parts.transport_min_workspace_bytes;
  impl->bound_generation_ = communication::detail::session_bulk_slot().generation;
  if (impl->options.codec != "raw" && impl->state.shard_size() > 1) {
    const auto local = orbit_alias_table::records_of(impl->state);
    std::vector<orbit_alias_table::Record> local_remote;
    local_remote.reserve(local.size());
    for (const auto& alias : local) {
      if (impl->distribution.holder(alias.alias) !=
          impl->distribution.holder(alias.owner)) {
        local_remote.push_back(alias);
      }
    }
    const std::uint64_t max_local = communication::allreduce_max_u64(
        static_cast<std::uint64_t>(local_remote.size()));
    impl->has_remote_aliases = (max_local > 0);
    if (impl->has_remote_aliases) {
      // 只保留 owner 由本 rank 持有的远端记录(norm/z 期望的逐 owner
      // 副本计数与按 alias 的集体解析共用这一份存储)。
      impl->remote_aliases = route_orbit_alias_records(
          local_remote, [&impl](const orbit_alias_table::Record& r) {
            return std::vector<int>{impl->distribution.holder(r.owner)};
          });
    }
    // Reserve the construction peak before the long-term structures grow:
    // the local/local_remote temporaries coexist with the remote vector and
    // the index map until this scope exits. Settlement by actual capacity
    // happens in build_remote_index (same handover point); a budget failure here
    // throws invalid_argument into simulate()'s existing
    // execution-failure Abort boundary -- no new budget negotiation.
    const std::uint64_t reservation =
        (local.capacity() + local_remote.capacity() + impl->remote_aliases.capacity()) *
            sizeof(orbit_alias_table::Record) +
        SimulationResult::Impl::index_host_bytes_upper_bound(
            impl->remote_aliases.size());
    if (reservation != 0) {
      impl->index_reservation_.emplace(impl->reservation_key("index"), reservation);
      impl->check_query_host_budget();
    }
  }
  if (impl->has_remote_aliases) {
    std::sort(impl->remote_aliases.begin(), impl->remote_aliases.end(),
              [](const orbit_alias_table::Record& a, const orbit_alias_table::Record& b) {
                return a.alias < b.alias;
              });
  }
  impl->build_remote_index();
  return SimulationResult(std::move(impl));
}

}  // namespace detail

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
  return run_collective_query("amplitude", [&] {
    const auto* amps = impl_->block_amplitudes(block_of(index, layout));
    const Amplitude amp = promote(amps[local_of(index, layout)]);
    // global_phase 恰乘一次(概率与 Z 期望不受影响,不走此路径)。
    return amp * std::polar(1.0, impl_->global_phase);
  });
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
  return run_collective_query("amplitudes", [&] {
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
    // one position index; counting also owns one offset per block. The sparse
    // path reads indices through the position index directly (no locals
    // vector). The lease admits these vectors before allocation. The optional
    // packed buffer and local decode scratch have separate leases below.
    const std::uint64_t query_bytes =
        indices.size() * sizeof(std::complex<double>) +
        (ordered ? 0
                 : indices.size() * sizeof(std::size_t) +
                       (counting ? block_count * sizeof(std::size_t) : 0));
    memory::HostLease out_lease(impl_->reservation_key("amplitudes"), query_bytes);
    impl_->check_query_host_budget();
    std::vector<std::complex<double>> out(indices.size());
    const std::complex<double> phase = std::polar(1.0, impl_->global_phase);
    std::vector<std::size_t> order(ordered ? 0 : indices.size());
    if (counting) {
      std::vector<std::size_t> offsets(block_count, 0);
      for (std::size_t i = 0; i < indices.size(); ++i) ++offsets[block_at(i)];
      std::size_t running = 0;
      for (auto& offset : offsets) {
        const auto frequency = offset;
        offset = running;
        running += frequency;
      }
      for (std::size_t i = 0; i < indices.size(); ++i) order[offsets[block_at(i)]++] = i;
    } else if (!ordered) {
      for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return block_at(a) < block_at(b);
      });
    }

    const auto position = [&](std::size_t at) { return ordered ? at : order[at]; };
    // One rank owns each intermediate block. Let these ranks decode in
    // parallel and exchange just the selected FP32 pairs, in sorted order.
    // Bound the extra buffer by one block and keep the quota/remote-alias
    // paths on their original admission and resolution protocol.
    // Shape and alias routing are global. Quotas may differ by rank, so
    // decide eligibility collectively before changing the MPI sequence.
    const bool sparse_batch = impl_->state.shard_size() > 1 && !impl_->has_remote_aliases &&
                              indices.size() > 2 && indices.size() < block_count &&
                              indices.size() <= layout.block_amplitudes() &&
                              indices.size() <= std::size_t(std::numeric_limits<int>::max());
    const bool parallel = sparse_batch && communication::allreduce_and(
        !impl_->options.host_memory_budget_mb && !impl_->options.window_host_budget_mb &&
        !impl_->options.device_memory_budget_mb);
    std::optional<memory::HostLease> packed_lease;
    if (parallel) {
      packed_lease.emplace(impl_->reservation_key("packed"), indices.size() * sizeof(std::uint64_t));
      impl_->check_query_host_budget();
    }
    std::vector<std::uint64_t> packed(parallel ? indices.size() : 0, 0);
    static_assert(sizeof(StateAmplitude) == sizeof(std::uint64_t));
    for (std::size_t at = 0; at < indices.size();) {
      const BlockId block = block_at(position(at));
      auto lo = local_of(indices[position(at)], layout);
      auto hi = lo;
      std::size_t end = at + 1;
      while (end < indices.size() && block_at(position(end)) == block) {
        const auto j = local_of(indices[position(end++)], layout);
        lo = std::min(lo, j);
        hi = std::max(hi, j);
      }
      // Intermediate groups are read only once. Keep the last block in
      // full for subsequent scalar queries and the cache budget contract.
      const std::uint64_t span = std::uint64_t(hi) - lo + 1;
      const std::size_t count = end - at;
      if (parallel && end < indices.size()) {
        if (impl_->state.is_held(block)) {
          const auto pack = [&](const StateAmplitude* values) {
            for (auto cur = at; cur < end; ++cur) {
              const auto offset = local_of(indices[position(cur)], layout) - lo;
              std::memcpy(&packed[cur], values + offset, sizeof(std::uint64_t));
            }
          };
          if (impl_->cached_block == block) {
            pack(impl_->cache.data() + lo);
          } else {
            memory::HostLease scratch(impl_->reservation_key("cache"),
                                      span * sizeof(StateAmplitude));
            impl_->check_query_host_budget();
            const auto values = decode_state_block(impl_->state.read_held(block), impl_->state,
                                                    impl_->options, impl_->query_context, lo, span);
            pack(values.data());
          }
        }
        at = end;
        continue;
      }
      if (parallel && at) {
        // Unsigned MAX copies the sole contributing bit pattern verbatim.
        // Other ranks supply zero. No FP summation or loss of signed zero.
        impl_->allreduce_max_u64_tiled(packed.data(), at);
        for (std::size_t cur = 0; cur < at; ++cur) {
          StateAmplitude value;
          std::memcpy(static_cast<void*>(&value), &packed[cur], sizeof(value));
          out[position(cur)] = promote(value) * phase;
        }
      }
      const bool sparse_candidate = end < indices.size() &&
                                    impl_->state.shard_size() > 1 &&
                                    impl_->cached_block != block;
      std::optional<orbit_alias_table::Record> remote;
      if (sparse_candidate) remote = impl_->resolve_remote_alias(block);
      if (sparse_candidate &&
          (count < span || (remote.has_value() && count < layout.block_amplitudes()))) {
        const auto picked = impl_->sparse_block_amplitudes(
            block, count,
            [&](std::size_t t) { return local_of(indices[position(at + t)], layout); }, lo,
            span, &remote);
        for (std::size_t t = 0; at < end; ++at, ++t) {
          out[position(at)] = promote(picked[t]) * phase;
        }
      } else {
        const auto* amps = end == indices.size()
            ? impl_->block_amplitudes(block, 0, 0,
                                      sparse_candidate ? &remote : nullptr) +
                  lo
            : impl_->block_amplitudes(block, lo, span,
                                      sparse_candidate ? &remote : nullptr);
        for (; at < end; ++at) {
          const auto i = position(at);
          out[i] = promote(amps[local_of(indices[i], layout) - lo]) * phase;
        }
      }
    }
    return out;
  });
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
  return run_collective_query("probability", [&] {
    // 概率不受 global_phase 影响:直接取块(不经相位乘法路径)。
    const auto* amps = impl_->block_amplitudes(block_of(index, layout));
    return std::norm(promote(amps[local_of(index, layout)]));
  });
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
  return run_collective_query("norm", [&] {
    // 流式:每块全局恰被一个持有者归约(发布/撤销不变量保证;不经单块
    // 缓存)。共享访问骨架负责跳过远端 alias 与 Zero,并按需预约。
    double partial = 0.0;
    impl_->for_each_decoded_block(
        "norm", [&](BlockId id, const std::vector<StateAmplitude>& amps) {
          double block_norm = 0.0;
          for (const Amplitude amp : amps) block_norm += std::norm(amp);
          // A remote alias has the same norm as its owner under the unitary
          // orbit transform, so the owner holder adds one copy per alias.
          partial += block_norm *
                     (1.0 + double(impl_->remote_alias_positions(id).size()));
        });
    // 先全局汇总平方模,再开方一次(不汇总各 rank 已开根值)。
    return std::sqrt(communication::allreduce_sum_f64(partial));
  });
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

  return run_collective_query("z_expectation", [&] {
    double partial = 0.0;
    // 块内低位变化、高位恒定:块基址贡献固定符号因子(mask & base 天然
    // 只剩高位)。共享访问骨架保持 for_each_held 顺序,局部累加次序不变。
    impl_->for_each_decoded_block(
        "z_expectation",
        [&](BlockId id, const std::vector<StateAmplitude>& amps) {
          const std::uint64_t base = id << b;
          const bool high_parity_odd = __builtin_parityll(mask & base) != 0;
          const double block_sign = high_parity_odd ? -1.0 : 1.0;
          for (std::uint64_t j = 0; j < amps.size(); ++j) {
            const double factor =
                block_sign * ((__builtin_parityll(low_mask & j) != 0) ? -1.0 : 1.0);
            partial += factor * std::norm(promote(amps[j]));
          }
          // Remote aliases owned by this block preserve each amplitude
          // magnitude; only the local index and block-sign factors change.
          // 索引按原序给出该 owner 的别名下标,累加次序与全表过滤一致。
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
  });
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
  return run_collective_query("storage_summary", [&]() -> StorageSummary {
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
      if (meta.representation == compqsim::compression::Representation::kRaw) add(counts[4], 1);
      else if (meta.representation == compqsim::compression::Representation::kZero) add(counts[5], 1);
      else if (meta.representation == compqsim::compression::Representation::kQuantized) add(counts[6], 1);
      else if (compression::is_template_representation(meta.representation)) add(counts[7], 1);
      else if (compression::is_real_representation(meta.representation)) add(counts[8], 1);
      else if (meta.representation == compqsim::compression::Representation::kAlias) add(counts[9], 1);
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
  });
}

}  // namespace compqsim
