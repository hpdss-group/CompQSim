// SimulationResult:运行结果边界。结果拥有最终编码状态,按需解码查询,
// 不强制暴露完整稠密数组;查询时延迟创建自有解码资源,绝不借用已销毁
// Runtime 的缓冲或流;查询开销与模拟统计分开记录。
//
// 本轮提供:振幅(单点 / 批量按块合并)、计算基概率、二范数、Pauli-Z
// 串期望、运行统计。shots 采样后移。
#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <memory>
#include <vector>

#include <compqsim/circuit.hpp>

namespace compqsim {

// 试探记录仅在阶段成功提交后生成,故记录本身即已接受的已认证试探
// (失败试探不生成记录,计数见 RunStats::attempted_groups)——不再设
// attempt/accepted/feasible 恒定字段误导消费者。
struct CompressionTrialStats {
  std::size_t stage = 0;
  bool exact = false;
  // Exact because the certified envelope did not construct at this budget
  // (proposal delta retained, tau zeroed), not because the controller's own
  // allowance was zero.
  bool exact_fallback = false;
  double tau = 0.0;
  double relative_l2 = 0.0;
  double angle = 0.0;
  double log_norm = 0.0;
  // Norm reconstruction: unscaled fields are measured; corrected
  // angle/log_norm and the rounding interval are analytical, not a second scan.
  bool norm_gain_active = false;
  float input_reconstruction_gain = 1.0f;
  double cumulative_log_norm_lower = 0.0, cumulative_log_norm_upper = 0.0;
  float reconstruction_gain = 1.0f;
  double unscaled_angle = 0.0, unscaled_log_norm = 0.0, unscaled_relative_l2 = 0.0;
  double norm_gain_alpha_roundoff = 0.0;
  double norm_gain_log_norm_lower = 0.0, norm_gain_log_norm_upper = 0.0;
  double norm_gain_relative_l2_upper = 0.0;
  std::uint64_t state_metadata_bytes = 0;
  double certificate_lower = 1.0;
  double certificate_upper = 1.0;
  std::uint64_t raw_bytes = 0;
  std::uint64_t stored_bytes = 0;  // Serialized block headers and selected payloads.
  std::uint64_t native_compress_calls = 0;
  std::uint64_t native_planes = 0;  // Native streams retained after alias replacement.
  // Streams produced at encoding points in this stage, before alias
  // replacement. This counter does not enumerate every encoder-internal retry.
  std::uint64_t native_encode_streams = 0;
  // Diagnostic decomposition measured only when COMPQSIM_NORM_AUDIT=1.
  double gate_log_norm_ratio = 0.0;
  double codec_log_norm_ratio = 0.0;
  double wall_ms = 0.0;  // Includes exchange, validation and commit.
  double compression_ms = 0.0;
  double validation_ms = 0.0;
};

// One complete encoded state after a planned stage commits. Initialization,
// rejected trials and unselected search probes are excluded. Bytes are global
// across ranks: payloads plus block envelopes plus whole-state gain metadata
// once; allocator capacity, scratch and message framing are excluded.
struct StageStorageStats {
  std::size_t stage = 0;
  std::uint64_t raw_bytes = 0;
  std::uint64_t stored_bytes = 0;
};

// 运行统计。三时间口径:墙钟(端到端)、Host 提交(入队耗时)、
// 设备事件(GPU 活动区间)——压缩器内部存在同步,局部耗时不可相加。
// Host dispatch counts of gate fusion plans (one per launched plan, not
// per gate). Collected in every build; summed across ranks by simulate().
struct GatePlanHits {
  std::uint64_t phase = 0;
  std::uint64_t permutation = 0;
  std::uint64_t counted = 0;
  std::uint64_t axial = 0;
  std::uint64_t plain = 0;
  std::uint64_t mapped = 0;
  std::uint64_t duo = 0;
  std::uint64_t perm_mix = 0;
  std::uint64_t single = 0;
};

struct RunStats {
  // Codec work includes rejected attempts. Trial records distinguish selected work.
  // Quality and these synchronous codec counters are collected in every build.
  std::vector<CompressionTrialStats> compression_trials;
  // All four profiles and internal exact fixtures, in stage order.
  // Independent of profiling; empty when the plan contains no stages.
  std::vector<StageStorageStats> stage_storage;
  // Resolved upper limit after rank and device admission. Stages may use fewer qubits.
  std::uint32_t group_qubit_limit = 0;
  std::uint64_t native_compress_calls = 0;
  std::uint64_t native_planes = 0;  // Includes all attempts; selected counts are in trials.
  std::uint64_t native_batched_encode_streams = 0;  // Physical scalar packets submitted.
  std::uint64_t native_batched_reload_streams = 0;
  std::uint64_t native_batched_scan_blocks = 0;
  std::uint64_t native_batched_quality_blocks = 0;
  std::uint64_t native_batch_capacity_blocks = 0;
  std::uint64_t native_max_submitted_batch_blocks = 0;
  // Orbit aliases committed this run. Creation is same-rank by construction
  // (paired groups share an executor; within-group owners are group-local).
  std::uint64_t aliases_committed = 0;
  // Actual transferred payload bytes (ordinary migrations + stage-start
  // owner fetches, receiver-counted and summed across ranks for native runs).
  std::uint64_t transfer_payload_bytes = 0;
  // Ordinary inputs served from the stage-start owner cache (registry hits).
  std::uint64_t alias_owner_cache_hits = 0;
  GatePlanHits gate_plan_hits;
  std::uint64_t attempted_groups = 0;  // Global group executions, including rejected trials.
  std::uint64_t abs_rejections = 0;
  double codec_compress_ms = 0.0;
  double codec_validation_ms = 0.0;
  double codec_decode_ms = 0.0;
  double codec_prepare_ms = 0.0;
  // 计数
  std::uint64_t stages = 0;
  std::uint64_t groups = 0;
  std::uint64_t blocks_materialized = 0;  // 解码进工作集的块次
  std::uint64_t blocks_encoded = 0;       // 编码写回的块次
  std::uint64_t encode_calls_raw = 0;
  std::uint64_t encode_calls_lossy = 0;
  std::uint64_t raw_fallbacks = 0;        // 有损编码越支持域/超误差界/更大而落 Raw 的块次
  // 字节
  std::uint64_t bytes_h2d = 0;
  std::uint64_t bytes_d2h = 0;
  // Host 账本瞬态峰值(仅统计构建;口径 v2):运行期间(自 simulate() 装配
  // 重置点起)Host 账本占用之最大值 = 池在用容量 + 外部 Host 登记 +
  // 存储集合元数据估价,在每次 Host 租约授予/外部登记增加/块安装时
  // 采样,跨 rank 取最大(max 归约)。不含池空闲保留容量与 Device 层
  // 载荷。v1 旧口径(per-set payload_len + 发布后 pending,重复计且漏
  // Native 候选)的基准数据不可与本字段直接对比。
  std::uint64_t host_peak_transient_bytes = 0;
  // 阶段②池统计(仅统计构建采集,未采集为 0)。统计构建下 simulate()
  // 集合区已做全局归约:payload/reserved/idle/device_resident/spill 与
  // overlap 计数为全体 rank 之和(sum),瞬态峰值为最大 rank(max)——
  // 读取方不得再把它们当本 rank 局部值;非统计构建为 0 且
  // performance_collected=false(不可用,非有效零值)。口径:有效载荷 =
  // Σ payload_len;persistent_reserved = 已发布编码载荷容量(不含工作
  // 集/scratch/池空闲保留);idle_retained = 池空闲保留;device_resident
  // = Device 驻留编码载荷容量;device_spills = 设备层降级 Host 次数;
  // oom_* = 设备 OOM 恢复计量(oom_events = 进入恢复流程的请求数,
  // oom_recovered = 恢复成功,oom_spilled = 恢复失败降级 Host;普通
  // 错误异常逃出路径不闭合恒等式)。均为采集时点的进程累计值。
  std::uint64_t persistent_payload_bytes = 0;
  std::uint64_t persistent_reserved_bytes = 0;
  std::uint64_t pool_idle_retained_bytes = 0;
  std::uint64_t device_resident_bytes = 0;
  std::uint64_t device_spill_count = 0;
  std::uint64_t oom_events = 0;
  std::uint64_t oom_recovered = 0;
  std::uint64_t oom_spilled = 0;
  // 设备池复用命中次数(sum);池保留峰值 = 采集时点进程内水位(自分配
  // 器挂载起,在用+空闲,不含外部登记;同构重复下 ≈ 单次模拟峰值),
  // 跨 rank 取最大 rank(max)——不得把各 rank 峰值之和当同时刻全局峰值。
  std::uint64_t device_reuse_hits = 0;
  std::uint64_t device_pool_peak_bytes = 0;
  // Profiling-only committed-snapshot classifications. These are captured at
  // the simulation boundary; stats() remains a local snapshot and does not
  // observe later queries or result destruction. Returned-byte fields are
  // increments within this simulation, not process-cumulative totals.
  std::uint64_t committed_rounded_bytes = 0;
  std::uint64_t committed_fragmentation_bytes = 0;
  std::uint64_t host_retiring_bytes = 0;
  std::uint64_t host_idle_reclaimable_bytes = 0;
  std::uint64_t host_idle_reusable_only_bytes = 0;
  std::uint64_t device_idle_reclaimable_bytes = 0;
  std::uint64_t device_idle_reusable_only_bytes = 0;
  std::uint64_t device_idle_free_failed_bytes = 0;
  std::uint64_t device_retiring_bytes = 0;
  std::uint64_t host_returned_bytes = 0;
  std::uint64_t device_returned_bytes = 0;
  std::uint64_t host_peak_bytes = 0;
  std::uint64_t host_committed_peak_bytes = 0;
  // ④重叠证据(统计构建):预取交换在组计算推进间隙被推进的次数
  //(结构证据:请求已贴出 + 交替推进;墙钟收益另以基准测)。
  std::uint64_t async_overlap_polls = 0;
  // RCCL 交换证据(统计构建):已提交交换轮数(max 归约;各 rank 锁步相等)、
  // RCCL 波次数(transport 累计,max)、后继组提前启动数(sum;本地推测计数)。
  std::uint64_t comm_rounds = 0;
  std::uint64_t comm_waves = 0;
  std::uint64_t successor_prelaunched_groups = 0;
  // 误差记录(D3):初始化为0;记录接受候选的
  // 最大实际分量 ABS 界(精确回退为0)。这是编码界,不是最终态实测误差。
  std::vector<double> encode_round_error_bounds;
  // 时间(毫秒)
  double init_wall_ms = 0.0;
  double execute_wall_ms = 0.0;
  double host_submit_ms = 0.0;
  double device_ms = 0.0;
  // 性能统计可用性:仅 COMPQSIM_ENABLE_PROFILING 构建采集并
  // 在 simulate() 集合区归约;false = stages/groups 至 device_ms 的传统
  // 性能字段未采集。文件顶部的 codec/trial/stage_storage 字段及误差界恒记录。
  bool performance_collected = false;
  // Native block exchange, sender-counted encoded directories including frame
  // headers. Cross-node is a subset. Excludes MPI protocol and alias discovery.
  std::uint64_t transfer_directory_bytes = 0;
  std::uint64_t cross_node_directory_bytes = 0;
  std::uint64_t transfer_directory_frames = 0;
  std::uint64_t zero_groups_skipped = 0;
  // 跨阶段预取计数(本 rank 累计,lossy 路径跨 rank 求和):触发阶段数与
  // 发送/接收/消费/去重抑制包数;四包数恒等是生产协议检查(重复发送/
  // 重复接收/未匹配提前传输均抛错)之外的触发证据。
  std::uint64_t stage_prefetch_stages_started = 0;
  std::uint64_t stage_prefetch_packets_sent = 0;
  std::uint64_t stage_prefetch_packets_received = 0;
  std::uint64_t stage_prefetch_packets_consumed = 0;
  std::uint64_t stage_prefetch_duplicates_suppressed = 0;
  // Disjoint subsets of transfer_directory_frames, counted on the sender.
  std::uint64_t bitmap_directory_frames = 0;
  std::uint64_t all_zero_directory_frames = 0;
};

// Final encoded state, summed over all ranks. This is the serialized block
// representation, not resident memory: headers include each block envelope and
// codec parameters, but not MPI message framing, allocator capacity or scratch.
struct StorageSummary {
  std::uint64_t raw_state_bytes = 0;
  std::uint64_t payload_bytes = 0;
  std::uint64_t serialized_state_bytes = 0;
  std::uint64_t block_count = 0;
  std::uint64_t raw_blocks = 0;
  std::uint64_t zero_blocks = 0;
  std::uint64_t generic_blocks = 0;   // Native generic AoS packets.
  std::uint64_t template_blocks = 0;  // exact templates + lossy products (family count)
  std::uint64_t real_blocks = 0;
  std::uint64_t alias_blocks = 0;
  // Logical global state metadata, charged once across ranks. There is no
  // persisted whole-state wire format; the gain accompanies this result object.
  std::uint64_t state_metadata_bytes = 0;
  float reconstruction_gain = 1.0f;
};

class SimulationResult;

namespace detail {
// 结果内部部件包(仅工厂签名引用;完整定义在 src/runtime 的实现 TU,
// 公开头不再前向声明 StageDistribution/CompressedState 等内部类型)。
struct SimulationResultParts;
SimulationResult make_simulation_result(SimulationResultParts&& parts);
}  // namespace detail

class SimulationResult {
 public:
  SimulationResult();
  ~SimulationResult();
  SimulationResult(SimulationResult&&) noexcept;
  SimulationResult& operator=(SimulationResult&&) noexcept;
  SimulationResult(const SimulationResult&) = delete;
  SimulationResult& operator=(const SimulationResult&) = delete;

  std::size_t num_qubits() const;

  // Query classification (SPMD contract): amplitude/amplitudes/probability/
  // norm/z_expectation/storage_summary are collective queries -- every rank
  // must call them with the same arguments in the same order while the
  // session is active (a cold block decode broadcasts, norm/Z/storage
  // reduce; a warm cache hit may communicate nothing, but the call itself
  // is still part of the collective sequence). Only the printing or
  // consumption of the returned value may be rank-local. In contrast,
  // num_qubits() and stats() are purely local reads with no communication.
  //
  // 振幅查询:统一乘 global_phase(恰一次;概率与 Z 期望不受影响)。
  std::complex<double> amplitude(std::uint64_t index);
  // 批量振幅:按 BlockId 合并请求,每块只解码一次;返回顺序与输入一致。
  std::vector<std::complex<double>> amplitudes(const std::vector<std::uint64_t>& indices);
  double probability(std::uint64_t index);
  // 二范数:逐块流式,不解出整个状态。
  double norm();
  // Pauli-Z 串期望 ⟨⊗ Z_q⟩:逐块流式;qubits 须互异且 < num_qubits。
  double z_expectation(const std::vector<std::uint32_t>& qubits);

  // Local read only: returns this rank's (already reduced) stats object
  // by reference; never communicates and is safe to call rank-locally.
  const RunStats& stats() const;

  // Collective, read-only metadata query, available in every build. Call on all
  // ranks while the execution session is active. No decode, payload transfer or
  // query-cache allocation; intended for use after simulation timing ends.
  StorageSummary storage_summary() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  friend SimulationResult detail::make_simulation_result(
      detail::SimulationResultParts&&);
  explicit SimulationResult(std::unique_ptr<Impl> impl);
};

}  // namespace compqsim
