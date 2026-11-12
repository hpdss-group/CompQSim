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

class StageDistribution;  // 内部分布描述(仅工厂签名引用;定义在 src/runtime)

struct Options;  // compqsim/options.hpp(此处仅友元声明需要)
class CompressedState;  // src/state/(仅内部构造入口需要)

struct CompressionTrialStats {
  std::size_t stage = 0;
  unsigned attempt = 0;
  bool accepted = false;
  bool feasible = false;  // Passed the unchanged controller; may not be selected.
  unsigned search_probe = 0;  // 0 = ordinary attempt; positive = fixed triangle terminal probe.
  bool exact = false;
  bool dynamic_model_valid = false;
  bool dynamic_budget_feedback_active = false;
  unsigned dynamic_update_reason = 0;
  double dynamic_a = 0, dynamic_p = 0, dynamic_lambda_proposal = 0;
  double dynamic_lambda_before = 0, dynamic_lambda_after = 0;
  double dynamic_predicted_energy = 0, dynamic_predicted_log_norm = 0;
  double dynamic_observed_energy = 0, dynamic_mismatch = 0;
  double dynamic_energy_log_error = 0, dynamic_norm_budget_error = 0;
  double dynamic_lower_slack = 0, dynamic_upper_slack = 0;
  bool invalid_recovery_applied = false;
  bool invalid_compensation_raw_fallback = false;
  unsigned invalid_quality_reason = 0, invalid_recovery_origin = 0;
  double recovery_anchor_absolute_bound = 0.0, recovery_invalid_ceiling = 0.0;
  double recovery_next_absolute_bound = 0.0;
  double raw_next_lambda = 0.0, compensated_next_lambda = 0.0;
  bool proposal_compensated = false, forced_compensated = false;
  bool compensated_retry = false, next_proposal_compensated = false;
  bool dynamic_response_compensated = false;
  double retry_factor = 0.0, raw_next_factor = 0.0, compensated_next_factor = 0.0;
  bool compensated_quality_valid = false;
  double compensated_angle = 0.0, compensated_angle_roundoff = 0.0;
  double compensated_log_norm_lower = 0.0, compensated_log_norm_upper = 0.0;
  float compensated_gain = 1.0f;
  double tau = 0.0;
  double factor = 0.0;
  double absolute_bound = 0.0;  // Uniform ABS proposal, zero for exact.
  double relative_l2 = 0.0;
  double angle = 0.0;
  double log_norm = 0.0;
  // Norm reconstruction: unscaled fields are measured; corrected
  // angle/log_norm and the rounding interval are analytical, not a second scan.
  bool norm_gain_active = false;
  // Final-stage proposal using only this candidate's existing empirical model.
  // This changes the actual rounded gain before the ordinary acceptance check;
  // it does not improve normalized F or certify RSS against a reference.
  bool terminal_h_centered = false;
  float terminal_h_original_gain = 1.0f;
  double terminal_h_model_min_before = 0.0;
  double terminal_h_model_min_after = 0.0;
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
  std::uint64_t native_planes = 0;  // Native streams retained in this candidate.
  double wall_ms = 0.0;  // Includes replay, exchange, validation and decision.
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
struct RunStats {
  // Codec work includes rejected attempts. Trial records distinguish selected work.
  // Quality and these synchronous codec counters are collected in every build.
  std::vector<CompressionTrialStats> compression_trials;
  // All four profiles and internal exact fixtures, in stage order.
  // Independent of profiling; empty when the plan contains no stages.
  std::vector<StageStorageStats> stage_storage;
  std::uint64_t native_compress_calls = 0;
  std::uint64_t native_planes = 0;  // Includes all attempts; selected counts are in trials.
  std::uint64_t native_batched_encode_streams = 0;  // Physical scalar packets submitted.
  std::uint64_t native_batched_reload_streams = 0;
  std::uint64_t native_batched_scan_blocks = 0;
  std::uint64_t native_batched_quality_blocks = 0;
  std::uint64_t native_batch_capacity_blocks = 0;
  std::uint64_t native_max_submitted_batch_blocks = 0;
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
  // ④重叠证据(统计构建):预取交换在组计算推进间隙被推进的次数
  //(结构证据:请求已贴出 + 交替推进;墙钟收益另以基准测)。
  std::uint64_t async_overlap_polls = 0;
  // 误差记录(D3):初始化为0;记录接受候选的
  // 最大实际平面ABS界(精确回退为0)。这是编码界,不是最终态实测误差。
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

  // Stable summary for consumers that only need the run-level outcome. The
  // remaining RunStats fields stay available for diagnostics and codec work;
  // performance fields are only meaningful when performance_collected is true.
  struct Summary {
    std::uint64_t stages = 0;
    std::uint64_t groups = 0;
    std::uint64_t attempted_groups = 0;
    std::uint64_t blocks_materialized = 0;
    std::uint64_t blocks_encoded = 0;
    std::uint64_t bytes_h2d = 0;
    std::uint64_t bytes_d2h = 0;
    std::uint64_t persistent_payload_bytes = 0;
    std::uint64_t persistent_reserved_bytes = 0;
    std::uint64_t device_resident_bytes = 0;
    double init_wall_ms = 0.0;
    double execute_wall_ms = 0.0;
    double host_submit_ms = 0.0;
    double device_ms = 0.0;
    std::size_t compression_trials = 0;
    std::size_t error_bounds = 0;
    bool performance_collected = false;
  };

  Summary summary() const {
    Summary out;
    out.stages = stages;
    out.groups = groups;
    out.attempted_groups = attempted_groups;
    out.blocks_materialized = blocks_materialized;
    out.blocks_encoded = blocks_encoded;
    out.bytes_h2d = bytes_h2d;
    out.bytes_d2h = bytes_d2h;
    out.persistent_payload_bytes = persistent_payload_bytes;
    out.persistent_reserved_bytes = persistent_reserved_bytes;
    out.device_resident_bytes = device_resident_bytes;
    out.init_wall_ms = init_wall_ms;
    out.execute_wall_ms = execute_wall_ms;
    out.host_submit_ms = host_submit_ms;
    out.device_ms = device_ms;
    out.compression_trials = compression_trials.size();
    out.error_bounds = encode_round_error_bounds.size();
    out.performance_collected = performance_collected;
    return out;
  }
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
  std::uint64_t planar_blocks = 0;
  // Plane counts are only for planar blocks; whole Raw/Zero blocks are above.
  std::uint64_t native_planes = 0;
  std::uint64_t raw_planes = 0;
  std::uint64_t zero_planes = 0;
  std::uint64_t interleaved_blocks = 0;  // Single-stream AoS packets.
  // Logical global state metadata, charged once across ranks. There is no
  // persisted whole-state wire format; the gain accompanies this result object.
  std::uint64_t state_metadata_bytes = 0;
  float reconstruction_gain = 1.0f;
};

class SimulationResult {
 public:
  SimulationResult();
  ~SimulationResult();
  SimulationResult(SimulationResult&&) noexcept;
  SimulationResult& operator=(SimulationResult&&) noexcept;
  SimulationResult(const SimulationResult&) = delete;
  SimulationResult& operator=(const SimulationResult&) = delete;

  std::size_t num_qubits() const;

  // 振幅查询:统一乘 global_phase(恰一次;概率与 Z 期望不受影响)。
  std::complex<double> amplitude(std::uint64_t index);
  // 批量振幅:按 BlockId 合并请求,每块只解码一次;返回顺序与输入一致。
  std::vector<std::complex<double>> amplitudes(const std::vector<std::uint64_t>& indices);
  double probability(std::uint64_t index);
  // 二范数:逐块流式,不解出整个状态。
  double norm();
  // Pauli-Z 串期望 ⟨⊗ Z_q⟩:逐块流式;qubits 须互异且 < num_qubits。
  double z_expectation(const std::vector<std::uint32_t>& qubits);

  const RunStats& stats() const;

  // Collective, read-only metadata query, available in every build. Call on all
  // ranks while the execution session is active. No decode, payload transfer or
  // query-cache allocation; intended for use after simulation timing ends.
  StorageSummary storage_summary() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  friend SimulationResult simulate(const Circuit&, const Options&);
  friend SimulationResult make_simulation_result(CompressedState&&, StageDistribution,
                                                 double,
                                                 const RunStats&, const Options&,
                                                 std::uint64_t run_id);
  explicit SimulationResult(std::unique_ptr<Impl> impl);
};

}  // namespace compqsim
