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

// 运行统计。三时间口径:墙钟(端到端)、Host 提交(入队耗时)、
// 设备事件(GPU 活动区间)——压缩器内部存在同步,局部耗时不可相加。
struct RunStats {
  // 计数
  std::uint64_t stages = 0;
  std::uint64_t groups = 0;  // 逻辑组数:计划覆盖的全部组(含零跳过组)
  // 物化口径:写入稠密工作集的输入块次。零证书输入经 memset 物化(无
  // 上传/解码)仍计入 —— 物化发生了,只是省去搬运与 codec 解码;整组
  // 零跳过的组不物化任何输入,不计入。
  std::uint64_t blocks_materialized = 0;
  std::uint64_t blocks_decoded = 0;  // 实际 codec 解码调用块次(零输入 memset 不计)
  std::uint64_t blocks_encoded = 0;  // 编码写回的块次(零证书输出无载荷,不计)
  std::uint64_t encode_calls_raw = 0;
  std::uint64_t encode_calls_hipszp = 0;
  std::uint64_t raw_fallbacks = 0;  // 有损 codec 越支持域/更大而落 Raw 的块次
  // 零跳过计量(逻辑/物理分离):整组跳过的组数及其输出块数;编码守护
  //(max_abs==0)产生的零证书输出块数;混合组中经 memset 物化的零输入
  // 块次(省去上传/解码,物化仍计入 blocks_materialized)。
  std::uint64_t groups_zero_skipped = 0;
  std::uint64_t blocks_zero_from_skip = 0;
  std::uint64_t blocks_zero_from_guard = 0;
  std::uint64_t zero_input_memsets = 0;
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
  std::uint64_t async_overlap_polls = 0;  // 提交期新旧载荷共存峰值
  // S3 执行器计量(与统计开关无关的进程内计数):PersistTask 满导致的
  // 等待块次;峰值并发编码通道占用;预算增量不足退化为单组推进的次数。
  std::uint64_t persist_task_waits = 0;
  std::uint32_t peak_lanes_busy = 0;
  std::uint64_t degraded_admissions = 0;
  // 误差记录(D3):每个编码轮次的约定误差界(含初始化轮;rel 模式 =
  // 该轮各块解析后实际绝对界的最大值,见 round_codec_eb_max)。
  std::vector<double> encode_round_error_bounds;
  // 轮内在途累计器(运行时内部用,非对外统计):当前轮各编码块解析后
  // 实际绝对界的最大值;驱动在轮开始时复位、轮末推入
  // encode_round_error_bounds。不参与跨 rank 归约。
  double round_codec_eb_max = 0.0;
  // 时间(毫秒)
  double init_wall_ms = 0.0;
  double execute_wall_ms = 0.0;
  double host_submit_ms = 0.0;
  double device_ms = 0.0;
  // 性能统计可用性:仅 COMPQSIM_ENABLE_PROFILING 构建采集并
  // 在 simulate() 集合区归约;false = 上方计数/时间未采集(不以全零冒充
  // 有效结果,也不把本 rank 局部值当全局值)。误差界与此开关无关(恒记录)。
  bool performance_collected = false;
};

class SimulationResult {
 public:
  SimulationResult() = default;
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
