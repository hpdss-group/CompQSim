// Options:运行配置。生产执行路径唯一 = HIP + MPI 分布式引擎;CPU 解释器
// 只作为测试参考存在,因此不再有 backend 选择字段。
//
// 字段语义(0 值 = 使用默认,见 planner::resolve_plan_config 与 runtime):
//   - device_id:-1 = auto(进入执行/查询上下文前一次性解析:可见设备数
//     == 1 → 设备 0;否则 local rank;见 runtime/device_binding.hpp);
//     ≥ 0 = 显式覆盖(校验 < 可见设备数)。默认 -1。
//   - block_qubits:持久分块位宽 b;0 ⇒ min(n, 16)。
//   - group_qubits:工作集总位宽上限(= b + 额外高位数);0 ⇒ min(n, 22)。
//     工作集字节 = 8 * 2^group_qubits。
//   - codec:"raw" | "hipsz" | "pfpl" | "pfpl_raw" | "pfpl_xor" | "pcodec"。
//     默认 pfpl_raw;生产态及门工作集均为 FP32 AoS。
//   - error_control:有损编码使用 ABS、每阶段 RMS 或 basic fidelity model。
//     默认 fidelity,目标 .999;Raw 恒等保存,忽略误差控制参数。
//   - abs_error_bound:ABS 模式每实分量的误差参数,必须 > 0 且有限。
//     planar 路径真解码检查严格界；原 hipSZ interleaved 路径保留原生
//     量化守护与异步编码，不额外真解码验证 FP32 算术舍入误差。
//   - rms_tolerance:RMS 模式每阶段相对 L2 界;默认 1e-3。
//   - fidelity_target:未归一化重叠 H 的目标,通过累计角度及范数预算
//     约束压缩误差;该模型不包含 FP32 门计算舍入误差。
//   - device_memory_budget_mb:设备显存预算(MiB);0 ⇒ 按设备当前空闲。
//   - host_memory_budget_mb:Host 内存预算(MiB):会话内本 rank 的 Host 层
//     总占用(持久载荷池+池空闲保留+pinned staging+查询缓存);超限时先
//     回收池空闲保留再判定。0 = 不检查。判定按本 rank 分片,在
//     初始化后与每个窗口提交点检查;0 ⇒ 不检查,仅统计峰值。
//   - aggregate_blocks / aggregate_bytes:通信打包阈值(K 块 / 整条消息
//     字节上限 B,含消息头与全部块信封;单块可超 B 独立成包)。纯性能
//     参数,不影响数值结果、不进计划指纹。
//   - window_host_budget_mb:有界组窗口的 Host 缓冲预算(MiB);0 ⇒ 不限
//     (窗口仅受每 executor 一组的结构性约束)。纯性能参数。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace compqsim {

enum class ErrorControl { kAbsolute, kRms, kFidelity };
// Experimental proposal searches; all retain the same fidelity acceptance rule.
enum class FidelitySearch { kBaseline, kGentle, kFinalSearch, kCombined };
enum class FidelityProposal { kPlaneRms, kAbsolute };
// Layout of the stream passed to the codec under H control. The gate working
// state remains AoS; interleaved RMS proposals use all 2N scalar components.
enum class FidelityLayout { kPlanar, kInterleaved };
// Predict the next stage's first proposal from accepted roundtrip quality.
enum class FidelityPredictor { kBaseline, kFeedback, kCalibrated };
// hipSZ ABS can preserve the original interleaved stream or use two planes.
// Fidelity has its own layout selection and always measures roundtrip quality.
enum class HipSZLayout { kInterleaved, kPlanar };

struct Options {
  int device_id = -1;
  std::size_t block_qubits = 0;
  std::size_t group_qubits = 0;
  std::string codec = "pfpl_raw";
  double abs_error_bound = 0.0;
  ErrorControl error_control = ErrorControl::kFidelity;
  HipSZLayout hipsz_layout = HipSZLayout::kInterleaved;
  double rms_tolerance = 1e-3;
  double fidelity_target = .999;
  // Opt-in experiment: gentle rejection and/or at most two final-stage probes.
  // Explicit host/device/window budgets disable the optional final-stage probes.
  // The baseline acceptance certificate and H target are unchanged.
  FidelitySearch fidelity_search = FidelitySearch::kBaseline;
  // Absolute proposals use one component bound across every block/plane.
  // The initial factor 1.5 gives this bound; rejection/search scales it by f/1.5.
  // The factor is inherited across stages and reset after exact fallback.
  FidelityProposal fidelity_proposal = FidelityProposal::kPlaneRms;
  FidelityLayout fidelity_layout = FidelityLayout::kPlanar;
  FidelityPredictor fidelity_predictor = FidelityPredictor::kBaseline;
  double fidelity_abs_error_bound = 0.0;
  // Experimental fused subtractive dither; FP32 PFPLraw + interleaved H only.
  // Packet keys are logical stage/attempt/scalar identities, persisted in-band.
  bool pfpl_dither = false;
  bool pfpl_dither_preserve_zero = false;
  // Experimental packet selection: -1 disables; [0,1] selects PTD2 when the
  // input contains exact signed zeros and their scalar fraction meets this.
  double pfpl_dither_zero_threshold = -1.0;
  std::uint64_t pfpl_dither_seed = 0;
  std::size_t device_memory_budget_mb = 0;
  std::size_t host_memory_budget_mb = 0;
  std::size_t aggregate_blocks = 8;
  std::uint64_t aggregate_bytes = std::uint64_t{4} << 20;  // 4 MiB
  std::size_t window_host_budget_mb = 0;

  // 校验配置(纯静态检查,不依赖电路规模);非法时抛 std::invalid_argument。
  void validate() const;
};

}  // namespace compqsim
