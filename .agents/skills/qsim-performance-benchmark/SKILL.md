---
name: qsim-performance-benchmark
description: 复现或审核 CompQSim 门内核、电路和多卡性能，执行同条件 A/B，评估跨模拟器结果的可比性。核对节点空闲、数值验收和计时范围。
---

# CompQSim 性能对比

先确定测量目标和范围。做 A/B 时明确基线、候选和允许变化的因素。仅审核已有结果时核对原始记录、输入和构建身份，无需重新启动作业。
缺陷复现与正确性回归用 [qsim-test](../qsim-test/SKILL.md)。

## 选择现有协议

| 问题 | 入口 | 结论边界 |
| --- | --- | --- |
| 单门索引、线程配置、位置或规模 | [门基准](../../../benchmark/gate_kernel/README.md) 的 `compqsim_gate_bench` | 连续提交的 HIP event 设备时间与 Host 提交时间分列。恢复、采样和自检在计时外。自检失败的数据不可用 |
| 电路级收益、压缩率或容量 | [电路基准](../../../benchmark/circuit/README.md) 的 `compqsim_circuit_bench` | `wall_ms` 取最慢 rank 的 simulate 时间，含内部初始化和检查。查询、独立验收在计时外 |
| 多电路末态对比 | [corpus_bench.py](../../../benchmark/circuit/scripts/corpus_bench.py) | 核对清单、输入哈希与有效压缩配置。设置变化用新结果目录 |
| 固定 20q 多卡验收 | [multicard_acceptance.py](../../../benchmark/circuit/scripts/multicard_acceptance.py) | 使用固定 synth 输入、b16/g18、预设阶段数和参考哈希。逐 rank 数、策略及重复核对验收项，列出缺测组合 |

`corpus_bench.py` 默认执行 `run`。传入 `--selection` 和 `--results` 后，用 `--dry-run` 预览选例。
仅汇总已有结果时显式用 `--action summarize`，它会写汇总文件。只读审核直接检查已有文件。
执行矩阵时用 `--runner` 和 `--reference-exporter` 指定程序，注意与多卡验收脚本的参数名不同。

## 测量前

- 先按 [开发指南](../../../docs/development.md) 配置工具链。构建项目基准目标时开启 `COMPQSIM_BUILD_BENCHMARKS=ON`。
  单门需要 HIP，电路需要 HIP、MPI 与 RCCL。`compqsim_reference_export` 可在 CPU 上构建。
  CTest 的辅助程序测试只验证工具逻辑。实际基准目标见 [基准总览](../../../benchmark/README.md)。
- 对比不同版本时分开构建和存放输出。记录提交、相关未提交差异、二进制路径与哈希、构建开关、设备与工具链。
  多卡脚本会搜索多个构建目录，直接执行时用 `--bench` 指定已核实的产物，需要生成参考态时用 `--reference-export` 指定导出程序。
  通过 `extended` 启动时先核实自动选择路径。`COMPQSIM_RUN_ACCEPTANCE=1` 会在 CTest 之后单独运行，`-R` 不限制该步骤。
- 对照实验除研究变量外固定适用条件，包括输入哈希、seed、位序、精度、误差预算、分块与分组、设备及内存预算、rank 映射、绑定、输出和计时范围。
  检查实际生效的配置。扩展性研究明确记录随 rank 数变化的因素。
- 运行设备任务前遵守项目共享锁规则。每次性能测量前执行 `bash scripts/check_nodes_idle.sh`。
  无参数仅查本机，多节点时追加全部远端主机参数。保留探测日志，并核对活动作业、进程和设备占用。
  节点忙、不可达或状态不明时换空闲节点并重新检查，无法确认则标记 BLOCKED。不得终止他人任务或放宽门槛。
- 先通过对应语义回归。正式电路速度结果配套同二进制、同输入的独立验收。
  `--verify ref-h` 检查原始 H，`--verify ref` 还提供归一化 F、相位对齐 L2 和范数。
  `--verify none` 仅表示跳过独立验收。压缩路径按 [数值判据](../qsim-test/references/quantum-correctness.md) 检查实际保留的编码流。

## 比较和报告

- 固定预热、重复、同步和缓存条件。区分冷启动与稳态。对比时交替执行 A/B 与 B/A，按噪声需要补 A/A。
  保留逐样本记录、median、IQR、基线和候选的绝对值。耗时加速比为基线中位数除以候选中位数。
  同步多 rank 样本先取该轮最慢 rank，再汇总。收益落在噪声内时注明无法确认。
- 电路级报告按验收模式列出 H、F、范数偏差、可测的峰值内存和压缩率。末态 CR 使用 FP32 Raw 字节除以完整序列化状态字节，含元数据。
  阶段 CR 使用完成阶段的等权调和平均。保留 CR 小于 1、数值失败、OOM 和超时记录，缺失计数标为不可用。
- CompQSim 正式计时使用 Release，关闭 `COMPQSIM_ENABLE_CONTRACT_CHECKS` 和 `COMPQSIM_ENABLE_PROFILING`，不附加 profiler。
  行为统计另用开启 profiling 的 Release 构建。需要解释瓶颈时用 [dcu-profiler-report](../dcu-profiler-report/SKILL.md)，
  核对 `performance_collected` 后再解读扩展统计。分别报告单门与端到端收益。
- 对外比较须说明模拟器版本、转译与门分解、精确或近似算法、采样与输出语义、资源及计时边界。
  校验各实现的等价输入和结果。无法对齐时分组报告，缺少可运行适配器时列出缺口，避免推断排名。
- 附可复现命令、空闲检查、原始 CSV/JSONL、验收日志与失败原因。结论仅覆盖实际完成的设备、规模和电路。
