---
name: qsim-perf-regression
description: >
  定位并解释 BMQSim 性能回退或差异：对照运行复核、轻量数值 diff、
  host/events/full 时间线归因、流水图与阶段统计。用于"变慢了"、收益停滞、
  需要解释时间花在哪、验证优化是否真实生效。跑基准本身用 qsim-benchmark。
---

# BMQSim 性能回退定位

在 `../BMQSim` 执行。原则：先确认两轮可比（预设、GPU、范围、重复数、采集模式一致，
见 qsim-benchmark 的可比性规则），再谈差异；每一步结论都要落到具体产物文件。

## 流程

1. **轻量 diff**：两轮都是 `--profile off` 时，直接比 `summary.json`：

   ```bash
   python3 <skill>/scripts/diff_summary.py results/run-a/summary.json results/run-b/summary.json
   ```

   输出逐用例 `simulation_ms` 变化与状态差异。只有部分用例回退时，按算法、
   qubit 数、阶段聚集情况缩小可疑面。
2. **归因采集**：对可疑用例用 `--profile full` 重新采集两组（保持一致），
   然后 `profile/compare_runs.py --baseline ... --optimized ... --output-dir ...`
   得到逐例加速比与活动指标；host/events 模式按需用于主机阶段与事件间隔。
3. **时间线定位**：`profile/plot_timeline.py "$BMQSIM_CAPTURE" --output results/timeline.svg`
   （可加 `--stages N` 聚焦单阶段）。看 CPU 行（含阻塞的 API 区间）与 GPU 行
   （仅真实 kernel/copy/memset）的分界，判断瓶颈在提交、编解码、传输还是同步。
4. **平台层深挖**：需要指令级/带宽证据时，NVIDIA 平台用 nsys/ncu 直接分析 capture；
   已移植到 DCU/HIP 的代码转交 `dcu-profiler-report`（XProf/XCompute 或 hipprof），
   kernel 级优化转交 `hygon-hip-kernel-optimizer`。跨卡通信问题转 `dtk-rccl`。

## 判读要点

- 计时口径与"不能把两卡活动时间相加"等陷阱见[归因指南](references/attribution-guide.md)
  与 qsim-benchmark 的[指标口径](../qsim-benchmark/references/metrics.md)。
- 优化开关是否真的生效：检查该轮 `manifest.json` 的 settings 与
  `environment`，不要相信"命令里写了"。
- 单用例抖动先看 `--repeats` 多次结果与 `run_order.json`，排除调度噪声后再下结论。
