---
name: qsim-debug
description: >
  排查 BMQSim 构建、运行与采集失败：编译/链接错误、环境缺失（CUDA、nvCOMP、
  cuFile、NVTX）、GPU 不足、运行崩溃或结果错误、profile_incomplete、resume 不复用。
  用于用例 failed 且原因不明的场景。正确性通过后的重跑用 qsim-test。
---

# BMQSim 故障排查

在 `../BMQSim` 执行。按证据链定位，不要先改代码：每个失败状态都有对应的日志文件。

## 定位顺序

1. **状态语义**：查该轮 `summary.json` 中用例的 `status`——
   `translating_failed`（QASM 转换失败）/ `compiling_failed`（编译失败）/
   `run_failed`（进程崩溃）/ `failed`（退出但未通过判定）/ `profile_incomplete`
   （运行通过、采集不完整）。`error` 字段带异常摘要。
2. **看对应日志**：编译错误在输出目录 `build/<case>.log`；运行问题看该用例
   `.txt` 日志与 `returncode`；采集问题看 capture 内 `coverage.json`、`run.log`、`export.log`。
3. **预检结论**：`preflight.json` 区分工具链、设备、资源三类原因。
4. 仍不明时对照[分诊表](references/triage-map.md)与 BMQSim README §10。

## 开关二分法

所有性能优化默认关闭、逐项独立开关，因此任何 optimized 下的异常都可以二分：

```bash
# 全关（等价 baseline 行为）确认基础路径
python3 run_benchmark.py --preset baseline --profile off \
  --algorithms <algo> --min-qubits 24 --max-qubits 24 --output-dir results/dbg-base

# 从 optimized 逐项关闭嫌疑开关，或从全关逐项打开
python3 run_benchmark.py --preset optimized --pinned-pool off --profile off ... --output-dir results/dbg-nopool
```

注意组合约束：`sign-1bit`/`sign-2bit` 互斥；`pinned-headroom`、`pinned-pool`
依赖 `pinned-reuse on`；`--profiling-build off` 必须配 `--profile off`。
组合参考 BMQSim docs/CHANGES_FROM_BASELINE.md §8。

## 边界

- 是"结果数值不对"而不是"跑挂了"时：确认用例不含测量/reset/经典反馈语义（未完整实现），
  并核对两轮 `manifest.json` 的 `source_sha256` 是否本就不同。
- CUDA→DCU 移植中的编译/链接错误转 `cuda-adapt`（能力边界先查 `dtk-compat`）；
  DTK 环境问题转 `dtk-env-usage`。
