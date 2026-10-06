---
name: qsim-benchmark
description: >
  运行并整理 BMQSim 基准测试：全量 88 用例、算法/位数子集、重复运行与随机顺序、
  断点恢复、baseline 与 optimized 预设对照、开关覆盖组合。用于产出可比较的
  性能数据、验证优化收益、对比不同配置或提交。回退原因定位转 qsim-perf-regression。
---

# BMQSim 基准测试执行

在 `../BMQSim` 执行。一切结论以输出目录中的 `summary.json` / `summary.csv`
及 profiling 产物为准；计时口径区分见[指标口径](references/metrics.md)。

## 标准命令

```bash
# 全量 88 用例
python3 run_benchmark.py --preset optimized --profile off --jobs 4 --output-dir results/full

# 子集（如 Ising、QSVM 30–32 qubits）
python3 run_benchmark.py --preset optimized --profile off \
  --algorithms ising qsvm --min-qubits 30 --max-qubits 32 --output-dir results/subset

# 重复 4 次并随机化顺序（顺序记录在 run_order.json）
python3 run_benchmark.py --preset optimized --profile off \
  --algorithms ising --min-qubits 30 --max-qubits 30 \
  --repeats 4 --randomize-order --seed 42 --output-dir results/ising-repeat

# 中断后恢复（保持原输出目录与参数）
python3 run_benchmark.py --preset optimized --profile off \
  --jobs 4 --output-dir results/full --resume
```

## 可比性规则（违反即数据作废）

1. 对照运行的 GPU 选择、用例范围、重复次数、采集模式必须一致；每轮独立 `--output-dir`。
2. 预设优先级为 **显式 CLI > 预设 > 环境变量 > 默认值**。覆盖单项开关时在命令里写明
   （如 `--preset optimized --pinned-pool off`），并记录进该轮 `manifest.json` 的 settings。
3. `sign-1bit` 与 `sign-2bit` 互斥；`pinned-headroom`、`pinned-pool` 依赖 `pinned-reuse on`；
   关闭容量复用须同时 `--pinned-reuse off --pinned-headroom off --pinned-pool off`。
4. 只测普通耗时时两组都用 `--profile off`，直接比 `summary.csv`；
   需要时间线归因时两组都用 `--profile full`。
5. `--resume` 只有在参数、源码、依赖指纹与必需文件匹配时才复用旧结果，不会静默重跑已完用例。

## 采集模式选择

| 模式 | 用途 | 额外依赖 |
|---|---|---|
| `off` | 纯耗时对比 | 无 |
| `host` | CPU 阶段、锁页分配、同步 | 程序内插桩 |
| `events` | host 数据 + CUDA Event 间隔 | 程序内插桩 |
| `full` | 真实 GPU 活动时间线，跨卡重叠归因 | Nsight Systems |

对照与流水图分析流程见 BMQSim README §3.3 与 §7；对既有数据的重新汇总
（无需 GPU）用 `profile/compare_runs.py --input docs/benchmark_comparison.json`。
