# 指标口径与输出文件

权威来源：BMQSim README §8。引用数字时必须先确认口径，混用三种时间是常见错误。

## 三种时间

| 时间 | 包含内容 | 来源字段 |
|---|---|---|
| 模拟时间 | 分区、门执行、数值转换、压缩/解压、传输、同步及模拟范围内的分配清理 | `summary.json` 的 `simulation_ms`（来自程序日志） |
| 目标进程时间 | 整个模拟器进程：初始化、模拟、清理、退出 | `wall_seconds` |
| 整轮任务时间 | 另含电路生成、编译、采集收尾、SQLite 导出与分析 | 整轮目录的时间戳差，一般不用于对比 |

注意：profiling 汇总 `cases.csv` 的 `simulation_ms` 来自插桩范围，与日志值存在
计时边界和打印精度差异；同名列旁的 `logged_simulation_ms` 保留日志值。对比时只用同一种来源。

## 跨卡重叠的坑

- 跨 GPU 重叠必须用 `--profile full` 的统一 NVTX/CUPTI 时钟下真实活动区间交集；
  CUDA Event 记录的是 stream 经过时间，不能用于跨卡重叠结论。
- 两卡累计活动时间、主机等待时间可能相互重叠，**不能相加为墙钟时间**。
- 资源采样（`resources.csv`）用于观察内存/CPU/GPU 状态，不用于精确重叠计算。

## 输出文件速查

| 文件/目录 | 用途 |
|---|---|
| `preflight.json` | 工具链、设备、资源预检查结果 |
| `manifest.json` | 实际参数、环境、构建命令、源码/依赖校验值（复现一轮的依据） |
| `run_order.json` | 用例及重复的执行顺序 |
| `summary.json` / `summary.csv` | 逐用例状态、返回码、模拟及进程时间 |
| `sources/` `executables/` `build/` | 生成源码、二进制、编译日志 |
| `scratch/` | 默认 SSD 溢出文件 |
| `cases/<case>/<capture>/` | 每次 profiling 的原始记录与派生统计 |
| `profile.json` `host_phases.csv` `allocations.csv` | 插桩元数据、CPU 范围、分配释放记录 |
| `trace.nsys-rep` `trace.sqlite` | Nsight 原始报告与可重导出的 SQLite |
| `host_summary.csv` `gpu_operations.csv` `stages.csv` | 主机汇总、GPU 活动、阶段统计 |
| `cases.csv` | 本轮 profiling 逐用例阶段耗时汇总 |
| `coverage.json` | 采集完整性；`profile_incomplete` 时先看它 |
| `timeline.svg` `timeline.json` | 流水图及活动指标 |

默认目录：普通运行 `results/benchmark/`，采集运行 `results/profiling/<timestamp>/`；
`results/` 下产物不入版本管理。
