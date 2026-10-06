# 回退归因指南

BMQSim 是两卡、每卡两 stream、FP64 + Bitcomp 压缩的状态向量模拟器。回退通常落在
以下几类，按排查成本从低到高排列：

## 1. 配置不可比（最常见，先排除）

- 两轮预设或开关不同：比对各自 `manifest.json` 的 `settings` 与 `environment`。
- GPU 或卡序不同：`CUDA_VISIBLE_DEVICES` 记录在 manifest 的 environment。
- 源码或依赖不同：manifest 的 `source_sha256`、`build_check`（nvcc/cxx/nvcomp 版本与库哈希）。
- 采集负担不同：`--profile full` 本身有开销，与 `off` 的轮次不可直接比。

## 2. 主机侧（提交/同步/内存）

用 `--profile host` 看 `host_phases.csv`、`allocations.csv`：

- 批次提交与回收节奏（`--async-submit`、`--parallel-host` 的作用域）。
- 锁页分配/释放、池扩容（`pinned-pool` 系列）是否成为阶段。
- `defer-error-sync` 影响的错误检查同步点。

## 3. 设备侧重叠与依赖

必须用 `--profile full` 的真实 GPU 活动区间（NVTX/CUPTI 统一时钟）：

- 同卡门计算与编解码路径的事件依赖（`--gate-exclusive`、`--gate-exclusive-stage`）。
- 两卡重叠：用 `timeline.json` 的各卡活动时间与交集时间；两卡累计活动时间
  **不能相加**为墙钟时间。
- 压缩/解压与传输的占比：`gpu_operations.csv` 按 kernel/copy 分类汇总。

## 4. 数值与符号表示

- `sign-1bit` / `sign-2bit` / byte 改变符号数组体积与带宽需求，n34 时相差 4–8 倍。
- `fast-exp2int`、`fast-sign-init` 影响特定 kernel；逐个开关二分定位
  （组合约束见 qsim-benchmark 可比性规则）。

## 5. 平台层（转交通用 Skill）

| 场景 | 去处 |
|---|---|
| DCU/HIP 上需要指令级、带宽、占用证据 | `dcu-profiler-report` |
| HIP kernel 本身调优 | `hygon-hip-kernel-optimizer` |
| 多卡通信/RCCL | `dtk-rccl` |
| NVIDIA 平台 | 直接用 nsys/ncu 分析 capture 中的 `trace.nsys-rep` |

## 常用命令

```bash
# 从 summary.json 取 capture 路径后重新分析（不重跑模拟）
python3 profile/analyze_profile.py "$BMQSIM_CAPTURE" [--export]

# 两轮带完整时间线的对比
python3 profile/compare_runs.py --baseline results/run-a --optimized results/run-b \
  --output-dir results/comparison

# 流水图（full capture）
python3 profile/plot_timeline.py "$BMQSIM_CAPTURE" --stages 1 --output results/stage1.svg
```
