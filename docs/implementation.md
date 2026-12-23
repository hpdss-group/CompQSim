# CompQSim 当前实现与协议说明

> 本文档记录当前代码库的具体实现口径、协议版本与已落地优化。稳定原则与分层不变量见 [architecture.md](architecture.md)；历史演进与基线见 [history/](history/)。

## 协议与数据格式版本

- **持久块格式 `v5`**：`BlockMeta` 与持久表示变体 `CodecParams`（`RawParams` / `ZeroParams` / `StructuralParams` / `InterleavedParams` / `RealParams` / `OrbitAliasParams`）随块保存，含 `v5` 版本号、FP32 与误差界。表示为封闭枚举 `Representation`（`raw=0`, `zero=1`, `structural=2`, `quantized=3`, `real=4`, `alias=5`, `lossy_product=6`），`v4` 及旧编号一律拒绝。
- **模板载荷 `v2`**：精确 `Product` 使用 `kStructural`，有损 `Product` 使用 `kLossyProduct`；`Constant`/`Sparse`/`Product` 子类编码在模板载荷头。Native 载荷恒为 AoS，`b>16` 时带 `uint32` 子包计数与 `{offset, error_bound}` 目录。
- **跨 rank 线协议 `RCL1`**：由 `src/communication/rccl_directory.*`、`bulk_wave_plan.*` 与 `rccl_exchange.*` 实现。目录经 MPI NBX + 全局波数 `W` 协商，数据面统一走 RCCL 双 arena 波次状态机（`R=1` 走本地路径）；旧线协议与旧 IPC 路径已彻底删除。

## 模块当前实现清单

| 目录 | 当前核心内容 |
|---|---|
| `src/core/` | `types`、`StateLayout`、拆分/拼接、`ws_local_bit`、`Options::validate` |
| `src/frontend/` | Builder、QASM2 子集解析、门目录/校验/dump |
| `src/planner/` | `circuit_simplifier`（已知状态传播 + P/CX 符号相位抵消，原位 `I` 替换）、mixing/condition 门语义分析、两遍贪心、`plan_candidates()`（联合评估通信/压缩/工作区执行成本，延迟 `refine_cuts()` 至 Top-1 的 1.20× 候选）、结构与电路覆盖校验 |
| `src/state/` | `CompressedState`（`publish`/`retract`/`for_each_held`）、`BlockPlacement`（初始轮转分布） |
| `src/compression/` | `BlockMeta` + 表示变体、容量上界公式、`CompressedBlock`（move-only 租约持有者）；`quality/` 为质量矩/账本/组重认证/原子安装与 HIP-free 窗口选择器（`window_encoder`）唯一模块 |
| `src/memory/` | `MemoryManager`（Host/Device 池、按 `run_id` 存储集合=唯一块表、受限 best-fit 选槽、容量预约、OOM 回收重试与 Host 降级、四口径核算）、`DeviceAllocator` 接口 |
| `src/communication/` | `RCL1` 目录（`rccl_directory`）、全局波数切片（`bulk_wave_plan`）、`BlockExchange` 契约、`RcclBlockExchange`、`LoopbackNetwork`、`mpi_session`（会话唯一持有 `DeviceBulkTransport`） |
| `src/runtime/` | 分布式 `simulate` 装配、分片初始化、`GroupOperation`（推进式组执行）、`window_driver` / `window_pipeline`（有界窗口 + 一窗口预取 + 跨阶段预取）、`window_admission`（全局 `MIN` 宽度 + `AND` 预取可行性）、`schedule_cost` / `schedule_cost_native`（联合成本评估）、`StageDistribution`、`plan_digest`、`device_binding`、`distributed_result` |
| `src/backend/hip/` | `gate/` FP32 `apply_gates`（28 个 kernel，含融合 tile 路径）；`codec/` 编解码与 `engine/` 原生压缩器；`session/` `ExecutionContext`（预算/staging/计时）、`scale_working_set`、FP64 质量归约；`comm/` `RcclTransport`（双 arena、单流、非阻塞 comm、波次状态、单块 pinned staging） |

## 预算与内存回收口径

- **`device_memory_budget_mb`**：会话内该设备总占用上界（工作集 + scratch + 持久池 + 预约 + 查询设备资源；`0` 表示自动预算 `占用 + max(0, 空闲 − 安全余量)`）。空闲保留仅与租出同一选槽规则兼容的槽（设备层受限 best-fit：容量 ∈ `[需求, 2×需求]`）可复用，不兼容空闲在准入时先回收。自动预算空闲读数按 1s 窗口缓存，窗口内以池自身物理净增校正，外部登记变化即失效重采样。
- **OOM 恢复契约**：设备物理申请 OOM 时刷新实际状态 → 回收该设备空闲 → 重新准入 → 最多重试一次，仍失败则降级 Host；普通设备错误原样上抛。
- **`host_memory_budget_mb`**：本 rank Host 层占用（持久 + 池保留 + staging + 查询缓存，超限先回收空闲）。
- **`window_host_budget_mb`**：单窗口瞬态（发送/接收/输出暂存）。执行与查询共享同一账本。

## 状态归属与窗口编解码管线

- **Group 一致性边界**：阶段质量按本 rank 物理块序直索引（`begin_group`/`end_group` 成对绑定）；组预算以 `WindowBudgetLedger::GroupCredit` 值快照逐批结算、整组一次提交。同卡配对与组内别名路径共用 `compression/quality` 的整组提案（`apply_alias_proposals`）整组认证与原子安装。
- **窗口三方选择**：`Template`/`Real`/`Generic` 由 HIP-free `compression/quality/window_encoder` 统一决策。结构模板提名顺序为 `Zero → Constant → Sparse → Product`（电路先验逐阶段传播、一次标量最小二乘拟合、FP32 实际重建）。
- **统计与三类构建**：`RunStats` 始终记录原生压缩调用、ABS 拒绝、编解码和验收耗时、逐轮容差及候选轨迹；Release Profiling（`COMPQSIM_ENABLE_PROFILING=ON`）额外记录执行计数、传输字节、内存峰值与扩展耗时（`performance_collected=true`）。

## 仍预留的扩展接缝

- 门融合与 `k` 参数扩展；
- 局部性调度（executor 选择策略与组计算解耦）；
- 跨 Stage 保留稠密工作集 / 跳过重编码；
- 传输分片重组、消息校验和与 shots 采样。
