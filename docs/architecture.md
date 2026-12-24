# CompQSim 架构

> 本文档记录 CompQSim 的稳定设计原则、模块分层、错误模型与依赖不变量。当前协议版本、具体模块文件与实现口径见 [implementation.md](implementation.md)；历史重构记录与基线归档见 [history/](history/)。

## 设计概要

CompQSim 以**压缩态为系统主体**：

- 量子态由编码块（`CompressedBlock`）组成并**持久存在**；
- 稠密振幅只在设备侧**工作集内临时物化**；
- 跨 rank 与跨节点**只传输编码载荷**。

执行模型为**一卡一 MPI rank 的 SPMD 分布式**：单进程直跑即 singleton，与多 rank 走同一执行路径。三类独立构建分离为：Debug（`CONTRACT_CHECKS=ON, PROFILING=OFF`）、Release（`CONTRACT_CHECKS=OFF, PROFILING=OFF`，正式计时唯一路径）与 Release Profiling（`CONTRACT_CHECKS=OFF, PROFILING=ON`，采集行为指标）。压缩质量验收及其必要通信在所有构建中均执行。

生产状态与门运算采用 FP32，AoS/SoA 配置使用各自原生工作集（8 字节/复振幅）；公开角度、查询结果与质量归约采用 FP64。

## 执行流水线

```text
Circuit(不可变;各 rank 独立构造 —— 一致性是调用前提,
   │        启动摘要 Allreduce 校验全构建执行)
   │  语义化简(CPU 确定性预处理:已知状态传播消除确定性冗余门,
   │        P/CX 段异或符号传播证明相位严格抵消;原位替换为 I 保持
   │        ops 长度/位置)
   │  Planner(mixing 驱动,两遍;条件位留 Outer;含通信/压缩/工作区
   │        联合成本评估的候选选择;确定性纯函数)
   ▼
ExecutionPlan(StageOp 有序模板,计划拥有局部化数据)
   │  装配(分布式 simulate,SPMD 集体):
   │    会话检查 → 设备绑定(一次性解析 -1=auto)
   │    → [契约]节点内物理唯一性 → [契约]指纹校验 → context 创建
   │    → run_id 分配(前置守卫后;存储集合身份)→ 初始化 → 窗口执行
   │    → codec/阶段质量归约缓存 + [profiling]扩展统计归约
   ▼
CompressedState(本地持有集合门面;块表唯一存在于 MemoryManager
   │    的存储集合,按 run_id 划分;无固定 Owner —— 当前分布 =
   │    初始轮转或最近 Stage 的 executor 分布,holder(b)=executor(group(b)))
   │  每 Stage 按组序切有界窗口(每 executor ≤1 组;窗口宽度与跨阶段
   │    预取可行性分别经全局 MIN 与 AND 归约协商):
   │    输入交换(旧持有者→executor;请求在 begin 内贴出,可与计算重叠)
   │    → GroupOperation(推进式编码:守护→压缩决策→长度→分配→persist;
   │      输出独立于临时编码缓冲,按实际长度驻留设备/Host)
   │    → 下一窗口预取;S3 启用时可用第二工作集重叠相邻组
   │    → [压缩控制]整阶段质量归约,共同提交候选态(逐批超额已回退精确包)
   ▼
SimulationResult(拥有本 rank 持有集合 + 最终分布描述;查询为文档化
  集体调用,振幅取回 root=当前持有者;[契约]digest 校验;运行统计归约
  缓存,stats() 恒纯本地)
```

S3 的启用条件、输入生命周期和上游合并记录见 [S3 流水说明](integration/s3-develop-handoff.md)。

## 错误模型

`simulate()` 与查询的失败边界（全构建一致）：

- **守卫 / 已协调配置类失败**（`UniformConfigError` 封闭站点：设备解析、规划配置、准入 `w==0`）→ 普通返回（CLI 退出码 0/1/2 契约）；
- **其余执行类失败**（可能单 rank 的分配 / HIP / MPI / 协议错误）→ 本 rank 诊断 + `MPI_Abort(42)`，不承诺回滚与错误调用可检测。

压缩控制没有整阶段重试：窗口内逐批不合证书的包直接回退精确包，阶段统一提交；整阶段证书/审计仍不通过属于执行失败（协调中止），不保留输入重试路径。

## 模块分层与职责

系统保持 9 个核心模块的无环分层架构（详细实现内容见 [implementation.md](implementation.md)）：

- `include/compqsim/`：公开接口（MPI-free、HIP-free）。
- `src/core/`：持久布局、索引、基础类型与选项校验（仅依赖自身与公开头）。
- `src/frontend/`：产出统一 `Circuit` 的薄前端（Builder、QASM2、门目录与校验）。
- `src/planner/`：电路语义化简与 `Circuit → ExecutionPlan` 确定性规划。
- `src/state/`：逻辑块身份与本地持有集合门面（`CompressedState`、`BlockPlacement`）。
- `src/compression/`：块格式 `v5` 元数据、容量上界、质量账本与 HIP-free 窗口选择器。
- `src/memory/`：本地编码存储唯一权威（Host/Device 池、按 `run_id` 存储集合、容量预约与受控降级）。
- `src/communication/`：通信层（MPI 头唯一所在，协议 `RCL1` + RCCL 双 arena 波次状态机）。
- `src/runtime/`：分布式执行装配、窗口准入/流水线、阶段分布与分布式查询。
- `src/backend/` 与 `src/backend/hip/`：数值计算契约、设备能力与 HIP 门/编解码/通信实现。

## 依赖方向守卫

`scripts/check_deps.sh` 守卫以下边界（挂进 ctest）：

- **头文件边界**：HIP 头只允许出现在 `src/backend/hip/`、`tests/hip/` 与 `benchmark/`；外部 `hipPFPL` 头全禁；MPI 头只允许出现在 `src/communication/` 与 `tests/mpi/`。
- **一级模块禁止边**（按 `src/` 一级目录核对，无基线例外）：
  - `core` 禁止依赖 `frontend`、`planner`、`state`、`compression`、`communication`、`runtime`、`backend`、`memory`；
  - `frontend` 禁止依赖 `backend`、`runtime`、`communication`、`memory`、`state`、`planner`；
  - `planner` 禁止依赖 `backend`、`runtime`、`communication`、`memory`、`state`、`compression`；
  - `state` 禁止依赖 `communication`；
  - `compression` 禁止依赖 `runtime`、`planner`；
  - `memory` 禁止依赖 `backend`、`runtime`、`frontend`、`planner`、`state`、`communication`；
  - `communication` 禁止依赖 `backend`、`planner`、`frontend`、`state`、`runtime`、`memory`（载荷操作经 `PayloadTransferPort` 由 `runtime` 适配器注入）；
  - `backend` 禁止依赖 `runtime`、`communication`。
- **链接期工厂唯一性**：由 `CMakeLists.txt` 能力矩阵集中选择（HIP=OFF 时 stub 编入 `compqsim`，ON 时唯一实现在 `compqsim_hip`；`COMPQSIM_WITH_MPI=OFF` 时由 core 内 stub 编译期互斥提供，明确报错不伪造结果）；重复/缺失定义由链接器报错，不在文本层重复守卫。
- **旧符号禁止守卫**：已删除的旧 IPC/打包/交换符号在源码中保持零命中。

## 数值验收分级

1. **字节精确**：当前 FP32 Raw 搬运、零误差编解码和拆分/拼接，包括 signed zero；有损 codec 的字节稳定性按实际用例单独检查。
2. **FP32 门数值**：对独立 FP64 解释器 / MQT 金值按预设 FP32 舍入容差检查振幅、范数与相位，覆盖门 kernel、不同 `b`/`g` 和真实分布式执行。
3. **压缩误差**：四配置先真实解码验收逐分量 ABS，再按累加或 RSS 的既定 H 模型整阶段验收；`COMPQSIM_NORM_AUDIT=1` 额外记录每阶段 `gate_log_norm_ratio` 与 `codec_log_norm_ratio`。具体配置与边界见 [fidelity-profiles.md](fidelity-profiles.md)。
