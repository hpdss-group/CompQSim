# CompQSim 架构

## 设计概要

CompQSim 以**压缩态为系统主体**：

- 量子态由编码块（`CompressedBlock`）组成并**持久存在**；
- 稠密振幅只在设备侧**工作集内临时物化**；
- 跨 rank 与跨节点**只传输编码载荷**。

执行模型为**一卡一 MPI rank 的 SPMD 分布式**：单进程直跑即 singleton，与多 rank 走同一执行路径。构建制度为两固定 HIP 构建——Debug = 契约检查 + 宿主净化器，Release = 正式路径；Release 默认关闭契约诊断和可选 profiling，压缩质量验收及其必要通信在两构建中均执行。

生产状态与门运算采用 FP32，AoS/SoA 配置使用各自原生工作集（8 字节/复振幅）；公开角度、查询结果与质量归约采用 FP64。

## 执行流水线

```text
Circuit(不可变;各 rank 独立构造 —— 一致性是调用前提,
   │        启动摘要 Allreduce 校验全构建执行)
   │  语义化简(CPU 确定性预处理:已知状态传播消除确定性冗余门,
   │        P/CX 段异或符号传播证明相位严格抵消;原位替换为 I 保持
   │        ops 长度/位置)
   │  Planner(mixing 驱动,两遍;条件位留 Outer;确定性纯函数)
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
   │  每 Stage 按组序切有界窗口(每 executor ≤1 组;瞬态足迹 + 持久集中
   │    增量经打包 MIN 决定共同范围与预取位):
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

simulate() 与查询的失败边界（两构建一致）：

- **守卫 / 已协调配置类失败**（`UniformConfigError` 封闭站点：设备解析、规划配置、准入 w==0）→ 普通返回（CLI 退出码 0/1/2 契约）；
- **其余执行类失败**（可能单 rank 的分配 / HIP / MPI / 协议错误）→ 本 rank 诊断 + `MPI_Abort(42)`，不承诺回滚与错误调用可检测。

压缩控制没有整阶段重试：窗口内逐批不合证书的包直接回退精确包，阶段统一提交；整阶段证书/审计仍不通过属于执行失败（协调中止），不保留输入重试路径。

## 模块与职责

| 目录 | 职责 | 当前内容 |
|---|---|---|
| `include/compqsim/` | 公开接口（MPI-free） | Circuit/Builder/QASM/validate、Options、execution_session、simulate、SimulationResult+RunStats |
| `src/core/` | 持久布局与索引（不依赖 HIP/MPI/压缩库） | types、StateLayout、拆分/拼接、ws_local_bit、Options::validate |
| `src/frontend/` | 产出统一 Circuit 的薄前端 | Builder、QASM2 子集、门目录/校验/dump |
| `src/planner/` | Circuit → ExecutionPlan | 电路语义化简（`circuit_simplifier`：已知状态传播 + P/CX 符号相位抵消，原位 I 替换，执行计划/Alias 统一消费化简电路，启动摘要仍覆盖原始电路）、mixing/condition 门语义分析、两遍贪心（条件模板）、结构校验与电路覆盖验证 |
| `src/state/` | 逻辑块身份与本地持有集合门面 | CompressedState（publish/retract/for_each_held;初始轮转分布仅用于初始化枚举）、BlockPlacement（初始分布） |
| `src/compression/` | 编码格式与元数据 | BlockMeta+表示变体、容量上界公式、CompressedBlock（move-only 载荷租约持有者）；`quality/` 为质量矩/账本/组重认证/原子安装唯一模块（含 HIP-free 窗口选择器 `window_encoder`） |
| `src/memory/` | 本地编码存储唯一权威 | MemoryManager（Host/Device 池、按 run_id 存储集合=唯一块表、容量预约、降级/回收、四口径核算）、DeviceAllocator 接口（HIP 实现在 backend/hip） |
| `src/communication/` | 通信层（MPI 头唯一所在） | RCL1 目录（rccl_directory）、全局波数切片（bulk_wave_plan）、BlockExchange 契约、RcclBlockExchange（MPI 目录 NBX + W 票 → RCCL 双 arena 波次状态机；R=1 本地路径）、LoopbackNetwork（测试回环，新目录/波次语义）、mpi_session（会话唯一持有 DeviceBulkTransport） |
| `src/runtime/` | 生命周期与执行组织 | distributed simulate 装配、分片初始化、GroupOperation（推进式组执行，submit_gates/begin_group/end_group 配对提交）、window_driver（有界窗口 + 一窗口预取）、StageDistribution（紧凑分布描述）、plan_digest、device_binding、window_admission、分布式结果 |
| `src/backend/` | 数值计算与设备能力 | prepare_gates、ExecutionContext 契约（链接期工厂）、设备计数/物理标识、backend_info |
| `src/backend/hip/` | HIP 实现 | `gate/` FP32 apply_gates（28 个 kernel 定义，含融合 tile 路径）；`codec/` 编解码（独立 HIP 量化与打包、内部 Raw/Zero；`engine/` 原生压缩器）；`session/` ExecutionContext（预算/staging/计时）、scale_working_set、FP64 质量归约；`comm/` RcclTransport（RCCL 唯一数据面：双 arena、单流、非阻塞 comm、波次状态；单块 pinned staging 按当次预算原子准备、D2H 内部队列打包/切片） |

## 依赖方向

`scripts/check_deps.sh` 守卫以下边界（挂进 ctest）：

- HIP 头只允许 `src/backend/hip/`、`tests/hip/` 与 `benchmark/`；外部 hipPFPL 头全禁；MPI 头只允许 `src/communication/` 与 `tests/mpi/`（文本模式匹配，语义边界另靠评审）。
- 模块包含方向禁止边（脚本按一级目录核对，无基线例外）：`state` 不引 `communication`；`compression` 不引 `runtime`/`planner`；`backend` 不引 `runtime`/`communication`；`planner` 不引 `backend`/`runtime`/`communication`/`memory`；`core` 只依赖自身与公开头。`communication` 不引 `memory`（步骤 4d 所有权注入已完成：载荷/Slab 操作经 `PayloadTransferPort` 由 runtime 适配器注入）。未列入该禁止表的模块（含 `runtime`）不新增额外的模块包含限制，`runtime` 与 `frontend` 的依赖边界仍按现有职责评审而非脚本强约束。
- 工厂为链接期强符号：HIP=OFF 时 stub 编入 compqsim；ON 时定义唯一在 compqsim_hip。simulate() / SimulationResult / 执行会话同理——唯一实现在 compqsim_dist（`COMPQSIM_WITH_MPI=ON`），无 MPI 构建由 core 内 stub 编译期互斥提供（报错，不伪造结果）。

## 关键类型

- `StageOp` = 一原始门一模板：orig_index + select_bits（≤2 Outer 位）+ effects[4]（Skip/Gate/Scale）；"≤2 select / 4 槽"是当前 17 门的内部表示限制，非永久契约。
- `BlockMeta`（公共）和持久表示变体 `CodecParams`（`RawParams` / `ZeroParams` / `StructuralParams`（Constant/Sparse/Product 子类在模板载荷头；精确 Product 用 kStructural，有损 Product 用 kLossyProduct）/ `InterleavedParams` / `RealParams` / `OrbitAliasParams`）随块保存，含 v5、FP32 与误差界；表示为封闭枚举 `Representation`（Raw/Zero/Structural/Quantized/Real/Alias/LossyProduct，对应家族 Raw/Structural/Quantized/Alias），精确性是属性（`exactness()`：Raw/Zero/Structural 精确、Quantized/Real/LossyProduct 有损、Alias 派生）。计算布局不再写入载荷，Native 载荷恒为 AoS，b>16 时带 uint32 子包计数 + `{offset,error_bound}` 目录，解码仅凭块自身元数据。线格式 v5 经表示 u8（枚举序 raw=0、zero=1、structural=2、quantized=3、real=4、alias=5、lossy_product=6）显式序列化；v4 及旧编号一律拒绝。精确报价统一为 `envelope_header_size(meta)+payload_len`（`ExactQuote`），预测报价分型（`PredictedQuote`）只用于排序与界限。
- `RunStats` 始终记录原生压缩调用、ABS 拒绝、编解码和验收耗时、逐轮容差及候选轨迹。有损作业的计数跨 rank 求和，耗时取最大值。
- profiling 构建另记录执行计数、传输字节、内存峰值和扩展耗时，由 `performance_collected` 标记。嵌套计时不可直接相加。
- **预算口径**：`device_memory_budget_mb` = 会话内该设备总占用上界（工作集+scratch+持久池+预约+查询设备资源;0=占用+max(0,空闲−安全余量),增量判定;空闲保留只有与租出同一选槽规则兼容的槽才可满足需求——设备层受限 best-fit,可复用容量 ∈ [需求, 2×需求] 的空闲槽、超出转物理分配;不兼容空闲在准入时先回收）;自动预算的空闲读数按 1s 窗口缓存,窗口内以池自身物理净增校正,外部登记变化即失效重采样。设备物理申请的 OOM(容量类)走恢复:刷新实际状态→回收该设备空闲→重新准入→最多重试一次,仍失败降级 Host;普通错误原样上抛。`host_memory_budget_mb` = 本 rank Host 层占用(持久+池保留+staging+查询缓存,超限先回收空闲);`window_host_budget_mb` = 单窗口瞬态(发送/接收/输出暂存)。执行与查询经同一账本。

## 数值验收分级

1. **字节精确**：当前 FP32 Raw 搬运、零误差编解码和拆分/拼接，包括 signed zero；有损 codec 的字节稳定性按实际用例单独检查。旧 FP64/v1 冻结摘要按对应格式复核。
2. **FP32 门数值**：对独立 FP64 解释器/MQT 金值按预设 FP32 舍入容差检查振幅、范数与相位，覆盖门 kernel、不同 b/g 和真实分布式执行。
3. **压缩误差**：四配置先真实解码验收逐分量 ABS，再按累加或 RSS 的既定 H 模型整阶段验收；`COMPQSIM_NORM_AUDIT=1` 额外记录每阶段 `gate_log_norm_ratio` 与 `codec_log_norm_ratio`，用于核验范数分解恒等式。最终 H 对独立 FP64 参考另测；RSS 不是任意电路的确定性保证，已有反例见配置说明，FP32 门舍入不包含在压缩证书中。

独立数值来源 = CPU 独立 FP64 解释器 + MQT 金值；稠密 HIP 为差分对照。算法覆盖同时要求实际 native 调用和最终保留的 native 平面，不能以全 Raw 回退代替通过。具体设备/rank/场景和原生边界以 [配置说明](fidelity-profiles.md)为准；本轮单节点最多四 rank，不能外推为八 rank 或多节点已验收。

## 扩展点

已落地：显式编码结果与独立持久输出（EncodedResult/persist，临时编码缓冲单结果约束）；唯一块表与缓冲租约（MemoryManager 存储集合、generation 身份、Host/Device 分层驻留、受控降级）；原生 codec scratch 复用（cmpSize 事件读回）；无固定 Owner 路由（StageDistribution、发布/撤销不变量、executor 本地发布、持有者查询）；有界异步（GroupOperation 推进式后继提供器、交换波次状态机 poll、一窗口预取、安全点协调拒绝）；RCCL 唯一数据面（双 arena/全局波数 W/读租约/查询分块，旧 IPC 与 MPI 块载荷路径已删除，check_deps 旧符号守卫）。

状态归属（88fe71e 后架构收敛）：Group 是计算与压缩的一致性边界。阶段质量按本 rank 物理块序直索引（`begin_group`/`end_group` 成对绑定，不再依赖编码/恢复顺序）；组预算以 `WindowBudgetLedger::GroupCredit` 值快照逐批结算、整组一次提交，Alias 仅决定 owner 预留并以组初始余额重认证；同卡配对与组内两条别名路径共用 `compression/quality` 的整组提案（`apply_alias_proposals`）整组认证与原子安装（非法提案修改前报错，预算拒绝保留普通编码）；Template/Real/Generic 三方决策由 HIP-free 窗口选择器（`compression/quality/window_encoder`）统一：后端只提供候选事实（模板提名一次发布：精确结构候选与经单块预准入的有损 Product 携带精确报价/预览矩；Real 只看剩余纯实槽；generic 已备包的精确报价/预览矩），选择器按固定阶梯（首选→被选中有损特殊候选替换 Generic→Raw，胜出精确槽位保持）整窗认证，后继门回调锚定首次异步提交之后。结构模板提名顺序为 Zero→Constant（首振幅）→Sparse（全部非零）→单项 Product（电路先验逐阶段传播、一次标量最小二乘拟合、FP32 实际重建）：逐分量精确时以恒等矩发布精确 Product，否则仅当本阶段允许有损且实测矩通过同一单块判据时发布有损 Product（获选打包时直测残差）；模板发布后不再补提名 Real，未发布模板的纯实槽仍有 Real 机会，Generic 按首选计划需要备包。旧双项 Phase/外部 hints 已删除；块格式 v5 与模板载荷 v2 不变，跨 rank 线协议切换为 RCL1 目录 + RCCL 波次（旧线协议明确拒绝，无兼容层）。阶段起始 Owner 请求按 (owner,dest) 去重登记（见 `price_stage_owners`），普通窗口输入命中登记时引用缓存副本，准入按去重后口径计价。

仍预留的接缝（未实现）：门融合与 k 参数；块级自适应压缩；编码直写预留输出（按测量迭代）；局部性调度（executor 选择策略与组计算分离的接缝仍在 —— GPU 驻留与 executor 发布不等于调度优化已实现）；压缩通信聚合 / RDMA（RCCL 数据面已落地，见 src/backend/hip/comm）；跨 Stage 保留稠密工作集 / 跳过重编码（改变编码轮次与误差行为，独立验收）；通用信用框架；传输分片重组与消息校验和；shots 采样。
