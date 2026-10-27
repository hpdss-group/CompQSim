# CompQSim 架构

## 设计概要

CompQSim 以**压缩态为系统主体**：

- 量子态由编码块（`CompressedBlock`）组成并**持久存在**；
- 稠密振幅只在设备侧**工作集内临时物化**；
- 跨 rank 与跨节点**只传输编码载荷**。

执行模型为**一卡一 MPI rank 的 SPMD 分布式**：单进程直跑即 singleton，与多 rank 走同一执行路径。构建制度为两固定 HIP 构建——Debug = 契约检查 + 宿主净化器，Release = 正式路径；诊断通信与纯统计不进入 Release 执行路径。

## 执行流水线

```text
Circuit(不可变;各 rank 独立构造 —— 一致性是调用前提,
   │        指纹 Allreduce 校验仅契约构建执行)
   │  Planner(mixing 驱动,两遍;条件位留 Outer;确定性纯函数)
   ▼
ExecutionPlan(StageOp 有序模板,计划拥有局部化数据)
   │  装配(分布式 simulate,SPMD 集体):
   │    会话检查 → 设备绑定(一次性解析 -1=auto)
   │    → [契约]节点内物理唯一性 → [契约]指纹校验 → context 创建
   │    → run_id 分配(前置守卫后;存储集合身份)→ 初始化 → 窗口执行
   │    → [统计]打包归约缓存
   ▼
CompressedState(本地持有集合门面;块表唯一存在于 MemoryManager
   │    的存储集合,按 run_id 划分;无固定 Owner —— 当前分布 =
   │    初始轮转或最近 Stage 的 executor 分布,holder(b)=executor(group(b)))
   │  每 Stage 按组序切有界窗口(瞬态足迹 + 持久集中增量经标量 MIN 决定
   │    共同范围;任意 R 下窗口边界不阻塞组级重叠 —— 组级重叠由引擎的
   │    两代活跃组承接):
   │    输入交换(旧持有者→executor;请求在 begin 内贴出,可与计算重叠;
   │      交换完成后即可撤销已发送旧记录 —— 消息缓冲为操作所有)
   │    → GroupStream 本地推进器(S3 固定配置:1 工作集流 qD=1 + 2 编码
   │      通道 qE=2 各自独占 codec/IO/守护;同 Stage 最多两代活跃组共享
   │      工作集(任意 rank 数,组对可跨相邻窗口),前驱逐块交还/后继
   │      逐块接入;六步循环:完成 persist 发布
   │      回收→通道推进→后继输入(槽位序)→组门提交→空闲通道分配→预算
   │      增量准入)
   │    → GroupOperation(单组按块状态机:范围等待→输入分型提交→门→
   │      通道编码守护/压缩决策→persist 按实际长度驻留设备/Host;
   │      完成票据两段式:范围/门/输入租约/PayloadReady)
   │    → executor 逐块发布(publish,替换旧载荷所有权移出并按输入读取
   │      票据退休);下一窗口预取(两分支:提交/静止点协调拒绝)
   ▼
SimulationResult(拥有本 rank 持有集合 + 最终分布描述;查询为文档化
  集体调用,振幅取回 root=当前持有者;[契约]digest 校验;[统计]归约
  缓存,stats() 恒纯本地)
```

## 错误模型

simulate() 与查询的失败边界（两构建一致）：

- **守卫 / 已协调配置类失败**（`UniformConfigError` 封闭站点：设备解析、规划配置、准入 w==0）→ 普通返回（CLI 退出码 0/1/2 契约）；
- **其余执行类失败**（可能单 rank 的分配 / HIP / MPI / 协议错误）→ 本 rank 诊断 + `MPI_Abort(42)`，不承诺回滚与错误调用可检测。

## 模块与职责

| 目录 | 职责 | 当前内容 |
|---|---|---|
| `include/compqsim/` | 公开接口（MPI-free） | Circuit/Builder/QASM/validate、Options、execution_session、simulate、SimulationResult+RunStats |
| `src/core/` | 持久布局与索引（不依赖 HIP/MPI/压缩库） | types、StateLayout、拆分/拼接、ws_local_bit、Options::validate |
| `src/frontend/` | 产出统一 Circuit 的薄前端 | Builder、QASM2 子集、门目录/校验/dump |
| `src/planner/` | Circuit → ExecutionPlan | mixing/condition 门语义分析、两遍贪心（条件模板）、两层验证；可接收成本信息，首版只用容量 |
| `src/state/` | 逻辑块身份与本地持有集合门面 | CompressedState（publish/retract/for_each_held;初始轮转分布仅用于初始化枚举）、BlockPlacement（初始分布） |
| `src/codec/` | 编码格式、元数据与设备 codec 隔离层 | BlockMeta+Codec 私有参数变体、容量上界公式、CompressedBlock（move-only 载荷租约持有者）、DeviceCodec 接口（守护/解析/编解码/scratch 字节数的抽象缝）；hipSZp 实现在 `src/codec/hipszp/`（hipSZp 头唯一源码目录） |
| `src/memory/` | 本地编码存储唯一权威 | MemoryManager（Host/Device 池、按 run_id 存储集合=唯一块表、容量预约、降级/回收、四口径核算）、DeviceAllocator 接口（HIP 实现在 backend/hip） |
| `src/communication/` | 通信层（MPI 头唯一所在） | wire_format v1、BlockExchange 契约、MpiBlockExchange（描述协商→就绪确认→Irecv/Isend/Waitall；R=1 fast path）、LoopbackNetwork（测试回环）、mpi_session |
| `src/runtime/` | 生命周期与执行组织 | distributed simulate 装配、分片初始化、prepare_stage/submit_gate_template、GroupOperation（单组按块状态机）、GroupStream（六步推进器：逐块交接/预算增量准入/退休回收）、RangeTracker（工作集范围票据与代身份）、window_driver（有界窗口 + 一窗口预取 + 组流解耦）、StageDistribution（紧凑分布描述）、plan_digest、device_binding、window_admission、分布式结果 |
| `src/backend/` | 数值计算与设备能力 | prepare_gates、ExecutionContext 契约（链接期工厂）、设备计数/物理标识、backend_info |
| `src/backend/hip/` | HIP 实现 | apply_gates（11 kernel）、ExecutionContext（1 ws 流 + 2 编码通道流、完成票据池双条件回池、有界 pinned 上传/下载池、drain 安全点、预算/staging/计时）、scale_working_set；codec 经 `src/codec` 的 DeviceCodec 接口接入，实例按流独占，不感知具体压缩器 |

## 依赖方向

`scripts/check_deps.sh` 守卫以下边界（挂进 ctest）：

- `core` 不依赖 HIP / MPI / 压缩库；`planner` 不分配显存、不调压缩器；`runtime` 不做门索引与压缩算法（误差界解析经 codec 接口）；`state` 不做设备调度。
- **HIP 头只在 `src/backend/hip/`、`src/codec/` 与 `tests/hip/`**；**hipSZp 头只在 `src/codec/hipszp/` 与 `tests/hip/`**；**MPI 头只在 `src/communication/` 与 `tests/mpi/`**。
- 工厂为链接期强符号：HIP=OFF 时 stub 编入 compqsim；ON 时定义唯一在 compqsim_hip。simulate() / SimulationResult / 执行会话同理——唯一实现在 compqsim_dist（`COMPQSIM_WITH_MPI=ON`），无 MPI 构建由 core 内 stub 编译期互斥提供（报错，不伪造结果）。

## 关键类型

- `StageOp` = 一原始门一模板：orig_index + select_bits（≤2 Outer 位）+ effects[4]（Skip/Gate/Scale）；"≤2 select / 4 槽"是当前 17 门的内部表示限制，非永久契约。
- `BlockMeta`（公共）+ `CodecParams`（Raw/HipSZ 私有参数变体）随块持久，解码仅凭块自身元数据；线格式经 codec u8 注册表显式序列化。
- `RunStats`：计数（raw/hipszp/回退分开）、字节、共存峰值、逐轮约定 eb（rel 模式 = 该轮各块解析后实际界的最大值）、三时间（墙钟 / Host / 设备；压缩器内部同步，局部耗时不可相加）+ `performance_collected` 可用性标记。池统计（有效载荷/实际分配/池空闲保留/设备驻留/降级次数/预取推进计数）在驱动尾采集。仅统计构建（`COMPQSIM_ENABLE_PROFILING`）采集，并在 simulate 集合区打包为 3 次归约缓存；未采集时不以全零冒充。逐轮 eb 与统计开关无关，恒记录。零跳过计量按逻辑/物理分离：`groups` 为逻辑组数（含零跳过组）；`blocks_materialized` 为写入稠密工作集的输入槽位（零证书输入经 memset 物化仍计入）；`blocks_decoded`/`blocks_encoded`/`bytes_*` 只计实际解码/编码/搬运；`groups_zero_skipped`、`blocks_zero_from_skip`、`blocks_zero_from_guard`、`zero_input_memsets` 单列。
- **预算口径**：`device_memory_budget_mb` = 会话内该设备总占用上界（工作集+scratch+持久池+预约+查询设备资源;0=占用+max(0,空闲−安全余量),增量判定;空闲保留只有与租出同一选槽规则兼容的槽才可满足需求——设备层受限 best-fit,可复用容量 ∈ [需求, 2×需求] 的空闲槽、超出转物理分配;不兼容空闲在准入时先回收）;自动预算的空闲读数按 1s 窗口缓存,窗口内以池自身物理净增校正,外部登记变化即失效重采样。设备物理申请的 OOM(容量类)走恢复:刷新实际状态→回收该设备空闲→重新准入→最多重试一次,仍失败降级 Host;普通错误原样上抛。`host_memory_budget_mb` = 本 rank Host 层占用(持久+池保留+staging+查询缓存,超限先回收空闲);`window_host_budget_mb` = 单窗口瞬态(发送/接收/输出暂存)。执行与查询经同一账本。

## 数值验收分级

1. **字节精确**：Raw / 搬运 / 拆分拼接、R=1 冻结基线、np 无关性；hipSZp 确定性已证，字节级附加检查启用。
2. **预定容差 + 范数 + 相位**：不同 b/g、kernel 分派、D4 优化。
3. **独立误差预算**（hipSZp abs/rel）：Σ ε_r√(2N) + 1e-10（ε_r 取该轮各块解析后实际界的最大值）。

独立数值来源 = CPU 独立解释器 + MQT 金值；稠密 HIP 为差分对照。真实多卡覆盖：group_count ≥ R 用例 + 全局执行组数与计划精确一致。判据一次性固定，失败后不调整。

## 扩展点

已落地（本轮四阶段 + S3 执行器生产化）：显式编码结果与独立持久输出（EncodedResult/persist，通道作用域消费身份）；唯一块表与缓冲租约（MemoryManager 存储集合、generation 身份、Host/Device 分层驻留、受控降级、发布替换旧载荷所有权移出与票据退休、准入预约增量口径 + 设备空闲可复用抵扣）；hipSZp 适配（src/codec/hipszp，scratch 复用 + cmpSize 事件读回 + DeviceCodec 隔离缝）；无固定 Owner 路由（StageDistribution、发布/撤销不变量、executor 本地发布、持有者查询）；有界异步（GroupStream 六步推进、逐块交接（范围票据代身份门）、两编码通道、PersistTask 上限、交换 begin 内贴出 + poll、一窗口预取两分支、安全点协调拒绝、组流与窗口交换解耦、墙钟看门狗全路径覆盖）。

零跳过（已落地）：Zero 是规范块状态（`BlockMeta.is_zero` + 零长度 + 空载荷；`is_zero=false` 仅表示无证书，允许保守漏判）。证书来源 = 初始化零块、hipSZp 编码守护（max_abs==0，严格零）、全零组快速路径输出；无任何模板字节机制。组内全部输入持证书 → 线性映射把零映到零，上传/解码/门计算/编码/持久化整体跳过，直接构造 Zero 输出块，仍走正常发布/撤销协议（证书按当前组判定、随发布更新，无永久免算标记）。混合组的零输入经工作区 memset（+0.0，与解码零载荷逐位一致）物化，输出编码不跳。零块线格式为信封描述（wire v3，无载荷字节），到达计数协议不变。误差契约：跳过轮无损失编解码往返，逐轮误差界不增。量化归零的近零块允许漏判（跳过数可低于内容级普查数）。

仍预留的接缝（未实现）：门融合与 k 参数；块级自适应压缩；编码直写预留输出（按测量迭代）；局部性调度（executor 选择策略与组计算分离的接缝仍在 —— GPU 驻留与 executor 发布不等于调度优化已实现）；压缩通信聚合 / RDMA、GPU-aware MPI 与 RCCL；跨 Stage 保留稠密工作集（非零块的中间态保留，改变编码轮次与误差行为，独立验收）；零证书补源（codec 量化结果识别量化归零块）；通用信用框架；传输分片重组与消息校验和；shots 采样。
