# ADR 0008:多卡多节点统一执行架构(一卡一 MPI rank,第一阶段单节点)

- 日期:2026-10-09
- 状态:Accepted
- 前置:ADR 0004(GPU-only 执行)、ADR 0005(布局/计划/装配)、ADR 0006(hipSZ)、
  ADR 0007(结果接口)
- 范围:第一阶段(单节点 np≤8)。通用信用/流水线、传输分片、消息校验和、
  双节点验收包、正式基准矩阵、所有权迁移、GPU-aware MPI/RCCL、双槽重叠、
  shots 全部后移。

## 决策

### 1. 进程模型:一卡一 rank,单节点与多节点同一执行模型

SPMD:每个 rank 一个进程、一张卡、自己的压缩态分片与设备上下文。电路与
计划复制(各 rank 从 rank0 广播的 QASM 字节独立 parse+plan,planner 是确
定性纯函数),**状态载荷只分片存储**。单节点是同一分布式实现的第一个运行
场景,不建单机专用执行器;不经 mpirun 直接运行 = singleton(np=1),单卡用
法不变。

### 2. 会话契约(公开头保持 MPI-free)

`compqsim::initialize_execution_session(argc, argv)` / `finalize_execution_session()`:

- MPI 已被调用者初始化 → **借用模式**:不调用 `MPI_Finalize`,但仍关闭本库
  会话并清理本库资源。
- 否则 `MPI_Init_thread(MPI_THREAD_SERIALIZED)` 并标记拥有;finalize 仅在拥
  有模式调用 `MPI_Finalize`。
- 拥有模式 finalize 后再初始化/使用 = 抛错(MPI 不支持 finalize 后重启)。
- 未初始化会话调用 `simulate()` 抛 `std::invalid_argument`。

[2026-10-10 多节点基线修订]:会话内部对象化为 `ExecutionSession`(进程级
单例,首版单会话),并新增:①**库专用通信域** `MPI_Comm_dup(MPI_COMM_WORLD)`
—— 库内全部通信(交换/归约/广播/Abort)仅经它,与调用者上下文隔离,
`ExecutionSessionInfo` 增加 `node_id`/`node_count`;②**节点拓扑快照**:
节点代表 = SHARED 域内最小全局 rank,Allgather 代表后升序编号,不依赖
主机名/IP(克隆镜像 machine-id 相同);③**初始化失败分类**:MPI 启动前/
`MPI_Init_thread` 自身失败普通抛出;线程级别不足(provided 各 rank 一致)
集体 Finalize 后抛出并标记不可重启;通信域复制/拓扑失败可能单 rank 不对
称 → 作业级 `MPI_Abort(42)`,不做局部恢复(`MPI_Comm_free` 有集体调用
要求);④**finalize 前置守卫**:未完成交换轮计数 != 0 时抛
`std::invalid_argument`(会话保持活跃),关闭无额外 Barrier。

`simulate(circuit, options)` 签名保留,旧单进程实现**完全删除**;语义改为
SPMD 集体调用(所有 rank 以相同参数调用)。实现位于 `compqsim_dist` 目标
(链接期与 CPU 无 MPI stub 互斥,沿用 stub/hip 强符号工厂先例)。

### 3. 设备绑定

`Options::device_id` 默认 -1=auto,**在进入执行与查询上下文前一次性解析**:

- 可见设备数 == 1 → 设备 0(支持"每进程一张可见卡"的调度器隔离部署);
- 否则 device = local rank(`MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)`),
  local_rank ≥ device_count 报错;
- 显式 ≥0 仅作覆盖(校验 < device_count)。

**节点内物理唯一性检查**:各 rank 取所选设备稳定物理标识(PCI 三元组,由
backend/hip 提供,HIP 头不越界),在 SHARED 通信域内交换;重复 = 协调后一
致报错(普通错误路径)。绑定逻辑为纯函数 (device_count, local_rank) →
device,可单测;唯一性检查需真实多 rank 测试。

### 4. 分片状态(取模规则只在本模块)

- `owner(block_id) = block_id mod R`,固定不迁移(第一阶段)。
- owned BlockId = mpi_rank + k×R,local_index = id/R —— 仍用 vector,无
  hash map;`complete()` 检查本 rank 应有块数,空分片合法(num_blocks < R)。
- `CompressedState` 保留类名与访问面(`read_block`/`replace_block`/
  `note_transient`),语义变为"本 rank 持有块";远端读取不经容器,只存在
  于 Stage 协议点。
- 初始化:各 owner 本地构造 |0..0> 对应块,零通信。

### 5. 计划指纹

各 rank 独立 plan 后对**电路摘要(含 global_phase)、layout、全部 Stage 边
界/inner/模板、数值相关 Options(codec、abs_error_bound、block/group_qubits)**
做稳定哈希(FNV-1a),Allreduce MIN==MAX 校验。排除 rank 本地属性(device_id)
与纯性能参数(窗口/聚合阈值)。容量类错误不假设各 rank 同步检出:本地判定
后集体 AND 协调,不可行则全体在同一安全点以相同错误退出。

### 6. 有界组窗口执行协议

`executor(group) = group_index mod R`(**不含 stage_index**,保局部性)。
每 Stage 按组序升序切窗口,每窗口每 executor 至多一个组:

```
for stage s:
  remaining = 本 stage 组序列(升序,全体一致)
  while remaining 非空:
    # ---- 集体窗口准入 ----
    cand = remaining 前至多 R 个组(每 executor ≤1 组)
    local_max = 本 rank 能容纳的 cand 最长前缀长度
                (该前缀输入+输出+工作集+打包/接收缓冲 ≤ 本地预算;
                 是"容纳"而非"执行":窗口内所有组都可能要求本 rank 出缓冲)
    w = Allreduce(min(local_max, |cand|), MIN)
    if w == 0: 安全点全体一致报错(单组放不下)
    window = cand 前 w 组; remaining 去除

    # ---- 输入交换(owner→executor)与输出回送(executor→owner)复用同一实现 ----
    发送方打包:多块聚合 ≤ K 块且整条消息 ≤ B(计入消息头与全部块信封);
                单大块独立成包,可超 B
    ① 交换描述:每 (src,dst) 包数与各包长度(Alltoall/Alltoallv,无阻塞 Probe)
    ② 各 rank 本地校验并落实接收缓冲:
        包长 ≤ 消息上界;总量 ≤ 接收预算;分配前检查整数溢出与 MPI 计数限制
    ③ 集体确认全体就绪(Allreduce AND):
        协议类失败(未知 codec/超界/错误块号/截断)→ MPI_Abort
        可处理的预算不足(如分配失败)→ 本安全点全体共同退出
    ④ 贴数据 Irecv(精确长度) → ⑤ Isend → ⑥ Waitall
    接收方解包校验:块号 ∈ 期望集合,exactly-once 计数

    # ---- 组计算(MPI 请求不进入组计算) ----
    各 executor: execute_group(编码输入 → 编码输出)   # 不写持久分片
    设备 synchronize
    # ---- 输出回送后 ----
    owner: 校验归属 + 三段校验(长度/容量/raw 恒等) → replace_block 提交
  Stage 屏障(本 rank 无未完成设备工作与通信请求后才进入)
```

**消息上界(双覆盖)**:

```
单块包上界 = 消息头 + 块信封 + max(Raw 字节数, 请求 codec 编码上界)  # 覆盖 hipSZ 回退 Raw
消息上界   = max(B, 单块包上界)     # B = 整条聚合消息字节上限(默认 4 MiB)
```

**有界性/可完成性论证**:

- 窗口成员与期望消息集合由复制计划全局确定;描述交换与就绪确认均为对称集
  体操作;数据阶段先贴收、再发送、Waitall 收尾 —— 无环等待、无未匹配请求
  遗留(与阻塞 Probe 的差别:Probe 在全体先收后发的模式下可能互相等待)。
- 内存:额外内存有明确上界 —— 旧状态、组装输入、新输出、打包与接收缓冲可
  能同时存在,上界 = 窗口内组 IO 总量 + 单组工作集,由准入控制约束。
- R=1:transport 内 self 消息直接内存移动(同一实现的 fast path,非第二条
  执行路径)。

### 7. 计算边界(后续优化的接入点)

- `execute_group`:编码输入 → 编码输出,**不写持久分片**(executor 经常处
  理远端 owner 的块);owner commit:校验归属 → 三段校验 → `replace_block`。
- 三条不变量:取模规则只在分片/调度模块;MPI 请求不泄漏进组计算;缓冲完成
  与状态发布分离。由此:双槽主要扩展执行槽与完成事件;RCCL 主要扩展设备缓
  冲与传输实现;所有权迁移主要扩展分片映射与交接协议;局部性调度主要替换
  executor 选择规则;GPU 编码缓存保持 BlockId 与 Host 驻留位置分离。
- 不做:动态目录、空 RCCL 后端、通用插件系统。

### 8. 线格式 v1(小端、显式版本)

> **[2026-10-10 修订]** 预留类型 AMP_REPLY/CONTROL 随查询取块定案为
> "owner 解码 + 振幅 Bcast"(不经线格式)而移除;类型集合收敛为
> {BLOCK_BATCH, BLOCK_SINGLE},新增类型须改版本号。

消息头 `{magic "CQS1", version u16=1, type u8(BLOCK_BATCH/BLOCK_SINGLE),
count u16, payload_len u32}`;块信封 `{id u64, codec
u8 注册表, format_version u16, amplitude_count u32, payload_len u32,
[codec=hipsz: mode u8, error_bound f64, component_layout u8], payload}`。
codec 字符串 ↔ u8 注册表;收端未知 codec/magic/版本 = 协议错误。进程内
`BlockMeta` 原生对象不得直接充当协议(核心约定四);聚合保持逻辑块边界。

### 9. 查询与统计契约

> **[2026-10-10 被 ADR 0009 部分取代]** 查询 digest 校验(MIN==MAX)与
> "统计在 simulate 集合区归约"自 ADR 0009 起为**契约检查/统计构建专用**:
> 正式构建不执行 digest 校验与统计归约(错误调用行为不作保证);统计
> `performance_collected` 标记与 3 次打包归约见 0009 §7。"RunStats 新增
> comm_bytes" 未兑现,由 0009 的统计契约取代。查询集体语义与数值口径
> 不变。
>
> **[2026-10-10 修订:振幅取块机制]** `amplitude(s)/probability()` 的取块
> 由"单一 owner 贡献 + 求和归约"改为 **owner 解码 + 振幅 Bcast**(本节
> 原文设计):求和路径对 -0.0 分量有位级 np 依赖(+0.0 + -0.0 = +0.0,
> np≥2 时 -0.0 变 +0.0),Bcast 位精确且更便宜(2 次 Bcast 替代 2 次全块
> Allreduce)。

- 查询为文档化 **collective**:各 rank 参数一致(SPMD 程序序保证调用序),
  入口做参数摘要校验:**digest = hash(查询类型标签, 结果身份 run_id, 参数)**
  —— 区分 `amplitude(0)` 与 `probability(0)`、发现各 rank 查询不同次模拟
  的结果;run_id 为会话内随每次集体 simulate 集体递增的代号,存于
  SimulationResult。Allreduce MIN==MAX 校验,不一致 = 不可恢复错误。
- `norm()`:各 rank 对 owned 块求 Σ|amp|² → Allreduce → **开方一次**。
- `z_expectation()`:本地部分和(块基址符号因子逻辑不变)→ Allreduce。
- `amplitude(s)` / `probability`:owner 解码计算 → root 收集 → Bcast;
  global_phase 恰乘一次(ADR 0007 相位契约不变)。
- 统计在 simulate 结束的集合区归约并**缓存**;`stats()` 纯本地读取(root
  单独出报告不触发隐式集合)。RunStats 新增 comm_bytes。
- 会话内顺序:查询与结果生命周期不得跨 `finalize_execution_session`
  (文档 + debug 断言);结果析构为本地操作;多结果对象可共存但查询不得串
  线(run_id 防护)。

### 10. 错误分类(归口)

> **[2026-10-10 被 ADR 0009 §6 部分取代]** 统一异常边界改为:守卫/已协
> 调配置类失败(UniformConfigError 封闭站点)普通返回;其余执行类失败
> (含无法保证各 rank 同点者)一律本 rank 诊断 + `MPI_Abort(42)`。"启动期
> 检查集体协调"仅契约构建保留;`check_host_budget` 持久预算按本 rank
> 分片量判定,归执行类。

- **启动期检查失败**(指纹/设备绑定/物理卡唯一性/容量):集体协调后全体以
  相同错误普通退出(异常路径 + CLI 0/1/2 契约),不 Abort。
- **交换/执行中的协议类不可恢复错误**(未知 codec、超界、错误块号、截断、
  就绪确认中的协议失败):rank 前缀诊断 + `MPI_Abort(comm, 42)`。
- **可处理的预算不足**(缩窗后仍不足、就绪点分配失败):安全点全体共同退出
  (普通路径)。

### 11. 构建矩阵与验收口径

四配置(CPU/MPI OFF、CPU/MPI ON、HIP/MPI OFF、HIP/MPI ON)的能力与测试注
册矩阵、preset 清单与迁移表见 docs/development.md。M0 已冻结 R=1 基线
(tests/data/baseline/)并确认 hipSZ 确定性(verdict=deterministic,故字节级
附加检查启用);**判据一次性固定,失败后不调整**:数值误差预算
(Σ ε_r·√(2N)+1e-10,ADR 0006 §7)必过;字节一致 Raw 强制、hipSZ 作为附
加检查。真实多卡覆盖:专门用例 group_count ≥ R 且断言 ≥R 个 executor 各实
际执行 ≥1 组;单组窗口与空分片另作边界测试。验证阶梯:先 2-rank(收发匹
配/共同缩窗/唯一提交)再扩 4/8 卡。

## 后果

- 正面:单节点与多节点同一模型;内存与可完成性可证明;后续优化有明确接缝;
  通信实现可替换(描述协商式交换对 RCCL 友好)。
- 代价:窗口协议同步边界多、吞吐有上限(已知取舍,二期流水线化);
  simulate 变集体调用,调用方(main)须管理会话生命周期。
- MPI 头隔离在 `src/communication/` 与 `tests/mpi/`(check_deps 守卫扩展)。
