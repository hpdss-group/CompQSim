# CompQSim 架构(第三阶段现状:分布式统一执行,ADR 0008/0009)

CompQSim 以**压缩态为系统主体**:量子态由编码块(CompressedBlock)组成
并持久存在;稠密振幅只在工作集内临时物化(设备侧),只有编码载荷过总线。
执行模型为**一卡一 MPI rank 的 SPMD 分布式**(单节点 8 rank 已验收,
双节点顺延);单进程直跑 = singleton,与多 rank 同一执行路径。
构建制度为**两固定 HIP 构建**(ADR 0009):Debug=契约检查+宿主净化器,
Release=正式路径;诊断通信与纯统计不进入 Release 执行路径。

## 执行主线(已闭环:ADR 0005/0006/0007/0008/0009)

```text
Circuit(不可变;各 rank 独立构造 —— 一致性是调用前提,
   │        指纹 Allreduce 校验仅契约构建执行)
   │  Planner(mixing 驱动,两遍;条件位留 Outer;确定性纯函数)
   ▼
ExecutionPlan(StageOp 有序模板,计划拥有局部化数据)
   │  装配(分布式 simulate,SPMD 集体):
   │    会话检查 → 设备绑定(一次性解析 -1=auto)
   │    → [契约]节点内物理唯一性 → [契约]指纹校验 → context 创建
   │    → 分片初始化 → 有界窗口执行 → [统计]打包归约缓存
   ▼
CompressedState(分片容器:本 rank 持有 id ≡ rank (mod R) 的块)
   │  每 Stage 按组序切有界窗口(每 executor ≤1 组;budget==0 直接采用
   │    候选窗口,有限预算经准入 MIN 决定共同范围):
   │    输入交换(owner→executor,描述协商式;Alltoall/Alltoallv)
   │    → execute_group(编码进→编码出,不写持久分片)
   │    → 输出回送(executor→原 owner,固定回送;[契约]就绪确认)
   │    → owner 轻量守卫 → replace_block 提交(exactly-once)
   ▼
SimulationResult(拥有本 rank 分片;查询为文档化集体调用,
  [契约]digest 校验;[统计]归约缓存,stats() 恒纯本地)
```

simulate()/查询失败边界(ADR 0009 §6,两构建一致):守卫与已协调配置
类失败(UniformConfigError 封闭站点:设备解析/规划配置/准入 w==0)普通
返回(CLI 0/1/2 契约);其余执行类失败(可能单 rank 的分配/HIP/MPI/
协议错误)= 本 rank 诊断 + MPI_Abort(42);不承诺回滚与错误调用可检测。

## 四条核心架构约定(长期约束,详见 ADR 0005 §7)

1. **编码格式独立于计算布局**:AoS 交错是解码后的门计算布局;载荷可
   采用其它坐标/分量/算法,由 Codec 还原;公共块描述与 Codec 私有参数
   分开(`compression/block_format.hpp`)。
2. **驻留与搬运独立于逻辑块身份**:BlockId 是逻辑身份;Host 驻留只是
   首版策略;Runtime 只经 `read_block/replace_block` 访问。
3. **Stage 是逻辑执行边界,物理写回由策略决定**:首版每组计算后立即
   编码写回;未来布局兼容、预算允许、一致性受控时可复用驻留工作集。
4. **编码缓冲可被传输层直接使用**:D2H 只是首版持久化;未来 GPU 编码
   缓冲 → RDMA/GDR → 远端;聚合消息保持逻辑块边界、不合并重压;
   跨节点需显式序列化元数据 —— 线格式 v1 已落地
   (`src/communication/wire_format.hpp`,小端、版本化、严格校验)。

分布式三条不变量(ADR 0008 §7):**取模规则只在分片/调度模块**
(`CompressedState::owner_of` 与 executor 选择);**MPI 请求不进入组计算**
(`execute_group` 只见编码块);**缓冲完成与状态发布分离**(owner 提交)。

## 模块与职责

| 目录 | 职责 | 当前内容 |
|---|---|---|
| `include/compqsim/` | 公开接口(MPI-free) | Circuit/Builder/QASM/validate、Options、execution_session、simulate、SimulationResult+RunStats |
| `src/core/` | 持久布局与索引(不依赖 HIP/MPI/压缩库) | types、StateLayout、拆分/拼接、ws_local_bit、Options::validate |
| `src/frontend/` | 产出统一 Circuit 的薄前端 | Builder、QASM2 子集、门目录/校验/dump |
| `src/planner/` | Circuit → ExecutionPlan | mixing/condition 门语义分析、两遍贪心(条件模板)、两层验证;可接收成本信息,首版只用容量 |
| `src/state/` | 逻辑块身份与分片访问 | CompressedState(owner_of 取模规则唯一所在、owned 索引、空分片合法、插入/替换/共存峰值) |
| `src/compression/` | 编码格式与元数据 | BlockMeta+Codec 私有参数变体、容量上界公式 |
| `src/communication/` | 通信层(MPI 头唯一所在) | wire_format v1、BlockExchange 契约(submit/wait)、MpiBlockExchange(描述协商→就绪确认→Irecv/Isend/Waitall;R=1 fast path)、LoopbackNetwork(测试回环)、mpi_session(公共会话契约+集合薄封装) |
| `src/runtime/` | 生命周期与执行组织 | distributed simulate 装配、分片初始化、prepare_stage/execute_group、window_driver(有界组窗口)、plan_digest、device_binding、window_admission、分布式结果(集体查询+run_id) |
| `src/backend/` | 数值计算与设备能力 | prepare_gates、ExecutionContext 契约(链接期工厂)、设备计数/物理标识、backend_info |
| `src/backend/hip/` | HIP 实现 | apply_gates(11 kernel,零改动)、ExecutionContext(预算/staging/计时)、scale_working_set、max-abs 归约、hipSZ 适配器 |

分层职责:`state`=逻辑身份与访问;`memory`=缓冲分配、块驻留、缓存与
放置策略(首版由 ExecutionContext 与窗口准入最小承担);`communication`
=数据搬运(聚合按逻辑块边界,已落地);`runtime`=协调与执行依赖。

## 依赖方向(scripts/check_deps.sh 守卫)

- `core` 不依赖 HIP/MPI/压缩库;`planner` 不分配显存、不调 hipSZ;
  `runtime` 不做门索引与压缩算法;`state` 不做设备调度。
- **HIP 头只在 `src/backend/hip/` 与 `tests/hip/`**;**hipSZ 头只在
  `src/backend/hip/` 与 `tests/hip/`**;**MPI 头只在 `src/communication/`
  与 `tests/mpi/`**。
- 工厂为链接期强符号(ADR 0005 §5):HIP=OFF 时 stub 编入 compqsim;
  ON 时定义唯一在 compqsim_hip。simulate()/SimulationResult/执行会话
  同理:唯一实现在 compqsim_dist(COMPQSIM_WITH_MPI=ON),无 MPI 构建
  由 core 内 stub 编译期互斥提供(报错,不伪造结果)。

## 关键类型关系

- `StageOp` = 一原始门一模板:orig_index + select_bits(≤2 Outer 位)
  + effects[4](Skip/Gate/Scale);"≤2 select/4 槽"是当前 17 门的内部
  表示限制,非永久契约。
- `BlockMeta`(公共)+ `CodecParams`(Raw/HipSZ 私有参数变体)随块
  持久,解码仅凭块自身元数据;线格式经 codec u8 注册表显式序列化。
- `RunStats`:计数(raw/hipsz/回退分开)、字节、共存峰值、逐轮约定 eb、
  三时间(墙钟/Host/设备;压缩器内部同步,局部耗时不可相加)+
  `performance_collected` 可用性标记。仅统计构建(COMPQSIM_ENABLE_
  PROFILING)采集,并在 simulate 集合区打包为 3 次归约(整数 SUM/整数
  MAX/浮点 MAX)缓存;未采集时计数/时间不以全零冒充。逐轮 eb 与统计
  开关无关,恒记录。

## 数值验收分级(ADR 0005 §6 / 0008 §11)

字节精确(Raw/搬运/拆分拼接、R=1 冻结基线、np 无关性 —— M0 已证
hipSZ 确定性成立,字节级附加检查启用)/ 预定容差+范数+相位(不同 b/g、
kernel 分派、D4 优化)/ 独立误差预算(hipSZ,ADR 0006 §7,Σ ε_r√(2N)
+1e-10)。独立数值来源 = CPU 独立解释器 + MQT 金值;稠密 HIP 为差分
对照。真实多卡覆盖:group_count ≥ R 用例 + 全局执行组数与计划精确一致。
判据在 M0 一次性固定,失败后不调整。

## 后续优化落点(本轮不实现、不加无用途字段)

门融合与 k 参数(独立执行准备步骤产生融合操作,不改公开 Circuit);
双槽位/流水线/通信重叠(execute_group 与 owner-commit 的四段分离即接缝);
hipSZ scratch 复用(vendor 补丁);块级自适应压缩;CPU–GPU 分层缓存;
压缩通信聚合/RDMA、GPU-aware MPI 与 RCCL(Runtime 只描述块传输,
MPI 请求与描述协商留在通信实现内);所有权迁移(owner_of 与本地索引
封装在分片模块);局部性调度(executor 选择与组计算分离);GPU 编码
缓存(BlockId 与 Host 驻留位置分离);通用信用/流水线框架;传输分片
重组与消息校验和;双节点验收包与正式基准矩阵;shots 采样(ADR 0007 §5)。
