# ADR 0005:块组布局、有序计划与执行装配契约(第二阶段 D1/D2/D4)

- 日期:2026-10-09
- 状态:Accepted
- 前置:ADR 0001(前端电路契约)、ADR 0004(GPU-only Production)

## 背景

第二阶段主线"固定逻辑块 → Stage → 块组物化 → 执行 → 重压缩"需要固定
持久布局、计划表示、验证契约、Options 修订与执行装配的链接方式。

## 决策

### 1. 布局记号(`src/core/layout.hpp`)

- `StateLayout{n, b}` 只含**持久布局**;工作集位宽上限(group_qubits)
  属于规划/执行配置,同一状态可用不同上限反复规划执行。
- **Inner = 额外高位集合**(升序,每个 ∈ [b,n));工作集局部位 =
  `[0,b) ∪ Inner`;工作集位宽 = b + |Inner|。Inner 语义保证块与组边界
  对齐(块不跨组)。`ws_local_bit` 是解码与写回共用的唯一映射规则。
- `BlockGroupIterator` 按 Outer 编号即时枚举 BlockId;计划不展开全部块组。

### 2. 计划表示(`src/planner/execution_plan.hpp`)

- **计划拥有局部化数据**,执行(`runtime::execute`)不依赖原始 Circuit;
  可追踪性由 `orig_index` + 布局映射保证;原始 Circuit 永不改写
  (拒绝 BMQSim 式原地改写门对象)。
- `StageOp`:**一个原始门一个操作模板**,select_bits(≤2 个 Outer 位)+
  4 槽效果表(按 `(bit1<<1|bit0)` 查表)。该形态是适配 17 门集合的当前
  内部表示限制,不是永久架构契约。
- Stage 是**逻辑执行边界**(伙伴封闭性);首版每组计算后立即编码写回;
  未来驻留复用是策略变化,不改本契约(核心约定之三)。
- 保守 planner 规则 ≠ 计划合法性:D4 起 planner 为 mixing 驱动
  (Inner 只由 mixing 闭包产生;condition 位留 Outer 条件),两层验证
  定义真正的合法性。

### 3. 两层验证

- **生成期**(`validate_plan_against_circuit`,持 Circuit):非 I 门恰被
  一个模板覆盖、映射与 CX 角色正确、select ⊆ condition、Gate 效果
  覆盖非 select 触位(条件模板的 Gate 效果必须是降级 X/Z 形态)、
  barrier 引用完整(空计划——电路无非 I 门——除外:其 barrier 无执行
  语义,计划不引用)。
- **执行前**(`validate_plan_for_execute`,无需 Circuit):结构保序、
  select 位为 Outer、效果位号 ∈ 工作集、容量、布局一致。

### 4. Options 修订

删除 `backend` 字段(生产路径唯一 = HIP,ADR 0004);新增
`block_qubits`(0⇒min(n,16))、`group_qubits`(0⇒min(n,22),工作集
总位宽)、`codec`("raw"|"hipsz")、`abs_error_bound`(绝对误差界/每实
分量,仅 hipsz)、`device/host_memory_budget_mb`。显式 block > n 报错,
group 超过 n 收敛为 n。

### 5. 执行装配:链接期强符号工厂

`create_execution_context` 由**链接期显式选择**实现:HIP=OFF 时 stub
编入 `compqsim`(抛"backend not built");HIP=ON 时强符号唯一存在于
`compqsim_hip`,simulate() 直接引用——漏链即构建期 undefined reference。
拒绝静态注册副作用(静态归档下未引用成员不被提取,注册器可能整体消失)。
**静态归档注意事项**:纯公共 API 的可执行文件若自身不引用任何
compqsim_hip 符号,`compqsim_hip.a` 会先于 `compqsim.a` 被扫描而整体
跳过;消费者需引用工厂符号或使用 `--whole-archive`/`LINK_GROUP:RESCAN`
(CMake ≥ 3.24)。仓库内基准以 volatile 分支强制引用;公共头验收由
同二进制内直接引用满足(`tests/hip/simulate_public_tests.cpp`)。

### 6. 数值验收分级(先定后测,不属"失败后放宽")

| 对象 | 方式 |
|---|---|
| Raw 编解码、纯搬运、拆分拼接 | 字节精确 |
| 规定为精确置换的 X/CX/SWAP | 保留既有针对性字节测试 |
| 不同 b/g、不同 kernel 分派、D4 优化 | 预定容差(短电路 atol=1e-12/rtol=1e-10;长电路沿用 ADR 0004 分档)+ 范数 + global_phase |
| 有损压缩、不同 Stage 划分 | 独立误差预算(ADR 0006) |

稠密 HIP 与分块 HIP 共用执行器,是**差分对照**;独立数值来源 =
CPU 独立解释器 + MQT 金值。

### 7. 四条核心架构约定(本文引用,长期约束)

1. 编码格式独立于计算布局(AoS 是解码后的门计算布局;公共块描述与
   Codec 私有参数分开);
2. 驻留与搬运独立于逻辑块身份(Host 驻留是首版策略;Runtime 只经
   块访问入口读写);
3. Stage 是逻辑执行边界,物理写回由策略决定;
4. 编码缓冲可被传输层直接使用(D2H 只是首版持久化;聚合保持逻辑块
   边界;跨节点需显式序列化,进程内 BlockMeta 不得直接充当协议)。

一致性契约:首版同步执行保证每块唯一有效状态;引入缓存/异步必须扩展。

### 8. 删除清单(一次性,无兼容层)

`Options::backend`、旧 `WorkingSet`、`ExecutionPlan::Segment`、
`compression::encode/decode` 旧自由函数、`CompressedState::blocks()`、
`src/memory/`、`src/communication/` 空占位文件(职责保留在
architecture.md,见分层职责一节)。

## 后果

- 分层职责(state=逻辑身份与访问;memory=缓冲分配/块驻留/缓存放置;
  communication=搬运;runtime=协调与执行依赖)在架构文档中保留;
  首版由 ExecutionContext 与块访问入口以最小形式承担。
- 后续优化尽量局限在对应模块(动态位重排除外,它天然影响 Planner、
  索引解释与结果查询)。
