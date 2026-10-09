# CompQSim 架构(第二阶段 D4 现状)

CompQSim 以**压缩态为系统主体**:量子态由编码块(CompressedBlock)组成
并持久存在;稠密振幅只在工作集内临时物化(设备侧),只有编码载荷过总线。
四个研究优化方向(压缩表示与块级自适应 / 压缩感知规划 / CPU–GPU 分层
压缩内存 / 压缩通信)各有明确落点。

## 执行主线(已闭环:ADR 0005/0006/0007)

```text
Circuit(不可变)
   │  Planner(mixing 驱动,两遍;条件位留 Outer)
   ▼
ExecutionPlan(StageOp 有序模板,计划拥有局部化数据)
   │  Runtime:先规划后分配;单上下文贯穿(预算检查)
   ▼
CompressedState(按 BlockId 的编码块容器)── 逐块流式初始化
   │  逐组:Host 载荷→H2D→设备解码→门执行→设备编码→长度→D2H→校验→提交
   ▼
SimulationResult(拥有最终态;按需解码查询,延迟创建自有解码资源)
```

simulate() = 校验 → 规划(容量错误先于任何分配)→ 创建上下文 →
流式初始化 → 执行 → 构造结果。失败边界:新载荷校验前不覆盖旧载荷;
失败即整次抛出;已完成块组可能已写回,不承诺回滚。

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
   跨节点需显式序列化元数据,进程内 `BlockMeta` 不得直接充当协议。

一致性契约:首版同步执行保证每块唯一有效状态;引入缓存或异步执行时
必须扩展新旧版本/异步借用/脏数据的一致性契约。

## 模块与职责

| 目录 | 职责 | 当前内容 |
|---|---|---|
| `include/compqsim/` | 公开接口 | Circuit/Builder/QASM/validate、Options(block/group/codec/eb/预算)、simulate、SimulationResult+RunStats |
| `src/core/` | 持久布局与索引(不依赖 HIP/压缩库) | types、StateLayout、拆分/拼接、ws_local_bit、Options::validate |
| `src/frontend/` | 产出统一 Circuit 的薄前端 | Builder、QASM2 子集、门目录/校验/dump |
| `src/planner/` | Circuit → ExecutionPlan | mixing/condition 门语义分析、两遍贪心(条件模板)、两层验证;可接收成本信息,首版只用容量 |
| `src/state/` | 逻辑块身份与访问 | CompressedState(id 索引容器、插入/替换/共存峰值统计) |
| `src/compression/` | 编码格式与元数据 | BlockMeta+Codec 私有参数变体、容量上界公式 |
| `src/runtime/` | 生命周期与执行循环 | simulate 装配、流式初始化、按组解释执行(查表+Scale 冲刷)、失败边界、统计、结果实现 |
| `src/backend/` | 数值计算与设备能力 | prepare_gates、ExecutionContext 契约(链接期工厂)、backend_info |
| `src/backend/hip/` | HIP 实现 | apply_gates(11 kernel,零改动)、ExecutionContext(预算/staging/计时)、scale_working_set、max-abs 归约、hipSZ 适配器 |

分层职责(空占位文件已删,职责保留在此,首版由 ExecutionContext 与
块访问入口最小承担):`state`=逻辑身份与访问;`memory`=缓冲分配、块
驻留、缓存与放置策略;`communication`=数据搬运(聚合按逻辑块边界);
`runtime`=协调与执行依赖。Context 持有资源 ≠ Runtime 承担所有分配策略。

## 依赖方向(scripts/check_deps.sh 守卫)

- `core` 不依赖 HIP/MPI/压缩库;`planner` 不分配显存、不调 hipSZ;
  `runtime` 不做门索引与压缩算法;`state` 不做设备调度。
- **HIP 头只在 `src/backend/hip/` 与 `tests/hip/`**;**hipSZ 头只在
  `src/backend/hip/` 与 `tests/hip/`**。
- 工厂为链接期强符号(ADR 0005 §5):HIP=OFF 时 stub 编入 compqsim;
  ON 时定义唯一在 compqsim_hip。纯公共 API 的静态归档消费者注意事项
  见 ADR 0005。

## 关键类型关系

- `StageOp` = 一原始门一模板:orig_index + select_bits(≤2 Outer 位)
  + effects[4](Skip/Gate/Scale);"≤2 select/4 槽"是当前 17 门的内部
  表示限制,非永久契约。
- `BlockMeta`(公共)+ `CodecParams`(Raw/HipSZ 私有参数变体)随块
  持久,解码仅凭块自身元数据。
- `RunStats`:计数(raw/hipsz/回退分开)、字节、共存峰值、逐轮 eb、
  三时间(墙钟/Host/设备;压缩器内部同步,局部耗时不可相加)。

## 数值验收分级(ADR 0005 §6)

字节精确(Raw/搬运/拆分拼接、既有置换测试)/ 预定容差+范数+相位
(不同 b/g、kernel 分派、D4 优化)/ 独立误差预算(hipSZ,ADR 0006 §7)。
独立数值来源 = CPU 独立解释器 + MQT 金值;稠密 HIP 为差分对照。

## 后续优化落点(本轮不实现、不加无用途字段)

门融合与 k 参数(独立执行准备步骤产生融合操作,不改公开 Circuit);
双槽位/流水线/批量搬运/事件限流;hipSZ scratch 复用(vendor 补丁);
块级自适应压缩;CPU–GPU 分层缓存;压缩通信聚合/RDMA;shots 采样
(未决契约见 ADR 0007 §5);内存池;自动 group_qubits;断点续跑;多 GPU。
