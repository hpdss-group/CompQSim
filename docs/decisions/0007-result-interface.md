# ADR 0007:结果接口契约(第二阶段 D2)

- 日期:2026-10-09
- 状态:Accepted
- 前置:ADR 0004(GPU-only)、ADR 0005(布局/装配)

## 决策

### 1. 结果拥有最终编码状态

`SimulationResult` 拥有 `CompressedState`(pimpl,公开头不暴露内部
类型),按需解码查询,不强制暴露完整稠密数组;批量振幅查询按 BlockId
合并、每块只解码一次(单块解码缓存);`norm()` / `z_expectation()` 逐块
流式。

### 2. 解码资源生命周期

查询时延迟创建自有解码上下文(`create_query_context`:最小单块上下
文),**绝不借用已销毁 Runtime 的缓冲或流**;hipSZ 块走设备解码,Raw
块纯 Host 恒等路径(无需设备)。查询开销与模拟统计分开(RunStats 归
simulate,查询不重置)。

### 3. global_phase 恰乘一次

振幅与全量导出统一乘 `exp(i·global_phase)`(恰一次);概率、二范数、
Pauli-Z 串期望不受相位影响,不走乘相位路径。MQT 金值对照按元数据
设置一次 circuit.global_phase 后经 simulate 走此路径。

### 4. 查询接口(本轮)

`amplitude(i)`、`amplitudes(indices)`(按块合并)、`probability(i)`、
`norm()`、`z_expectation(qubits)`(块内低位变化/高位恒定的分解求和)、
`stats()`、`num_qubits()`。

### 5. shots 采样后移(未决契约)

本轮不实现 shots。未来实现时须先定:有损态总概率 Z=Σ|ψ|² 的归一化
处理;排序随机数后是否恢复 shot 原序;零范数/非有限值/无 readout/
零 shots 的行为;跨平台浮点累计差异(固定 PRNG 只保证随机数序列,
不保证累计与结果逐位一致);检验须用考虑整体误报率的预先确定方案
(不做逐项 3σ)。readout 语义(顺序赋值、后赋覆盖、未测 clbit=0)
已由 ADR 0001 固定,采样实现遵守之。

### 6. 运行统计

RunStats 公开:stages/groups/blocks、H2D/D2H 字节、encode 调用计数
(raw/hipsz 分开,raw_fallbacks 单列)、Host 峰值(提交期新旧载荷
共存)、逐编码轮次实际 eb、三时间(墙钟/Host 提交/设备事件——压缩器
内部存在同步,局部耗时不可相加)。
