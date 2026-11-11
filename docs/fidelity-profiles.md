# 压缩配置

`--fidelity-profile` 选择控制策略和布局，`--codec` 选择 `pfpl_raw`、`pfpl_xor` 或 `pcodec`。四种配置均支持这三个压缩器，默认 `triangle-aos` 和 `pcodec`。

| 配置 | 角度累计 | 门工作区与压缩布局 | 末段处理 |
| --- | --- | --- | --- |
| `triangle-aos` | 测得角度直接累加 | 实虚交错 | 满足条件时精炼末包，保留首次末段重试规则 |
| `triangle-soa` | 同上 | 实虚双平面 | 同上 |
| `rss-aos` | 测得角度的平方和开根 | 实虚交错 | 调整已有可行增益，沿用压缩载荷 |
| `rss-soa` | 同上 | 实虚双平面 | 同上 |

## 预算与验收

`--abs-budget` 默认 `0.001`，目标为 `H = 1 - budget`。预算范围为 `[0,1)`，零预算走精确回退。CLI 拒绝使 H 舍入为 1 的非零预算。保真度配置保存策略、布局和原始预算，H 目标由预算派生。

多阶段的物理 ABS 初值为 `budget * exp2(-0.5 * n)`。单阶段首包按可用角度预算选初值。每次试算从已提交输入出发，真实解码候选包并测量质量，验收后才提交。拒绝时保留原输入重试。范数增益随状态保存，计入完整包字节，并在后续门运算前应用。

参考态用于独立验收。累加策略基于角度三角不等式，浮点测量与门舍入尚无端到端误差证明。RSS 是经验模型，历史反例见下文。

## 编解码边界

AoS 使用一条实虚交错流，SoA 使用两个标量平面。CompQSim 链接固定 hipPFPL 的 FP32 接口。Pcodec 每条标量流至少为 16 KiB，且须为 16 KiB 的整数倍，否则走精确回退。内部 Raw 和 Zero 用于精确存储与回退。

标量 Pcodec 使用私有流，FP32 批接口借用调用方的 HIP 流。hipPFPL 提供包容量、设备工作区和锁页 Host 工作区的估算。压缩沿用原 PFPL 量化和网格，实际解码越过 ABS 界时精确回退。

固定 ABS、裸 RMS、混合提案、抖动、门数预算和分平面双容差等研究入口已退役，旧参数显式报错。历史 PTD、PQG1/PQG2 包由归档程序读取。

## 实现与测试入口

| 位置 | 职责 |
| --- | --- |
| `fidelity_policy.hpp`、`error_control.*` | 角度表达式、预算、候选验收、重试和首包初值 |
| `dynamic_lambda.hpp`、`compensated_response.hpp` | 未补偿和补偿响应的容差提案 |
| `norm_gain.hpp`、`compensated_sum.hpp`、`invalid_recovery.hpp` | 增益与舍入界、稳定质量归约、无效候选恢复 |
| `terminal_gain_target.hpp` | RSS 末段增益调整 |
| `window_driver.cpp` | 汇总阶段质量、提交候选、拒绝后重放 |
| `planar_codec.*`、`execution_context.hip` | 布局、编解码、质量测量、工作区及增益应用 |
| `block_format.*`、`native_packet.hpp`、`wire_format.*` | 包校验、编码身份和存储及传输字节 |
| `options`、`plan_digest`、`circuit_bench`、`cmake/hippfpl.cmake` | 参数、执行身份、独立验收记录和依赖固定 |

相关测试见[覆盖说明](../tests/COVERAGE.md)，构建见[开发指南](development.md)。

## 历史验收

四版源码、依赖、二进制、结果和绘图恢复记录归档于 `/workspace/recovery-20261031/four-profiles-closeout-20261105/archive`。各结果对应原构建和依赖。该次收口完成定向验收，103 例全量未重跑。

2026-11-05 的 14 比特、141 门、16 阶段电路在两种 RSS 布局下测得原始 `H=0.9988739956560143`，低于 `0.999`。当次冻结版与重构版的 H、实际容差、增益、包字节（AoS 8023 B，SoA 7971 B）及候选轨迹一致，失败记录在 `/workspace/recovery-20261031/four-only-refactor-20261105/rss-complex-ab/attempt2/result.json`。
