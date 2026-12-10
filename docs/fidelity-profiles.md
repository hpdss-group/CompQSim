# 压缩配置

`--codec native` 指定 CompQSim 原生压缩，也是省略该选项时的默认值。`--fidelity-profile` 选择角度累计方式和门工作布局，默认 `triangle-aos`。

| 配置 | 角度累计 | 门工作区 |
| --- | --- | --- |
| `triangle-aos` | 测得角度直接累加 | 实虚交错 |
| `rss-aos` | 测得角度的平方和开根 | 实虚交错 |
| `triangle-soa` | 测得角度直接累加 | 实虚双平面 |
| `rss-soa` | 测得角度的平方和开根 | 实虚双平面 |

加载[阶段预算配置](../benchmark/circuit/configs/stage-gain-native.env)后，原生有损路径支持单 rank、AoS、16 比特块且总比特数不超过 28。和已有记录做同配置累加对照时，可以保留 `rss-aos` 并用 `COMPQSIM_COMPARE_TRIANGLE=1` 切换账本。零预算、未加载认证配置或超出当前认证范围时执行精确存储。

## 预算与验收

`--fidelity-budget` 默认 `0.001`，目标为 `H = 1 - budget`。预算范围为 `[0,1)`，零预算走精确回退。CLI 拒绝使 H 舍入为 1 的非零预算。保真度配置保存策略、布局和原始预算，H 目标由预算派生。

直接预算路径从各阶段剩余角度和范数预算生成窗口约束。压缩器对候选重建计算范数、重叠与残差，窗口超额时可以局部修补或写入精确包。认证模式汇总最终包的质量统计，供阶段账本和后续预算使用。共用范数增益随提交态保存，并在后续物化时应用。

累加的方向界来自角度三角不等式。RSS 的概率结论依赖最终提交压缩误差的方向分布。设备浮点误差和独立参考态验收属于实际运行的校验。

## 编解码边界

原生压缩器在 HIP 上编解码。通用包保存量化标签，并按实际字节选择无损表示。符合结构条件的窗口可以采用相位模板、常值或稀疏包、实值编码和精确别名。内部 Raw 和 Zero 用于精确存储与回退。

现行 CLI 接受 `native`。旧压缩器参数和实验控制选项会显式报错。历史结果和历史码流应配套原归档二进制复核。

## 实现与测试入口

| 位置 | 职责 |
| --- | --- |
| `fidelity_policy.hpp`、`error_control.*` | 角度、范数和跨阶段预算 |
| `stage_fidelity.hpp`、`window_driver.cpp` | 窗口约束、阶段质量汇总、验收与提交 |
| `planar_codec.*`、`native_codec/`、`execution_context.hip` | 编解码、结构选择、质量测量和增益应用 |
| `block_format.*`、`native_packet.hpp`、`wire_format.*` | 包校验、编码身份和存储及传输字节 |
| `options`、`plan_digest`、`circuit_bench` | 参数、执行身份和独立验收记录 |

相关测试见[覆盖说明](../tests/COVERAGE.md)，构建见[开发指南](development.md)。

## 历史验收

四版源码、依赖、二进制、结果和绘图恢复记录归档于 `/workspace/recovery-20261031/four-profiles-closeout-20261105/archive`。各结果对应原构建和依赖。该次收口完成定向验收，103 例全量未重跑。

2026-11-05 的 14 比特、141 门、16 阶段电路在两种 RSS 布局下测得原始 `H=0.9988739956560143`，低于 `0.999`。当次冻结版与重构版的 H、实际容差、增益、包字节（AoS 8023 B，SoA 7971 B）及候选轨迹一致，失败记录在 `/workspace/recovery-20261031/four-only-refactor-20261105/rss-complex-ab/attempt2/result.json`。
