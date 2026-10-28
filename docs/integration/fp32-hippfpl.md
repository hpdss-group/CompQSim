# FP32 AoS 与 hipPFPL 接入

工作分支为 `dev_ztx`。生产状态、工作集、准备后的门系数、门运算和压缩器输入/输出采用 FP32 AoS，每个复振幅 8 字节。公开角度与查询结果仍使用 double，概率/范数和压缩质量计算先将 FP32 分量提升为 FP64 再乘加；独立参考模拟器使用 FP64。当前没有生产 FP64 切换，SoA 后续独立适配与测试。

## 编码与默认配置

| `Options::codec` / `--codec` | 实现 | 误差控制 |
|---|---|---|
| `raw` | 精确保留 FP32 AoS 字节 | 无压缩误差；门运算仍为 FP32 |
| `hipsz` | 固定 hipSZ 的 FP32 plain kernel | ABS / RMS / basic H |
| `pfpl` | 原 PFPL 差分预测管线 | ABS / RMS / basic H |
| `pfpl_raw` | PFPL 去除预测阶段 | ABS / RMS / basic H |
| `pfpl_xor` | PFPL 相邻量化字 XOR 预测 | ABS / RMS / basic H |
| `pcodec` | 固定 Pcodec 模型与 tANS 管线 | ABS / RMS / basic H |

默认 `codec="pfpl_raw"`、`error_control=ErrorControl::kFidelity`、`fidelity_target=0.999`；`rms_tolerance=1e-3`、`abs_error_bound=0`。`pfpl_raw` 是有损算法名，与精确的 `raw` 不同。当前接入固定原生实现，不提供 balanced/fastest/smallest 或额外 H 消融开关。

```bash
# 默认 pfpl_raw + basic H=.999
build/dtk-hip-release/compqsim_cli --qasm circuit.qasm --simulate

# 原 PFPL，逐阶段 RMS
build/dtk-hip-release/compqsim_cli --qasm circuit.qasm --simulate \
  --codec pfpl --error-control rms --rms-tolerance 1e-3

# Pcodec，逐分量 ABS；b>=12 才满足原生 FP32 平面最小几何
build/dtk-hip-release/compqsim_cli --qasm circuit.qasm --simulate \
  --codec pcodec --error-control abs --abs-error-bound 1e-6 --block-qubits 12
```

CLI 单独传入 `--abs-error-bound` 会选择 ABS；它与显式 RMS/fidelity 互斥。C++ API 不做该推断，需同时设置 `error_control=ErrorControl::kAbsolute` 和正有限的 `abs_error_bound`。未编入所选 codec 的依赖时会报错，不会静默换算法。

## 表示与回退

AoS 只在 codec 边界拆成实、虚两个独立 FP32 平面。每个平面选择 Native、Raw 或精确正零；块元数据记录算法、平面类型、有效误差界及长度，解码按块自身元数据分派。全正零块使用无载荷的 `zero` marker；负零不能被当作正零 marker，零误差路径逐位保留 FP32 输入。正误差量化允许改变零的符号。

块格式与 wire 格式均为 v2，记录 FP32 与布局。v1 被拒绝，当前 decoder 不接收旧 AoS hipSZ 持久载荷；旧 `HipSZParams` 仅保留为内部请求兼容入口。PFPL 的 FP32 头部预留字节在编码前清零。拼接后的平面包可能不对齐，解码前复制到独立对齐的原生输入缓冲。

所有有损原生尝试都做真实解码，以 FP64 差值检查实际 FP32 输出的逐分量绝对误差。请求界向下转换为支持的正正常 FP32 值，再逐值检查量化转换支持域。不能安全量化时用 Raw；真实 ABS 验收失败时整个复数块回退精确 Raw。Native 平面不比 Raw 小时保留 Raw 平面，整个平面包加 26 字节参数后不小于 AoS Raw 时整个块回退 Raw，比较包含不同表示的元数据成本。

Pcodec 每个平面要求非空且为 16 KiB 整数倍，即 FP32 的 `N>=4096` 且 `N%4096==0`。不满足时不调用 Pcodec 原生；全正零仍使用 marker，其余保留 Raw。非有限振幅会令模拟失败，不把 NaN/Inf 包装成成功结果。

Release 和 Debug 都执行元数据、有效误差界及原生包头/长度目录检查。PFPL/Pcodec 内部压缩码流仍要求来自本适配器且未被修改；这些 extent 检查不是任意损坏或不可信码流的完整验证器。

## 三种误差控制

### ABS

`--error-control abs --abs-error-bound eb` 保证每次实际存储的重编码，相对于该次压缩输入，每个实/虚分量的误差不超过 `eb`。它不是完整电路的最终振幅误差界，也不包含后续门运算舍入。

### RMS

`--error-control rms --rms-tolerance t` 在实际 planner stage 边界验收整阶段真实解码的相对 L2 误差 `||v-u||₂ / ||u||₂ <= t`。原生 ABS 请求按各块实、虚平面 RMS 独立缩放，乘以 `0.99` 余量和当前尝试因子。默认 `t=1e-3` 是逐阶段界，不是整条电路的最终误差上限。

### basic H（CLI 名 `fidelity`）

使用未归一化指标 `H = 1 - |1 - |<reference, output>|²|`，不会通过事后归一化或修正全局相位提高分数。

每阶段以 FP64 汇总输入/输出平方范数、复内积、直接误差和投影残差，维护累计夹角 `A` 与累计对数范数比 `L`。接受条件约束 `exp(L) cos²(A)` 的下界和 `exp(L)` 的上界，目标默认 H≥0.999，内部损失预算带 `0.99` 余量。局部残差转换到全局投影时包含交叉项，避免直接相减两个近等范数。

RMS/basic H 都先构建独立候选存储集合，全部 rank 完成质量归约和共同决策后才发布。拒绝时源阶段保持可重放，候选释放，重新从原阶段输入执行；最多 6 次有损尝试后精确回退。精确回退仍验收质量，失败直接终止。阶段质量摘要在首个窗口前整批准入并预留。

**压缩证书只计压缩引入的误差，FP32 门系数与门算术舍入不在证书内。** 最终对 FP64 理想参考的 H 必须独立测量；不能由内部证书推导所有深度、全部电路的最终 H 保证。下文矩阵同时检查阶段判据和独立 FP64 参考。

## 固定依赖与构建

| 依赖 | 本轮固定版本 | 本地验收位置 |
|---|---|---|
| hipPFPL | `b8e1945a68d82666786e8af181a060dc2a3d6159` | `/workspace/hipPFPL-dcu`，源码只读 |
| hipSZ | `edaa03ffb5f8bfaea8190ea84d8c359ae0a8c1de` | `third-party/hipSZ/install` |
| Catch2 | v3.5.2 / `05e10dfccc28c7f973727c54f850237d07d5e10f` | `third-party/Catch2` |
| 工具链 | DTK 26.04，HIP target `gfx936` | `/opt/dtk-26.04` |

依赖获取和本地 preset 模板见[开发指南](../development.md)。配置示例：

```bash
source /opt/dtk-26.04/env.sh
cmake --preset dtk-hip-release \
  -DCOMPQSIM_WITH_MPI=ON -DCOMPQSIM_WITH_HIPSZ=ON \
  -DCOMPQSIM_WITH_HIPPFPL=ON \
  -DCOMPQSIM_HIPPFPL_SOURCE_DIR=/workspace/hipPFPL-dcu \
  -DCOMPQSIM_CATCH2_SOURCE="$PWD/third-party/Catch2"
cmake --build build/dtk-hip-release --parallel 4
```

CMake 校验 hipPFPL 提交和 native 源码状态，在 CompQSim 构建树内编译；允许依赖的文档改动，不使用预编译 archive。host OpenMP runtime 显式目标链接，避免普通 host archive 进入 HIP OpenMP offload linker。hipSZ 必须同时设置厂商 `HIPSZ_HIP_ARCHITECTURES=gfx936` 和 CMake HIP 架构，命令见开发指南。

设备准入包括工作集、持久载荷、编码输入、split/trial/concat、两个原生包缓冲、归约和原生 scratch；Host 包括四个 pinned staging 槽、原生 pinned 读回及整阶段质量摘要。Pcodec scratch 包括模型表、排序和 hipCUB 构造期临时容量，不能只用最终 Raw 包界估算。候选与旧状态提交前共存，预算需计入该峰值。

## 验收证据

2026-10-28 更正了本次工作的 Git 作者与提交者。下述日志中的旧提交号保持当时记录；对应的新提交内容树完全相同，见[署名更正映射](authorship-rewrite-20261028.md)。当前依赖固定值已更新为更正后的 hipPFPL 提交。

本轮最终代码为 `dev_ztx` 上的 `d945be254c88b0a9138bd7f3a2f28e30dff16c44`，前序 FP32 提交为 `6855905`。以下 2026-10-28 日志记录开发期间各轮工作树，最终定向回归覆盖后续增量；不将它们表述为同一个最终 HEAD 上重新全跑。日志路径相对仓库根，属于本地构建产物，不保证随源码分发。测试期间未修改固定 hipPFPL 原生源码。Catch2 用例数、矩阵场景数和 CTest 注册项数是不同口径。

机器可读汇总为 `build/integration-validation-summary.json`，记录最终代码与依赖提交、8 组最终日志的 SHA-256、benchmark 指标及未运行范围。

| 状态 | 覆盖范围 | 证据 |
|---|---|---|
| PASS | 独立 CPU 构建，无 HIP runtime 链接；178 个有效 CTest 项，CLI 44/44，MQT 3,924 断言 | `build/integration-artifacts/cpu-integration-final-20261028/summary.json` 与同目录 `cli.stdout`、`corpus.stdout`；初次未配置语料的内部 skip 已通过定向语料补跑补齐 |
| PASS | 完整接入后的 Release fast/premerge，193/193 CTest 项 | `build/integration-release-premerge-final.log` |
| PASS | Release 单/双 rank 压缩算法矩阵，分别 50/22 场景；事务调整后单 rank 重跑 | `build/compression-matrix-np1.log`、`build/compression-matrix-np2.log`、`build/compression-transaction-np1.log` |
| PASS | Release 四 rank 分布式数值（含 24q）和四 rank 压缩矩阵，2/2 CTest 项 | `build/integration-release-four-rank-final.log`；分布式每 rank 13 用例、15,673 或 15,675 断言；压缩矩阵每 rank 7 用例、724,297 断言 |
| PASS | 完整接入后的 Debug fast/premerge，196/196 CTest 项 | `build/integration-debug-premerge-final.log` |
| PASS | Debug 单/双/四 rank 压缩矩阵及 MQT，4/4 CTest 项 | `build/integration-debug-compression-final.log`；单 rank 矩阵 7 用例、1,642,745 断言，双/四 rank 每 rank 7 用例、724,297 断言 |
| PASS | Debug 四 rank 分布式回归，含 24q，1/1 CTest 项 | `build/integration-debug-four-rank-final.log`，每 rank 15 用例、15,682 或 15,684 断言 |
| PASS | profiling 独立构建的双 rank 压缩矩阵与统计断言 | `build/integration-profiling-compression-final-2.log`，每 rank 7 用例、724,301 断言；实际二进制位于 `build/integration-profiling/` |
| PASS，仅冒烟 | benchmark 输出、真实 profiling 字段、解析 GHZ 参考验收 | `build/integration-benchmark-smoke.log` 与 `.jsonl`；16q、单 rank、`pfpl_raw`/H=.999、1 次预热/2 次重复 |
| PASS | 最后增量：Raw `attempted_groups` 全局计数、collective 探针通信次数、单卡 Bell/GHZ examples，4/4 CTest 项 | `build/integration-final-stats-examples.log` |

本轮编译/CPU 证据目录已整体保留到忽略目录 `build/integration-artifacts/`；历史 command JSON 中的原始路径保持原样，不据此改写当时的执行记录。

首轮 Release 回归在查询上下文预算处失败，`build/integration-release-regression.log` 为 187/188；修复后的 `build/query-budget-regression-2.log` 定向通过，随后 Release fast/premerge 全部通过。首轮定向 extended 的 `build/integration-release-extended-final.log` 为 5/6，其余语料、探针和压缩测试通过，四 rank 失败来自旧 fixture 的 Host 预算 `1 MiB`，连 4 个 pinned staging 槽所需的 `16 MiB` 都无法容纳，提前在上下文创建处失败。fixture 调整为 `21 MiB`，允许上下文和初始化通过，仍不足以容纳集中输出组；上表四 rank 回归明确检查 `window admission: a single group is inadmissible` 的协调拒绝，不通过放开目标窗口预算来隐藏失败。

`build/integration-profiling-compression-final.log` 的首次命令受 preset 影响，实际重复执行了 Release 构建；该日志保留但不计为 profiling 证据。有效统计构建证据是上表带 `-2` 的日志，其测试目录、可执行文件路径与统计断言均对应独立 profiling 构建。

矩阵为本地独立 FP64 解释器对照的 QAOA 形状、QFT 形状、BV 和 VQE 形状 14q 电路，`b=12`、`g=13`，真实 planner 产生 8–16 阶段。单 rank 为四个 hipPFPL 算法 × ABS/RMS/H × 四类电路的 48 场景，加 hipSZ RMS/H 两场景；双/四 rank 为每个 hipPFPL 算法各 1 个 ABS、2 个 RMS、2 个 H，共 20 场景，加 hipSZ 两场景。ABS 使用 `1e-6`，RMS 使用默认 `1e-3`，H 使用默认 `0.999`。所有矩阵场景检查实际 native 调用且保留 native 平面；受控模式另检查已接受候选中存在 native 平面，避免把全部 Raw 回退误当作算法验收。矩阵目标也覆盖零/单阶段、空 rank、重复模拟、查询生命周期及事务边界。

日志打印的 H 模式最终实测 H：单 rank 17 场景为 `0.999753–0.999985`，双 rank 9 场景为 `0.999753–0.999983`（显示精度取自日志）。这些数值只覆盖上述电路和参数。阶段重试、最终全振幅、查询范数/概率也参加断言。

benchmark 冒烟 JSONL 另记录未归一化 H=`0.99982368404322841`，`performance_collected=true`。其 normalized fidelity=`1` 与 H 是不同指标；单个 GHZ 冒烟没有算法 A/B 对照，不是压缩率或速度优越性的证据。

前序直接 hipSZ FP32 原生 ABS 探针曾有 3/8 用例失败，包括 `n=64, eb=1e-9` 和 `n=1000 sine, eb=1e-6`。该证据保留；现有严格 ABS 合同通过的是加入真实解码验收与 Raw 回退的生产 PlanarCodec，不能解释为厂商原生量化器已修复。测试输入、seed 和数学误差界未放宽。

按当前设备授权范围定向运行已注册项，执行前确认目标设备与 rank 数：

```bash
ctest --preset dtk-hip-release -R '^(planar_codec_contract|hipsz_contract_tests)$' --output-on-failure
ctest --preset dtk-hip-release -R '^compression_matrix_np1$' -V
ctest --preset dtk-hip-release -R '^compression_matrix_np2$' -V
ctest --preset dtk-hip-release -R '^compression_matrix_np4$' -V
ctest --preset dtk-hip-release -R '^compression_boundaries_np4$' -V
```

## 明确限制

- 原生 PFPL 仍继承 U010：FP32 量化/反量化中的有符号移位存在 C++17 未定义行为。整数转换 preflight 不消除该源码问题；固定源码保持不变，本轮未将其报告为已复现运行损坏或已修复。
- FP32 门舍入不计入压缩证书；SoA 和生产 FP64 尚未实现。八 rank 因本轮无足够可用设备而未运行，多节点未运行；单节点四 rank 结果不能外推为这两项已通过。
- codec 调用和分解计时包括失败尝试；`compression_trials` 区分接受/拒绝，记录含块信封的 `stored_bytes`。压缩调用数不等于最终保留的 native 平面数。
- 尚未在相同电路、设备、布局、目标误差和计时范围下完成匹配的压缩率/速度比较。当前日志时长是正确性证据，不能据此宣称某算法更快或压缩率更优；后续优化按压缩率优先评估。
- 历史 FP64/v1 冻结字节摘要保持不动，因不适用于新精度/格式契约，本轮未运行该 digest 验收。当前数值验收使用独立 FP64 解释器、MQT 金值、严格编解码误差与真实单/多 rank 回归；它们不构成旧包字节兼容声明。Debug 宿主 ASan/UBSan 不等于 GPU 原生 kernel 已被净化器验证。
