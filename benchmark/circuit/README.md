# circuit:冻结电路统一端到端基准(取代 blocked_sim 的生产入口)

## 当前版

`compqsim_circuit_bench` 默认使用 `triangle-aos` 和 CompQSim 原生压缩器（`native`）。可选策略和布局见[压缩配置](../../docs/fidelity-profiles.md)。`--fidelity-budget` 默认 `0.001`，独立 H 验收使用 `H >= 1 - budget`。

`corpus_bench.py` 在 20q 四类电路上运行原生 `triangle-aos` 和 `rss-aos`，只汇总末态。续跑会核对压缩器和 `COMPQSIM_S3_PIPELINE`（未设置按 `1`）。变更设置须使用新结果目录。历史 PFPLRaw 和 Pcodec 结果可各自汇总，保留原来的四种配置。

## 单实例

按[开发指南](../../docs/development.md#构建)加载 DTK 和 MPI 环境。从仓库根目录运行。

    source /opt/dtk-26.04/env.sh
    cmake --preset hip-release -DCOMPQSIM_BUILD_BENCHMARKS=ON \
      -DCMAKE_HIP_COMPILER=/opt/dtk-26.04/llvm/bin/clang++ \
      -DCMAKE_HIP_ARCHITECTURES=gfx936 -DCOMPQSIM_WITH_MPI=ON
    cmake --build --preset hip-release --target compqsim_circuit_bench compqsim_reference_export -j8
    source benchmark/circuit/configs/stage-gain-native.env
    mpirun -np 1 build/hip-release/compqsim_circuit_bench \
      --qasm circuit.qasm --meta circuit.meta \
      --codec native --fidelity-profile rss-aos --fidelity-budget .001 \
      --verify ref-h --state-file reference.f64 --state-format binary-fp64 \
      --warmup 1 --repeats 2 --out results.jsonl

`--block-qubits` 和 `--group-qubits` 为 `0` 时由规划器选择。显式设置须满足 `b <= g <= n`。旧 sweep 和配置清单配套使用 `develop@b9188d8` 的基准程序。

## 计时与验收

每次从初态运行 `simulate()`，`wall_ms` 取最慢 rank，含原生初始化、模拟和内部检查。查询和独立参考态验收在计时外。默认预热 1 次、正式运行 5 次，记录正式样本及中位数、IQR 和极值。

- `--verify none` 跳过独立验收。正式速度对照配套同二进制、同电路的独立 H 结果。
- `--verify ref-h` 用完整参考态检查原始 H。`ref` 同时报归一 F、相位对齐 L2 和范数。`analytic:ghz` 和 `analytic:w` 用解析参考。`ref` 和 `analytic` 也检查 H，F 或范数阈值超限时独立验收失败（退出码 3）。
- `binary-fp64` 为无头小端实虚双精度。超过 24q 的参考态使用该格式和单 rank，流式读取上限为 32q。结果保存参考态和电路的 SHA。

## 结果口径

阶段 CR 为完成阶段 CR 的等权调和平均。末态 CR 为 FP32 Raw 字节数除以最终完整包字节，计入块封套、载荷和全局状态元数据。结果保留失败和 `CR < 1`。

JSONL 保留配置、全部正式时间样本、候选轨迹、增益、完整包字节和独立 H/F。顶层 `encode_round_error_bounds` 取最后一次正式运行。扩展 Host/设备耗时和计数由 profiling 构建提供，不可用时为 `null`。

<details>
<summary>develop@b9188d8 原版参数、清单与基准流程</summary>

`compqsim_circuit_bench`(独立可执行,**不注册 ctest**,无绝对值断言)。
输入是冻结的 MQT 电路 QASM + 元数据,经生产 `simulate()` 集体入口执行;
每个进程只运行一个 **实例 × 模式 × 精度 × rank** 配置,批量矩阵、超时与
失败分类由本目录 `scripts/sweep.py` 承担(本目录自包含:runner 源码 +
`configs/` 作业清单 + `scripts/` 驱动 + 协议文档)。

## 快速开始

```bash
# 1) 离线生成性能语料(装有 mqt.bench==2.3.0 / qiskit==2.5.2 的环境;
#    产物入 corpus/mqtbench-performance/,不入库)
utils/mqt_corpus/generate.sh performance --sizes 24,28,32,40

# 2) 构建(需 HIP + MPI;建议独立构建目录,勿与日常测试混用)
cmake --preset dtk-hip-release -DCOMPQSIM_BUILD_BENCHMARKS=ON \
      -B build/dtk-hip-release-bench   # 或对现有目录追加开关
cmake --build build/dtk-hip-release-bench -j

# 3) 单实例(直接可复现;等于 sweep 的一条命令)
mpirun -np 1 build/dtk-hip-release-bench/compqsim_circuit_bench \
  --qasm corpus/mqtbench-performance/ghz_32q.qasm \
  --meta corpus/mqtbench-performance/ghz_32q.meta \
  --mode blocked-hipszp --block-qubits 16 --group-qubits 22 \
  --epsilon 1.5e-8 --verify analytic:ghz --fidelity-min 0.99 \
  --repeats 5 --warmup 1 --label ghz32.hipsz --out runs.jsonl

# 4) 矩阵(配置清单驱动;失败分类、链边界、运行清单见下)
python3 benchmark/circuit/scripts/sweep.py \
  --config benchmark/circuit/configs/smoke.json \
  --corpus corpus/mqtbench-performance \
  --runner build/dtk-hip-release-bench/compqsim_circuit_bench \
  --results build/benchmark-results/smoke
python3 benchmark/circuit/scripts/summarize.py --results build/benchmark-results/smoke
```

## 对照模式(R3:保留因果解释)

| 模式 | b | g | codec | 意义 |
|---|---|---|---|---|
| `dense-raw` | n | n | raw | 稠密参照;**仅真实预算允许时由配置显式给出**,禁止大规模默认先试 |
| `blocked-raw` | 可配 | 可配 | raw | 与压缩模式相同 b/g/rank/预算/布局 → 隔离压缩净收益 |
| `blocked-hipszp` | 可配 | 可配 | hipsz | 同组织下扫描 `--epsilon`;质量经验证档判定 |

narrow/wide 对照 = 同 `b` 不同 `g` 的两条 blocked-raw/hipsz 配置(见
`configs/standard.json` 的 qft narrow 档;四档清单 smoke / standard /
capacity / profile 均在本目录 `configs/` 下)。约束 `b<=g<=n` 违反即
`config_error`,不静默纠正;`dense-raw` 下显式传 b/g 也报错。

## 计时协议(R4)

- **单独计时**:MPI session 初始化、QASM 读取/广播、解析各自记录
  (`timing.session_init_ms / broadcast_ms / parse_ms`),不混入 simulate。
- **每次重复**:全体 rank `session_barrier` 对齐 → 各自测 `simulate()`
  墙钟 → `allreduce max` 为该次作业墙钟(`reps[i].wall_ms`)。
- **新鲜初态**:每轮独立 `simulate()`;上一轮结果与载荷在下一轮计时
  区间之外析构。预热轮(默认 1)不计入;正式轮(默认 5)报告
  median / IQR(近端秩四分位)/ min / max 与全部原值。极大容量实验可
  `--repeats 1`,记录里 `config.repeats` 如实标注,不宣称稳定速度。
- **三时间并列**:`wall_ms`(必测)与 `host_submit_ms / device_ms`
  (仅统计构建,`COMPQSIM_ENABLE_PROFILING=ON`)。压缩器内部存在同步,
  局部耗时不可相加;统计不可用时字段为 `null`,不以零值冒充。
- **计时区间外**:查询计时(`--queries K`,cold/warm/batch,先于验证以
  保持"simulate 后首个单块查询必为冷")与全部数值验证。

## 数值验证分层(§5.2)

| 档 | 内容 | 判定 |
|---|---|---|
| `none` | 不验证 | `evaluated=false`;正式结论不得只依赖该档 |
| `light` | 范数 + 预指定 Z/ZZ 可观测量 + 3 个抽样振幅 | 仅范数阈值;状态=部分验证 |
| `ref` | 全振幅参考态(`--state-file`,≤24q):归一化 fidelity、范数偏差、相位对齐 L2 | `--fidelity-min` + `--norm-tol` |
| `analytic:ghz` / `analytic:w` | O(n) 次振幅查询的解析 overlap(大规模可用) | 同上 |

- fidelity = |⟨ref|ψ⟩|²/(‖ref‖²·‖ψ‖²)(归一化,全局相位对齐);
  L2 = sqrt(‖ψ‖²+‖ref‖²−2|⟨ref|ψ⟩|)。参考态文件与正确性金值档同格式
  (每行 `re im`,q0=LSB,含生成器 global_phase → 相位对齐处理)。
- 阈值未过 → `status=accuracy_failed`,退出码 3,记录完整保留;
  汇总层不做 raw/hipsz 速度配对时排除该点(不以牺牲 fidelity 的点
  宣称提速)。
- `--norm-tol` 默认 1e-3;hipsz 大误差扫描按需放宽并如实记录。

## epsilon 规则(§5.1)

`Options::abs_error_bound` 是**每实分量绝对误差界**,既非相对误差也非
fidelity。跨规模扫描用 `epsilon = alpha·2^(−n/2)`(sweep 配置里写
`"epsilon": {"alpha": 1e-3}`),不用固定 1e-6——40q 均匀态振幅 ~9.5e-7,
固定 1e-6 会与振幅同量级,产生虚高压缩率。`encode_rounds` 与
`encode_round_error_bounds` 是**约定界**(非实测全态误差),多轮重编码
下相同 epsilon 不保证相同最终质量,最终以验证档为准。

## 输出(R6:JSONL,一行一记录)

rank 0 追加到 `--out` 并打印到 stdout(人类可读进度走 stderr)。顶层
分节:`run`(schema/label/状态/时间戳)、`session`、`source`(路径/
SHA-256/字节数/meta 全量透传)、`circuit`、`config`(全部有效参数,
无隐藏环境变量)、`timing`(分阶段 + 每轮原值 + median/IQR)、
`queries`?、`verification`?、`stats`(全局归约值或明确 null)、
`metrics`(payload_ratio、materialization_amplification、
raw_fallback_ratio;仅统计构建有效,否则 null)。

**冻结身份**:runner 对 QASM 计算 SHA-256,与 meta 的 `qasm_sha256`
核对,不一致 = `config_error` —— 任何一个性能数字都能追溯到同一份
冻结电路。

**退出码**:`0` 成功;`2` 参数/输入/不支持(配置类,各 rank 一致落盘);
`3` accuracy_failed;执行类失败在 simulate 内走 `MPI_Abort(42)`,
runner 无法就地落盘,由 sweep 按退出码与 stderr 分类(host/device 预算、
runtime_error、timeout)。

## 统计语义(R5)

- `stats.performance_collected=false`(默认 Release 构建)→ 计数/时间
  字段全部 `null` + `reduction: unavailable`,不以全零冒充;
- 统计构建下 `simulate()` 集合区已全局归约:`payload/reserved/idle/
  device_resident/spill/overlap` 为全体 rank 之和,时间与瞬态峰值为
  最大 rank —— 读取方不得当本 rank 值;`payload_ratio =
  16·2^n / persistent_payload_bytes`(全局有效载荷口径);
- 尚不提供:全程最差压缩率、同一时刻的全局内存峰值、网络线字节与
  stage 时间线(诊断接口后续项)。

## sweep / 汇总 / profiling 入口

- `scripts/sweep.py --config <json> --corpus <dir> --runner <exe>`:逐作业
  `mpirun` 子进程;`chains=true` 时同链容量/执行类失败后更大规模记
  `not_run`(到达边界即停,不堆叠大态);每作业保存 stdout/stderr 与
  命令行到 `runs/<job>.log`;`run_manifest.json` 记录 commit/dirty、
  二进制 SHA-256、mpirun 版本、主机/环境子集;
- `scripts/summarize.py --results <dir>`:`summary.csv`(缺失留空不填 0)+
  `summary.md`(状态总览、分组明细、raw/hipsz 配对速度比、失败清单);
- profiling:先跑无 profiler 计时,再 `scripts/sweep.py --print-command <substr>`
  导出同一冻结输入的精确命令,交 XProf/XCompute/hipprof 包裹(证据
  要求见 `.agents/skills/dcu-profiler-report/SKILL.md`);三种产物
  (Release 计时 / 统计诊断 / 外部采集)分开保存,不混图。

## 与旧 blocked_sim 的关系(迁移已完成)

旧入口的四组对照在本 runner 中表达为:dense=`dense-raw`、
raw-narrow/raw-wide=同 b 不同 g 的两条 `blocked-raw`、hipsz-wide=
`blocked-hipszp`。迁移于 2026-10-15 完成(条件核对、等价性复核数据与
语义差异说明见 [MIGRATION.md](MIGRATION.md));旧口径历史结果不与新
口径混表。

</details>
