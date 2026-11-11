# circuit:冻结电路统一端到端基准(取代 blocked_sim 的生产入口)

## 当前版

compqsim_circuit_bench 只运行 triangle-aos、triangle-soa、rss-aos、rss-soa。
四者均可选 --codec pfpl_raw、pfpl_xor 或 pcodec；默认 triangle-aos 与 pcodec。Raw/Zero 仅为内部精确存储、回退与参考基础。
corpus_bench.py 当前只组织 20q 四类电路、四 profile 的固定 pcodec 队列，仅汇总末态，不是 28q 或三后端十二组合的通用入口。
队列显式传入并核验 pcodec；续跑身份记录有效 COMPQSIM_S3_PIPELINE（未设置等价于1）。续跑时改变开关或沿用旧 Raw 身份会报错，须使用独立结果目录。汇总仍可读取纯旧 Raw 目录（缺少 codec 字段按旧协议识别），但拒绝 Raw/Pcodec 混表。
原来的其他算法、mode、固定 ABS、裸 RMS、proposal、predictor、独立 H 参数入口均报退役错误。

## 单实例

按[开发指南](../../docs/development.md#构建)检出固定的 hipPFPL 提交并设置 COMPQSIM_HIPPFPL_SOURCE_DIR，再从仓库根目录运行。

    source /opt/dtk-26.04/env.sh
    cmake --preset hip-release -DCOMPQSIM_BUILD_BENCHMARKS=ON \
      -DCMAKE_HIP_COMPILER=/opt/dtk-26.04/llvm/bin/clang++ \
      -DCMAKE_HIP_ARCHITECTURES=gfx936 -DCOMPQSIM_WITH_MPI=ON \
      -DCOMPQSIM_HIPPFPL_SOURCE_DIR="$COMPQSIM_HIPPFPL_SOURCE_DIR"
    cmake --build --preset hip-release --target compqsim_circuit_bench compqsim_reference_export -j8
    mpirun -np 1 build/hip-release/compqsim_circuit_bench \
      --qasm circuit.qasm --meta circuit.meta \
      --codec pcodec --fidelity-profile rss-soa --abs-budget .001 \
      --verify ref-h --state-file reference.f64 --state-format binary-fp64 \
      --warmup 1 --repeats 2 --out results.jsonl

profile 前缀选择角度直接累加或经验 RSS；后缀同时选择门工作区及压缩包的
AoS 交错流或 SoA 双平面表示。策略各自的动态提案、接受顺序、重试与末段行为保持已验收语义，
不提供独立研究开关。电路分组、分块、分片、MPI 调度与查询接口不变。

--abs-budget 是唯一压缩误差参数。原始 double 原样传给 Options::fidelity_error_budget，
H 目标由 fidelity_target() = 1-budget 导出，独立 ref-h 验收使用同一目标。
初始物理 ABS seed 保持 budget * exp2(-.5 * double(n))；单阶段首包优化仍由控制器执行。
不从舍入后的 H 反推预算，也不提供第二个可调物理误差界。
CLI 与公共 Options 的预算均在 [0,1)；零预算要求 H=1并进入既有精确回退。
非零预算若小到 H 舍入为1，CLI仍按原边界拒绝。

## 计划与资源参数

--block-qubits、--group-qubits 的零值继续使用生产 planner 默认值，
通常为 min(n,16)、min(n,22)。显式值须满足 b<=g<=n，非法配置报错。
--device、--device-budget-mb、--host-budget-mb、--window-budget-mb、
--aggregate-blocks、--aggregate-bytes 保留原有资源与通信含义。
该基准不提供 dense-raw、blocked-raw、blocked-hipsz 等退役模式。
原有 sweep、summarize 与配置清单继续保留，用于对应 develop 版本的基准程序。

## 计时与独立验收

MPI session、输入读取/广播/解析单独计时。每轮从新鲜初态运行 simulate()；
前后由各 rank 同步，wall_ms 取最慢 rank，包含原生初始化、执行与内部检查。
上轮结果在下一轮计时之外析构。默认 warmup=1、repeats=5，保存所有正式样本与
median/IQR/min/max。查询与独立参考态验证均在 simulate 计时之外。

--verify none 只计时；正式速度结论必须有同二进制、同电路的独立 H 验收。
--verify ref-h 使用完整参考态，保留原始范数与重叠，唯一判据是 H>=1-budget。
--verify ref 同时报告归一 F、相位对齐 L2 与范数；analytic:ghz / analytic:w 使用解析参考。
ref/analytic 的可选 --fidelity-min、--norm-tol 只影响离线诊断，不进入压缩控制器；
ref-h 不使用这两个阈值。light 不测 H，已从本 runner 移除。

binary-fp64 是无头小端实虚双精度数据；单 rank 可流式读取 <=32q，
超过24q须使用该格式和单 rank。文本参考 <=24q。参考 SHA 与电路 SHA 保留在结果中。

## 结果口径

JSONL 保留 profile、实际 codec、实际布局、原始预算、派生 H 目标、所有正式时间样本、
实际 FP32 encode_round_error_bounds、候选接受轨迹、gain、完整包字节、阶段与末态 CR、独立 H/F。
退役模式的 config 字段不再输出，也不新增同义参数字段。

阶段主指标为完成阶段 CR 的等权调和平均；末态 CR 使用 FP32 Raw 字节数除以
最终完整包字节，包含块信封、载荷与全局状态元数据，排除消息 framing 和预留容量。
保留失败与 CR<1，不以只选成功点掩盖回退。

统计构建才提供 host_submit/device 时间和额外计数；不可用时为 null。
GPU kernel duration 的和不等于端到端 wall；profiler 数据与正式计时分开保存。
退出码0成功、2配置/输入错误、3验收失败；执行错误经 MPI_Abort(42)保留外层日志。

详细策略与实现用途见 docs/fidelity-profiles.md。历史格式与旧实验用归档程序重放，
不通过当前入口恢复旧算法分支。

Pcodec 沿用原生16KiB标量流粒度；不足或非整倍数时精确回退，不通过padding、更改电路分组来适配。AoS是一条2N交错流，SoA为两条N标量平面；两种门工作集均原生执行。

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
