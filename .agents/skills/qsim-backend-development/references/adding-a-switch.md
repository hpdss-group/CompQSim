# 新增执行开关流程

设计原则：性能改动默认关闭、可独立评价、可在 benchmark 中组合。优先级链固定为
**显式 CLI > 预设 > 环境变量 > 默认值**。新增开关必须一次改完以下六处，缺一处会在
指纹/文档层面留下不一致。

## 六处同步清单

1. **`execution_options.hpp`**：定义环境变量名（`BMQSIM_<NAME>`）、默认值、读取、
   校验与缓存；参与预留长度计算的参数在此算好。
2. **`run_benchmark.py`**：
   - argparse 增加 `--<name>`（布尔用 `on/off`，数值参数带默认）；
   - `settings` 字典加入该项（进入 `manifest.json` 与复用指纹）；
   - `env['BMQSIM_<NAME>']` 注入运行环境（布尔转 `1/0`）。
3. **`compile.py`**（仅编译期开关，如 `--fast-exp2int`）：接收参数并传给编译命令。
4. **`benchmark_presets.json`**：决定 baseline（通常 off）与 optimized（按设计）的取值；
   数值池参数注意上限语义（optimized 现用 96 GiB）。
5. **`docs/CHANGES_FROM_BASELINE.md`**：§2 改动表、§3 完整开关表（CLI/环境变量/默认值/作用）、
   §4 实现原理逐项说明；有组合约束写进 §3.3。
6. **`README.md` §5.2 速查表**：一行参数/环境变量/默认值与作用；编译期生效的标注"切换需重编译"。

## 约束与惯例

- 布尔 CLI 用 `on/off`，环境变量用 `1/0`。
- 互斥/依赖要在 `execution_options.hpp` 校验并在文档声明
  （现有例子：`sign-1bit`/`sign-2bit` 互斥；`pinned-headroom`、`pinned-pool` 要求
  `pinned-reuse on`；`gate-exclusive-stage` 仅在 `gate-exclusive on` 时生效）。
- 改动会改变 `source_sha256` → 旧输出目录 `--resume` 不再复用，属预期，不要为复用绕过指纹。

## 验证

```bash
# 1) 默认关闭时行为与 baseline 一致（开关幂等）
python3 run_benchmark.py --preset baseline --profile off \
  --algorithms ghz --min-qubits 24 --max-qubits 24 --output-dir results/sw-off

# 2) 显式打开后单用例正确
python3 run_benchmark.py --preset baseline --<name> on --profile off \
  --algorithms ghz --min-qubits 24 --max-qubits 24 --output-dir results/sw-on

# 3) optimized 组合回归 + 与关闭态对照计时
python3 run_benchmark.py --preset optimized --profile off \
  --algorithms <受影响算法> --min-qubits <N> --max-qubits <N> --output-dir results/sw-opt
```

对照数据口径见 qsim-benchmark 的[指标口径](../../qsim-benchmark/references/metrics.md)；
轻量 diff 用 qsim-perf-regression 的 `diff_summary.py`。
