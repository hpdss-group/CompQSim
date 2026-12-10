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

`--block-qubits` 和 `--group-qubits` 为 `0` 时由规划器选择。显式设置须满足 `b <= g <= n`。

## 计时与验收

每次从初态运行 `simulate()`，`wall_ms` 取最慢 rank，含原生初始化、模拟和内部检查。查询和独立参考态验收在计时外。默认预热 1 次、正式运行 5 次，记录正式样本及中位数、IQR 和极值。

- `--verify none` 跳过独立验收。正式速度对照配套同二进制、同电路的独立 H 结果。
- `--verify ref-h` 用完整参考态检查原始 H。`ref` 同时报归一 F、相位对齐 L2 和范数。`analytic:ghz` 和 `analytic:w` 用解析参考。`ref` 和 `analytic` 也检查 H，F 或范数阈值超限时独立验收失败（退出码 3）。
- `binary-fp64` 为无头小端实虚双精度。超过 24q 的参考态使用该格式和单 rank，流式读取上限为 32q。结果保存参考态和电路的 SHA。

## 结果口径

阶段 CR 为完成阶段 CR 的等权调和平均。末态 CR 为 FP32 Raw 字节数除以最终完整包字节，计入块封套、载荷和全局状态元数据。结果保留失败和 `CR < 1`。

JSONL 保留配置、全部正式时间样本、候选轨迹、增益、完整包字节和独立 H/F。顶层 `encode_round_error_bounds` 取最后一次正式运行。扩展 Host/设备耗时和计数由 profiling 构建提供，不可用时为 `null`。

旧 sweep、汇总工具和四份实验清单可在 `develop@b9188d8` 随对应 runner 一同复跑。
