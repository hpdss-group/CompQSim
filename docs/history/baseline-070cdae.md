# CompQSim 架构重构基线归档（`dev_lzx@070cdae`）

- **基线提交**：`070cdae` (`dev_lzx`)
- **采集环境**：`node171`（Hygon BW3000 `gfx936` × 8，空闲校验 `worst HCU 0.0%`），DTK 26.04，GCC 11.4.0 / Clang 17.0.0
- **三类独立构建**：
  - Debug：`CMAKE_BUILD_TYPE=Debug`, `COMPQSIM_ENABLE_CONTRACT_CHECKS=ON`, `COMPQSIM_ENABLE_PROFILING=OFF`
  - Release：`CMAKE_BUILD_TYPE=Release`, `COMPQSIM_ENABLE_CONTRACT_CHECKS=OFF`, `COMPQSIM_ENABLE_PROFILING=OFF`
  - Release Profiling：`CMAKE_BUILD_TYPE=Release`, `COMPQSIM_ENABLE_CONTRACT_CHECKS=OFF`, `COMPQSIM_ENABLE_PROFILING=ON`

## 1. 测试清单基线（CTest + Catch2）

### CTest 注册总数

| 构建预设 | CTest 注册数 |
|---|---:|
| `cpu-release` | Total Tests: 440 |
| `hip-release` | Total Tests: 529 |
| `hip-debug` | Total Tests: 530 |

### Catch2 测试二进制用例数（`hip-release`）

| 测试目标 | 用例数 |
|---|---:|
| `compqsim_circuit_bench_helpers_tests` | 10 test cases |
| `compqsim_compression_tests` | 29 test cases |
| `compqsim_corpus_tests` | 1 test case |
| `compqsim_dist_tests` | 33 test cases |
| `compqsim_hip_codec_tests` | 38 test cases |
| `compqsim_hip_executor_tests` | 29 test cases |
| `compqsim_hip_runtime_tests` | 64 test cases |
| `compqsim_hip_workspace_tests` | 2 test cases |
| `compqsim_mpi_tests` | 9 test cases |
| `compqsim_rccl_exchange_tests` | 16 test cases |
| `compqsim_reference_large_tests` | 2 test cases |
| `compqsim_tests` | 448 test cases |

## 2. 10 类代表性场景基线

### 场景 1：Raw 精确模拟（`compqsim_cli --codec raw`, `qft_24q.qasm`, `b=16`, `g=22`, 1 rank）

- Release：`rounds=4`, `norm=0.999999880791`, `native_calls=0`, `abs_rejections=0`
- Release Profiling：`stages=3`, `groups=24`, `blocks_encoded=768`, `encode_raw=768`, `encode_lossy=0`, `fallbacks=0`, `init=32.1 ms`, `execute=38.0 ms`, `device=19.5 ms`

### 场景 2–10：Release 耗时与配置摘要

| 场景 | Ranks | b / g | Wall 中位数 (ms) | Wall 样本 (ms) | 压缩后存储 (B) | 最终块分布 (Gen/Tpl/Zero/Raw) |
|---|---:|---|---:|---|---:|---|
| `02_small_short_qaoa16` | 1 | 16 / 16 | 1.35 | `[26.32, 1.35, 1.05]` | 86905 | `1/0/0/0` |
| `03_qaoa_24q` | 1 | 16 / 24 | 16.23 | `[17.26, 16.23, 16.1]` | 21221828 | `256/0/0/0` |
| `04_qft_24q` | 1 | 16 / 24 | 5.5 | `[26.49, 5.5, 5.19]` | 11264 | `0/256/0/0` |
| `05_ghz_24q` | 1 | 16 / 24 | 9.46 | `[33.21, 9.46, 9.25]` | 5176 | `0/2/254/0` |
| `06_random_24q` | 1 | 16 / 24 | 464.09 | `[471.82, 464.09, 463.89]` | 23272162 | `256/0/0/0` |
| `07_vram_tight_qaoa24` | 1 | 16 / 24 | 19.48 | `[20.48, 19.38, 19.48]` | 21224782 | `256/0/0/0` |
| `08_host_spill_qaoa24` | 1 | 16 / 22 | 58.78 | `[64.77, 58.78, 58.57]` | 13551776 | `128/0/0/0` |
| `09_repeat_query_qaoa24` | 1 | 16 / 24 | 16.27 | `[17.14, 16.27, 16.08]` | 21209011 | `256/0/0/0` |
| `10_multirank_pair_qaoa24` | 4 | 16 / 22 | 11.99 | `[14.96, 11.83, 11.99]` | 26962987 | `256/0/0/0` |

### 场景 2–10：Release Profiling 执行行为基线

| 场景 | 轮次 | Native 调用 | 传输载荷 (B) | Device 峰值 (B) | Host 峰值 (B) | 压缩耗时 (ms) | 验证 |
|---|---:|---:|---:|---:|---:|---:|---|
| `02_small_short_qaoa16` | 2 | 1 | 0 | - | - | 0.11 | `none:PASS` |
| `03_qaoa_24q` | 2 | 256 | 0 | - | - | 1.09 | `none:PASS` |
| `04_qft_24q` | 2 | 256 | 0 | - | - | 0.28 | `none:PASS` |
| `05_ghz_24q` | 2 | 2 | 0 | - | - | 0.78 | `analytic:ghz:PASS` |
| `06_random_24q` | 2 | 256 | 0 | - | - | 1.0 | `none:PASS` |
| `07_vram_tight_qaoa24` | 2 | 256 | 0 | - | - | 1.36 | `none:PASS` |
| `08_host_spill_qaoa24` | 5 | 832 | 0 | - | - | 6.45 | `none:PASS` |
| `09_repeat_query_qaoa24` | 2 | 256 | 0 | - | - | 1.09 | `none:PASS` |
| `10_multirank_pair_qaoa24` | 5 | 832 | 49488833 | - | - | 1.09 | `none:PASS` |
