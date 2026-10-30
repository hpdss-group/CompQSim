# CompQSim 开发指南

## 环境要求

- **两固定构建均为 HIP 构建**：Hygon DTK（本机验证基于 26.04 / HIP 6.3.26113 / Clang 17）+ OpenMPI（本机 5.0.3）。CMake ≥ 3.25、Ninja、GCC ≥ 11（C++17，主机编译器）。
- 无 DTK 环境可做纯 C++ core 构建与依赖守卫检查（`scripts/check_deps.sh`），不能执行生产模拟。CPU 专用 preset 已随两固定构建制度取消，MPI=OFF stub 路径无常驻构建覆盖（外部消费者面，需要时临时配置验证）。

当前生产状态与门运算为 FP32 AoS，公开角度/结果、质量归约及独立参考为 FP64。工作集占用 `8 × 2^group_qubits` 字节，SoA 尚未接入。完整压缩配置与本轮验证状态见 [FP32 与 hipPFPL 接入说明](integration/fp32-hippfpl.md)。

## 依赖获取

### Catch2

测试框架 Catch2 v3.5.2 由 CMake FetchContent 自动获取（浅克隆，固定 tag）。网络不可达时离线替换：

```bash
cmake --preset dtk-hip-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
```

本轮验收使用 v3.5.2 对应提交 `05e10dfccc28c7f973727c54f850237d07d5e10f`，本地目录为 `third-party/Catch2`。改变依赖版本需要重新验证。

### hipSZ（vendored，不入库）

`COMPQSIM_WITH_HIPSZ=ON` 时默认查找 vendored 安装 `third-party/hipSZ/install`，可用 `-DHIPSZ_ROOT=` 指向其它安装；不做目录探测自动开启。本轮固定提交为 `edaa03ffb5f8bfaea8190ea84d8c359ae0a8c1de`（上游：<https://gitee.com/li-zixuan01/hipSZ.git>，BSD-3-Clause）。以下获取步骤用于尚不存在的依赖目录：

```bash
git clone https://gitee.com/li-zixuan01/hipSZ.git third-party/hipSZ
git -C third-party/hipSZ checkout --detach edaa03ffb5f8bfaea8190ea84d8c359ae0a8c1de
source /opt/dtk-26.04/env.sh
cmake -S third-party/hipSZ -B third-party/hipSZ/build \
      -DCMAKE_HIP_COMPILER=/opt/dtk-26.04/llvm/bin/clang++ \
      -DCMAKE_HIP_ARCHITECTURES=gfx936 \
      -DHIPSZ_HIP_ARCHITECTURES=gfx936 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_INCLUDEDIR=include \
      -DhipSZ_BUILD_EXAMPLES=OFF \
      -DCMAKE_INSTALL_PREFIX="$PWD/third-party/hipSZ/install"
cmake --build third-party/hipSZ/build -j
cmake --install third-party/hipSZ/build
```

`HIPSZ_HIP_ARCHITECTURES` 是厂商项目自身的架构选项，必须与 `CMAKE_HIP_ARCHITECTURES` 一起设置；仅设置后者可能仍编译厂商默认架构。CompQSim 直接调用其 FP32 plain kernel，并在适配层完成真实解码误差验收。

### hipPFPL（固定的只读源码依赖）

启用 `COMPQSIM_WITH_HIPPFPL=ON` 并显式指定 `COMPQSIM_HIPPFPL_SOURCE_DIR`。当前验收目录是 `/workspace/hipPFPL-quantizer-fix`，必须保持在提交 `7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8`。`cmake/hippfpl.cmake` 检查 HEAD 和 `include/`、`src/`、`codecs/`、`makefile` 下的源码状态；文档变更可保留。新版 FP32 原生包分别保存对外 ABS 和内部量化网格；新版解码器兼容旧包，新包需要新版解码器。

依赖由 CompQSim 的 CMake 在自己的构建树内编译，不运行依赖的 makefile、不采用预编译 archive，也不向依赖目录写构建产物。四种运行时算法为 `pfpl`、`pfpl_raw`、`pfpl_xor`、`pcodec`；当前不提供额外 profile 开关。原生 TU 保留固定实现所需的编译参数，host OpenMP runtime 通过目标依赖链接。

## 构建配置

### CMake 选项

| 选项 | 默认 | 说明 |
|---|---|---|
| `COMPQSIM_BUILD_HIP` | OFF | HIP 后端（生产执行路径唯一） |
| `COMPQSIM_WITH_MPI` | OFF | 分布式执行层 `compqsim_dist`（`simulate()` 唯一实现）与 MPI 测试 |
| `COMPQSIM_WITH_HIPSZ` | OFF | hipSZ 压缩适配 |
| `COMPQSIM_WITH_HIPPFPL` | OFF | 固定 hipPFPL 四算法适配 |
| `COMPQSIM_HIPPFPL_SOURCE_DIR` | 空 | 启用 hipPFPL 时必须指定的固定源码目录 |
| `COMPQSIM_ENABLE_CONTRACT_CHECKS` | = Debug 构建类型 | 内部 SPMD 契约检查（digest / 交换协同失败 / wire 故障注入） |
| `COMPQSIM_ENABLE_PROFILING` | OFF | 扩展运行/内存统计；压缩尝试质量与 codec 计时始终采集 |
| `COMPQSIM_WITH_TESTS` | ON | 测试 |
| `COMPQSIM_WITH_EXAMPLES` | ON | 示例 |

开关经单一配置目标 `compqsim_build_config` 传入，库与测试读同一内部头 `src/build_config.hpp`，不存在第二套宏。同一次 MPI 作业必须使用一致构建（调用前提，不做运行期检查）。

### 两固定构建

| 构建 | preset | 用途 | 契约检查 | 净化器 |
|---|---|---|---|---|
| HIP Debug | `dtk-hip-debug` | 开发、排障、故障注入 | ON（随 Debug） | 宿主 ASan/UBSan（`.hip` TU 保持 `-O0 -g`） |
| HIP Release | `dtk-hip-release` | 正式运行、性能验收 | OFF | 无 |

本轮完整两构建均启用 `COMPQSIM_WITH_MPI=ON`、`COMPQSIM_WITH_HIPSZ=ON`、`COMPQSIM_WITH_HIPPFPL=ON`，同一二进制可运行六种 codec。默认 `pfpl_raw` 需要 hipPFPL；没有编入对应依赖时必须显式选择可用的 codec，不会静默改为 Raw。需要扩展统计时给 Release **临时**叠加统计开关重建到独立目录（不原地翻转固定构建目录）：

```bash
cmake --preset dtk-hip-release -B build/tmp-profiling -DCOMPQSIM_ENABLE_PROFILING=ON
cmake --build build/tmp-profiling -j
```

### 本地 preset（CMakeUserPresets.json）

提交版 preset 不含机器路径。在仓库根创建本地 `CMakeUserPresets.json`（已被 .gitignore 忽略），从以下模板复制后按机器调整：

```json
{
  "version": 6,
  "cmakeMinimumRequired": { "major": 3, "minor": 25, "patch": 0 },
  "configurePresets": [
    {
      "name": "dtk-hip-debug",
      "displayName": "DTK 26.04 HIP debug + MPI + six codecs (local, not committed)",
      "inherits": "hip-debug",
      "binaryDir": "${sourceDir}/build/dtk-hip-debug",
      "environment": {
        "ROCM_PATH": "/opt/dtk-26.04",
        "HIP_PATH": "/opt/dtk-26.04/hip",
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib",
        "MPI_HOME": "/opt/mpi"
      },
      "cacheVariables": {
        "CMAKE_HIP_COMPILER": "/opt/dtk-26.04/llvm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES": "gfx936",
        "CMAKE_HIP_PLATFORM": "amd",
        "COMPQSIM_WITH_MPI": "ON",
        "COMPQSIM_WITH_HIPSZ": "ON",
        "COMPQSIM_WITH_HIPPFPL": "ON",
        "COMPQSIM_HIPPFPL_SOURCE_DIR": "/workspace/hipPFPL-dcu",
        "COMPQSIM_CATCH2_SOURCE": "${sourceDir}/third-party/Catch2"
      }
    },
    {
      "name": "dtk-hip-release",
      "displayName": "DTK 26.04 HIP release + MPI + six codecs (local, not committed)",
      "inherits": "hip-release",
      "binaryDir": "${sourceDir}/build/dtk-hip-release",
      "environment": {
        "ROCM_PATH": "/opt/dtk-26.04",
        "HIP_PATH": "/opt/dtk-26.04/hip",
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib",
        "MPI_HOME": "/opt/mpi"
      },
      "cacheVariables": {
        "CMAKE_HIP_COMPILER": "/opt/dtk-26.04/llvm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES": "gfx936",
        "CMAKE_HIP_PLATFORM": "amd",
        "COMPQSIM_WITH_MPI": "ON",
        "COMPQSIM_WITH_HIPSZ": "ON",
        "COMPQSIM_WITH_HIPPFPL": "ON",
        "COMPQSIM_HIPPFPL_SOURCE_DIR": "/workspace/hipPFPL-dcu",
        "COMPQSIM_CATCH2_SOURCE": "${sourceDir}/third-party/Catch2"
      }
    }
  ],
  "buildPresets": [
    { "name": "dtk-hip-debug", "configurePreset": "dtk-hip-debug" },
    { "name": "dtk-hip-release", "configurePreset": "dtk-hip-release" }
  ],
  "testPresets": [
    {
      "name": "dtk-hip-debug",
      "configurePreset": "dtk-hip-debug",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib:${sourceDir}/third-party/hipSZ/install/lib",
        "ASAN_OPTIONS": "detect_leaks=0"
      },
      "output": { "outputOnFailure": true }
    },
    {
      "name": "dtk-hip-release",
      "configurePreset": "dtk-hip-release",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib:${sourceDir}/third-party/hipSZ/install/lib"
      },
      "output": { "outputOnFailure": true }
    }
  ]
}
```

要点：

- `CMAKE_HIP_COMPILER` 指向 **DTK 底层 Clang**（如 `/opt/dtk-26.04/llvm/bin/clang++`）。CMake 原生 HIP 模式不使用 `hipcc` wrapper；主机 CXX 仍用 GCC。
- `CMAKE_HIP_ARCHITECTURES`：本机 BW1000 为 `gfx936`。
- 环境变量 `ROCM_PATH` / `HIP_PATH` **必须在配置期存在**（DTK 的 hip-lang CMake 包依赖 ROCM_PATH 展开运行库路径）。
- 运行 HIP 程序需 `LD_LIBRARY_PATH` 含 `/opt/dtk-26.04/hip/lib`（测试 preset 已带）。
- Debug 净化器的两处显式环境调整：① testPreset 的 `LD_LIBRARY_PATH` 追加 `/opt/dtk-26.04/lib` 与 `/opt/dtk-26.04/.hyhal/hydm/lib`（净化器二进制下 DTK 运行库惰性 dlopen 的搜索路径）；② `ASAN_OPTIONS=detect_leaks=0`（LeakSanitizer 报告的退出期泄漏栈帧全部位于厂商运行库内部，非本库缺陷；ASan 内存错误检测与 UBSan 保持全开）。
- hipPFPL 原生 TU 按依赖要求保留 `-O3 -ffp-contract=off`，包括 Debug 构建；宿主 ASan/UBSan 不等于对第三方 GPU kernel 做了净化器验证。

### 运行时编码与误差选项

| 配置 | CLI | 默认与含义 |
|---|---|---|
| `Options::codec` | `--codec` | `pfpl_raw`；可选 `raw/hipsz/pfpl/pfpl_raw/pfpl_xor/pcodec` |
| `Options::error_control` | `--error-control abs\|rms\|fidelity` | `fidelity`，即 basic H 控制 |
| `Options::abs_error_bound` | `--abs-error-bound` | `0`；有损 ABS 模式必须显式给正有限值 |
| `Options::rms_tolerance` | `--rms-tolerance` | `1e-3`；逐阶段相对 L2 验收界 |
| `Options::fidelity_target` | `--fidelity-target` | `0.999`；取值 `(0,1]` |

CLI 单独传 `--abs-error-bound` 会选择 ABS；与显式 `--error-control rms/fidelity` 同时传入时报错。C++ API 使用 ABS 时需同时设置 `error_control=ErrorControl::kAbsolute`。`raw` 只作精确存储，仍使用 FP32 门运算，不是 FP64 参考模拟器。RMS 与 H 的阶段定义、重试及证书边界见[接入说明](integration/fp32-hippfpl.md)。

## 构建与测试

### 日常检查

```bash
scripts/run_tests.sh fast      # 纯逻辑单元+守卫+CLI(Release 构建,仅必要目标)
scripts/run_tests.sh premerge  # fast + 小规模 HIP/codec/公共 API/最小 MPI/
                               #       Debug 契约负例(两固定构建)
scripts/run_tests.sh extended -- -R '<名字>'   # 定向小范围(透传 ctest 参数)
```

三档累计、按标签选择（档位 `fast/premerge/extended` + 运行域标签
`cpu/cli/guard/hip/hipsz/mpi/dist/e2e/component/corpus/baseline/probe` 等，
见 CMakeLists 注册；单元用例只挂 `fast`）；设备测试统一 `RESOURCE_LOCK(compqsim_gpu)`，
`--parallel` 下安全。缺测即失败（--no-tests=error）。原 run_checks.sh /
run_dist_checks.sh 已由本入口取代（旧四腿内容分别落在 premerge/extended）。

#### 档位选择原则（加快反馈；重量级只在必要时跑）

三档成本差两个数量级（fast ≈16 s / premerge ctest ≈1 min+两构建全目标 /
extended ≈44 min 含冻结基线腿 ≈9 min 与临时 profiling 构建）。**默认从
最低充分档位起**，上调需要明确理由——重档位不是"更稳妥"，只是更慢。

| 改动面 | 最低充分档位 |
|---|---|
| 文档、注释、脚本、纯 CPU 逻辑（前端/planner/内存池/线格式/回环） | fast |
| HIP kernel、runtime 执行路径、公共 API、MPI 会话；合入前 | premerge |
| 交换层 / window_driver / distributed_simulator、codec 误差界；里程碑或发布验收 | extended |

- 反馈内环优先"只构建受影响目标 + 定向 ctest"，不整档：任意档位可透传
  `-- -R '<正则>'`（如 `run_tests.sh premerge -- -R 'd4' --output-on-failure`）。
- 某档失败也先用 `-R` 定向复现、修复，再跑一次所在档确认；不反复整档重跑。
- extended 即使 `-R` 定向也要先付三构建（含临时 profiling 构建）成本，
  定向排查优先在 premerge 档做；extended 留给上面第三行的场景。

### 分布式全量验收（extended 档）

```bash
scripts/run_tests.sh extended
# fast+premerge 全部 + 4/8 rank、24q/语料、集体探针专项、冻结基线腿
```

冻结基线腿已注册为 ctest（`verify_baseline`，extended 标签）：直接调用
`utils/correctness/verify_baseline.sh` 并传入 dump 二进制路径——脚本据此
进入 ctest 模式（反推构建目录、按运行时可见卡数生成全设备列表；分片
调度与完整性检查原样保留，不另建调度/比对实现）。设备列表经
`COMPQSIM_VERIFY_DEVICES` 透传；未设置时按运行时可见卡数自动生成全列表。
临时 profiling 构建由入口在 extended 档准备、成功后清理。多节点验收仍走
`scripts/run_dist_multinode.sh`（只提供环境/拓扑/调度，不维护第二套断言）。

### 多节点验收

```bash
scripts/run_dist_multinode.sh <hostfile>
# 拓扑（块+交错映射）、数值矩阵（2 节点全量）、np 无关性 digest 对照、
# 通信域隔离、借用生命周期、失败路径、挂起超时 + 四节点冒烟。
# 只核查/运行/收集证据，不部署；每腿 PASS/FAIL/NOT_RUN 口径。
```

### 测试注册一览

| 测试 | 构建 | 说明 |
|---|---|---|
| unit（wire / window / loopback / options / planner / …） | 两构建 | CPU 单元测试统一在 HIP 构建中运行 |
| wire 五类故障注入、digest 负例、交换协同失败、loopback 超界 | 仅 Debug（契约 ON） | 与被测行为同一步门控（`COMPQSIM_CONTRACT_CHECKS`）；unknown-codec / 截断两构建都拒绝 |
| 集体通信探针（np=2，精确计数） | 仅正式构建（契约/统计均 OFF） | 期望值独立推导自固定场景与调用清单；验证通信契约 |
| stats 计数断言、`performance_collected` 真值 | 统计构建（临时目录）+ Release 未采集断言 | 打包归约正确性：计数/字节公式、groups/stages=计划值 |
| dist 数值矩阵、MQT 金值、examples、CLI | 两构建（Release 跑全 np 矩阵） | 数值正确性与构建无关 |
| hip_runtime_tests（singleton） | 两构建 + 统计腿 | Debug 含 hipSZ 路径 |
| planar_codec_contract / hipsz_contract_tests | 两构建 | FP32 真实往返、严格 ABS、预检/零流/载荷边界 |
| compression_matrix_np1 / np2 / np4 | 完整六 codec 构建 | hipPFPL 四算法 × 三控制模式；另含 hipSZ RMS/H、事务与独立 FP64 参考 |
| compression_boundaries_np4 | 完整六 codec 构建 | 空 rank、零/单阶段与查询生命周期；不是四卡完整算法矩阵 |

全部 MPI 测试经 `tests/mpi/run_mpi.sh` 启动（超时默认 120s，可用 `COMPQSIM_MPI_TIMEOUT` 覆盖；root 容器授权；ASan 泄漏检测按上文说明关闭）。

## 电路语料

语料统一由 MQT 生成链产出（统一入口 `utils/mqt_corpus/generate.sh`，固定 mqt.bench 2.3.0 / qiskit 2.5.2，种子、位序与相位约定记录在各目录 PROVENANCE.md 与 MANIFEST.sha256）；`correctness` 子命令产出下述两层，`performance` 子命令产出性能语料 `corpus/mqtbench-performance/`（冻结电路 + manifest，供 benchmark/circuit，不入库）。按可用性分两层：

- **`corpus/mqtbench/`（不入库，gitignore）**——完整语料：7 族（ghz / wstate / qft / qftentangled / qaoa / vqe_su2 / randomcircuit）× 三档规模——2–8 qubit 金值档（与生成期 Qiskit 参考态向量做全振幅对照）、16 qubit 结构档（仅解析 + 校验 + 门计数）、24 qubit digest 档（文本金值不可行，数值验证走冻结基线）。测试经 `COMPQSIM_MQT_CORPUS_DIR` 取路径，未设置时跳过、设置后缺失即失败。
- **`tests/data/qasm/corpus/mqt24/`（入库）**——24q digest 档的入库副本（生成器自动发布，字节与主语料一致）：`dist` 端到端与冻结基线复核读取该副本，保证日常验收不依赖本地语料、网络与 Python。
- **`tests/data/qasm/reject/if_3q.qasm`（入库，手写）**——动态电路拒绝夹具（MQT 族均为幺正电路，无法生成；拒绝语义与规模无关）。

```bash
utils/mqt_corpus/generate.sh correctness
# 测试经环境变量取路径；用绝对路径（测试工作目录在构建树内，相对路径不可解析）：
COMPQSIM_MQT_CORPUS_DIR="$PWD/corpus/mqtbench" ctest --preset dtk-hip-debug -R frontend_corpus_mqt
```

未设置 `COMPQSIM_MQT_CORPUS_DIR` 时金值/结构档测试跳过；设置后缺失或损坏即失败。fast/premerge 不依赖 MQT 语料（不联网、不装 Python，24q 端到端走入库副本）；extended 档选中语料后缺失即整体失败，不静默缩小范围；语料再生成属维护操作，与日常验收分离。

## 冻结基线

`tests/data/baseline/` 保存 R=1 冻结基线：raw 42 例（MQT 5q/8q 28 + mqt24 14）+ hipSZ 42 例（同构）的逐块摘要清单（case/n/codec/eb/b/g/norm/digest/blocks/rounds/det + REJECT 定位）与 hipSZ 确定性结论（verdict=deterministic ⇒ 字节级附加检查启用）。2026-10-14 一次性修订：24q 规模档由 bmqsim n24 语料切换为 MQT 24q digest 档（同族延续、单一生成链），拒绝行由 cc_n24 换为 if_3q；其余判据未动。判据一次性固定：数值误差预算必过；字节一致 raw 强制、hipSZ 为附加检查；失败后不调整判据。

以上是历史冻结数据，不适用于本轮 FP32 状态与 v2 载荷契约，本轮未运行旧 digest 验收、未修改冻结文件。当前通过独立 FP64 数值参考、MQT 金值和编解码/单多 rank 回归验收；对 FP32 的重新解释或建立新字节基线必须单独评审，证据以[接入说明](integration/fp32-hippfpl.md)列出的实际日志为准。

```bash
utils/correctness/verify_baseline.sh   # 只读复核，绝不写冻结文件
```

复核后端 `utils/correctness/baseline_dump.cpp` 构建为 `compqsim_baseline_dump` 目标（执行配置无条件构建）；MQT 语料缺失时本腿直接失败，不缩小比对范围。

## 多节点运行

- **环境唯一真实源**：多节点工作前 `source scripts/env.sh`（环境数据在 `scripts/cluster.env`，换环境只改该文件；每进程 NUMA 绑定用 `scripts/launch_with_binding.sh`）。env.sh 只导出 CompQSim 当前消费的变量（`HSA_FORCE_FINE_GRAIN_PCIE` / `OMP_NUM_THREADS` / SSH agent）；RCCL / 训练栈变量为后续接入预留，整块注释在文件内，接入时取消注释。
- env.sh **有意不导出** `COMPQSIM_MPI_HOSTFILE`——它是 run_mpi.sh 的跨节点开关，一旦进入 shell 环境会让所有单节点测试腿静默切成跨节点。手动跨节点：`COMPQSIM_MPI_HOSTFILE=scripts/hostfile bash tests/mpi/run_mpi.sh <np> <exe>`（验收脚本按腿自行设置，不受影响）。
- **集群**：4 节点 dcu0–dcu3，入口 `10.18.133.8x:2282`（root 免密）；8 DCU / 节点；/workspace 为同一 NFS 导出（二进制同路径，无需部署）。hostfile 条目形如 `10.18.133.80 slots=8`（IP + slots，不含端口）。
- **控制面**：SSH 端口经 PRRTE 参数传递（OpenMPI 5.0.3 实测入口）：`--prtemca plm_ssh_agent "ssh -p 2282"`；run_mpi.sh 以 `COMPQSIM_MPI_SSH_AGENT` 定制（设 `COMPQSIM_MPI_HOSTFILE` 后自动附加）。
- **数据面**：跨节点走默认 UCX（RDMA/IB，实测 32 GB/s、16 MiB 校验和一致）；**本系统 pml ob1 跨节点在 MPI_Init 挂起**（与网卡无关），因此 run_mpi.sh 的 `COMPQSIM_MPI_PML` 默认：单节点 ob1（ASan 通道）、跨节点不固定。数据网卡为独立启动配置（`COMPQSIM_MPI_MCA_EXTRA`，如需 `btl_tcp_if_include`）。
- **环境传播**：远端非交互 ssh 无 profile；run_mpi.sh 在多节点模式自动 `-x LD_LIBRARY_PATH / -x ASAN_OPTIONS / -x OMPI_ALLOW_RUN_AS_ROOT*`。
- **部署**：当前集群 /workspace 为同一 NFS 导出，二进制同路径，无需部署步骤；验收脚本绝不兼任部署。（原 deploy_multinode.sh 已删，非共享存储站点需要时从 git 历史恢复。）

## 工程约定

- C++17 基线；依赖（含编译选项、第三方库）一律按 CMake 目标声明，不全局注入。
- 未实现的执行入口必须抛 `std::logic_error` 且消息含 "not implemented"；禁止空实现或伪造结果。
- 第三方类型（HIP 等）不出现在公开头文件与 core 数据模型。
- 错误边界：守卫 / 已协调配置类失败（`UniformConfigError` 封闭站点）普通返回；执行类失败一律本 rank 诊断 + `MPI_Abort(42)`。新增轻量守卫在评审中说明必要性与成本。
- 依赖方向守卫（HIP / hipSZ / MPI 头文件边界）：`scripts/check_deps.sh`（挂进 ctest）。
- 目录约定：`scripts/` 放不参与编译的工程驱动脚本；具体工具放 `utils/`（编译型辅助程序作为 CMake 目标也放这里，不与脚本混放）。
- 代码格式基线见 `.clang-format`（LLVM 风格、列宽 100）。

## 存储与生命周期重构(四阶段)后的口径

本节保留此前四阶段重构的历史测量与资源口径，所列性能和多节点结果不是本轮 FP32/hipPFPL 接入的新验收结论。本轮独立 profiling、benchmark 冒烟、单节点四 rank 及未运行范围见[接入记录](integration/fp32-hippfpl.md)。

- 池统计复现:临时统计构建(`cmake --preset dtk-hip-release -B build/tmp-profiling
  -DCOMPQSIM_ENABLE_PROFILING=ON`)运行后读 `RunStats`:有效载荷
  (`persistent_payload_bytes`)=Σ payload_len;实际分配
  (`persistent_reserved_bytes`)=已发布编码载荷容量(不含工作集/scratch/
  池空闲保留 —— `pool_idle_retained_bytes` 单列);`device_resident_bytes`
  = Device 驻留载荷;`device_spill_count` = 设备降级次数;验收后清理目录。
- 容量验收为纯实测口径:固定用例记录四个实测数,不与虚构的旧分配模式
  对比;"实际分配 ≈ 有效载荷 + 有界取整"为编码载荷口径的目标线。
- **重构 A/B 实测记录(2026-10-14,dcu0 本机,基线 = 2b93368 worktree,
  blocked_sim n=20 layers=8 seed=20261009,墙钟 ×3 取中位)**:
  - 单进程: dense 207→116ms(-44%)、raw-narrow 894→178ms(-80%)、
    raw-wide 407→66ms(-84%)、hipsz-wide 4025→2842ms(-29%)。
  - np=4(rank0): dense 243→94ms(-61%)、raw-narrow 381→140ms(-63%)、
    raw-wide 197→149ms(-24%)、hipsz-wide 1006→764ms(-24%)。
  - 机制拆解(统计构建,单进程): D2H 全模式归零(基线 16/560/272/25.6
    MiB → 0;产出驻留设备,HipSZ 持久化 D2D);H2D 基本持平(+3%,初始化
    直拷入账);hipSZ host_submit 4057→500ms(库内同步拆除)。
  - 口径:单机单负载、×3 中位;dense 首跑方差大(设备预热),已取中位;
    查询路径与多节点墙钟未在本记录内(blocked_sim 第 4 参数可追加查询
    计时;多节点验收为功能矩阵)。复现:基线 `git worktree` + 上述
    cmake 参数构建 release 基准即可。
- **溢出(GPU 显存不够 → 降级 Host)工况实测(2026-10-14,n=26、1 GiB 态、
  设备预算 256 MiB、blocked_sim 同负载;经 COMPQSIM_BENCH_DEVICE_MB/
  MODES 注入)**:
  - raw-wide:基线 ~78s → **~30s(-62%)**;hipSZ:基线 ~445s → **~314s
    (-29%)**;hipSZ 自动预算(全驻留):~311s(-30%)。
  - 正确性:raw norm=1.000000;hipSZ 溢出与全驻留 norm 逐位一致
    (0.982656,31 轮有损累积误差的合法值)。
  - 该工况曾暴露两个真实缺陷并已修复(均有回归测试/门禁覆盖):
    ①staging 上传/延迟下载共用槽位,未消费的 D2H 被 H2D 覆写 → 结果
    错误(norm≈0.01)——上传/下载槽分离,下载槽以票据制在被消费或强制
    排干前不得复用;②层级核算逐槽扫描 O(n),分配热路径上 O(n²)
    (n=26 hipSZ 自动预算 2291s)——增量计数 O(1)+ hipMemGetInfo 1s
    时间缓存;③溢出失败路径的回收曾清空 Host 空闲表 → 每块 new+清零
    churn,改为仅回收设备空闲。
- 多节点验收:`scripts/run_dist_multinode.sh`(PASS/FAIL/NOT_RUN 口径);
  ③④里程碑各跑一轮,结果记录在本节(最近:12/12 PASS)。
- 预算语义:`device_memory_budget_mb` 为会话内该设备总占用上界
  (设备池+工作集+scratch+预约+查询设备资源;0=自动 = 当前占用 +
  max(0, 空闲 − 安全余量),增量判定;空闲保留按与租出同一选槽规则
  判兼容,不兼容空闲不抵扣新增需求,准入失败时先回收再判)。自动预算
  的空闲读数 1s 时间缓存 + 池自身物理净增校正;外部登记
  (`note_external_device_usage`)值变化即失效缓存强制重采样。设备
  物理申请 OOM(DeviceOOMError,容量类)恢复:失效缓存→回收该设备
  空闲→重新准入→最多重试一次→仍失败降级 Host;普通错误不进恢复。
  设备层槽位匹配为受限 best-fit:复用容量 ∈ [需求, 2×需求] 的空闲槽
  (lower_bound 天然优先精确命中),超出转物理分配;准入与租出共用同一
  选槽规则,核算/回收按实际槽容量。RunStats 池统计另含
  `oom_events/oom_recovered/oom_spilled` 与 `device_reuse_hits`(采集
  时点进程累计,跨 rank 求和;oom_events=进入恢复流程的请求数,普通
  错误异常逃出路径不闭合恒等式)及 `device_pool_peak_bytes`(池保留
  水位,跨 rank 取最大 rank——各 rank 峰值之和不代表同时刻全局峰值)。
  `host_memory_budget_mb` 约束 Host 层占用(超限先回收池空闲);
  `window_host_budget_mb` 约束单窗口瞬态。
- 基准每 rank 诊断:`compqsim_circuit_bench --out X` 时每个 rank 追加
  一行本地计量到 `X.rank<r>`(单次 simulate 前后快照差值:oom/spill/
  物理申请/复用命中/保留水位),与 rank0 主记录的全局归约值分工;
  MPI 验收以该文件确认每 rank 压力,不把各 rank 峰值之和当全局峰值。
