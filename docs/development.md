# CompQSim 开发指南

## 当前分支构建和验收

### 构建

需要 CMake 3.25+、C++17、Ninja；设备构建还需要 DTK 和 MPI。CPU 构建不加载 DTK。Catch2 固定 v3.5.2，可通过 COMPQSIM_CATCH2_SOURCE 使用离线源码。

```bash
cmake --preset cpu-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
cmake --build --preset cpu-release -j8
ctest --preset cpu-release --output-on-failure
```

设备构建从 `src/backend/hip/codec/engine/` 编译 CompQSim 原生压缩器。原生压缩器复用的第三方算法及其许可证见该目录的 [THIRD_PARTY](../src/backend/hip/codec/engine/THIRD_PARTY.md)。

```bash
source /opt/dtk-26.04/env.sh
cmake --preset hip-release \
    -DCMAKE_HIP_COMPILER=/opt/dtk-26.04/llvm/bin/clang++ \
    -DCMAKE_HIP_ARCHITECTURES=gfx936 -DCOMPQSIM_WITH_MPI=ON \
    -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
cmake --build --preset hip-release -j8
export LD_LIBRARY_PATH=/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib
ctest --preset hip-release -R '^(hip_executor_kernel|compression_matrix_np[12])$' --output-on-failure
```

hip-debug 与 hip-release 采用同一设备配置；Debug 的宿主代码启用 ASan/UBSan，设备 TU 保持调试编译。固定原生 TU 仍用 -O3 -ffp-contract=off。COMPQSIM_ENABLE_CONTRACT_CHECKS 默认随 Debug，COMPQSIM_ENABLE_PROFILING 默认关闭。时间字段必须连同 performance_collected 解释。

CPU-only 构建可以验证控制器、格式、参数和公开头文件；它不提供模拟器的 CPU 执行替代，实际 `simulate` 需要 HIP 和 MPI。HIP 预设随执行引擎一起构建原生压缩器。

### 参数和格式

参数和兼容边界见[压缩配置](fidelity-profiles.md)，完整选项见 CLI 帮助。

工作区布局、块格式 `v5` 与跨 rank 线协议 `RCL1` 见[架构说明](architecture.md)与[当前实现说明](implementation.md)，压缩率的字节口径见[基准说明](../benchmark/circuit/README.md)。

### 测试

统一入口为 scripts/run_tests.sh fast|premerge|extended，支持 -- 后透传 CTest 参数。先配置相应构建；定向检查优先直接构建受影响目标并按 -R 过滤。fast 采用独立 CPU Release；premerge 增加 HIP Debug/Release 的小规模设备与单/双 rank；extended 包含更大 rank 和语料，不默认启动。

只运行有必要的最小范围。103 例 n28 属于独立实验验收，不在日常 CTest 中自动启动；是否执行 GPU 验收及其结果以该次报告为准。历史原始结果和四版封存不被当前测试覆盖。

每次记录实际源码身份、配置、命令、有效用例/断言、失败和日志。未执行、零收集、全跳过不能算通过。验证风险与测试映射见 [COVERAGE](../tests/COVERAGE.md)。

### 多节点与资源

执行保持一卡一 rank；单节点测试入口为 tests/mpi/run_mpi.sh。跨节点显式设置 COMPQSIM_MPI_HOSTFILE；不要把它常驻导出，避免单节点测试静默变为多节点。SSH 控制面可用 COMPQSIM_MPI_SSH_AGENT，数据面由 COMPQSIM_MPI_PML 和 COMPQSIM_MPI_MCA_EXTRA 配置。环境传播和 NUMA 绑定沿用 scripts/env.sh、scripts/cluster.env、scripts/launch_with_binding.sh。

当前验收范围以实际日志为准；单节点单/双 rank 通过不能外推多节点。运行 GPU 前使用项目共享锁和既定空闲门槛，不停止其他任务。

### 工程约定

- 变更在本项目独立分支/worktree；保护 dev_ztx、主线、上游和远程引用。先封存，再清理。
- C++17；依赖和编译参数按 CMake 目标声明。第三方类型不进入公开头文件或 core。
- runtime 不实现门索引或原生编码算法，planner 不分配显存。scripts/check_deps.sh 校验头文件边界。
- 已协调配置错误普通返回；未协调执行错误由本 rank 诊断并 MPI_Abort(42)。
- 不改电路分组/分片来改善测量，不降低数值门槛，不覆盖失败。格式参照 .clang-format。

<details>
<summary>develop@b9188d8 的原版指南与历史验收记录</summary>

以下内容对应原版工具链及当时的验收记录。旧 hipSZp 构建与统计口径应配套使用该版本。

> 2026-12-14 清理：hipSZp 适配、vendored 依赖与冻结基线工具/数据已删除；下文仅保留当时的历史验收与性能记录。

## 环境要求

- **两固定构建均为 HIP 构建**：Hygon DTK（本机验证基于 26.04 / HIP 6.3.26113 / Clang 17）+ OpenMPI（本机 5.0.3）。CMake ≥ 3.25、Ninja、GCC ≥ 11（C++17，主机编译器）。
- 无 DTK 环境可运行 CPU 构建（`cpu-release`/`cpu-debug`）与 `fast` 档，覆盖纯逻辑单元、依赖守卫与 MPI=OFF stub 路径；需要验证契约检查与 MPI 组合时请显式配置 Debug+MPI 构建。

## 依赖获取

### Catch2

测试框架 Catch2 v3.5.2 由 CMake FetchContent 自动获取（浅克隆，固定 tag）。网络不可达时离线替换：

```bash
cmake --preset dtk-hip-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
# 或改用其他已发布 tag
cmake --preset dtk-hip-release -DCOMPQSIM_CATCH2_TAG=<tag>
```

## 构建配置

### CMake 选项

| 选项 | 默认 | 说明 |
|---|---|---|
| `COMPQSIM_BUILD_HIP` | OFF | HIP 后端（生产执行路径唯一） |
| `COMPQSIM_WITH_MPI` | OFF | 分布式执行层 `compqsim_dist`（`simulate()` 唯一实现）与 MPI 测试 |
| `COMPQSIM_ENABLE_CONTRACT_CHECKS` | = Debug 构建类型 | 内部 SPMD 契约检查（digest / 交换协同失败 / wire 故障注入） |
| `COMPQSIM_ENABLE_PROFILING` | OFF | 运行统计采集 |
| `COMPQSIM_WITH_TESTS` | ON | 测试 |
| `COMPQSIM_WITH_EXAMPLES` | ON | 示例 |

开关经单一配置目标 `compqsim_build_config` 传入，库与测试读同一内部头 `src/build_config.hpp`，不存在第二套宏。同一次 MPI 作业必须使用一致构建（调用前提，不做运行期检查）。

### 两固定构建

| 构建 | preset | 用途 | 契约检查 | 净化器 |
|---|---|---|---|---|
| HIP Debug | `dtk-hip-debug` | 开发、排障、故障注入 | ON（随 Debug） | 宿主 ASan/UBSan（`.hip` TU 保持 `-O0 -g`） |
| HIP Release | `dtk-hip-release` | 正式运行、性能验收 | OFF | 无 |

两构建均 `COMPQSIM_WITH_MPI=ON`。需要统计时给 Release **临时**叠加统计开关重建到独立目录（验收脚本自动完成并清理，不原地翻转固定构建目录）：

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
      "displayName": "DTK 26.04 HIP debug + MPI (local, not committed)",
      "inherits": "hip-debug",
      "binaryDir": "${sourceDir}/build/dtk-hip-debug",
      "environment": {
        "ROCM_PATH": "/opt/dtk-26.04",
        "HIP_PATH": "/opt/dtk-26.04/hip",
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib",
        "MPI_HOME": "/opt/mpi"
      },
      "cacheVariables": {
        "CMAKE_HIP_COMPILER": "/opt/dtk-26.04/llvm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES": "gfx936",
        "CMAKE_HIP_PLATFORM": "amd",
        "COMPQSIM_WITH_MPI": "ON"
      }
    },
    {
      "name": "dtk-hip-release",
      "displayName": "DTK 26.04 HIP release + MPI (local, not committed)",
      "inherits": "hip-release",
      "binaryDir": "${sourceDir}/build/dtk-hip-release",
      "environment": {
        "ROCM_PATH": "/opt/dtk-26.04",
        "HIP_PATH": "/opt/dtk-26.04/hip",
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib",
        "MPI_HOME": "/opt/mpi"
      },
      "cacheVariables": {
        "CMAKE_HIP_COMPILER": "/opt/dtk-26.04/llvm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES": "gfx936",
        "CMAKE_HIP_PLATFORM": "amd",
        "COMPQSIM_WITH_MPI": "ON"
      }
    }
  ],
  "buildPresets": [
    {
      "name": "dtk-hip-debug",
      "configurePreset": "dtk-hip-debug",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib"
      }
    },
    {
      "name": "dtk-hip-release",
      "configurePreset": "dtk-hip-release",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib"
      }
    }
  ],
  "testPresets": [
    {
      "name": "dtk-hip-debug",
      "configurePreset": "dtk-hip-debug",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib",
        "ASAN_OPTIONS": "detect_leaks=0"
      },
      "output": { "outputOnFailure": true }
    },
    {
      "name": "dtk-hip-release",
      "configurePreset": "dtk-hip-release",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib"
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
- **链接 `.hip` 可执行文件**时 HIP 链接助手会 dlopen `libamd_comgr.so`（位于
  `/opt/dtk-26.04/lib`）：configure/build preset 环境均已带该路径；不经 preset
  直接 `cmake --build <dir>` 时 shell 侧需已含（`source /opt/dtk/env.sh` 即含，
  `scripts/run_tests.sh` 已如此）——缺失时链接结尾报两条 comgr 加载错误
  （非致命，退出码 0、产物有效，仅噪音）。
- Debug 净化器的两处显式环境调整：① testPreset 的 `LD_LIBRARY_PATH` 追加 `/opt/dtk-26.04/lib` 与 `/opt/dtk-26.04/.hyhal/hydm/lib`（净化器二进制下 DTK 运行库惰性 dlopen 的搜索路径）；② `ASAN_OPTIONS=detect_leaks=0`（LeakSanitizer 报告的退出期泄漏栈帧全部位于厂商运行库内部，非本库缺陷；ASan 内存错误检测与 UBSan 保持全开）。

## 构建与测试

### 日常检查

```bash
scripts/run_tests.sh fast      # 纯逻辑单元+守卫+CLI(Release 构建,仅必要目标)
scripts/run_tests.sh premerge  # fast + 小规模 HIP/codec/公共 API/最小 MPI/
                               #       Debug 契约负例(两固定构建)
scripts/run_tests.sh extended -- -R '<名字>'   # 定向小范围(透传 ctest 参数)
```

三档累计、按标签选择（档位 `fast/premerge/extended` + 运行域标签
`cpu/cli/guard/hip/mpi/dist/e2e/component/corpus/probe` 等，
见 CMakeLists 注册；单元用例只挂 `fast`）；设备测试统一 `RESOURCE_LOCK(compqsim_gpu)`，
`--parallel` 下安全。缺测即失败（--no-tests=error）。原 run_checks.sh /
run_dist_checks.sh 已由本入口取代（旧四腿内容分别落在 premerge/extended）。

#### 档位选择原则（加快反馈；重量级只在必要时跑）

三档成本差两个数量级（fast ≈16 s / premerge ctest ≈1 min+两构建全目标 /
extended ≈44 min（含临时 profiling 构建）。**默认从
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
# fast+premerge 全部 + 4/8 rank、24q/语料、集体探针专项
```

多节点验收仍走 `scripts/run_dist_multinode.sh`（只提供环境/拓扑/调度，
不维护第二套断言）。

### 多节点验收

```bash
scripts/run_dist_multinode.sh <hostfile>
# 拓扑（块+交错映射）、数值矩阵（2 节点全量）、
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
| hip_runtime_tests（singleton） | 两构建 + 统计腿 | 设备会话与运行时路径 |

全部 MPI 测试经 `tests/mpi/run_mpi.sh` 启动（超时默认 120s，可用 `COMPQSIM_MPI_TIMEOUT` 覆盖；root 容器授权；ASan 泄漏检测按上文说明关闭）。

## 电路语料

语料统一由 MQT 生成链产出（统一入口 `utils/mqt_corpus/generate.sh`，固定 mqt.bench 2.3.0 / qiskit 2.5.2，种子、位序与相位约定记录在各目录 PROVENANCE.md 与 MANIFEST.sha256）；`correctness` 子命令产出下述两层，`performance` 子命令产出性能语料 `corpus/mqtbench-performance/`（冻结电路 + manifest，供 benchmark/circuit，不入库）。按可用性分两层：

- **`corpus/mqtbench/`（不入库，gitignore）**——完整语料：7 族（ghz / wstate / qft / qftentangled / qaoa / vqe_su2 / randomcircuit）× 三档规模——2–8 qubit 金值档（与生成期 Qiskit 参考态向量做全振幅对照）、16 qubit 结构档（仅解析 + 校验 + 门计数）、24 qubit digest 档（文本金值不可行，作为 dist 端到端回归档）。测试经 `COMPQSIM_MQT_CORPUS_DIR` 取路径，未设置时跳过、设置后缺失即失败。
- **`tests/data/qasm/corpus/mqt24/`（入库）**——24q digest 档的入库副本（生成器自动发布，字节与主语料一致）：`dist` 端到端读取该副本，保证日常验收不依赖本地语料、网络与 Python。
- **`tests/data/qasm/reject/if_3q.qasm`（入库，手写）**——动态电路拒绝夹具（MQT 族均为幺正电路，无法生成；拒绝语义与规模无关）。

```bash
utils/mqt_corpus/generate.sh correctness
# 测试经环境变量取路径；用绝对路径（测试工作目录在构建树内，相对路径不可解析）：
COMPQSIM_MQT_CORPUS_DIR="$PWD/corpus/mqtbench" ctest --preset dtk-hip-debug -R frontend_corpus_mqt
```

未设置 `COMPQSIM_MQT_CORPUS_DIR` 时金值/结构档测试跳过；设置后缺失或损坏即失败。fast/premerge 不依赖 MQT 语料（不联网、不装 Python，24q 端到端走入库副本）；extended 档选中语料后缺失即整体失败，不静默缩小范围；语料再生成属维护操作，与日常验收分离。

## 多节点运行

- **环境唯一真实源**：多节点工作前 `source scripts/env.sh`（环境数据在 `scripts/cluster.env`，换环境只改该文件；每进程 NUMA 绑定用 `scripts/launch_with_binding.sh`）。env.sh 导出 CompQSim 当前消费的变量（`HSA_FORCE_FINE_GRAIN_PCIE` / `OMP_NUM_THREADS` / SSH agent）；RCCL（librccl，HIP+MPI 硬依赖）数据面已启用：`NCCL_*` 调优变量由启动环境透传（逐节点 HCA 选择见 exp/scripts/rccl_wrap.sh 的实测口径），`BUS_*`/`HCA_*` 仅在 cluster.env 存档。
- env.sh **有意不导出** `COMPQSIM_MPI_HOSTFILE`——它是 run_mpi.sh 的跨节点开关，一旦进入 shell 环境会让所有单节点测试腿静默切成跨节点。手动跨节点：`COMPQSIM_MPI_HOSTFILE=scripts/hostfile bash tests/mpi/run_mpi.sh <np> <exe>`（验收脚本按腿自行设置，不受影响）。
- **集群**：节点/IP/端口/slots 以 `scripts/cluster.env` 与 `scripts/hostfile` 为准（唯一真实源，本文不重复硬编码）；/workspace 为同一 NFS 导出（二进制同路径，无需部署）。hostfile 条目形如 `<IP> slots=<每节点 DCU 数>`（IP + slots，不含端口）。
- **控制面**：SSH 端口经 PRRTE 参数传递（OpenMPI 5.0.3 实测入口）：`--prtemca plm_ssh_agent "ssh -p <cluster.env 的 COMPQSIM_SSH_PORT>"`；run_mpi.sh 以 `COMPQSIM_MPI_SSH_AGENT` 定制（设 `COMPQSIM_MPI_HOSTFILE` 后自动附加）。
- **数据面**：跨节点走默认 UCX（RDMA/IB，实测 32 GB/s、16 MiB 校验和一致）；**本系统 pml ob1 跨节点在 MPI_Init 挂起**（与网卡无关），因此 run_mpi.sh 的 `COMPQSIM_MPI_PML` 默认：单节点 ob1（ASan 通道）、跨节点不固定。数据网卡为独立启动配置（`COMPQSIM_MPI_MCA_EXTRA`，如需 `btl_tcp_if_include`）。
- **环境传播**：远端非交互 ssh 无 profile；run_mpi.sh 在多节点模式自动 `-x LD_LIBRARY_PATH / -x ASAN_OPTIONS / -x OMPI_ALLOW_RUN_AS_ROOT*`，并按名透传 env.sh 导出的运行时与 RCCL 调优变量（§② PXN 口径，值唯一来自 env.sh，其他脚本不得硬编码 `NCCL_*`/`RCCL_*` 调优值；例外仅 exp GATE0 sweep 变体与 rccl_wrap 逐节点 HCA 发现）。
- **部署**：当前集群 /workspace 为同一 NFS 导出，二进制同路径，无需部署步骤；验收脚本绝不兼任部署。（原 deploy_multinode.sh 已删，非共享存储站点需要时从 git 历史恢复。）

## 工程约定

- C++17 基线；依赖（含编译选项、第三方库）一律按 CMake 目标声明，不全局注入。
- 未实现的执行入口必须抛 `std::logic_error` 且消息含 "not implemented"；禁止空实现或伪造结果。
- 第三方类型（HIP 等）不出现在公开头文件与 core 数据模型。
- 错误边界：守卫 / 已协调配置类失败（`UniformConfigError` 封闭站点）普通返回；执行类失败一律本 rank 诊断 + `MPI_Abort(42)`。新增轻量守卫在评审中说明必要性与成本。
- 依赖方向守卫（HIP / MPI 头文件边界）：`scripts/check_deps.sh`（挂进 ctest）。
- 目录约定：`scripts/` 放不参与编译的工程驱动脚本；具体工具放 `utils/`（编译型辅助程序作为 CMake 目标也放这里，不与脚本混放）。
- 代码格式基线见 `.clang-format`（LLVM 风格、列宽 100）。

## 历史记录与基线归档

- [存储与生命周期重构（四阶段）口径记录](history/storage-lifecycle-refactor.md)
- [架构重构基线归档（`dev_lzx@070cdae`）](history/baseline-070cdae.md)
