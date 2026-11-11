# CompQSim 开发指南

## 当前分支构建和验收

### 构建

需要 CMake 3.25+、C++17、Ninja；设备构建还需要 DTK 和 MPI。CPU 构建不加载 DTK。Catch2 固定 v3.5.2，可通过 COMPQSIM_CATCH2_SOURCE 使用离线源码。

```bash
cmake --preset cpu-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
cmake --build --preset cpu-release -j8
ctest --preset cpu-release --output-on-failure
```

设备构建需要访问 hipPFPL 仓库。在 CompQSim 根目录获取固定提交：

```bash
git clone --branch develop https://github.com/moranzhiyuan/hipPFPL.git ../hipPFPL
git -C ../hipPFPL switch --detach 69747ea2b44abcbef19ddd1b3e369e6d91655228
export COMPQSIM_HIPPFPL_SOURCE_DIR="$(cd ../hipPFPL && pwd)"
```

CMake 通过 cmake/hippfpl.cmake 校验 hipPFPL 的 HEAD 与源码状态，通过 add_subdirectory(EXCLUDE_FROM_ALL) 在 CompQSim 构建树内连接 hippfpl::fp32，不写依赖目录。标量入口使用 hippfpl::Codec<float>，批入口使用 hippfpl::BatchCodecF32，均由 CodecKind 选择 Raw/XOR/Pcodec。批上下文借用 CompQSim 的工作流，输入就绪后提交，完成后按原顺序消费；工作槽须在消费和持久化完成后才能复用。SDK estimate 是包容量、设备工作区和锁页 Host 工作区的唯一来源；后者计入 Host 预算与 external ledger。

```bash
source /opt/dtk-26.04/env.sh
cmake --preset hip-release \
    -DCMAKE_HIP_COMPILER=/opt/dtk-26.04/llvm/bin/clang++ \
    -DCMAKE_HIP_ARCHITECTURES=gfx936 -DCOMPQSIM_WITH_MPI=ON \
    -DCOMPQSIM_HIPPFPL_SOURCE_DIR="$COMPQSIM_HIPPFPL_SOURCE_DIR" \
    -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
cmake --build --preset hip-release -j8
export LD_LIBRARY_PATH=/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib
ctest --preset hip-release -R '^(hip_executor_kernel|compression_matrix_np[12])$' --output-on-failure
```

hip-debug 与 hip-release 采用同一设备配置；Debug 的宿主代码启用 ASan/UBSan，设备 TU 保持调试编译。固定原生 TU 仍用 -O3 -ffp-contract=off。COMPQSIM_ENABLE_CONTRACT_CHECKS 默认随 Debug，COMPQSIM_ENABLE_PROFILING 默认关闭。时间字段必须连同 performance_collected 解释。

CPU-only 构建可以验证控制器、格式、参数和公开头文件；它不提供模拟器的 CPU 执行替代，实际 simulate 需要 HIP+MPI。HIP 预设默认启用唯一的 hipPFPL 依赖；COMPQSIM_WITH_HIPPFPL=OFF 仅供内部精确路径测试，不增加一个可选压缩版本。

### 参数和格式

四种策略/布局、三种原生压缩器与一个预算的完整契约见[配置说明](fidelity-profiles.md)，CLI 帮助列出实际支持的参数。旧选择器显式报错。Options 内部的 raw 用于精确基础设施与参考验证，不是公开第五种有损配置。

FP32 状态的工作集大小为 8×2^group_qubits 字节。AoS 直接编码交错标量流；SoA 直接编码两个平面。实际解码输出按请求的可表示 FP32 ABS 界校验，候选由 H 控制器整阶段验收后提交。本轮明确回退原生量化边界和细网格两项修复，恢复原始 PFPL 量化与网格；若实际解码越过 ABS 界，仍按既有规则精确回退，不增加容差或补偿机制。存储字节包含块封套、有效载荷与一次全局 gain 元数据；scratch、allocator capacity、MPI framing 不计入压缩率。

当前 wire v2 的编码号保持 raw=0、pfpl_raw=3、pfpl_xor=4、pcodec=5、zero=6；历史算法、dither 和 PQG1/PQG2 包由归档旧程序读取，Raw/XOR 解码只接受原生正常 16 字节头格式，FP32 头末四字节为 padding，不是量化网格。Pcodec 保留独立 64 字节头、目录和末尾 guard。Pcodec 要求每个原生标量流为16KiB整倍数；不满足时用既有精确回退，不 padding、不改变分组。累加/RSS、gain、重试及末段行为不得通过任意研究开关拼接。

### 测试

统一入口为 scripts/run_tests.sh fast|premerge|extended，支持 -- 后透传 CTest 参数。先配置相应构建；定向检查优先直接构建受影响目标并按 -R 过滤。fast 采用独立 CPU Release；premerge 增加 HIP Debug/Release 的小规模设备与单/双 rank；extended 包含更大 rank 和语料，不默认启动。

只运行有必要的最小范围。103 例 n28 属于独立实验验收，不在日常 CTest 中自动启动；是否执行 GPU 验收及其结果以该次报告为准。原有冻结基线工具和数据保留在 utils/correctness/ 与 tests/data/baseline/。复核旧基线时，将 develop@b9188d8 构建的目录传给 verify_baseline.sh。该工具依赖旧版 hipSZp 和 Options 接口。历史原始结果和四版封存不被当前测试覆盖。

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

以下内容对应原版工具链及当时的验收记录。旧 hipSZp 构建、冻结基线和统计口径应配套使用该版本。

## 环境要求

- **两固定构建均为 HIP 构建**：Hygon DTK（本机验证基于 26.04 / HIP 6.3.26113 / Clang 17）+ OpenMPI（本机 5.0.3）。CMake ≥ 3.25、Ninja、GCC ≥ 11（C++17，主机编译器）。
- 无 DTK 环境只能做源码级检查（`scripts/check_deps.sh`）；CPU 专用 preset 已随两固定构建制度取消，MPI=OFF stub 路径无常驻构建覆盖（外部消费者面，需要时临时配置验证）。

## 依赖获取

### Catch2

测试框架 Catch2 v3.5.2 由 CMake FetchContent 自动获取（浅克隆，固定 tag）。网络不可达时离线替换：

```bash
cmake --preset dtk-hip-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
# 或改用其他已发布 tag
cmake --preset dtk-hip-release -DCOMPQSIM_CATCH2_TAG=<tag>
```

### hipSZp（vendored，不入库）

`COMPQSIM_WITH_HIPSZP=ON` 时默认查找 vendored 安装 `third-party/hipSZp/install`，可用 `-DHIPSZP_ROOT=` 指向其它安装；不做目录探测自动开启。hipSZp 是 cuSZp v3.0.0 的 HIP 移植版（<https://github.com/Lizixuan05/hipSZp>，BSD-3-Clause；vendored 版本与提交号见 `third-party/hipSZp/NOTICE.md`）。首次使用需获取并构建：

```bash
git clone https://github.com/Lizixuan05/hipSZp.git third-party/hipSZp
cmake -S third-party/hipSZp -B third-party/hipSZp/build \
      -DCMAKE_HIP_COMPILER=/opt/dtk-26.04/llvm/bin/clang++ \
      -DCMAKE_HIP_PLATFORM=amd \
      -DCMAKE_HIP_ARCHITECTURES=gfx936 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$PWD/third-party/hipSZp/install"
cmake --build third-party/hipSZp/build -j
cmake --install third-party/hipSZp/build
```

codec 隔离层：`src/codec/`（块格式与元数据 + `DeviceCodec` 设备接口），
hipSZp 实现在 `src/codec/hipszp/`（hipSZp 头唯一允许出现的源码目录，
`scripts/check_deps.sh` 守卫）。接入新 codec = 新增 `src/codec/<name>/`
实现 DeviceCodec + 工厂加臂 + 参数变体/容量公式/线注册表各一条。

## 构建配置

### CMake 选项

| 选项 | 默认 | 说明 |
|---|---|---|
| `COMPQSIM_BUILD_HIP` | OFF | HIP 后端（生产执行路径唯一） |
| `COMPQSIM_WITH_MPI` | OFF | 分布式执行层 `compqsim_dist`（`simulate()` 唯一实现）与 MPI 测试 |
| `COMPQSIM_WITH_HIPSZP` | OFF | hipSZp 压缩适配（abs / rel 误差界） |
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

两构建均 `COMPQSIM_WITH_MPI=ON`、`COMPQSIM_WITH_HIPSZP=ON`（raw / hipszp 为运行时选择，同一二进制双 codec 验收）。需要统计时给 Release **临时**叠加统计开关重建到独立目录（验收脚本自动完成并清理，不原地翻转固定构建目录）：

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
      "displayName": "DTK 26.04 HIP debug + MPI + hipSZp (local, not committed)",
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
        "COMPQSIM_WITH_MPI": "ON",
        "COMPQSIM_WITH_HIPSZP": "ON"
      }
    },
    {
      "name": "dtk-hip-release",
      "displayName": "DTK 26.04 HIP release + MPI + hipSZp (local, not committed)",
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
        "COMPQSIM_WITH_MPI": "ON",
        "COMPQSIM_WITH_HIPSZP": "ON"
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
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib:${sourceDir}/third-party/hipSZp/install/lib",
        "ASAN_OPTIONS": "detect_leaks=0"
      },
      "output": { "outputOnFailure": true }
    },
    {
      "name": "dtk-hip-release",
      "configurePreset": "dtk-hip-release",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib:${sourceDir}/third-party/hipSZp/install/lib"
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
`cpu/cli/guard/hip/hipszp/mpi/dist/e2e/component/corpus/baseline/probe` 等，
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
| hip_runtime_tests（singleton） | 两构建 + 统计腿 | Debug 含 hipSZp 路径 |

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

`tests/data/baseline/` 保存 R=1 冻结基线：raw 42 例（MQT 5q/8q 28 + mqt24 14）+ hipSZp 42 例（同构）的逐块摘要清单（case/n/codec/eb/b/g/norm/digest/blocks/rounds/det + REJECT 定位）与 hipSZp 确定性结论（verdict=deterministic ⇒ 字节级附加检查启用）。2026-10-14 一次性修订：24q 规模档由 bmqsim n24 语料切换为 MQT 24q digest 档（同族延续、单一生成链），拒绝行由 cc_n24 换为 if_3q；其余判据未动。判据一次性固定：数值误差预算必过；字节一致 raw 强制、hipSZp 为附加检查；失败后不调整判据。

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
- 依赖方向守卫（HIP / hipSZp / MPI 头文件边界，hipSZp 头限 `src/codec/hipszp/`）：`scripts/check_deps.sh`（挂进 ctest）。
- 目录约定：`scripts/` 放不参与编译的工程驱动脚本；具体工具放 `utils/`（编译型辅助程序作为 CMake 目标也放这里，不与脚本混放）。
- 代码格式基线见 `.clang-format`（LLVM 风格、列宽 100）。

## 存储与生命周期重构(四阶段)后的口径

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

- **S3 执行器 M1 实测记录(2026-10-27,HCU1 单机,ABBA×4 区块 + A/A 校准,
  A=新 P0、B=新 P3 同底座、C=旧生产 f5f867c;全进程墙钟;判据与逐样本
  数据见会话外档 criteria2/results2)**:
  - 主信号(qaoa/rc hipSZp):B/A +9.0%/+18.0%,B/C +18.8%/+31.4%;
    组间分离远超各自 A/A 带(3.5%/0.2%);新底座在压缩重载上本身快于
    旧生产(A 也赢 C 约 10–14%)。
  - 分段(profiling 构建):收益集中于 execute 段(qaoa 891→710ms、
    rc 6096→4827ms);norm 查询固定 ~110–220ms/次;init ~62ms(hipszp)。
  - 跨实现一致性:四场景全部 run 三个执行的 norm 值逐位一致(12 位)。
  - 跟踪项(未收敛):轻载 raw 场景(qft raw)新底座对旧生产全进程回退
    ~5–6%(execute 段 P3≈P0,差异在固定开销;量级小于该场景自身噪声带
    5.9%)—— 待诊断项,不影响主信号;机制疑点:多流/票据/账本固定成本。
  - 过程缺陷修复:票据事件回收把 hipErrorNotReady 误判为失败(release
    触发,已修);已入常驻回归覆盖路径。

- **S3 执行器 M2/M3 记录(2026-10-27)**:
  - M2 完整单 rank:实验室冻结四 28q 电路(qft/qftentangled @ b16g22,
    rc/graphstate @ b16g26)× raw/hipszp —— 新引擎 vs 旧生产 f5f867c 的
    全编码块表(4096 块/例)逐位一致,采样振幅哈希与 norm 全同;hipSZp
    超出"≤1e-3"容差要求达到逐位一致(编解码路径未改 + 确定性)。
    比对工具为会话外档(双树各编译),不入仓库。
  - M3 两 rank:双组受控批次(任意 rank 数恒 ≤2 活跃组;组对跨相邻
    窗口,预取交替推进);窗口共同准入的打包 MIN 改为对 (w, pf) 分量
    归约(打包字典序会掩盖预取拒绝;两次标量归约,集合次序不变)。
    np1/np2/np4 矩阵绿;np8 环境受阻(4 卡可见,每 rank 一卡)。
  - np=2 收益(探索性 ×2 重复,vs 旧生产):qaoa hipszp ~1.75s vs ~1.90s
    (约 -8%)、rc hipszp ~4.77s vs ~5.67s(约 -16%)。
  - **勘误(2026-10-27 审阅发现)**:M3 的两项代码改动从未进入本仓库 ——
    补丁在 worktree 清理事故中丢失(见下方"工作区清理"条),193a543
    仅含本文档。仓库内 R>1 一直运行过渡期单组(resolve_max_active=
    ranks>1?1:2),打包 MIN 及其掩蔽缺陷一直在(因 pf 位恒真而潜伏);
    上方 np=2 数字对应的治疗组二进制无法由仓库源码重建。已在同日
    重落(见下方"M3 重落"条),测量需以重落后代码复跑。

- **M3 重落与执行器修缮(2026-10-27,代码审阅驱动)**:
  - M3 功能重落:max_active = 2 对任意 rank 数(组对跨相邻窗口,交换
    完成即门输入;引擎与测试沿用 R=1 已验证的同一机制)。
  - 窗口准入取更简修复:删除恒真的 pf 预取位与 coexistence_bytes 参数
    (自引入起恒传 0 → pf 恒真,为死位),单标量 MIN;掩蔽缺陷随之不
    存在,零集体快速路径保持。
  - 缺陷修复:GroupStream ② 的 persist_room 原为整轮预读,多通道同轮
    相继提交可突破 kMaxPersistTasks(8)达 9;改为逐通道现读。
  - 简化:删除 raw 回退的"借通道"机制(kTaskWaitRaw/try_submit_raw_
    persist/slot_persist_owns_lane/⑤ 第二重扫描)——raw 与压缩成功者
    同等保留通道至 persist 余量出现(kMaxPersistTasks 8 ≫ 通道 2,
    饱和罕见,吞吐代价可忽略)。
  - 预算口径统一:budget_admits 增加设备空闲可复用抵扣(新
    MemoryManager::device_idle_reusable_bytes,与租出同一受限 best-fit
    选槽规则的字节版),消除与 device_admits 的双公式分歧;保守口径
    只计能完整吸收一笔 capacity_bound 需求的空闲槽。
  - 看门狗补齐:StallGuard 统一墙钟口径,覆盖主循环/交换等待/
    drain_stream/退休排干(原仅主循环有 120s 上限,交换等待可无限挂)。
  - 其余:persist_task_waits/degraded_admissions 按 result.hpp 声明的
    "与统计开关无关"语义解除 kProfiling 门控;删除 TicketPool::
    recycle_all_completed(无调用者)、submit_next_inputs 不可达防御
    分支;设备分配意外失败降级 Host 的注释改为如实描述(下一安全点
    check_host_budget 失败,执行类)。
  - 重落验证(同日,4×BW150):premerge 档位两树 190/190 全绿(np1/np2
    分布执行含新双组路径);extended 193/195 —— np8 为既记环境限制
    (4 卡对 8 rank,无卡 rank 无可见设备),debug 树 verify 腿 raw
    randomcircuit_24q b14g16 超 300s 逐例预算系 ASan 构建 4.65× 开销
    贴边(预算按 release 63s 标定),非代码回归;release 树 verify
    裁定 "frozen baseline reproduced"(85 例 × release/profiling 两遍
    606.9s)。A/B 同卡独占定时:旧/新代码 randomcircuit_24q raw 14/16
    62.4/62.6s、hipszp 14/16 124.5/124.4s —— 无性能回归。

- **冻结基线复核补跑(2026-10-27 追记)**:S3 引擎接入后 verify_baseline
  完整通过(85 例 × release/profiling 两遍,3 卡分片 739s,"frozen
  baseline reproduced")。此前"外部语料不可得"结论有误 —— 实验室
  worktree 存有同管线语料副本(corpus/mqtbench 为仓库根相对路径,
  /corpus/ 已 gitignore,副本接入即跑,无需 mqt.bench 再生成)。
  该副本已置于本仓库 corpus/mqtbench 供后续复用。

- **工作区清理与来源修正(2026-10-27 追记)**:删除三个实验/参照
  worktree(async-lab、lifecycle-probes、f5f867c 参照),只保留主仓库;
  exp/* 分支与其提交数据保留在库内。清理时发现并修正一处来源事故:
  M3 的分量归约补丁曾因工作目录残留误入参照树,随后一次失败的
  premerge 使参照 release 二进制被污染源码重编;M1 两轮测量的
  old_binary 哈希记录(38f86e38)证实未受影响,参照树还原后可复现
  构建(同哈希),np=2 探索性对比已用纯净参照复测,结论不变
  (qaoa ~−8.7%、rc ~−15.6%)。实验流二进制(1.5 GiB,未入 git)移存
  会话外档 lab-streams/;语料 qasm 已在 exp 分支与主仓库 corpus/ 各有一份。

</details>
