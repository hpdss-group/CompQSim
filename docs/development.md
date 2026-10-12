# CompQSim 开发指南

## 环境要求

- **固定构建(两档,均 HIP)**:Hygon DTK(本机验证基于 DTK 26.04 /
  HIP 6.3.26113 / Clang 17)+ OpenMPI(本机 5.0.3,`/opt/mpi`)。CMake ≥
  3.25、Ninja、GCC(≥ 11,C++17,主机编译器)。
- 测试依赖 Catch2 v3 由 CMake FetchContent 获取(固定 tag `v3.5.2`,浅克隆)。
- 无 DTK 环境只能做源码级检查(`scripts/check_deps.sh`);CPU 专用 preset
  已随 ADR 0009 的两固定构建制度取消,MPI=OFF stub 路径无常驻构建覆盖
  (外部消费者面,需要时临时配置验证)。

## 两固定构建(ADR 0009)

| 构建 | preset | 用途 | 契约检查 | 性能统计 | 其他 |
|---|---|---|---:|---:|---|
| HIP Debug | `dtk-hip-debug` | 开发、排障、故障注入 | ON(随 Debug 构建类型) | OFF | 宿主 C++ ASan/UBSan(`.hip` TU 保持 `-O0 -g`) |
| HIP Release | `dtk-hip-release` | 正式运行、性能验收 | OFF | OFF | 统计=验收时临时构建目录 |

两构建均 `COMPQSIM_WITH_MPI=ON`、`COMPQSIM_WITH_HIPSZ=ON`(raw/hipSZ 为
运行时选择,同一二进制双 codec 验收);CMake 选项默认 OFF 保持不变。开关
`COMPQSIM_ENABLE_CONTRACT_CHECKS`(默认 = Debug 构建类型,可覆盖)与
`COMPQSIM_ENABLE_PROFILING`(默认 OFF)经单一配置目标
`compqsim_build_config` 传入,库与测试读同一内部头 `src/build_config.hpp`,
不存在第二套宏;同一次 MPI 作业必须使用一致构建(调用前提)。

需要统计时,**临时**给 Release 叠加统计开关重建(不是常驻 preset,更不
原地翻转固定构建目录;验收脚本 `run_dist_checks.sh` 自动完成并清理):

```bash
cmake --preset dtk-hip-release -B build/tmp-profiling -DCOMPQSIM_ENABLE_PROFILING=ON
cmake --build build/tmp-profiling -j
```

## HIP(DTK)本地配置

提交版预设不含机器路径。在仓库根目录创建本地 `CMakeUserPresets.json`
(已被 .gitignore 忽略),从下面模板复制后按机器调整路径:

```json
{
  "version": 6,
  "cmakeMinimumRequired": { "major": 3, "minor": 25, "patch": 0 },
  "configurePresets": [
    {
      "name": "dtk-hip-debug",
      "displayName": "DTK 26.04 HIP debug + MPI + hipSZ (local, not committed)",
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
        "COMPQSIM_WITH_HIPSZ": "ON"
      }
    },
    {
      "name": "dtk-hip-release",
      "displayName": "DTK 26.04 HIP release + MPI + hipSZ (local, not committed)",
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
        "COMPQSIM_WITH_HIPSZ": "ON"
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
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib:/workspace/CompQSim/third-party/hipSZ/install/lib",
        "ASAN_OPTIONS": "detect_leaks=0"
      },
      "output": { "outputOnFailure": true }
    },
    {
      "name": "dtk-hip-release",
      "configurePreset": "dtk-hip-release",
      "environment": {
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib:/workspace/CompQSim/third-party/hipSZ/install/lib"
      },
      "output": { "outputOnFailure": true }
    }
  ]
}
```

要点:

- `CMAKE_HIP_COMPILER` 指向 **DTK 底层 Clang**(如 `/opt/dtk-26.04/llvm/bin/clang++`)。
  CMake 3.29 原生 HIP 模式不使用 `hipcc` wrapper;主机 CXX 仍用 GCC。
- `CMAKE_HIP_ARCHITECTURES`:本机 BW1000(KFD 拓扑名 `beimeizhou`,即伯温 a0)为 `gfx936`。
- 环境变量 `ROCM_PATH=/opt/dtk-26.04`、`HIP_PATH=/opt/dtk-26.04/hip` **必须在配置期存在**
  (DTK 的 hip-lang CMake 包依赖 ROCM_PATH 展开运行库路径)。
- 运行 HIP 程序需要 `LD_LIBRARY_PATH` 含 `/opt/dtk-26.04/hip/lib`(测试预设已带)。
- **Debug 净化器两处显式环境调整**(ADR 0009 §8,2026-10-10 一次性兼容性
  验证结论;验证失败不得自动降级,须先定位根因):
  ① testPreset 的 `LD_LIBRARY_PATH` 追加 `/opt/dtk-26.04/lib` 与
  `/opt/dtk-26.04/.hyhal/hydm/lib` —— 净化器二进制下 DTK 运行库惰性
  dlopen libamd_comgr/libhydmi 的搜索路径;
  ② `ASAN_OPTIONS=detect_leaks=0` —— LeakSanitizer 报告的退出泄漏栈帧
  全部位于 libhsa-runtime64/libgalaxyhip(厂商运行库内部结构,非本库
  缺陷);ASan 内存错误检测与 UBSan 保持全开。

（早期"构建与可选 HIP"探针的编号 0002/0003 从未成文——悬空引用；相关
事实已并入本节与 [decisions/0004-dense-gpu-executor-contract.md](decisions/0004-dense-gpu-executor-contract.md)。）

## 一键检查与验收分层(ADR 0009 §9)

```bash
scripts/run_checks.sh      # 日常(无参数):dtk-hip-debug + dtk-hip-release
                           # 的 configure/build/ctest。
                           #   Release ctest:数值正例 + 集体通信探针(精确计数,
                           #     验证正式路径无诊断通信)+ 代表性负例子集
                           #   Debug ctest:全部契约负例(digest/交换协同失败/
                           #     wire 五类故障注入)+ 同套数值正例
scripts/run_dist_checks.sh # 完整验收,四腿:
                           # ① Release dist 数值矩阵 np∈{1,2,4,8}(raw+hipSZ
                           #    同二进制)+ MQT 金值 singleton + 通信探针
                           # ② Debug np∈{1,2} 负例 + 代表性正例 + 线路故障注入
                           # ③ 统计腿:临时 profiling 构建目录(用后清理)→
                           #    np∈{1,2} stats 打包归约正确性 + singleton 统计断言
                           # ④ 冻结基线只读比对(scripts/verify_baseline.sh,工具随仓库交付)
scripts/run_dist_multinode.sh <hostfile>  # 多节点验收(ADR 0010;只核查/运行/
                           # 收集证据,不部署):拓扑(块+交错映射)、数值矩阵
                           # (2 节点全量 + 2×8 卡数允许时,否则 NOT_RUN)、
                           # np 无关性 digest 对照、通信域隔离、借用生命周期、
                           # 穿真实交换实现的失败路径、挂起超时 + 远端进程
                           # 清理检查、四节点冒烟。
```

全部 MPI 测试经 `tests/mpi/run_mpi.sh` 启动(超时默认 120s,可用
`COMPQSIM_MPI_TIMEOUT` 覆盖;root 容器授权;ASan 泄漏检测按上述说明关闭)。

## 多节点运行(ADR 0010)

- **网络环境唯一真实源**:多节点工作前 `source scripts/env.sh`(环境数据在
  `scripts/cluster.env`,换环境只改该文件;每进程 NUMA 绑定用
  `scripts/launch_with_binding.sh`)。env.sh 只导出 CompQSim 当前消费的
  变量(HSA_FORCE_FINE_GRAIN_PCIE/OMP_NUM_THREADS/SSH agent);RCCL/
  训练栈变量为后续 RCCL 接入预留,整块注释在文件内,接入时取消注释。
  **注意**:env.sh 有意不导出 `COMPQSIM_MPI_HOSTFILE` —— 它是 run_mpi.sh
  的跨节点开关,一旦进入 shell 环境会让所有单节点测试腿静默切成跨节点。
  手动跨节点:
  `COMPQSIM_MPI_HOSTFILE=scripts/hostfile bash tests/mpi/run_mpi.sh <np> <exe>`
  (验收脚本按腿自行设置,不受影响)。
- **集群**:4 节点 dcu0–dcu3,入口 `10.18.133.8x:2282`(root 免密);
  8 DCU/节点;/workspace 为同一 NFS 导出(二进制同路径,无需部署)。
  hostfile 条目形如 `10.18.133.80 slots=8`(IP + slots,不含端口)。
- **控制面**:SSH 端口经 PRRTE 参数传递(OpenMPI 5.0.3 实测入口):
  `--prtemca plm_ssh_agent "ssh -p 2282"`;`run_mpi.sh` 以
  `COMPQSIM_MPI_SSH_AGENT` 定制(设 `COMPQSIM_MPI_HOSTFILE` 后自动附加)。
- **数据面(重要)**:跨节点走默认 UCX(RDMA/IB,实测 32 GB/s、16 MiB
  校验和一致);**本系统 pml ob1 跨节点在 MPI_Init 挂起**(与网卡无关),
  因此 `run_mpi.sh` 的 `COMPQSIM_MPI_PML` 默认:单节点 ob1(ASan 通道,
  ADR 0009 §8)、跨节点不固定。数据网卡为独立启动配置
  (`COMPQSIM_MPI_MCA_EXTRA`,如需 `btl_tcp_if_include`)。
- **环境传播**:远端非交互 ssh 无 profile;`run_mpi.sh` 在多节点模式自动
  `-x LD_LIBRARY_PATH/-x ASAN_OPTIONS/-x OMPI_ALLOW_RUN_AS_ROOT*`。
- **部署**(仅非共享存储环境需要):`scripts/deploy_multinode.sh` 为独立
  步骤,部署到带 git sha 的版本目录并做清单校验;验收脚本绝不兼任部署。
- **验收证据口径**:每腿 PASS/FAIL/NOT_RUN(原因);资源不足记 NOT_RUN
  不冒充全绿;Abort 口径 = 作业非零 + 失败标记 + 无遗留进程;超时腿检查
  远端进程清理。

hipSZ:选项默认 OFF,绝不做目录探测自动开启(ADR 0006);两固定 preset
显式 ON,vendored 安装默认 `third-party/hipSZ/install`,可用 `-DHIPSZ_ROOT=`
覆盖。

### 测试注册(两固定构建下的分工)

| 测试 | 构建 | 说明 |
|---|---|---|
| unit(wire/window/loopback/options/planner/…) | 两构建 | CPU 单元测试统一在 HIP 构建中运行 |
| wire 五类故障注入、digest 负例、交换协同失败、loopback 超界 | 仅 Debug(契约 ON) | 与被测行为同一步门控(`COMPQSIM_CONTRACT_CHECKS`);unknown-codec/截断(count-lie)两构建都拒绝(解析必需/保留守卫) |
| 集体通信探针(`compqsim_collective_probe_tests`,np=2,精确计数) | 仅正式双关构建(契约/统计均 OFF) | 期望值独立推导自固定场景与调用清单;验证固定场景的通信契约,不代表证明所有程序路径 |
| stats 计数断言、`performance_collected` 真值 | 统计构建(临时目录)+ 未采集标记断言在 Release | 打包归约正确性:groups 总和=计划值、计数/字节公式、stages=计划值 |
| dist 数值矩阵、MQT 金值、examples、CLI | 两构建(Release 跑全 np 矩阵) | 数值正确性与构建无关 |
| hip_runtime_tests(singleton) | 两构建 + 统计腿 | Debug 含 hipSZ 路径 |

### R=1 冻结基线

`tests/data/baseline/`:stage-2(commit `7c5ffdc`)的 R=1 逐块摘要清单
(raw 42 例 + cc_n24 拒绝定位;hipSZ 42 例)与 hipSZ 确定性结论
(verdict=deterministic ⇒ 字节级附加检查启用)。判据一次性固定:
数值误差预算必过;字节一致 raw 强制、hipSZ 为附加检查;失败后不调整
判据。**复核工具 `scripts/verify_baseline.sh`(随仓库交付):只读比对,
绝不写冻结文件** —— Release 二进制比对数值字段(case/n/codec/eb/b/g/
norm/digest/blocks/rounds/det + REJECT),临时统计构建额外比对
enc_raw/enc_hipsz/fallbacks 计数;后端 `utils/baseline_dump.cpp` 构建为
`compqsim_baseline_dump` 目标(执行配置无条件构建),MQT 语料缺失时本腿
直接失败,不缩小比对范围。

依赖方向守卫(HIP 头只允许出现在 `src/backend/hip` 与 `tests/hip`;
hipSZ 头只允许出现在 `src/backend/hip` 与 `tests/hip`;
**MPI 头只允许出现在 `src/communication/` 与 `tests/mpi/**`**):

```bash
scripts/check_deps.sh
```

目录约定(沿用 cuda-quantum 风格):`scripts/` 放不参与编译的工程驱动脚本
(run_checks、check_deps);具体工具放 `utils/`——语料生成工具
(generate_mqt_corpus)已在此,将来的编译型辅助程序(如 QASM 检查器)
作为 CMake 目标也放入 `utils/`,不与脚本混放。

## 工程检查清单(第二阶段)

- 公开头文件独立包含:构建期目标 `compqsim_public_headers`。
- 单元测试(Catch2):Builder/QASM/校验、Options、布局与计划、门语义、
  两层验证、状态容器与编码格式。
- HIP:烟雾、稠密执行器矩阵、块组 Runtime(Raw/hipSZ、D4 条件执行)、
  公共头 simulate 端到端(链接验收)、MQT 49 金值(`COMPQSIM_MQT_CORPUS_DIR`)、
  hipSZ 契约测试(两固定构建均 WITH_HIPSZ=ON)。
- 基准:`benchmark/gate_kernel`(单门)与 `benchmark/blocked_sim`
  (四组对照;可选第 4 参数 `<queries>` 追加单次冷查询/同块热循环/批量
  查询计时,多 rank
  报告最慢 rank,归约在计时区间外;基准自行测端到端墙钟,不以统计构建
  数字冒充 Release 性能;均为独立可执行,不注册 ctest)。

## Catch2 离线获取

网络不可达时,将 Catch2 源码树放本地并传入:

```bash
cmake --preset dtk-hip-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
```

或改用 `-DCOMPQSIM_CATCH2_TAG=<其他已发布 tag>`。

## 约定

- C++17 基线;依赖(含编译选项、第三方库)一律按 CMake 目标声明,不全局注入。
- 未实现的执行入口必须抛 `std::logic_error` 且消息含 "not implemented";
  禁止空实现或伪造结果。
- 第三方类型(HIP 等)不出现在公开头文件与 core 数据模型。
- 错误边界(ADR 0009 §6):守卫/已协调配置类失败(UniformConfigError
  封闭站点)普通返回;执行类失败一律本 rank 诊断 + `MPI_Abort(42)`。
  新增轻量守卫在评审中说明必要性与成本;改变架构边界或对外契约才更新 ADR。
- 代码格式基线见 `.clang-format`(LLVM 风格、列宽 100;本机未装 clang-format,暂不强制)。
