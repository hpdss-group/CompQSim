# 覆盖分层与执行

## 三个维度分别描述

不要用设备数量替代测试类型。每个用例描述：**范围（单元/集成/E2E）＋资源（CPU/HIP/多 rank）＋目的（回归/数值/压力/性能）**。

| 测试类型 | 边界 | CompQSim 示例 |
| --- | --- | --- |
| 单元/组件 | 一个明确组件契约；真实计算逻辑，可隔离外部依赖 | Builder 顺序与错误输入、门矩阵/位映射、Raw 往返、planner 合法划分、Result 的 Z 串计算；HIP 单门属于设备组件测试 |
| 集成 | 两个以上真实组件间的数据和状态交接 | Planner→WorkingSet，物化→门执行→写回再读取，跨卡交换→全局态重建 |
| 端到端 E2E | 从用户入口到可观察结果 | Builder/QASM→公共 simulate→振幅/概率/期望；CLI 输入→结果或诊断和退出码 |
| 工程检查/烟雾 | 构建、依赖或环境是否基本可用 | 头文件独立编译、CPU 无 HIP 依赖、最小 HIP launch/readback；不替代上述数值断言 |

“回归”指保护已存在行为或缺陷修复，既可以是单元，也可以是集成/E2E。“差分/属性测试”是构造判据的方法；“压力/性能”是验证目的，并非另一套互斥硬件层级。

## 档位和实际覆盖

从仓库根用 `cmake --list-presets=all` 查看可用配置。按 [开发指南](../../../../docs/development.md) 配置
[共享预设](../../../../CMakePresets.json)。`CMakeUserPresets.json` 中的本机配置可能使用不同构建目录。
[统一入口](../../../../scripts/run_tests.sh) 要求事先配置对应的 `build/<preset>`，按标签累计选测。注册项从 `CMakeLists.txt` 及其引入的测试文件（如 `cmake/tests/*.cmake`）核实。

| 档位 | 构建与前提 | 适用范围 |
| --- | --- | --- |
| `fast` | `cpu-release`，HIP/MPI 关闭，测试开启 | CPU 单元、依赖守卫、CLI 和无 MPI 桩。脚本尝试加载 DTK，验证独立环境时另在未加载 DTK 的环境直接配置、构建和运行 CTest |
| `premerge` | `hip-release` 和 `hip-debug`，HIP/MPI 和测试开启，需要 mpirun | 两树的 fast 和 premerge 标签，覆盖设备、公共 API、最小 MPI 和 Debug 契约。独立 CPU 树另测 |
| `extended` | 同两棵 HIP 树，另需 `corpus/mqtbench` | 增加大规模、语料、通信及 `dist_golden_np1`、`dist_golden_np2` 等回归，适合交换层、窗口执行、误差边界或里程碑验收 |

- 普通多节点用例需要 `COMPQSIM_MULTINODE_HOSTS` 至少两个端点。整套 `multinode_acceptance` 由 `COMPQSIM_RUN_MULTINODE=1` 启用。缺条件时 [包装脚本](../../../../tests/mpi/run_multinode.sh) 返回 77，记为跳过。
- 若当前分支注册了 `dist_stage_prefetch_2node`，该专项在关闭契约检查时可用，使用 `COMPQSIM_MPI_HOSTS` 指定两个同构节点。它没有三档标签，需单独筛选，不能从 extended 的结果推断通过。
- `extended` 仅在 `COMPQSIM_RUN_ACCEPTANCE=1` 时额外启动 [20q 多卡验收](../../qsim-performance-benchmark/SKILL.md)。该步骤独立于 CTest，`-R` 不限制它。定向检查前核对环境开关。默认 `acceptance NOT_RUN` 可与 `ALL GREEN` 同时出现。
- 数量、时长和跳过情况以实际输出为准。profiling 需要单独配置，历史冻结基线与当前 [黄金包](../../../../tests/data/golden/README.md) 分开记录。

## 按语义挑选边界

| 模块 | 有区分能力的输入与输出 |
| --- | --- |
| 前端 | 零/最小 qubit 按契约接受或拒绝；越界、重复 control/target、未知门、非法参数；顺序不能被改变；Builder 重复 build |
| QASM 子集 | 与手写 Builder 同义电路；SWAP 语义、barrier、末端 readout；if/reset/中段测量等不支持项带行号拒绝，不能静默跳过 |
| 门/索引 | 最低/最高位、非相邻两位、control<target 和反向、计算基与复数非对称态；旋转角 0、±π/2、π 及非特殊角 |
| 分段/块布局 | 块内、跨块、边界两侧；空/单门 segment；同一电路不同合法划分；块列表换序后全局语义不变 |
| 工作集/写回 | 一次物化多门后写回、同一块重复物化、脏块再次读取、无关块保持原状、写回失败不能伪装为完整结果 |
| Result | 单振幅、零振幅、单概率、Z 串与标量 reference；非法索引按契约失败 |
| codec | Raw 恒等、无损 roundtrip、元数据一致、坏 tag/截断 payload/非法长度；有损多轮误差与完整链路 |
| 内存/HIP | 合法最小规模、kernel 覆盖范围和线程/块尾部、重复初始化/释放、设备不可用/非法 id、异步错误和回读同步 |
| 分布式 | rank 局部位与全局位、跨设备控制/目标互换、交换后重建、归约；支持集合内最小多 rank，较大卡数按需要 |

尺寸选择按实际块布局定义。例如固定 B=2^b 振幅后，测试 n<b、n=b、n=b+1（在支持范围内），以及作用位 b−1/b；检查地址在 B−1/B 两侧。B 尚无契约时不写死布局或虚构参数。尾块和非整除只在契约允许时测试，禁止构造不可能的状态空间。

## 定向复现

已配置 CPU Release 时可直接验证单个 Planner 用例：

```bash
cmake --build --preset cpu-release --target compqsim_tests
ctest --preset cpu-release -R '^planner rejects a gate the working set cannot hold$' --no-tests=error
```

单树定向检查只需相应构建。以下示例核对 premerge 的两棵 HIP 树，先确保两树已配置并构建。`[d4]` 是 Catch2 标签，以下 CTest 注册项运行包含 D4 的整个非语料 runtime 组。
仅运行 D4 时用 `ctest --preset hip-release --show-only=json-v1` 核对注册命令，保留 MPI 启动方式，给测试二进制传入 `'[d4]'`。

```bash
for preset in hip-release hip-debug; do
  ctest --preset "$preset" -N -L 'fast|premerge' -R '^hip_runtime_core$'
done
# 确认两树均命中、已取得项目共享锁且节点空闲后运行
bash scripts/run_tests.sh premerge -- -R '^hip_runtime_core$'
```

脚本打印的注册数只统计档位标签，尚未应用透传过滤器。核对实际运行结果。仅一棵树注册的用例直接指定对应 preset。
`RESOURCE_LOCK` 只协调同一次 CTest 调度，跨进程或跨节点仍须遵守项目资源规则。

## 新用例如何进入执行入口

- CPU Catch2 源文件加入 `compqsim_tests` 的 source list；`TEST_CASE` 给行为名称与可筛选 tag。标签是 Catch2 tag，不自动等于 CTest `LABELS`。
- HIP 专用代码放 `tests/hip`，由 `COMPQSIM_BUILD_HIP` 控制构建；加入明确的 `add_test` 或对应 Catch2 测试目标。CPU 主路径保持无 HIP 依赖。
- 新集成/分布式目标按现有构建习惯加入，不先建空目录或通用框架。所有文件写好后都要配置、构建、检查收集和运行。
- GPU 数、rank 数、精度、运行时间和超时是用例能力描述；如建立 CI，映射到真实 runner 并检查调度入口。目录中有文件不代表 CI 会执行。
- 可用 `ctest --preset <preset> --show-only=json-v1` 审查测试名称、命令和属性；`<preset>` 是待按当前环境替换的占位。
- 默认不添加自动重试、xfail 或 skip。必要隔离要记录原因、追踪项与恢复条件；要求的设备路径 SKIP 意味着验证缺口。

## CI 接线与覆盖审查（建立 CI 时）

CI 命令应与本地预设/测试入口一致；记录 commit、dirty diff、工具链与输入。核对 path filter、label、硬件 runner 和超时没有漏掉此次变动；尤其不能把 tests-only 改动全部过滤。

CPU/HIP 和 debug/release 使用独立 build 目录；依赖按当前固定 Catch2 版本，离线构建可用已有 `COMPQSIM_CATCH2_SOURCE`。缓存 key 至少反映工具链、preset 和相关构建/依赖配置；怀疑陈旧对象时在另一个构建目录确认，不清除他人正在使用的目录。

覆盖率用于发现未验证的逻辑分支，不自行设定全局百分比门槛，也不以行覆盖率证明相位、写回或跨卡正确。优先检查此次改动的正常/边界/错误分支和组件交接；设备覆盖与宿主覆盖分开。

失败需保留错误输入、原始输出和日志，数值诊断含首个差异；阶段失败后不执行依赖其成功的验收。定向筛选通过后按改动影响范围做回归，不每次盲跑全仓，也不只跑新用例。
