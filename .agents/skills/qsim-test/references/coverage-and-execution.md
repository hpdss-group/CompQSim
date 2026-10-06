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

## 执行车道与频率

以下是建立 CI 时的建议，当前不假设已有 CI 工作流或 runner。先复用现有目标，需要时才添加 label/资源配置。

| 车道 | 包含什么 | 何时运行 |
| --- | --- | --- |
| 快速 CPU | 工程检查、受影响单元、廉价小规模 reference | 开发反馈和提交检查；接口/核心语义变动增加相邻回归 |
| 受影响链路/设备 | 小规模真实集成与 E2E、HIP 组件和必要跨卡用例 | 改动触及该路径时；对应 runner 可用时作为合入验证 |
| 扩展/长期 | 多 seed、深电路、大布局、更多 rank、资源循环、性能样本 | 定时或按任务运行；不挤入每个单元测试 |

简单叶子改动从定向单元和相邻契约开始；公共接口、位映射、codec、调度或构建变动扩大至真实受影响链路。只修改文档时校验格式/示例，不重复所有硬件测试。

短反馈不允许跳过直接受影响路径。大矩阵按代表性和已知故障选择；先全覆盖小规模关键语义，再组合高风险维度，不机械执行完整笛卡尔积。设备缺失时报告未验证与补跑命令，不把 CI 计划写成已执行。

## 按语义挑选边界

| 模块 | 有区分能力的输入与输出 |
| --- | --- |
| 前端 | 零/最小 qubit 按契约接受或拒绝；越界、重复 control/target、未知门、非法参数；顺序不能被改变；Builder 重复 build |
| QASM 子集（接入时） | 与手写 Builder 同义电路；SWAP 分解、barrier、末端 readout；if/reset/中段测量等不支持项带行号拒绝，不能静默跳过 |
| 门/索引 | 最低/最高位、非相邻两位、control<target 和反向、计算基与复数非对称态；旋转角 0、±π/2、π 及非特殊角 |
| 分段/块布局 | 块内、跨块、边界两侧；空/单门 segment；同一电路不同合法划分；块列表换序后全局语义不变 |
| 工作集/写回 | 一次物化多门后写回、同一块重复物化、脏块再次读取、无关块保持原状、写回失败不能伪装为完整结果 |
| Result | 单振幅、零振幅、单概率/区间/边缘概率、Z 串与标量 reference；非法区间/索引按契约失败 |
| codec | Raw 恒等、无损 roundtrip、元数据一致、坏 tag/截断 payload/非法长度；有损多轮误差与完整链路 |
| 内存/HIP | 合法最小规模、kernel 覆盖范围和线程/块尾部、重复初始化/释放、设备不可用/非法 id、异步错误和回读同步 |
| 分布式 | rank 局部位与全局位、跨设备控制/目标互换、交换后重建、归约；支持集合内最小多 rank，较大卡数按需要 |

尺寸选择按实际块布局定义。例如固定 B=2^b 振幅后，测试 n<b、n=b、n=b+1（在支持范围内），以及作用位 b−1/b；检查地址在 B−1/B 两侧。B 尚无契约时不写死布局或虚构参数。尾块和非整除只在契约允许时测试，禁止构造不可能的状态空间。

## 当前可执行入口

在容器的 `/workspace/CompQSim`，先核对现有文件。现有预设和工具已检查，不创建机器路径相同的替代配置：

```bash
cmake --list-presets=configure
cmake --list-presets=build
cmake --list-presets=test
bash scripts/check_deps.sh

cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release -N
ctest --preset cpu-release --output-on-failure --no-tests=error

# 只运行已有的明确用例；随后按改动范围运行相关集成集合
ctest --preset cpu-release -R '^builder rejects cnot with equal control and target$' \
  --output-on-failure --no-tests=error

# 相关改动的现有完整 CPU 工程检查：debug ASan/UBSan + release
bash scripts/run_checks.sh cpu
```

`run_checks.sh` 目前没有传 `--no-tests=error`，也不检查过滤后覆盖；调用它不能代替新增用例的收集核对。只有出现实际风险或任务要求时再修改该工具。

```bash
# 新的非交互 HIP 会话先初始化 DTK；执行前核对设备可用和空闲状况
source /opt/dtk/env.sh
cmake --list-presets=configure
# 仓库当前 CMakeUserPresets.json 提供 dtk-hip-debug/release
cmake --preset dtk-hip-release
cmake --build --preset dtk-hip-release
ctest --preset dtk-hip-release -N
ctest --preset dtk-hip-release -R '^hip_smoke$' \
  --output-on-failure --no-tests=error
# HIP 相关改动的现有 debug/release 工程检查
bash scripts/run_checks.sh hip
```

HIP 工具链来自本地 `CMakeUserPresets.json` 和当前开发文档，当前采用 CMake 原生 HIP 与 DTK 底层 Clang。不要直接复制上游 nvcc/cuStateVec/CUPTI/nvidia-smi 命令到 Hygon。

测试/构建并行度按内存与设备资源决定。没有 CTest 设备锁定机制时，同一张卡的测试默认串行；`ctest -j` 不会自动分配 GPU。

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
