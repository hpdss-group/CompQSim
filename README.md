# CompQSim

A compression-centric quantum circuit simulator（以压缩态为中心的量子电路模拟器）

量子态持久保存为编码块（raw 或有损压缩），稠密振幅仅在设备侧工作集内临时物化，跨 rank 与跨节点只传输编码载荷。执行引擎为一卡一 rank 的 SPMD 分布式架构，运行于海光 DCU（HIP）集群。

## 快速开始

构建与依赖见[开发指南](docs/development.md)。当前编解码器为 `native`，默认配置为 `triangle-aos`，误差预算为 `0.001`，对应目标 `H = 0.999`。

```bash
scripts/run_tests.sh fast

# 单卡、28 比特、16 比特块、有损压缩
source benchmark/circuit/configs/stage-gain-native.env
build/hip-release/compqsim_cli --qasm circuit_28q.qasm --simulate \
    --fidelity-profile rss-aos --fidelity-budget 0.001 --block-qubits 16

# 双卡、每卡一 rank、精确存储
mpirun --allow-run-as-root -np 2 build/hip-release/compqsim_cli \
    --qasm circuit_28q.qasm --simulate --fidelity-budget 0
```

原生有损压缩的启用范围见[压缩配置](docs/fidelity-profiles.md)。

C++ API 示例见 `examples/cpp/`；CLI 全部选项见 `compqsim_cli --help`。

## 目录结构

```
include/compqsim/   公开 C++ 接口（MPI-free）
src/                内部模块（core / frontend / planner / state / compression /
                    communication / runtime / backend）
apps/               CLI 入口
examples/           C++ API 与 QASM 示例
tests/              单元 / MPI / dist / 语料测试与冻结基线数据
benchmark/          性能基准
scripts/            构建检查与测试脚本
utils/              工具
docs/               开发目标、架构与开发指南
```

## 文档

- [压缩配置](docs/fidelity-profiles.md) —— 策略、布局、预算与限制
- [开发目标](docs/goals.md) —— 愿景与四个核心优化方向
- [架构](docs/architecture.md) —— 执行流水线、模块职责、依赖方向、错误模型
- [开发指南](docs/development.md) —— 构建配置、测试分层、语料与基线、多节点运行、工程约定
