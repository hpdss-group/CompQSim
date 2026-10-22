# CompQSim

A compression-centric quantum circuit simulator（以压缩态为中心的量子电路模拟器）

量子态持久保存为编码块（raw 或有损压缩），稠密振幅仅在设备侧工作集内临时物化，跨 rank 与跨节点只传输编码载荷。执行引擎为一卡一 rank 的 SPMD 分布式架构，运行于海光 DCU（HIP）集群。

## 快速开始

环境要求与依赖获取（DTK 26.04 / OpenMPI ≥ 5 / CMake ≥ 3.25 / hipSZp）见[开发指南](docs/development.md)。

```bash
# 按开发指南的模板创建本地 CMakeUserPresets.json，然后：
scripts/run_tests.sh fast     # 档位入口:fast/premerge/extended

# 模拟一个电路（一卡一 rank；单进程直跑 = singleton）
mpirun --allow-run-as-root -np 8 compqsim_cli --qasm circuit.qasm --simulate \
    --codec hipszp --rel-error-bound 1e-6     # 逐块相对误差界(rel 模式)
#   或 --codec hipszp --abs-error-bound 1e-6  # 每实分量绝对误差界
```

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

- [开发目标](docs/goals.md) —— 愿景与四个核心优化方向
- [架构](docs/architecture.md) —— 执行流水线、模块职责、依赖方向、错误模型
- [开发指南](docs/development.md) —— 构建配置、测试分层、语料与基线、多节点运行、工程约定
