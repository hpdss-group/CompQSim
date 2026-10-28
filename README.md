# CompQSim

A compression-centric quantum circuit simulator（以压缩态为中心的量子电路模拟器）

量子态持久保存为编码块（raw 或有损压缩），稠密振幅仅在设备侧工作集内临时物化，跨 rank 与跨节点只传输编码载荷。执行引擎为一卡一 rank 的 SPMD 分布式架构，运行于海光 DCU（HIP）集群。

生产状态、门系数与门运算采用 FP32 AoS（每个复振幅 8 字节），质量归约和公开查询结果采用 FP64。可选编码为 `raw`、`hipsz`、`pfpl`、`pfpl_raw`、`pfpl_xor`、`pcodec`；默认是 `pfpl_raw`，使用 basic H 控制，目标 `0.999`。SoA 后续单独适配与验收。

## 快速开始

环境要求、固定版本的 hipPFPL/hipSZ 依赖与构建配置见[开发指南](docs/development.md)。完整默认配置需要同时启用 HIP、MPI 与 hipPFPL。

```bash
# 按开发指南的模板创建本地 CMakeUserPresets.json，然后：
scripts/run_tests.sh fast     # 档位入口:fast/premerge/extended

# 默认 pfpl_raw + basic H=.999；单进程直跑 = singleton
build/dtk-hip-release/compqsim_cli --qasm circuit.qasm --simulate

# 一卡一 rank，使用逐分量 ABS
mpirun --allow-run-as-root -np 2 build/dtk-hip-release/compqsim_cli \
    --qasm circuit.qasm --simulate --codec hipsz \
    --error-control abs --abs-error-bound 1e-6
```

C++ API 示例见 `examples/cpp/`；CLI 全部选项见 `compqsim_cli --help`。

五种有损编码均支持 `abs`、`rms`、`fidelity`。RMS 按实际规划阶段验收，basic H 使用压缩误差证书；该证书不包含 FP32 门运算舍入，最终对独立 FP64 参考的 H 需要另行测量。接入范围、回退行为和实测证据见[FP32 与 hipPFPL 接入说明](docs/integration/fp32-hippfpl.md)。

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
- [FP32 与 hipPFPL 接入](docs/integration/fp32-hippfpl.md) —— 六种编码、三种误差控制、固定依赖与验收边界
