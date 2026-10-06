# 来源与迁移依据

调研日期：2026-10-06（Asia/Shanghai）。本 skill 是依据实际工程进行的原创规范汇总，未复制第三方测试实现。上游在线 `main` 是阅读时版本，之后可能变化；下列本地 Ref 仓库 SHA 是实际核对的固定版本，仓库当时无工作区改动。

## 从 LLM 工程 skill 借鉴什么

| 原始来源 | 采用的经验 | CompQSim 的适配 |
| --- | --- | --- |
| [Megatron mcore-testing](https://github.com/NVIDIA/Megatron-LM/blob/main/skills/mcore-testing/SKILL.md) | 单元与功能测试分别组织；实际 runner/recipe 决定执行；固定 golden 的精度与来源；保留每 rank 证据 | CTest/Catch2 的收集与注册；分段执行链路；独立 FP64 goldens |
| [vLLM kernel-microbenchmark](https://github.com/vllm-project/vllm/blob/main/.agents/skills/kernel-microbenchmark/SKILL.md) | 先正确性后计时；明确计时边界、环境与版本；多 rank 测量关键路径 | HIP events/实际端到端边界；单卡与分布式 A/B 回归 |
| [vLLM-Omni vllm-omni-test](https://github.com/vllm-project/vllm-omni/blob/main/.claude/skills/vllm-omni-test/SKILL.md) | 按成本/能力分层；选择最窄相关验证；复用 fixtures，核对硬件标记及真正 CI 接线 | 自定义 测试范围与资源分别描述，使用当前 CMake 目标；缺硬件明确未验证 |
| [SGLang write-sglang-test](https://github.com/sgl-project/sglang/blob/main/.claude/skills/write-sglang-test/SKILL.md) | 可观测行为断言，mock 仅限外部边界；最小必要硬件；注册与失败时资源清理 | 数值/状态/异常断言，真实 HIP 回读；任务专属资源清理 |
| [SGLang kl-consistency-test](https://github.com/sgl-project/sglang/blob/main/.claude/skills/kl-consistency-test/SKILL.md) | 不同执行路径的状态一致性独立于任务总体准确率；区分重放确定性与路径等价 | Raw 分段/不分段、cache 复用/重新物化，定位首个状态分歧 |

这是经验迁移，不把 LLM 的 KL 阈值、torchrun 8 卡、CUDA 专属工具、CI 标签、重试/skip 机制或模型 fixtures 设为 CompQSim 要求。上游例子本身也需判断是否适用。

## `/workspace/Ref` 实际测试

### QuEST

版本 `a61289550ab17a784739cde43094e0ec340dc648`。

- [tests/README.md](https://github.com/QuEST-Kit/QuEST/blob/a61289550ab17a784739cde43094e0ec340dc648/tests/README.md)：明确区分 test utilities、unit、integration、deprecated；utils 提供非优化 reference。
- [tests/unit/operations.cpp](https://github.com/QuEST-Kit/QuEST/blob/a61289550ab17a784739cde43094e0ec340dc648/tests/unit/operations.cpp)：显式固定/参数化矩阵，不同 qureg 部署与 reference 对照。
- [tests/utils/compare.cpp](https://github.com/QuEST-Kit/QuEST/blob/a61289550ab17a784739cde43094e0ec340dc648/tests/utils/compare.cpp)：绝对/相对容差和失败振幅定位。CompQSim 采用自己的明确混合误差式，不复制其 epsilon。

### Qiskit Aer

版本 `755381a015037c66af3e3d0cc54ff1a56dbe7ace`。

- [test/terra/backends/simulator_test_case.py](https://github.com/Qiskit/qiskit-aer/blob/755381a015037c66af3e3d0cc54ff1a56dbe7ace/test/terra/backends/simulator_test_case.py)：固定 seed，按实际 method/device 能力组织参数化。
- [test/terra/reference/ref_rotation.py](https://github.com/Qiskit/qiskit-aer/blob/755381a015037c66af3e3d0cc54ff1a56dbe7ace/test/terra/reference/ref_rotation.py)：旋转电路与参考 counts；特别提醒概率等价不等于振幅固定相位等价。
- [test/terra/backends/aer_simulator/test_fusion.py](https://github.com/Qiskit/qiskit-aer/blob/755381a015037c66af3e3d0cc54ff1a56dbe7ace/test/terra/backends/aer_simulator/test_fusion.py)：fusion 选项及实际触发 metadata 验证，启发分段/优化路径“结果+路径”双证据。

### qsim

版本 `a64daebe5c3ff5bec77edc3032436a0c3d601a6d`。

- [tests/simulator_basic_test.cc](https://github.com/quantumlib/qsim/blob/a64daebe5c3ff5bec77edc3032436a0c3d601a6d/tests/simulator_basic_test.cc) 与 [tests/simulator_cuda_test.cu](https://github.com/quantumlib/qsim/blob/a64daebe5c3ff5bec77edc3032436a0c3d601a6d/tests/simulator_cuda_test.cu)：CPU 与 CUDA 复用数学场景，包含控制门、dagger、global phase、expectation；CUDA 区分 float/double。
- [tests/fuser_testfixture.h](https://github.com/quantumlib/qsim/blob/a64daebe5c3ff5bec77edc3032436a0c3d601a6d/tests/fuser_testfixture.h)：验证门恰好一次、qubit 时间顺序和测量归属。迁移到 planner 时同样防漏门、重复门和非法重排，再查最终数值。

### CUDA-Q

版本 `06d2165c95b257ced99f1612a74f9edf56776166`。

- [unittests/nvqpp/integration/get_state_tester.cpp](https://github.com/NVIDIA/cuda-quantum/blob/06d2165c95b257ced99f1612a74f9edf56776166/unittests/nvqpp/integration/get_state_tester.cpp)：振幅索引/越界、bit order、overlap 与不同相位 Bell 态。
- [unittests/nvqpp/mpi/mpi_tester.cpp](https://github.com/NVIDIA/cuda-quantum/blob/06d2165c95b257ced99f1612a74f9edf56776166/unittests/nvqpp/mpi/mpi_tester.cpp)：有 reference 的 broadcast/reduce/gather/sendrecv 验证，精度分别给误差要求。
- [targettests/CMakeLists.txt](https://github.com/NVIDIA/cuda-quantum/blob/06d2165c95b257ced99f1612a74f9edf56776166/targettests/CMakeLists.txt)：限制并发并给 CTest 资源/超时以控制设备内存争用，不能直接套用它的 worker 数。

### NWQSim：需识别测试证据不足

版本 `1745dc4a226848773f710e89865fe5ee96485207`。

[svsim/test/unit_test_nvgpu_mpi.cu](https://github.com/qir-alliance/nwqsim/blob/1745dc4a226848773f710e89865fe5ee96485207/svsim/test/unit_test_nvgpu_mpi.cu) 提供 MPI、门序列和 real/imag 检查的代码线索，但已读的 `test_X()` 中 expected 数组与 `check_sv` 调用被注释，`pass` 一直为 true，`main` 返回 0。这份文件不能当成数值通过证据，也不能代表整个 NWQSim 的测试质量。

## CompQSim 的依据与建议边界

远程 HEAD `90b240b67606e4cd79a05af5d5ebe48c3727ff19`；工程骨架处于未提交工作区，实际内容以读取的 `CMakeLists.txt`、`CMakePresets.json`、`CMakeUserPresets.json`、`scripts/run_checks.sh`、`scripts/check_deps.sh`、`tests/unit/*.cpp`、`tests/hip/hip_smoke_test.cpp` 和 ADR 0003 为依据。

实际执行了现有 CPU release 收集及测试：12 个用例通过，其中包含 Builder、Options、公开未实现异常及两个电路记录示例。另核对 CPU release 配置/构建、依赖守卫及单用例筛选，并运行现有 dtk-hip-release 构建中的 hip_smoke（1/1 通过）；没有重新构建完整 HIP 或跑 debug 全套。未因此宣称量子门、codec 或分布式数值已通过，也未执行 Ref 仓库的全套测试。

独立数学参考、相位策略、混合误差式、Raw 链路验收与有损多轮误差预算是面向 CompQSim 的设计建议。执行车道、建议尺寸、FP64 初始容差和 warmup/样本起点须按实际任务校准，不是从任一上游搬来的已批准硬门槛。

## 本轮工程审核的补充（2026-10-06）

本轮重新核对当前 Builder/Catch2 测试与 CMake 入口，发现旧 ADR 路径已不存在、示例已移到 `examples/cpp`；阶段结论应从当前开发/验收材料核实。已将入口中的旧快照移除，保留本文件作为历史依据。

新增单元/集成/E2E 的范围定义和独立资源维度；Catch2 断言、生成器及 fixture 经验核对了官方 [assertions](https://catch2-temp.readthedocs.io/en/latest/assertions.html)、[generators](https://catch2-temp.readthedocs.io/en/latest/generators.html)、[fixtures](https://catch2-temp.readthedocs.io/en/latest/test-fixtures.html)。CTest 收集/筛选与失败语义参见官方 [ctest](https://cmake.org/cmake/help/latest/manual/ctest.1.html)，实际能力以容器安装版本和运行结果为准。

单元用例准入、边界成对选择、契约内失败恢复、测试夹具隔离、针对性错误变体、改动影响范围与 CI 漏测审查是本轮凝练的工程建议，不表示已实现上述未来模块或已部署 CI。
