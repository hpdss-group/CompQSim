# CompQSim

以编码态为中心的量子电路模拟器，运行于海光 DCU（HIP），一卡一 MPI rank。持久状态保存为编码块；设备工作集仅在执行门时物化，跨 rank 传输编码载荷。

活跃有损配置只有 triangle-aos、triangle-soa、rss-aos、rss-soa，默认 triangle-aos。四种策略/布局可选 --codec pfpl_raw、pfpl_xor 或 pcodec（默认pfpl_raw），共用 H 预算；--abs-budget 默认 0.001，对应 H 目标 0.999。其他旧算法、固定 ABS、裸 RMS 和研究开关不再提供。

生产状态、门系数与门运算为 FP32；质量归约和公开查询结果为 FP64。SoA 配置直接使用 SoA 工作集和门内核，不在压缩边界拆分 AoS。Raw/Zero 仅用于精确存储、失败回退和内部参考测试。

## 运行

依赖固定提交、构建和测试见[开发指南](docs/development.md)。

```bash
build/hip-release/compqsim_cli --qasm circuit.qasm --simulate \
    --fidelity-profile triangle-soa --abs-budget 0.001

mpirun --allow-run-as-root -np 2 build/hip-release/compqsim_cli \
    --qasm circuit.qasm --simulate --fidelity-profile rss-aos
```

四版的策略、边界和归档恢复见[配置说明](docs/fidelity-profiles.md)。累加模型与 RSS 模型的保证不同；RSS 全量实测通过 H 不构成任意电路的确定性保证，FP32 门舍入也不计入压缩误差证书。

## 工程

- include/compqsim：公开 C++ 接口，保持 MPI/HIP-free。
- src：planner、编码状态、压缩控制、通信、运行时与 HIP 后端。
- tests：CPU、真实设备和 MPI 契约测试；benchmark：基准与独立参考。
- [架构](docs/architecture.md)、[测试覆盖](tests/COVERAGE.md)、[开发目标](docs/goals.md)。

电路分组、分片和执行计划沿用原方案。

三后端集成只完成 CPU 验收和 HIP 编译链接；GPU roundtrip、H 与性能尚未验收。此前全量队列按用户要求已停，不会因本次重构恢复。
