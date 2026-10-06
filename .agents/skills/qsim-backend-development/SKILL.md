---
name: qsim-backend-development
description: >
  开发 BMQSim 模拟器内核与执行流水线：修改 bmlqsim.cuh/utils.cuh 等源码、
  新增执行开关、扩展 compile.py/qasm_to_c.py 工程链、添加 profiling 插桩、
  以及向 HIP/DCU 移植后端。用于实现新优化、新平台后端或工程改造；
  大改动的方案评审先走 qsim-architecture-review。
---

# BMQSim 后端与执行流水线开发

代码库 `../BMQSim`。改动前先读[架构地图](references/architecture.md)与
docs/CHANGES_FROM_BASELINE.md（每项现有修改的原理、文件与开关对照表）。

## 改动流程

1. **定位改动层**（见架构地图）：内核/会话层 `bmlqsim.cuh`、数值辅助 `utils.cuh`、
   执行选项 `execution_options.hpp`、锁页池 `pinned_host_pool.hpp`、符号编码 `sign1bit.cuh`。
2. **按开关开发**：凡是可评价的性能改动都做成默认关闭的开关，
   走[新增开关流程](references/adding-a-switch.md)（CLI + 环境变量 + 预设 + 文档四处同步）。
3. **插桩**：新路径需要可观测时，沿用 profile 体系（NVTX 范围/事件，
   `--profiling-build off` 可裁剪），不要引入第二套计时。
4. **验证**：qsim-test 的回归流程（baseline/optimized 双预设）+ qsim-benchmark 对照；
   保持 `manifest.json` 指纹链有效——改动会改变 `source_sha256`，旧 resume 不复用是预期行为。
5. **文档同步**（强制）：更新 docs/CHANGES_FROM_BASELINE.md（逐项改动表 + 完整开关表）
   与 README §5.2 速查表；涉及预设时更新 benchmark_presets.json 的说明。

## 移植到 HIP/DCU

按阶段转交通用 Skill，不在项目 Skill 里复制平台知识：

1. 兼容性评估（CUDA API、数学库、OS 内核）→ `dtk-compat`；DTK 工具链环境 → `dtk-env-usage`。
2. 源码迁移（HIPIFY、header/API 替换、构建配方）→ `cuda-adapt`。
3. 无可运行 HIP 基线时先建基线 → `hygon-hip-baseline-generator`。
4. kernel 级优化 → `hygon-hip-kernel-optimizer`；多卡通信（RCCL，替代 NCCL 语义）→ `dtk-rccl`。

参考实现对照：`../Ref/`（QuEST、qiskit-aer、nwqsim、qsim、cuda-quantum）；
上游血缘：BMQSim 基于 SV-Sim（见其 README）。
