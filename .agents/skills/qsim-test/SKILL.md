---
name: qsim-test
description: 为 CompQSim 的缺陷修复和行为变更选择、编写、执行或诊断 CPU、HIP 与 MPI/RCCL 测试，核对实际覆盖和数值证据。
---

# CompQSim 测试

从本次改动可能破坏的行为选择最小充分验证。复用 CMake、CTest 和 Catch2 v3。
按需查阅 [当前测试覆盖](../../../tests/COVERAGE.md) 和 [开发指南](../../../docs/development.md) 的当前分支部分。
以实际检出目录和构建环境为准。下表按受影响的行为选用，单个改动无需遍历整行。远程工具仅在需要且可用时使用。

## 选择验证范围

| 变更 | 重点验证 |
| --- | --- |
| 构建、公开头、依赖 | CPU 独立构建、`compqsim_public_headers`、`deps_guard`，影响 HIP 时补设备构建 |
| Builder、QASM、配置 | 正常、非法及边界输入，检查门顺序、参数、barrier 和末尾 readout |
| Planner、位映射 | CPU 检查计划覆盖、依赖顺序、容量与所选电路的一致性，执行语义变化时用小电路跨块、跨划分对独立参考 |
| HIP 门、物化、写回 | `hip_executor_kernel`、`hip_runtime_core`，检查非对称输入、相位、布局边界和写回后重读 |
| 原生压缩、预算、包格式 | 控制器和格式单测、`hip_codec_operators`、`compression_matrix_np1`、`compression_matrix_np2`，按影响补多轮电路和黄金包回归 |
| 内存、生命周期 | 准入边界、租约释放、重复运行、失败清理和 Host 降级，分别检查宿主净化器与设备路径 |
| MPI/RCCL、分布式结果 | `rccl_exchange_np*`、`dist_exec_np*`，检查持有者变化、集体调用顺序、超时与各 rank 失败传播 |
| 性能优化 | 先验证语义和优化路径命中，再按 [性能技能](../qsim-performance-benchmark/SKILL.md) 做同条件 A/B |

- 写或审核用例时参考 [测试设计](references/test-design.md)。明确哪种错误实现会使断言失败。修复尽量先复现，保留失败输入。
- 涉及门、查询或 codec 时读 [数值验收](references/quantum-correctness.md)。独立参考不得复用候选算法。禁止为通过测试而修改 oracle、golden、输入规模或容差。
- 涉及设备生命周期、分布式或失败归因时读 [证据与诊断](references/evidence-and-performance.md)。追溯设计依据时再读 [历史来源](references/sources-and-adaptation.md)。

## 执行和交付

按 [构建、筛选与注册](references/coverage-and-execution.md) 确认预设和实际用例。优先定向复现，再按影响面扩展到
`bash scripts/run_tests.sh fast`、`premerge` 或 `extended`。运行 GPU 前按项目要求取得共享锁并核对节点空闲。
纯文档修改核对相关链接和示例。脚本改动验证实际分支和错误路径。

运行测试时报告实际命令、执行和跳过数量、结果及缺口。区分 `PASS`、`FAIL`、`SKIP`、`BLOCKED`、`NOT_RUN`。
零收集、全跳过和仅编译成功均不能证明行为通过。设备不可用时继续 CPU 验证，列出待跑命令。
保留首次失败及复测记录。正式验收补充源码身份（含相关未提交差异）、构建、环境、退出码、日志与数值指标。
