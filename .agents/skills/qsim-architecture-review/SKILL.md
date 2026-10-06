---
name: qsim-architecture-review
description: >
  评审 BMQSim 模拟器的整体设计、大改动方案与移植方案：模块依赖与分层、
  开关组合合理性、性能证据完整性、与参考模拟器（QuEST、qiskit-aer、nwqsim、
  qsim、cuda-quantum）的对照。用于合并前把关、移植方案评估、周期性架构审视。
---

# BMQSim 架构评审

评审对象：`../BMQSim` 的设计或改动（改动 diff、移植方案、新优化提案）。
产出 findings 列表，不做泛泛评价；每条 finding 必须附证据（文件:行 / 产物路径）。

## 流程

1. **建立基线认知**：读 qsim-backend-development 的
   [架构地图](../qsim-backend-development/references/architecture.md)、BMQSim README §9、
   docs/CHANGES_FROM_BASELINE.md 的改动表。
2. **收集改动事实**：diff 范围、新增开关与默认值、受影响的算法/规模、
   附带的性能证据（summary/对照/流水图）。没有证据的性能主张记为 finding 而不是结论。
3. **按清单评审**：[评审清单](references/review-checklist.md)，覆盖正确性、
   开关与组合、性能证据、可维护性、文档同步、平台方向六个维度。
4. **对照参考实现**（按需）：`../Ref/` 中 QuEST（状态向量/多精度）、qiskit-aer
   （并行与噪声）、nwqsim（NVQLA 类后端组织）、qsim（门分解与_amplitude）、
   cuda-quantum（后端抽象与 IR）。对照只回答"别人如何处理同类问题"，
   不要求 BMQSim 改成别人的架构。
5. **输出报告**：按严重级别排序（blocker / major / minor / note），
   每条含证据、影响、建议动作；末尾给出"可合并/需修改后合并/不可合并"结论。

## 边界

- 评审不替代测试：结论引用 qsim-test/qsim-benchmark 的产物编号，不重跑大套件
  （可抽查单用例）。
- 涉及 CUDA→DCU 移植方案时，平台可行性判断转 `dtk-compat`（API/库覆盖）与
  `cuda-adapt`（迁移路径），本 skill 负责集成与取舍。
