---
name: dcu-profiler-report
description: 为 Hygon DCU HIP/Triton 算子采集和解读性能证据，按目标支持选择 XProf/XCompute 或 hipprof/DTK 工具，定位热点与瓶颈并形成一项具体优化建议。用于收益停滞、回退、耗时原因不明及基线与候选对比。
metadata:
  type: flow
---

# DCU profiling 证据与诊断

为 HIP/Triton kernel、compiled extension 或工程 benchmark 整理可复现证据，输出 digest 和一项具体下一步修改。
用于收益停滞、回退、原因不明或需要解释性能变化的场景；正确性失败先修正确性。

## 输入与工具选择

调用方提供 workload/shape/dtype、baseline/candidate、真实构建产物、正确性结果和证据目录。
从 [性能分析入口](../hygon-hip-kernel-optimizer/references/dcu_metrics_guide.md) 选择实际目标支持的工具，
再读该工具指南。XProf/XCompute、hipprof 和 AMD rocprof* 的参数、格式与指标定义不能互换；AMD 支持不代表 Hygon 支持。
已有同源码/输入/环境的有效采集可以复用；按问题升级 PMC/SQTT/ISA，不要求所有任务采全套。

## 工作流

1. 记录当前设备状态、完整 gfx、驱动/DTK/runtime/工具版本和加载代码对象；选空闲卡并固定可见设备。
2. 使用固定输入、预热、重复次数与显式同步，先取得未开启 profiler 的真实 benchmark；比较 baseline/candidate 时保持口径一致。
3. 先找 API/kernel/copy 热点；解释不充分时采目标支持的 counters/时间线/资源和实际 ISA。
4. 解释有效内存带宽时，引用同环境读/写/copy 校准或用 [校准脚本](scripts/measure-device-bandwidth.sh) 测量；其结果不是硬件峰值认证。
5. 按 [指标解释](references/metrics.md) 连接“观察→机制假设→下一项修改”，并比较基准与候选的预期指标变化。
6. 用 [报告模板](references/report-template.md) 写 digest。保留相应原始产物、命令/返回码和不确定项；自动解析/ISA grep 不能代替语义诊断。
7. 将 digest 路径交回调用方，后续修改仍须通过其正确性与性能晋级规则。

## 产物与缺口

默认 `.dcu-profile/profile-artifacts/<version>/`，也可使用调用方目录。
至少保留 device-status、未采集 benchmark、所选工具的原件和 digest；深入采集时另留 PMC/SQTT/ISA/code-object/resource 证据。
对照报告引用 parent/baseline 路径，选定设备保持一致。
工具或权限缺失时保存准确失败和待采命令，诊断标为未完成，不能把静态推测写成采集结论。

## 按需资源

- [采集、同步、校准和 helper 示例](references/examples.md)。
- [时间、内存、LDS、compute、资源、dispatch 与 ISA 指标](references/metrics.md)。
- [digest 模板](references/report-template.md)。
- [文本 digest helper](scripts/dcu_profile_digest.py) 仅生成初步草稿。

与 [HIP optimizer](../hygon-hip-kernel-optimizer/SKILL.md)、[Triton optimizer](../hygon-triton-kernel-optimizer/SKILL.md) 配合使用。
项目特定的 ledger/reviewer/百分比门禁由调用方决定，不强加给整套通用使用。
