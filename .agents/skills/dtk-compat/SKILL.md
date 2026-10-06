---
name: dtk-compat
description: 海光DTK兼容性指南，用于评估应用迁移方案。提供操作系统内核兼容性、CUDA API兼容性、数学库兼容性等参考。
metadata:
  keywords:
  - dtk-compat
  - 海光
  - DTK
  - 兼容性
  - CUDA API
  - 迁移
  - 开发
---

# DTK 兼容性评估

评估应用、操作系统、驱动/runtime、设备架构与数学库是否可迁移到目标 Hygon DTK。
CUDA API 名称映射与 binary/ABI 兼容是不同检查，不能从映射表推断无修改运行。

## 评估流程

1. 明确目标 DTK/驱动、OS/内核、完整 gfx、应用构建版本及依赖库。
2. 按当前发行资料核对支持范围；[历史兼容性清单](references/compatibility.md) 只作为查找线索。
3. 区分源码 API 迁移、链接库/ABI、设备代码目标与运行时行为；对不确定 API 做最小编译、链接和运行核验。
4. 按 [API 能力判断](references/api-mapping.md#能力判断) 输出“直接支持 / 替代 / 不支持 / 需验证”，注明目标版本、设备、证据和限制。
5. 仅需判断支持能力时，使用本 Skill 的资料完成评估；需要修改源码/构建时再交给 `cuda-adapt`。

## 按需资料

- [OS/内核历史清单](references/compatibility.md#操作系统和内核兼容性列表)。
- CUDA→HIP 的 [共享 API 映射](references/api-mapping.md)：名称候选与能力判断，独立于迁移配方。
- [数学库历史清单](references/compatibility.md#数学库兼容性)：dtype、shape、API 版本仍须实际确认。
- [版本与运行问题](references/compatibility.md#故障排查)。

原资料范围是 DTK 26.04，不是当前全部发行的支持保证。
CUDA cubin/NVIDIA 驱动接口与库不能直接当作 DCU 原生 binary；zero-padding 改变 FFT 问题，不能作为等价兼容证明。
需要迁移实施时用 [cuda-adapt](../cuda-adapt/SKILL.md)，环境使用用 [dtk-env-usage](../dtk-env-usage/SKILL.md)。
