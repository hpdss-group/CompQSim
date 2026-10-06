---
name: dtk-env-usage
description: 海光DTK开发环境使用指南，用于HIP程序开发和编译。包含DTK工具链、HIP编程样例、环境变量配置。
metadata:
  keywords:
  - dtk-env-usage
  - 海光
  - DTK
  - HIP
  - 开发环境
  - 编译器
  - 开发
  - 部署
---

# DTK 开发环境使用

用于已有 DTK 安装中的 HIP 编译、运行、调试和环境变量核查。
整套共用同一实际 DTK 环境；不同 Skill 不应反复假设或切换安装版本。

## 环境与目标

```bash
# DTK_ENV_SH 指向实际安装脚本；有的安装使用 set_env.sh
source "${DTK_ENV_SH:-/opt/dtk/env.sh}"
command -v hipcc
hipcc --version
hy-smi
```

记录 DTK 安装路径、编译器/runtime 版本、设备完整 gfx 和可见设备映射。
编译器号不等于 DTK 包版本；本机已有有效环境时，先用它，不根据导入失败直接重装。
`hy-smi` 属驱动包 hyhal（如 /opt/hyhal/bin），不在 DTK 内；"hy-smi 找不到" 先检查 hyhal 环境是否加载。

## 按问题读取

| 任务 | 资料 |
|---|---|
| HIP 编译/链接、VMFault、launch bounds | [开发手册](references/usage.md#hip编程与编译) |
| hipgdb、工具和随 DTK 提供的样例 | [工具链](references/usage.md#dtk工具链)、[样例索引](references/usage.md#hip编程样例) |
| HIP/数学库运行配置 | [环境变量](references/usage.md#环境变量) |
| 程序加载或运行失败 | [故障排查](references/usage.md#故障排查) |

手册保留原资料范围，API、编译参数和变量以当前安装支持为准。
`hipInfo`、样例 binary 和调试器属于外部 DTK 包，不是随 Skill 附带的脚本。

## 整套分工

- CUDA 源码迁移用 [cuda-adapt](../cuda-adapt/SKILL.md)。
- OS/ABI/API 支持评估用 [dtk-compat](../dtk-compat/SKILL.md)。
- 性能采集与诊断用 [dcu-profiler-report](../dcu-profiler-report/SKILL.md)，不在本入口重复 profiler 命令。
