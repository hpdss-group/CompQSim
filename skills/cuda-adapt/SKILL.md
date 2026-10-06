---
name: cuda-adapt
description: 将 CUDA 源码迁移到 Hygon DCU 的实施指南，提供 HIPIFY、header/API 替换、构建与调试配方。目标支持能力由 dtk-compat 判断；已正确 kernel 的性能优化交给专门 optimizer。
metadata:
  keywords:
  - cuda-adapt
  - 海光
  - DCU
  - CUDA
  - HIP
  - 适配
  - 迁移
  - hipify
  - hipcc
  - DTK
---

# DTK CUDA程序适配指南

## 适用场景

FAE在客户CUDA代码迁移到海光DCU平台时的全流程支持：代码自动转换、手动API替换、编译调试、性能调优。

## 快速开始

### 环境初始化

```bash
# 加载DTK环境（路径以实际安装为准）
source "${DTK_ENV_SH:-/opt/dtk/env.sh}"

# 验证DCU驱动
hy-smi

# 验证DTK编译器
hipcc --version
```

### 基本验证

```bash
# 查看设备信息
hipInfo

# 编译运行Hello World
cat > test.cpp <<'CPP'
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k() { printf("DCU works!\n"); }
int main() {
  k<<<1,1>>>();
  if (hipGetLastError() != hipSuccess) return 1;
  return hipDeviceSynchronize() == hipSuccess ? 0 : 1;
}
CPP
hipcc test.cpp -o test
./test
```

## 核心适配概览

### 迁移流程

```
1. 代码分析 → 2. 自动转换(hipify) → 3. 手动修改 → 4. 编译测试 → 5. 性能优化
```

### 迁移工具

| 工具 | 说明 | 位置 |
|------|------|------|
| hipify-perl | Perl脚本批量转换 | 当前 DTK 的 bin/hipify-perl |
| 项目提供的 Python HIPIFY（如 PyTorch torch.utils.hipify） | Python转换+兼容检查 | python -m torch.utils.hipify.hipify_python --help |
| hipcc | HIP编译驱动 | 当前 DTK 的 bin/hipcc |

### API 与线程模型

本 Skill 负责源码、header/API 与构建的迁移配方；“目标是否支持”用 `dtk-compat` 的能力判断，按需直接读取共享 reference。

具体名称用 [共享 API 映射](../dtk-compat/references/api-mapping.md)。
CUDA driver/runtime、warp/wave、同步、布局和数值语义分别检查，HIPIFY 替换不是正确性证明。

## 典型工作流

### 场景一：单文件快速迁移

```bash
# hipify-perl转换单文件并查看统计
hipify-perl --print-stats app.cu > app.hip.cpp
hipcc -o app app.hip.cpp && ./app
```

### 场景二：工程或复杂 API

按 [详细用法](references/usage.md) 选择实际 HIPIFY、手动替换与构建方式。
保留原 reference 和测试；CUDA 库按目标 DTK API 改写并链接实际使用的库。

## 故障排查速查

| 症状 | 可能原因 | 排查命令 | 解决方案 |
|------|----------|----------|----------|
| hipcc找不到 | DTK环境未加载 | `which hipcc` | `source "${DTK_ENV_SH:-/opt/dtk/env.sh}"` |
| 编译报未定义引用 | 缺少HIP库链接 | `hipcc -v -o app app.cpp` | 添加`-lrocblas`等库链接 |
| 运行时设备不可见 | 驱动异常或设备未挂载 | `hy-smi` | 检查DCU驱动是否正常加载 |
| hipify后仍有编译错误 | 存在不支持API | `hipify-perl --print-stats file.cu` | 参见[troubleshooting](references/troubleshooting.md)手动替换 |
| 核函数执行结果异常 | GPU架构不匹配 | `hipInfo`查看架构 | `hipcc --offload-arch="$DCU_ARCH"`指定目标 |

## 延伸阅读

- [详细迁移用法](references/usage.md) — 源码替换示例、手动适配、编译选项与 CMake 集成
- [故障排查详细指南](references/troubleshooting.md) — 编译错误、运行时错误、不支持API的深入排查
- [环境自检脚本](scripts/check_env.sh) — DTK/DCU驱动环境一键自检

## 官方参考

- 官网: https://developer.hpccube.com
- 文档: https://developer.sourcefind.cn
- HIP编程指南: 《HIP C++编程指南》
- HIP最佳实践: 《HIP最佳实践手册》
- HIPIFY文档: https://hipify.llvm.org/
## 版本与目标边界

`DCU_ARCH` 必须由实际设备属性/已验证工具输出取得（保留完整 gfx 名称），再用当前 hipcc 支持的架构选项编译。
API 对照是迁移起点，CUDA driver API 与 runtime API 不应只按前缀一概映射。
Python HIPIFY CLI、CMake HIP target 和调试选项依安装版本，先看该工具 help/包配置；不保证存在通用 `hipify --check`。
`HIP_ENABLE_PRINTF` 等历史变量不是内存检测工具；内存错误用返回码、同步和支持的调试器核验。
已转换源码的正确性基线交给 [hygon-hip-baseline-generator](../hygon-hip-baseline-generator/SKILL.md)，
已正确 kernel 的性能优化交给 [hygon-hip-kernel-optimizer](../hygon-hip-kernel-optimizer/SKILL.md)。
