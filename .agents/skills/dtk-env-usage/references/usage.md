# DTK 开发环境使用手册

原资料以 DTK 26.04 为范围，功能随发行包/设备变化，不是所有版本保证。非交互会话加载实际环境：`source "${DTK_ENV_SH:-/opt/dtk/env.sh}"`；有的安装使用 set_env.sh，需指定真实路径。

## DTK简介

DTK（DCU Toolkit）是DCU硬件平台开发工具包。开发人员可以在DCU上开发、优化和部署应用。

DTK 资料列出的开发接口（是否随当前包安装、支持设备范围应核对）：
- HIP编程接口
- CUDA兼容接口
- OpenCL编程接口
- OpenMP
- OpenACC

DTK包含：
- 编译器 (hipcc)
- 性能分析工具 (hipprof)
- 调试工具 (hipgdb)
- 运行时系统
- 图计算引擎
- 高速通讯模组

---

## HIP编程与编译

### HIP编程模型

HIP是一种异构并行编程模型，对C/C++语言进行扩展。

**主机端(Host)**：在CPU上运行的代码
- 使用HIP Runtime API控制设备端
- 负责存储控制、双端数据传输、核函数加载

**设备端(Device)**：在加速器上运行的代码
- 核函数(Kernel)使用`<<<...>>>`语法启动
- 创建数千线程以SIMT方式执行

### HIP编译器

编译过程：
```bash
# 编译源文件
hipcc -c -o object.o src1.cpp -I${INCLUDE_PATH}

# 链接生成可执行文件
hipcc -o exec object.o -L${LIBRARY_PATH} -l${LIBRARY_NAME}

# 编译动态库
hipcc -fPIC -shared ${GPU_OBJS} -o ${LIB_NAME}
```

### HIP VMFault

VMFault是常见问题，通常由以下原因导致：
- 数组地址错误
- 数组偏移错误
- 空指针
- 计算错误

在支持相应诊断功能的 DTK/驱动版本中，可能输出：
- 崩溃进程信息
- 核函数信息
- 核函数参数信息
- 进程设备地址

### __launch_bounds__设置

某些编译配置的 kernel launch bounds 为 256，超过可能告警；这不是所有 DCU 的硬件最大 block 线程数。使用设备属性、实际编译元数据和当前编译器说明核对：
```
Launch params (512, 512, 1) are larger than launch bounds (256)
```

设置方法：
```cpp
// 在核函数中设置
__global__ __launch_bounds__(512) void kernel() {
    // ...
}
```

或使用当前编译器明确支持的编译参数（先查 `hipcc --help`）：
```bash
hipcc --gpu-max-threads-per-block 512 -o test test.cpp
```

---

## DTK工具链

### hipprof - 性能分析工具

采集步骤与工具选择用 [dcu-profiler-report](../../dcu-profiler-report/SKILL.md)，不另维护一套重复命令。

### hipgdb - 调试工具

用于调试HIP程序和核函数。

```bash
# 调试程序
hipgdb ./your_program

# 设置断点
break kernel_name
```

---

## HIP编程样例

### 0_Simple - 基础示例
| 示例 | 说明 |
|------|------|
| 2dshfl | 二维线程束shfl函数 |
| assembly_to_executable | 生成汇编代码 |
| cmake_hip_add_executable | CMake构建 |
| dynamic_shared | 动态共享内存 |
| gpu_arch | 获取DCU架构 |
| hipEvent | 事件性能测试 |
| inline_asm | 内联GCN汇编 |
| matrixTranspose | 矩阵转置 |
| module_api | Module API用法 |
| Occupancy | 占用率计算 |
| peer2peer | P2P内存访问 |
| profiler | 性能分析 |
| shared_memory | 共享内存优化 |
| shfl | threadLane shfl操作 |
| streams | 多流编程 |
| texture_driver | Texture API |
| unroll | #pragma unroll |

### 1_Utilities - 实用工具
```bash
# 带宽测试
./hipBusBandwidth --help

# 查询DCU参数
./hipInfo（另有 rocminfo：列出 HSA agent 与 gfx，验证设备可见性更常用）
```

### 2_Advanced - 高级特性
```bash
# hipGraph测试
make
./graph
./graph_large
```

---

## 环境变量

### 运行时环境变量

以下是原资料变量索引；名称、取值和效果须按当前安装组件确认，未确认时保持默认值。

| 变量 | 说明 | 用法 |
|------|------|------|
| `HIP_VISIBLE_DEVICES` | 指定使用的DCU设备 | `HIP_VISIBLE_DEVICES=0,1` |
| `HIP_LOG_LEVEL` | 原资料日志变量，名称/级别依 runtime 版本核验 | 不确认时不设置 |
| `HIP_MODULE_MASK` | 模块掩码 | 用于控制告警输出 |

### BLAS环境变量 (rocBLAS)

| 变量 | 说明 |
|------|------|
| `ROCBLAS_LAYER` | 日志位掩码，按安装库文档核对 |
| `ROCBLAS_ATOMICS_MODE` | 原资料变量，待目标核验；atomics mode 优先查库实际 API，不保证此环境开关存在 |
| `TENSILE_DB` | Kernel选择信息 |

### FFT环境变量 (rocFFT)

| 变量 | 说明 |
|------|------|
| `ROCFFT_LAYER`（上游 rocFFT 已改为 `rocfft_setup_logging()` 回调 API，此变量在 DTK 上是否仍有效待核验） | 日志级别 |
| `ROCFFT_RTC_CACHE_PATH` | Kernel缓存路径 |

### SOLVER环境变量 (rocSOLVER)

| 变量 | 说明 |
|------|------|
| `ROCSOLVER_LAYER` | 日志级别 |
| `ROCSOLVER_LEVELS` | 函数调用栈深度 |

### MIOpen环境变量

| 变量 | 说明 |
|------|------|
| `MIOPEN_LOG_LEVEL` | 日志级别(0-7) |
| `MIOPEN_ENABLE_LOGGING_CMD` | 输出计算参数 |
| `MIOPEN_FIND_MODE` | Find模式选择 |

---

## 故障排查

### 编译问题

**问题：找不到hipcc**
```bash
# 检查DTK环境
which hipcc
echo $DTK_PATH
```

**问题：链接错误**
```bash
# 检查库路径
hipcc -v -o program program.cpp -L"${DTK_PATH}/lib"  # HIP runtime 由 hipcc 配置，具体数学库另行链接
```

### 运行时问题

**问题：设备ID不存在**
```bash
# 检查可见设备
HIP_VISIBLE_DEVICES=0,1 ./program

# 查看设备信息
hipInfo
```

---

## 官方参考

- 官网: https://developer.hpccube.com
- 文档: https://developer.sourcefind.cn
- HIP编程指南: 《HIP C++编程指南》
- 最佳实践: 《HIP最佳实践手册》
性能证据整理可调用 [dcu-profiler-report](../../dcu-profiler-report/SKILL.md)；历史环境变量以安装组件版本文档为准，不把 AMD ROCm 新功能视为 Hygon 支持证明。
