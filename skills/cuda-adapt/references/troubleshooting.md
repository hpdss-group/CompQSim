# DTK CUDA程序适配故障排查详细指南

## 编译错误排查

### hipcc找不到

**症状：** 执行hipcc命令时提示"command not found"

**排查步骤：**
```bash
# 检查hipcc是否在PATH中
which hipcc

# 检查DTK安装路径
ls /opt/dtk/

# 加载DTK环境
source "${DTK_ENV_SH:-/opt/dtk/env.sh}"

# 再次验证
which hipcc
hipcc --version
```

**常见原因及解决方案：**

| 原因 | 解决方案 |
|------|----------|
| DTK未安装 | 取得与目标设备/OS匹配的厂商 DTK 包，按其安装说明处理 |
| 环境未加载 | `source "${DTK_ENV_SH:-/opt/dtk/env.sh}"` |
| PATH配置错误 | 手动添加：加载实际 DTK 环境脚本，核对当前 hipcc 路径 |
| 多版本冲突 | 确认使用正确版本路径 |

---

### 编译报未定义引用

**症状：** 编译时出现"undefined reference to hipXXX"或"undefined reference to rocXXX"

**排查步骤：**
```bash
# 详细编译输出
hipcc -v -o program program.cpp

# 查看预处理输出
hipcc -E program.cpp > preprocessed.cpp

# 检查include路径
hipcc -v

# 查看已安装的HIP库
ls "${DTK_PATH:-/opt/dtk}/lib/"
```

**常见原因及解决方案：**

| 原因 | 解决方案 |
|------|----------|
| 缺少HIP库链接 | 由 hipcc 配置 HIP runtime，另链接实际用到的数学库（如 -lrocblas） |
| 库路径不正确 | 添加与当前头文件匹配的实际 DTK 库目录 |
| 头文件版本不匹配 | 确认头文件与库版本一致 |
| CMake未找到HIP | 核对当前 CMake HIP language/toolchain 与安装包配置；旧 FindHIP 流程和现代 HIP language 配方分别处理 |

---

### 编译报语法错误

**症状：** hipify转换后编译报语法错误

**排查步骤：**
```bash
# 检查转换后的代码
hipify-perl --print-stats cuda_file.cu

# 查看不兼容的API
hipify-perl --print-stats cuda_file.cu > hip_file.cpp  # 再人工检查并编译验证

# 手动检查转换后的文件
diff cuda_file.cu hip_file.cpp
```

**常见原因及解决方案：**

| 原因 | 解决方案 |
|------|----------|
| CUDA特有语法未转换 | 手动替换CUDA特有宏和类型 |
| 头文件未替换 | 按共享映射与实际头文件逐项替换，不按前缀机械拼接文件名 |
| 纹理内存语法差异 | 将texture<>改为hipTextureObject_t模式 |

---

## 运行时错误排查

### 设备不可见

**症状：** 运行时提示"no HIP devices"或设备数量为0

**排查步骤：**
```bash
# 检查DCU驱动状态
hy-smi

# 查看内核模块
lsmod | grep hy

# 查看设备节点
ls /dev/dcu*

# 查看设备信息
hipInfo
```

**常见原因及解决方案：**

| 原因 | 解决方案 |
|------|----------|
| DCU驱动未安装 | 安装DCU驱动RPM包 |
| 驱动未加载 | 按已安装驱动文档确认模块名称并处理 |
| 设备权限不足 | 依据实际设备节点和部署用户组修复访问权限 |
| PCIe链路异常 | 检查PCIe插槽和链路状态 |

---

### 核函数执行结果异常

**症状：** 核函数运行但输出结果不正确

**排查步骤：**
```bash
# 查看GPU架构信息
hipInfo

# 指定正确的GPU架构编译
hipcc --offload-arch="$DCU_ARCH" -o program program.cpp

# 在代码中检查 launch 错误和同步返回码，再与独立 reference 比较
# hipGetLastError() / hipDeviceSynchronize()，错误文本用 hipGetErrorString()
./program
```

**常见原因及解决方案：**

| 原因 | 解决方案 |
|------|----------|
| GPU架构不匹配 | 使用`--offload-arch`指定正确架构 |
| 数据类型精度差异 | 检查float/double精度，DCU可能行为不同 |
| 数据竞争或越界 | 核对访问范围、输出覆盖及同步；bank 冲突属于性能问题，不能用 padding 代替正确性排查 |
| warp调度差异 | 验证线程同步逻辑 |

---

### 内存相关错误

**症状：** 运行时出现段错误或内存分配失败

**排查步骤：**
```bash
# 查看可用显存
hipInfo

# 查看设备内存信息
hy-smi

# 检查分配/释放返回码、生命周期和长期显存变化；使用目标支持的调试工具
# printf 开关不是泄漏或越界检测工具
./program
```

**常见原因及解决方案：**

| 原因 | 解决方案 |
|------|----------|
| 显存不足 | 先查占用和分配生命周期；缩小规模或分批需符合原任务契约，不能冒充原用例已通过 |
| Pinned内存分配失败 | 检查 hipHostMalloc 返回码、主机内存与部署限制，并按实际需求选择 flags；Portable 不是通用修复 |
| 内存越界访问 | 添加边界检查 |
| 内存未释放 | 确保每个hipMalloc都有对应的hipFree |

---

## 不支持的API排查

### 识别不支持API

```bash
# 使用hipify检查不兼容API
hipify-perl --print-stats cuda_file.cu > hip_file.cpp  # 再人工检查并编译验证

# 查看详细转换报告
hipify-perl --print-stats myfile.cu

# 对比转换前后差异
hipify-perl myfile.cu > myfile.hip.cpp
diff myfile.cu myfile.hip.cpp
```

### CUDA 库/API 迁移候选

| CUDA 库/API | 目标候选 |
|------------------|----------|
| cuBLAS | 核对 hipBLAS/rocBLAS 的具体接口、参数和 dtype |
| cuDNN | MIOpen 或框架实现候选，不保证全 API 等价覆盖 |
| cuSPARSE | 核对 hipSPARSE/rocSPARSE 的具体接口与格式 |
| cuFFT | 核对 hipFFT/rocFFT 的具体接口、长度和精度 |
| cuRAND | 核对 hipRAND/rocRAND，随机序列不保证与 CUDA 相同 |
| cudaTextureReference | 使用hipTextureObject_t |
| cudaBindTexture | 使用hipCreateTextureObject |
| warp shuffle函数 | 使用__shfl_down等HIP版本 |

候选库安装和接口支持由 [dtk-compat](../../dtk-compat/SKILL.md) 判断；
迁移时保留所需语义、正确性与精度验证。NPP 不保证存在通用 hipNPP，需另选 Hygon 可用实现。
上表不把库名当作单个 API，也不作“所有 CUDA 函数不支持/全部有等价替代”的结论。

---

## 环境变量速查

原资料变量仅供查找：按当前 DTK/runtime 支持核验后再设置，不照搬其他 ROCm 版本默认值。

> 完整环境变量说明以 [dtk-env-usage 环境变量章节](../../dtk-env-usage/references/usage.md#环境变量) 为准，此处只保留迁移排查常用项；ROCm 1.x/2.x 时代的遗留变量（HSA_ENABLE_SDMA、GPU_MAX_* 等）已移除。

| 环境变量 | 说明 | 示例 |
|----------|------|------|
| HIP_VISIBLE_DEVICES | 限制可见设备 | `export HIP_VISIBLE_DEVICES=0,1` |
| HIP_ENABLE_PRINTF | 原资料 printf 开关，支持条件待目标核验；不检测内存错误 | 不确认时不设置 |

---

## 调试技巧

### 编译阶段调试

```bash
# 查看预处理结果
hipcc -E program.cpp > preprocessed.cpp

# 查看详细编译过程
hipcc -v -o program program.cpp

# 仅编译不链接
hipcc -c program.cpp

# 生成调试信息
hipcc -g -O0 -o program_debug program.cpp
```

### 运行阶段调试

```bash
# 单设备调试
export HIP_VISIBLE_DEVICES=0
./program

# 设备端 printf 仅作定位线索，按当前编译器/runtime 支持使用
./program

# 错误回调
# 在代码中使用：
# hipError_t err = hipGetLastError();
# if (err != hipSuccess) printf("Error: %s\n", hipGetErrorString(err));
```

### 性能调试

性能采集与工具选择交给 [dcu-profiler-report](../../dcu-profiler-report/SKILL.md)。
不因 AMD ROCm 提供 rocprof 就假定当前 Hygon DTK 可采集；使用已确认支持的工具与参数。
