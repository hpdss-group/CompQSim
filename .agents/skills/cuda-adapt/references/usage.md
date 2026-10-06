# DTK CUDA程序适配详细用法

## 迁移方法

### 方法一：使用hipify-perl

```bash
# 转换单个文件
hipify-perl cuda_file.cu > hip_file.cpp

# 转换整个项目
for file in $(find . -name "*.cu"); do
    hipify-perl "$file" > "${file%.cu}.hip.cpp"
done

# 查看转换报告（DTK 的 hipify-perl 统计输出走 stderr，转换后源码走 stdout）
hipify-perl --print-stats cuda_file.cu 2> hipify_stats.txt

# 仅统计转换情况，不输出转换后的源码（按当前 help 支持）
hipify-perl --examine cuda_file.cu
```

### 方法二：项目提供的 Python HIPIFY

例如 PyTorch 环境可先执行 `python -m torch.utils.hipify.hipify_python --help`，
再按该版本实际参数指定输入/输出目录。项目工具与 hipify-perl 是不同实现，不混用 CLI。

### 方法三：手动迁移

详见下方"手动适配详解"章节。

---

## API 替换示例

名称候选及能力判断直接查 [共享 API 映射](../../dtk-compat/references/api-mapping.md)。
本节负责具体源码替换；仅凭 HIPIFY 或名称相似不能认定兼容。

### 头文件

替换方法：
```cpp
// CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

// HIP
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
```

---

### 设备管理API

示例：
```cpp
// CUDA
int deviceCount;
cudaGetDeviceCount(&deviceCount);
cudaSetDevice(0);
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);

// HIP
int deviceCount;
hipGetDeviceCount(&deviceCount);
hipSetDevice(0);
hipDeviceProp_t prop;
hipGetDeviceProperties(&prop, 0);
```

---

### 内存管理API

示例：
```cpp
// CUDA - 内存分配
float* d_data;
cudaMalloc(&d_data, size * sizeof(float));
cudaMemcpy(d_data, h_data, size * sizeof(float), cudaMemcpyHostToDevice);
cudaFree(d_data);

// HIP - 内存分配
float* d_data;
hipMalloc(&d_data, size * sizeof(float));
hipMemcpy(d_data, h_data, size * sizeof(float), hipMemcpyHostToDevice);
hipFree(d_data);
```

---

### 流和事件API

示例：
```cpp
// 创建流
hipStream_t stream;
hipStreamCreate(&stream);

// 异步执行
hipMemcpyAsync(d_data, h_data, size, hipMemcpyHostToDevice, stream);
hipLaunchKernelGGL(kernel, dim3(grid), dim3(block), 0, stream, d_out);
hipStreamSynchronize(stream);
hipStreamDestroy(stream);
```

---

### 错误处理API

示例：
```cpp
// CUDA
cudaError_t err = cudaMalloc(&ptr, size);
if (err != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(err));
}

// HIP
hipError_t err = hipMalloc(&ptr, size);
if (err != hipSuccess) {
    printf("HIP error: %s\n", hipGetErrorString(err));
}
```

---

### 核函数相关

示例：
```cpp
// CUDA核函数
__global__ void kernel(float* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    data[idx] *= 2.0f;
}
kernel<<<grid, block>>>(d_data);

// HIP核函数 (使用hipLaunchKernelGGL)
hipLaunchKernelGGL(kernel, dim3(grid), dim3(block), 0, 0, d_data);

// 或者使用 HIP kernel 语法
kernel<<<grid, block>>>(d_data);  // DTK也支持
```

---

### 数学函数

数学函数按共享候选表定位，并核对当前目标的精度、特殊值与编译选项语义；不要仅凭相似名称改前缀。

---

## 手动适配详解

头文件、内存与核函数使用上面的替换样例；共享/常量声明查共享 API 映射。
逐项核对语义和线程模型，避免重复进行一轮机械前缀替换。

### 纹理内存

```cpp
// CUDA
texture<float, 2, cudaReadModeElementType> tex;
cudaBindTexture(NULL, tex, devPtr, &desc, size);

// HIP
// HIP使用texture对象
hipTextureObject_t tex;
hipResourceDesc resDesc = {0};   // 注意：HIP 无 _t 后缀形式，写 hipResourceDesc_t 会编译失败
hipTextureDesc texDesc = {0};    // 同上，hipTextureDesc_t 不存在
// ... 配置
hipCreateTextureObject(&tex, &resDesc, &texDesc);
```

---

## 编译

### 使用hipcc编译

```bash
# 编译已转换的 HIP 代码（hipcc 不自动迁移任意 CUDA API）
hipcc -o program program.cpp

# 指定GPU架构
hipcc -o program program.cpp --offload-arch="$DCU_ARCH"

# 编译优化
hipcc -O3 -o program program.cpp

# 生成调试信息
hipcc -g -O0 -o program program.cpp

# 链接库
hipcc -o program program.cpp -lrocblas -lrocsolver

# 静态链接
# 全静态链接仅在对应 DTK runtime/依赖明确支持时使用

# 编译成动态库
hipcc -fPIC -shared -o libprogram.so program.cpp
```

### CMake集成

```cmake
# 使用支持 HIP language 的 CMake 与当前 DTK toolchain 配置
cmake_minimum_required(VERSION 3.21)
project(MyProject LANGUAGES CXX HIP)
set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)
add_executable(myapp main.cpp)
# 具体数学库使用当前发行包导出的 target；不要假定 HIP::hip 总是存在
```

### 编译选项

| 选项 | 说明 |
|------|------|
| -O0, -O1, -O2, -O3 | 优化级别 |
| -g | 调试信息 |
| 设备调试参数 | 按实际 DTK hipcc/hipgdb 说明选择，不照搬 nvcc -G |
| --gpu-max-threads-per-block | 某些工具链提供的默认 launch bound 参数，先核对 hipcc --help；不等于设备硬件上限 |
| --offload-arch | GPU架构 |
| -fPIC | 位置无关代码 |
| -shared | 编译动态库 |
| -static | 仅在当前 runtime/依赖支持全静态链接时使用 |

---

## 性能优化交接

先验证迁移后的语义；需要生成正确性 baseline 用
[hygon-hip-baseline-generator](../../hygon-hip-baseline-generator/SKILL.md)，
已正确 kernel 的性能工作用
[hygon-hip-kernel-optimizer](../../hygon-hip-kernel-optimizer/SKILL.md)。
不再在迁移文档另维护合并访问、LDS、occupancy 和多流的通用优化教程。
