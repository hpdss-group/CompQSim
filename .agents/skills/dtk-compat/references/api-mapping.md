# CUDA/HIP API 候选映射（共享 reference）

由 `dtk-compat` 和 `cuda-adapt` 直接按需读取，不需要加载另一 Skill 的完整入口或迁移手册。
本表保留两个上游手册合并后的名称候选，属于能力调查索引，不是 Hygon DTK 支持认证。
原兼容性手册以 DTK 26.04 为资料范围；LLVM/AMD HIP 存在某个名称，也不证明目标 Hygon DTK 实现它。

## 能力判断

先记录目标 DTK/驱动/runtime/库版本、完整 gfx、源 API 和使用语义。
按目标发行文档、安装头文件与库、最小编译/链接/运行证据逐项判定：

| 结论 | 所需证据及含义 |
|---|---|
| 直接支持 | 目标 HIP 对应接口已确认可用，当前用法的参数、返回值及运行语义已核验；仍需源码名称/构建迁移，不表示 CUDA binary 可原样运行 |
| 替代 | 目标没有等价直接接口，但已确认其他接口或组合实现能满足所需语义；说明差异、限制和验证结果 |
| 不支持 | 目标发行文档明确不支持，或已定位目标版本/设备缺少所需能力且无适用替代；不能仅由一次编译失败得出 |
| 需验证 | 只有名称映射、上游历史表或其他平台资料，缺少当前目标的支持证据；列出待验证项 |

不要给本表所有 API 预填统一“支持”状态；未取得当前目标证据时使用“需验证”。
评估输出至少包含 `CUDA API / HIP 候选或替代 / 结论 / 目标版本与设备 / 证据 / 限制与下一步`。
重点区分 runtime 与 driver API、IPC/peer 的设备与进程条件、异步/stream/event 语义、
memory flags/managed memory 行为，以及被弃用的 launch/texture 接口。
下面保留历史候选名称；按类别定位相关行，无需加载全部迁移配方。

## 完整API对照表

### 头文件

| CUDA头文件 | HIP头文件 |
|------------|-----------|
| cuda.h | hip/hip_runtime.h |
| cuda_runtime.h | hip/hip_runtime.h |
| cuda_runtime_api.h | hip/hip_runtime_api.h |
| device_functions.h | hip/device_functions.h |
| texture_fetch_functions.h | hip/texture_fetch_functions.h |
| vector_functions.h | hip/vector_functions.h |

### 设备管理API

| CUDA API | HIP API | 说明 |
|----------|---------|------|
| cudaChooseDevice | hipChooseDevice | 选择设备 |
| cudaDeviceGetAttribute | hipDeviceGetAttribute | 获取设备属性 |
| cudaDeviceGetByPCIBusId | hipDeviceGetByPCIBusId | 通过PCIe ID获取设备 |
| cudaDeviceGetCacheConfig | hipDeviceGetCacheConfig | 获取缓存配置 |
| cudaDeviceGetLimit | hipDeviceGetLimit | 获取限制 |
| cudaDeviceGetPCIBusId | hipDeviceGetPCIBusId | 获取PCIe ID |
| cudaDeviceGetSharedMemConfig | hipDeviceGetSharedMemConfig | 获取共享内存配置 |
| cudaDeviceGetStreamPriorityRange | hipDeviceGetStreamPriorityRange | 获取流优先级范围 |
| cudaDeviceReset | hipDeviceReset | 重置设备 |
| cudaDeviceSetCacheConfig | hipDeviceSetCacheConfig | 设置缓存配置 |
| cudaDeviceSetLimit | hipDeviceSetLimit | 设置限制 |
| cudaDeviceSynchronize | hipDeviceSynchronize | 设备同步 |
| cudaGetDevice | hipGetDevice | 获取当前设备 |
| cudaGetDeviceCount | hipGetDeviceCount | 获取设备数量 |
| cudaGetDeviceProperties | hipGetDeviceProperties | 获取设备属性 |
| cudaSetDevice | hipSetDevice | 设置当前设备 |
| cudaSetDeviceFlags | hipSetDeviceFlags | 设置设备标志 |

### 内存管理API

| CUDA API | HIP API |
|----------|---------|
| cudaFree | hipFree |
| cudaFreeArray | hipFreeArray |
| cudaFreeHost | hipHostFree |
| cudaGetSymbolAddress | hipGetSymbolAddress |
| cudaGetSymbolSize | hipGetSymbolSize |
| cudaHostAlloc | hipHostMalloc |
| cudaHostGetDevicePointer | hipHostGetDevicePointer |
| cudaHostGetFlags | hipHostGetFlags |
| cudaHostRegister | hipHostRegister |
| cudaHostUnregister | hipHostUnregister |
| cudaMalloc | hipMalloc |
| cudaMalloc3D | hipMalloc3D |
| cudaMalloc3DArray | hipMalloc3DArray |
| cudaMallocArray | hipMallocArray |
| cudaMallocHost | hipHostMalloc |
| cudaMallocManaged | hipMallocManaged |
| cudaMallocPitch | hipMallocPitch |
| cudaMemGetInfo | hipMemGetInfo |
| cudaMemcpy | hipMemcpy |
| cudaMemcpy2D | hipMemcpy2D |
| cudaMemcpy2DAsync | hipMemcpy2DAsync |
| cudaMemcpy2DToArray | hipMemcpy2DToArray |
| cudaMemcpy3D | hipMemcpy3D |
| cudaMemcpy3DAsync | hipMemcpy3DAsync |
| cudaMemcpyAsync | hipMemcpyAsync |
| cudaMemcpyFromArray | hipMemcpyFromArray |
| cudaMemcpyFromSymbol | hipMemcpyFromSymbol |
| cudaMemcpyFromSymbolAsync | hipMemcpyFromSymbolAsync |
| cudaMemcpyPeer | hipMemcpyPeer |
| cudaMemcpyPeerAsync | hipMemcpyPeerAsync |
| cudaMemcpyToArray | hipMemcpyToArray |
| cudaMemcpyToSymbol | hipMemcpyToSymbol |
| cudaMemcpyToSymbolAsync | hipMemcpyToSymbolAsync |
| cudaMemset | hipMemset |
| cudaMemset2D | hipMemset2D |
| cudaMemset2DAsync | hipMemset2DAsync |
| cudaMemset3D | hipMemset3D |
| cudaMemset3DAsync | hipMemset3DAsync |
| cudaMemsetAsync | hipMemsetAsync |

### 流和事件API

| CUDA API | HIP API |
|----------|---------|
| cudaStreamAddCallback | hipStreamAddCallback |
| cudaStreamCreate | hipStreamCreate |
| cudaStreamCreateWithFlags | hipStreamCreateWithFlags |
| cudaStreamCreateWithPriority | hipStreamCreateWithPriority |
| cudaStreamDestroy | hipStreamDestroy |
| cudaStreamGetFlags | hipStreamGetFlags |
| cudaStreamGetPriority | hipStreamGetPriority |
| cudaStreamQuery | hipStreamQuery |
| cudaStreamSynchronize | hipStreamSynchronize |
| cudaStreamWaitEvent | hipStreamWaitEvent |

### 错误处理API

| CUDA API | HIP API |
|----------|---------|
| cudaGetErrorName | hipGetErrorName |
| cudaGetErrorString | hipGetErrorString |
| cudaGetLastError | hipGetLastError |
| cudaPeekAtLastError | hipPeekAtLastError |

### 核函数相关

| CUDA | HIP | 说明 |
|------|-----|------|
| __global__ | __global__ | 设备端核函数 |
| __device__ | __device__ | 设备端函数 |
| __host__ | __host__ | 主机端函数 |
| __device__ __host__ | __device__ __host__ | 设备+主机 |
| __shared__ | __shared__ | 共享内存 |
| __constant__ | __constant__ | 常量内存 |
| __threadfence() | __threadfence() | 内存顺序/fence，不代替线程 barrier |
| __threadfence_block() | __threadfence_block() | 块内内存顺序/fence，不代替线程 barrier |
| __syncthreads() | __syncthreads() | 块内同步 |
| __launch_bounds__ | __launch_bounds__ | 启动限制 |

#### 内置变量

| CUDA | HIP |
|------|-----|
| threadIdx | threadIdx |
| blockIdx | blockIdx |
| blockDim | blockDim |
| gridDim | gridDim |

### 内存拷贝方向

| CUDA | HIP |
|------|-----|
| cudaMemcpyHostToHost | hipMemcpyHostToHost |
| cudaMemcpyHostToDevice | hipMemcpyHostToDevice |
| cudaMemcpyDeviceToHost | hipMemcpyDeviceToHost |
| cudaMemcpyDeviceToDevice | hipMemcpyDeviceToDevice |
| cudaMemcpyDefault | hipMemcpyDefault |

### 数学函数

| CUDA数学函数 | HIP数学函数 |
|--------------|-------------|
| __sinf | __sinf |
| __cosf | __cosf |
| __tanf | __tanf |
| __expf | __expf |
| __logf | __logf |
| __powf | __powf |
| rsqrtf | rsqrtf |
| rsqrt | rsqrt |

### Warp/Wave 内置函数（迁移高危项）

CUDA warp 为 32 线程；DCU wave 依目标模式可为 64（或其它宽度）。以下名称映射仅是候选，
**warp/wave 宽度差异、掩码语义和 `*_sync` 变体的参与线程集合必须逐目标核对**，不能只做前缀替换：

| CUDA | HIP 候选 | 备注 |
|------|----------|------|
| `__shfl_sync` / `__shfl` | `__shfl` / `__shfl_xor` 等（HIP 无全量 `_sync` 家族） | HIP 以 `__shfl_*` 系列与 width 参数表达；活跃掩码语义不同，需检查目标头文件 |
| `__shfl_down_sync` / `__shfl_up_sync` | `__shfl_down` / `__shfl_up` | 掩码参数与 delta 方向核对 |
| `__shfl_xor_sync` | `__shfl_xor` | 同上 |
| `__ballot_sync` / `__ballot` | `__ballot` | 返回位宽取决于 wave 宽度 |
| `__any_sync` / `__all_sync` | `__any` / `__all` | HIP 同名宏/函数；掩码语义差异同上 |
| `__syncwarp()` | `__syncwarp()`（如目标提供） | wave 宽度非 32 时语义不同，需目标核验 |
| `warpSize` | `warpSize`（HIP 同名） | 运行时值以目标为准，不要硬编码 32 |
| `__activemask()` | 无直接等价（目标依可用性） | 需按目标头文件重写 |

### Driver API（cu\*）说明

本表不逐条列 driver API。`cuda.h`（driver 头）与 `hip/hip_runtime.h` 的映射**不能按前缀机械替换**：
常用入口的候选关系是 `cuInit → hipInit`、`cuDeviceGet → hipDeviceGet`、`cuCtxCreate → hipCtxCreate`、
`cuMemAlloc → hipMalloc` 系列、`cuModuleLoad → hipModuleLoad`、`cuLaunchKernel → hipModuleLaunchKernel`，
但 driver/runtime 混用、句柄类型（`CUdevice*` vs `int`）与错误码集合均需按目标头文件核对。
含大量 driver API 的工程优先评估 hipify 工具的转换统计，再逐条人工确认。

### 其他历史 API 映射

| CUDA API | HIP 候选 API | 说明 |
|---|---|---|
| cudaDeviceSetSharedMemConfig | hipDeviceSetSharedMemConfig | 历史映射，待目标核验 |
| cudaIpcCloseMemHandle | hipIpcCloseMemHandle | 历史映射，待目标核验 |
| cudaIpcGetMemHandle | hipIpcGetMemHandle | 历史映射，待目标核验 |
| cudaIpcOpenMemHandle | hipIpcOpenMemHandle | 历史映射，待目标核验 |
| cudaEventCreate | hipEventCreate | 历史映射，待目标核验 |
| cudaEventCreateWithFlags | hipEventCreateWithFlags | 历史映射，待目标核验 |
| cudaEventDestroy | hipEventDestroy | 历史映射，待目标核验 |
| cudaEventElapsedTime | hipEventElapsedTime | 历史映射，待目标核验 |
| cudaEventQuery | hipEventQuery | 历史映射，待目标核验 |
| cudaEventRecord | hipEventRecord | 历史映射，待目标核验 |
| cudaEventSynchronize | hipEventSynchronize | 历史映射，待目标核验 |
| cudaFuncGetAttributes | hipFuncGetAttributes | 历史映射，待目标核验 |
| cudaFuncSetCacheConfig | hipFuncSetCacheConfig | 历史映射，待目标核验 |
| cudaLaunchKernel | hipLaunchKernel | 历史映射，待目标核验 |
| cudaConfigureCall | hipConfigureCall | 历史映射，待目标核验 |
| cudaLaunch | hipLaunchByPtr | DTK 自带 hipify 规则；CUDA 10.1 起已移除该旧 API，老代码含此符号不能假定自动转换 |
| cudaSetupArgument | hipSetupArgument | 历史映射，待目标核验 |
| cudaDeviceCanAccessPeer | hipDeviceCanAccessPeer | 历史映射，待目标核验 |
| cudaDeviceDisablePeerAccess | hipDeviceDisablePeerAccess | 历史映射，待目标核验 |
| cudaDeviceEnablePeerAccess | hipDeviceEnablePeerAccess | 历史映射，待目标核验 |
| cudaDriverGetVersion | hipDriverGetVersion | 历史映射，待目标核验 |
| cudaRuntimeGetVersion | hipRuntimeGetVersion | 历史映射，待目标核验 |
| cudaPointerGetAttributes | hipPointerGetAttributes | 历史映射，待目标核验 |
| cudaProfilerStart | hipProfilerStart | 历史映射，待目标核验 |
| cudaProfilerStop | hipProfilerStop | 历史映射，待目标核验 |


## 头文件核对来源

[HIP 上游迁移指南](https://rocm.docs.amd.com/projects/HIP/en/docs-6.1.0/how-to/hip_porting_guide.html)
区分 `hip_runtime.h` 与 `hip_runtime_api.h`；kernel 定义/启动需完整 runtime 头文件。
上游资料用于名称与语言层的对照，目标 Hygon DTK 的声明和行为仍以安装头文件与探针为准。
