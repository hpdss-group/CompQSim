# BMQSim 环境与预检清单

权威来源：BMQSim README §2（安装与环境配置）、§10（常见问题）。本清单是执行侧速查，冲突时以 README 为准。

## 必要条件

| 项 | 要求 |
|---|---|
| GPU | 两张可见 NVIDIA CUDA GPU，程序使用逻辑设备 0、1 |
| CUDA | `CUDA_HOME` 指向含 `bin/nvcc` 的工具链根；cuFile/GDS 头文件与库可见 |
| nvCOMP | `NVCOMP_ROOT` 指向安装根，需含 `include/nvcomp/native/bitcomp.h` 与 `lib/libnvcomp.so`（或 `libnvcomp_bitcomp.so`，存在时优先） |
| C++ | 支持 C++14 与 OpenMP（`CXX` 可指定） |
| Python | 3.10+，构建/运行管理仅用标准库 |
| NVTX | `nvtx3/nvToolsExt.h`，默认编译采集需要；`--profiling-build off` 可绕开 |
| Nsight Systems | 仅 `--profile full` 需要 `nsys`（PATH 或 `--nsys`） |
| 文件系统 | SSD 溢出目录需支持 `O_DIRECT` 与 cuFile I/O |

已验证工具链组合：CUDA 12.8.93、GCC 11.4、nvCOMP 4.2.0.11。

## 快速命令

```bash
export CUDA_HOME=/path/to/cuda && export PATH="$CUDA_HOME/bin:$PATH"
export NVCOMP_ROOT=/path/to/nvcomp-install
export CUDA_VISIBLE_DEVICES=0,1   # 分配给本任务的两张卡

python3 compile.py --check --check-gpus          # 构建依赖 + 两卡可见性
python3 run_benchmark.py --check-only --preset optimized --profile off \
  --algorithms ghz --min-qubits 24 --max-qubits 24 --output-dir results/preflight
```

无 GPU 的编译节点做链接检查：`python3 compile.py --check --arch sm_120`（架构换成实际运行卡的）。

## 内存下限（固定符号数组，仅 n34 实部+虚部）

| 符号格式 | n34 符号数组合计 |
|---|---|
| byte | 32 GiB |
| 2bit | 8 GiB |
| 1bit | 4 GiB |

此外还有数值缓冲、GPU 缓冲与采集开销；预检查仅核对固定符号空间下限。

## 常见预检失败 → 处理

| 现象 | 处理 |
|---|---|
| 找不到 `nvcc` | 检查 `CUDA_HOME/bin/nvcc` 或 PATH |
| `nvCOMP is not configured` | 设置 `NVCOMP_ROOT` 或传 `--nvcomp` |
| 缺 Bitcomp 头/API | 用 `compile.py --check` 核对 SDK 接口 |
| 缺 `cufile.h`/`libcufile.so` | 为所选 CUDA 安装 cuFile/GDS 开发组件 |
| GPU 不足两张 | 检查设备分配与 `CUDA_VISIBLE_DEVICES` |
| 架构不受 nvcc 支持 | 换 `--arch` 或换工具链 |
| `cuFile driver failed to open` | 检查 GDS 驱动、权限与运行配置 |
| 主机内存不足 | 先跑较小用例；检查符号格式与数值池上限 |
