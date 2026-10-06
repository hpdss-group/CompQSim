# 分诊表：现象 → 检查 → 处理

权威来源：BMQSim README §10；状态字段语义见 run_benchmark.py。先查日志再动手。

## 构建阶段

| 现象 | 检查 | 处理 |
|---|---|---|
| `compiling_failed` | 输出目录 `build/<case>.log` | 按日志修编译错误；依赖问题见下行 |
| 找不到 `nvcc` | `CUDA_HOME/bin/nvcc`、PATH | 设置 `CUDA_HOME` 并把 `bin` 加入 PATH |
| `nvCOMP is not configured` | `NVCOMP_ROOT` | 设置之，或传 `--nvcomp`；目录需含 `include/nvcomp/native/bitcomp.h` 与 `lib/libnvcomp.so` |
| 缺 Bitcomp 头/API | `python3 compile.py --check` | 换完整 SDK；`lib/libnvcomp_bitcomp.so` 存在时会被优先使用 |
| 缺 `cufile.h`/`libcufile.so` | 所选 CUDA 的 include/lib | 安装 cuFile/GDS 开发组件 |
| 缺 NVTX 头文件 | `nvtx3/nvToolsExt.h` | 安装 NVTX 开发头；无需采集用 `--profiling-build off --profile off` |
| 架构不受支持 | `--arch` / `CUDA_ARCH` | 指定实际 GPU 架构，或换支持该卡的工具链 |
| 动态库加载失败（运行期） | `ldd` 可执行文件 | 依赖位置变化后重编译；运行节点补系统库 |
| `translating_failed` | `build/<case>.log` 前半段 | QASM 文件问题或转换器异常；确认输入是支持的电路子集 |

## 运行阶段

| 现象 | 检查 | 处理 |
|---|---|---|
| GPU 不足两张 | `CUDA_VISIBLE_DEVICES` | 重新选卡；程序固定用逻辑设备 0、1 |
| `cuFile driver failed to open` | GDS 驱动、权限、配置 | 修 cuFile 运行环境；SSD 源文件系统须支持 `O_DIRECT` |
| 主机内存不足 | 符号格式、池上限 | 先跑小用例；n34 byte/2bit/1bit 符号数组分别需 32/8/4 GiB，池上限只管数值池 |
| `run_failed`（崩溃） | 用例 `.txt` 日志、`returncode` | 看崩溃前最后的阶段；用开关二分缩小到具体优化 |
| `failed`（退出码 0 但未通过） | 日志是否输出模拟时间 | 输出缺失通常是提前退出或日志格式被改动 |
| 结果数值可疑 | 用例是否含测量/reset/经典反馈 | 这些语义未完整实现，换用受支持的电路验证 |

## 采集与恢复

| 现象 | 检查 | 处理 |
|---|---|---|
| `profile_incomplete` | capture 内 `coverage.json`、`run.log`、`export.log` | 按其中的错误修（常见：nsys 缺失、导出失败）；修复后重跑该用例 |
| 找不到 `nsys` | PATH / `--nsys` | 加入 PATH 或显式传路径 |
| `--resume` 不复用 | `manifest.json` vs 旧轮 | 参数、源码、依赖指纹任一变化即不复用；完成日志/二进制/必需采集文件须还在 |
| 带 profiling 的恢复报错 | 是否显式 `--output-dir` | 恢复采集轮必须明确指定输出目录 |

## 日志文件地图

| 位置 | 内容 |
|---|---|
| `<output>/build/<case>.log` | QASM 转换 + 编译全过程 |
| `<output>/<case>.txt` | 普通运行日志（模拟时间从这里解析） |
| `<output>/preflight.json` | 预检查结果 |
| `<output>/manifest.json` | 参数、环境、源码/依赖哈希 |
| `<output>/cases/<case>/<capture>/` | run.log、export.log、coverage.json 等采集产物 |
