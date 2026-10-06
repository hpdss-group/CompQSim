# BMQSim 架构地图

权威来源：BMQSim README §9、docs/CHANGES_FROM_BASELINE.md §2。此处是开发视角的依赖与职责速查。

## 模块与依赖方向

```text
qasm_files/*.qasm
      │ qasm_to_c.py（静态电路转换，固定两卡；生成带插桩入口的 main()）
      ▼
cu 源码 ── compile.py（CUDA_HOME/NVCOMP_ROOT、--arch、编译开关、预检）──▶ 可执行文件
      │
      │  #include 依赖（编译期）:
      │  bmlqsim.cuh ──▶ utils.cuh ──▶ config.hpp
      │       │              │
      │       ├──▶ sign1bit.cuh（1bit 符号 + 数值特殊编码，CPU/GPU 两侧）
      │       └──▶ pinned_host_pool.hpp（主机数值锁页内存池）
      ▼
run_benchmark.py（调度、预设、恢复、采集集成、结果记录）
      │ 运行期通过环境变量注入执行选项
      ▼
execution_options.hpp（开关/参数读取、校验、缓存、预留长度计算）
```

要点：

- 执行选项的唯一运行期入口是环境变量（`BMQSIM_*`）；`run_benchmark.py` 的 CLI
  只是转换层。直接跑二进制时默认全关、不读预设。
- `--fast-exp2int` 是编译期开关（compile.py 与 run_benchmark.py 都接收），切换需重编译；
  其余均为运行期开关。
- 基础正确性修复（门表分配、设备归属、cuFile 失败处理等）**始终生效、无开关**，
  见 CHANGES_FROM_BASELINE.md §5。
- profile 体系三件套：程序内插桩（host/events）、NVTX 范围（qasm_to_c.py 生成）、
  Nsight Systems 外壳（full）。分析工具独立于模拟器，可离线运行。

## 各文件职责

| 文件 | 职责 |
|---|---|
| `bmlqsim.cuh` | 模拟器主体：分区、门执行、批次提交重组、每卡主机线程、事件依赖、缓冲复用/池化接入、计时 |
| `utils.cuh` | 数值辅助：错误检查与延迟同步、整数幂、2bit 转换、分配与 cuFile 计时/错误处理 |
| `config.hpp` | 基础配置（相对上游未改） |
| `execution_options.hpp` | 运行时开关读取、校验、缓存、预留长度计算 |
| `pinned_host_pool.hpp` | 锁页内存池：按需增长、slab/quantum 粒度、上限 |
| `sign1bit.cuh` | 1bit 符号表示与配套数值编码 |
| `qasm_to_c.py` | QASM → cu 源码，注入 profiling 范围标记 |
| `compile.py` | 显式依赖配置、架构选择、编译/链接预检 |
| `run_benchmark.py` | 用例筛选、并行编译、顺序模拟、预设、重复/随机、恢复、采集集成 |
| `benchmark_presets.json` | baseline / optimized 集中配置 |
| `profile/` | 采集、分析、对比、流水图（可离线重跑） |

## 移植 DCU 时的映射

| 当前（CUDA） | DCU/HIP 侧 | 相关 Skill |
|---|---|---|
| nvcc / compile.py 工具链 | HIPCC + DTK 环境 | dtk-env-usage |
| CUDA API、数学库 | 兼容性清单核对 | dtk-compat、cuda-adapt |
| cuFile / GDS 溢出 I/O | 评估替代或裁剪 | cuda-adapt |
| NCCL 语义的多卡协同（如有） | RCCL | dtk-rccl |
| NVTX/nsys 采集 | XProf/XCompute 或 hipprof | dcu-profiler-report |
| Bitcomp（nvCOMP）压缩 | 评估 DTK 侧压缩库或保留 CPU/GPU 自实现 | dtk-compat |

上游血缘：BMQSim 基于 SV-Sim（github.com/pnnl/SV-Sim），上游原始仓库见其 README。
