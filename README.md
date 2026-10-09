# CompQSim

A Compression-Centric Quantum Circuit Simulator（以压缩态为中心的量子电路模拟器）

> 当前处于**第三阶段：分布式统一执行（一卡一 MPI rank，ADR 0008）**。
> 前端、伙伴封闭块组规划、hipSZ 压缩编码与结果查询已闭环;执行引擎为
> SPMD 分布式(有界组窗口 + 固定 owner + 描述协商式 MPI 交换),单节点
> np∈{1,2,4,8} 已验收(R=1 冻结基线逐字节一致、np 无关性 raw/hipSZ 均
> 字节级成立)。双节点验收与所有权迁移等后移项见 docs/architecture.md。

## 当前状态

| 能力 | 状态 |
|---|---|
| C++17 + CMake + Ninja，CPU/HIP × MPI 四配置矩阵 | 已完成（见 docs/development.md） |
| CPU 构建完全独立（无 DTK/MPI 环境可用） | 已完成，已验证 |
| HIP 工具链（CMake 原生 HIP + DTK 底层 Clang，gfx936/BW1000） | 已完成，设备验证通过 |
| 数据模型（Circuit / CompressedBlock / 分片 CompressedState / ExecutionPlan / Options / Result） | 已完成 |
| CircuitBuilder（17 门规范集 + barrier + 末尾测量，共享校验路径） | 已完成 |
| OpenQASM 2 静态子集读取器（`parse_qasm2` / `load_qasm2`，错误带行列） | 已完成 |
| 公共电路校验（`validate_circuit`，覆盖 Builder/QASM/手工构造） | 已完成 |
| 块组规划与条件位优化（mixing 闭包 Stage + D4 Outer 模板） | 已完成（ADR 0005） |
| hipSZ 有损编码适配（守护/回退/混合编码/误差预算） | 已完成（ADR 0006） |
| 分布式执行（窗口驱动/固定 owner/线格式 v1/会话契约/集体查询 digest） | 已完成（ADR 0008；单节点 8 rank 验收） |
| CLI（前端检查 + `--qasm <file> --simulate`，mpirun 启动或 singleton 直跑） | 已完成 |
| 电路语料（BMQSim 固定回归入库 + MQT Bench 主语料本地生成、显式传路径） | 已完成 |
| 公开头独立包含检查、单元/MPI/dist 测试、依赖方向守卫（HIP/hipSZ/MPI） | 已完成 |
| R=1 冻结基线（tests/data/baseline/）与 hipSZ 确定性结论 | 已冻结（M0，判据一次性固定） |
| 双节点验收包、所有权迁移、双槽重叠、GPU-aware MPI/RCCL、shots | **后移**（ADR 0008 §后移清单） |

## 快速开始

```bash
# CPU（任何有 CMake>=3.25 + Ninja + GCC 的环境）
scripts/run_checks.sh cpu         # 依赖守卫 + cpu-debug/cpu-release 配置构建测试

# HIP（DTK 环境：先按 docs/development.md 的模板创建本地 CMakeUserPresets.json）
scripts/run_checks.sh hip         # dtk-hip-debug/release(-hipsz) 配置构建测试（含设备烟雾）

# 分布式（DTK+OpenMPI 环境）
scripts/run_checks.sh mpi         # cpu-debug-mpi + dtk-hip-release-mpi(-hipsz)，含 np=1/2 冒烟
scripts/run_dist_checks.sh        # np=8 全量矩阵（raw+hipsz）+ MQT 金值 + 故障注入 + 计时摘要

# 模拟一个电路（一卡一 rank；单进程直跑 = singleton）
mpirun --allow-run-as-root -np 8 compqsim_cli --qasm circuit.qasm --simulate \
    --codec hipsz --abs-error-bound 1e-6

# 或手动
cmake --preset cpu-release && cmake --build --preset cpu-release && ctest --preset cpu-release
```

## 电路语料

语料按角色分置（SGLang 式"数据不入库、显式传路径"）：

- **`tests/data/qasm/corpus/bmqsim/`（入库）**——8 个 n24 基准文件的固定回归
  金值（结构金值 + cc_n24 拒绝），缺失即 `frontend_corpus_bmqsim` 失败。
- **`corpus/mqtbench/`（不入库，gitignore）**——MQT Bench 主语料：7 族
  （ghz/wstate/qft/qftentangled/qaoa/vqe_su2/randomcircuit）× 2–8 qubit
  正确性实例（与生成期 Qiskit 参考态向量做全振幅对照）+ 每族一个 16 qubit
  结构档。`frontend_corpus_mqt` 经环境变量取路径：未设置时跳过，设置后
  缺失或损坏则失败：

```bash
utils/generate_mqt_corpus.sh    # 生成到 corpus/mqtbench/（需网络 + python3）
# 用绝对路径传给 ctest（测试工作目录在构建树内，相对路径不可解析）：
COMPQSIM_MQT_CORPUS_DIR="$PWD/corpus/mqtbench" ctest --preset cpu-debug -R frontend_corpus_mqt
```

默认 `run_checks.sh cpu` 不依赖 MQT 语料（不联网、不装 Python）。再生成属
**语料维护操作**（与日常验收分离）；版本、种子、位序与相位约定记录在
corpus/mqtbench/ 的 PROVENANCE.md 与 MANIFEST.sha256。

## 目录

- `include/compqsim/` 公开 C++ 接口（circuit / circuit_builder / circuit_validation / qasm / options / execution_session / result / simulator / version；MPI-free）
- `src/core|frontend|state|planner|runtime|compression|communication|backend` 内部模块（职责见 [docs/architecture.md](docs/architecture.md)；MPI 头只允许出现在 `src/communication/`）
- `apps/` CLI 薄入口（前端检查 + 分布式 `--simulate`）；`examples/` 按入口类型严格分类：`examples/cpp/`（C++ API 示例，session + simulate），`examples/qasm/`（电路文件示例）
- `tests/` 单元测试（含线格式/分片/准入/回环）、语料测试、CLI 集成测试、公开头包含检查、HIP 烟雾、`tests/mpi/`（会话/交换/故障注入）、`tests/dist/`（np 矩阵）、回归语料与 R=1 冻结基线（`tests/data/`）
- `corpus/` 本地生成的电路语料（不入库；`corpus/mqtbench/` 由 `utils/generate_mqt_corpus.sh` 再生成，测试经 `COMPQSIM_MQT_CORPUS_DIR` 取路径）
- `benchmark/` 性能基准（gate_kernel 单门 / blocked_sim 四组对照，经 mpirun 启动）
- `scripts/` 工程驱动脚本（run_checks.sh cpu|hip|mpi 一键检查、run_dist_checks.sh np=8 全量、check_deps.sh 依赖方向守卫）
- `utils/` 具体工具（语料生成 generate_mqt_corpus）；将来编译型辅助程序按 cuda-quantum 惯例作 CMake 目标也放这里
- `docs/` 架构、开发指南与决策记录（ADR；分布式架构与协议见 0008）

## 文档

- [docs/architecture.md](docs/architecture.md) —— 模块职责、依赖方向、分布式执行接入位置
- [docs/development.md](docs/development.md) —— 构建方法、DTK/MPI 配置、四配置矩阵
- [docs/decisions/](docs/decisions/) —— 决策记录（ADR，只增不改；分布式架构见 0008）
