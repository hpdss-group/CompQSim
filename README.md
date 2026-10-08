# CompQSim

A Compression-Centric Quantum Circuit Simulator（以压缩态为中心的量子电路模拟器）

> 当前处于**第一阶段：工程骨架**。构建体系、模块边界与最小接口已就位并经过验证；
> 电路执行逻辑（分段、门计算、状态物化与编解码）在第二阶段填入。

## 当前状态

| 能力 | 状态 |
|---|---|
| C++17 + CMake + Ninja，CPU/HIP × debug/release 四预设 | 已完成 |
| CPU 构建完全独立（无 DTK 环境可用） | 已完成，已验证 |
| HIP 工具链（CMake 原生 HIP + DTK 底层 Clang，gfx936/BW1000） | 已完成，设备验证通过 |
| 最小数据模型（Circuit / GateOp / CompressedBlock / CompressedState / WorkingSet / ExecutionPlan / Options / Result） | 已定义 |
| CircuitBuilder（17 门规范集 + barrier + 末尾测量，共享校验路径） | 已完成 |
| OpenQASM 2 静态子集读取器（`parse_qasm2` / `load_qasm2`，错误带行列） | 已完成 |
| 公共电路校验（`validate_circuit`，覆盖 Builder/QASM/手工构造） | 已完成 |
| CLI（--help / --version / --check-config + `--qasm <file> --check-circuit\|--dump-circuit`） | 已完成 |
| 电路语料（BMQSim 固定回归入库 + MQT Bench 主语料本地生成、显式传路径，49 例全振幅对照） | 已完成 |
| 公开头文件独立包含检查、单元测试、HIP 设备烟雾测试、依赖方向守卫 | 已完成 |
| 量子计算执行（simulate / planner / runtime / codec / executor） | **第二阶段**（入口已定义，调用明确报"not implemented"） |

## 快速开始

```bash
# CPU（任何有 CMake>=3.25 + Ninja + GCC 的环境）
scripts/run_checks.sh cpu         # 依赖守卫 + cpu-debug/cpu-release 配置构建测试

# HIP（DTK 环境：先按 docs/development.md 的模板创建本地 CMakeUserPresets.json）
scripts/run_checks.sh hip         # dtk-hip-debug/release 配置构建测试（含设备烟雾）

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

- `include/compqsim/` 公开 C++ 接口（circuit / circuit_builder / circuit_validation / qasm / options / result / simulator / version）
- `src/core|frontend|state|planner|runtime|compression|memory|communication|backend` 内部模块（职责见 [docs/architecture.md](docs/architecture.md)）
- `apps/` CLI 薄入口；`examples/` 按入口类型严格分类：`examples/cpp/`（C++ API 示例），`examples/qasm/`（电路文件示例）
- `tests/` 单元测试、语料测试、CLI 集成测试、公开头包含检查、HIP 烟雾测试、回归语料（`tests/data/qasm/corpus/`）
- `corpus/` 本地生成的电路语料（不入库；`corpus/mqtbench/` 由 `utils/generate_mqt_corpus.sh` 再生成，测试经 `COMPQSIM_MQT_CORPUS_DIR` 取路径）
- `benchmark/` 预留给执行阶段的性能基准（当前未使用）
- `scripts/` 工程驱动脚本（run_checks.sh 一键检查、check_deps.sh 依赖方向守卫）
- `utils/` 具体工具（语料生成 generate_mqt_corpus）；将来编译型辅助程序按 cuda-quantum 惯例作 CMake 目标也放这里
- `docs/` 架构、开发指南与决策记录（ADR）

## 文档

- [docs/architecture.md](docs/architecture.md) —— 模块职责、依赖方向、第二阶段接入位置
- [docs/development.md](docs/development.md) —— 构建方法、DTK 配置、依赖获取
- [docs/decisions/](docs/decisions/) —— 决策记录（ADR，只增不改）
- [dev-doc/](dev-doc/) —— 开发过程文档：阶段验收与交接记录
