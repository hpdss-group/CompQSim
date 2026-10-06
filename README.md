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
| CircuitBuilder（最小门集 h/x/cnot + 越界检查） | 已完成 |
| CLI（--help / --version / --check-config） | 已完成 |
| 公开头文件独立包含检查、单元测试、HIP 设备烟雾测试、依赖方向守卫 | 已完成 |
| 量子计算执行（simulate / planner / runtime / codec / executor） | **第二阶段**（入口已定义，调用明确报"not implemented"） |
| OpenQASM 2 子集读取器、BMQSim 基准适配 | **第二阶段** |

## 快速开始

```bash
# CPU（任何有 CMake>=3.25 + Ninja + GCC 的环境）
scripts/run_checks.sh cpu         # 依赖守卫 + cpu-debug/cpu-release 配置构建测试

# HIP（DTK 环境：先按 docs/development.md 的模板创建本地 CMakeUserPresets.json）
scripts/run_checks.sh hip         # dtk-hip-debug/release 配置构建测试（含设备烟雾）

# 或手动
cmake --preset cpu-release && cmake --build --preset cpu-release && ctest --preset cpu-release
```

## 目录

- `include/compqsim/` 公开 C++ 接口（circuit / circuit_builder / options / result / simulator / version）
- `src/core|frontend|state|planner|runtime|compression|memory|communication|backend` 内部模块（职责见 [docs/architecture.md](docs/architecture.md)）
- `apps/` CLI 薄入口；`examples/` 按入口类型严格分类：`examples/cpp/`（C++ API 示例），第二阶段增加 `examples/qasm/`（电路文件示例）
- `tests/` 单元测试、头文件包含检查、HIP 烟雾测试
- `scripts/` 工程驱动脚本（run_checks.sh 一键检查、check_deps.sh 依赖方向守卫）；编译型辅助程序将来按 cuda-quantum 惯例作 CMake 目标放 `utils/`
- `docs/` 架构、开发指南与决策记录（ADR）

## 文档

- [docs/architecture.md](docs/architecture.md) —— 模块职责、依赖方向、第二阶段接入位置
- [docs/development.md](docs/development.md) —— 构建方法、DTK 配置、依赖获取
- [docs/decisions/](docs/decisions/) —— 决策记录（ADR，只增不改）
- [dev-doc/](dev-doc/) —— 开发过程文档：阶段验收与交接记录
