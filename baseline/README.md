# baseline/ —— 参考实现与基线记录

本目录第一阶段只记录参考仓库的位置与用途；对照运行方法、版本与适配脚本
随第二阶段补齐。本仓库语料统一由 MQT 生成链产出（见 docs/development.md
电路语料一节），不消费任何兄弟项目的电路语料。

## 参考仓库（位于本仓库外侧的兄弟目录，勿提交进本仓库）

| 路径 | 内容 | 用途 |
|---|---|---|
| `../BMQSim/` | 双卡 CUDA FP64 + Bitcomp 压缩态模拟器（BML-QSim/SV-Sim 谱系），docs/PERFORMANCE.md | 性能与压缩行为的对照基线；第二阶段 demo 与基准对齐的目标 |
| `../Ref/QuEST/` | QuEST（C，多层后端） | 数值正确性与构建组织参考 |
| `../Ref/qiskit-aer/` | Qiskit Aer（C++ 引擎 + Python 接口） | 同上 |
| `../Ref/nwqsim/` | nwqsim（含 SV-Sim 谱系） | 同上 |
| `../Ref/qsim/` | qsim（C++ 核心 + Python binding） | 同上 |
| `../Ref/cuda-quantum/` | NVIDIA CUDA-Q | 同上 |

## 注意

- 这些仓库是上游克隆/既有工程，**不纳入本仓库构建**，也不做修改。
- 具体版本（commit）在第二阶段启用对照时逐项记录。
