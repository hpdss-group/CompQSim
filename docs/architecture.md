# CompQSim 架构（第一阶段现状）

CompQSim 以**压缩态为系统主体**：量子态由压缩块（CompressedBlock）组成并持久存在；
未压缩数据（WorkingSet）只在执行过程中临时物化。四个研究优化方向各有明确的扩展位置。

## 执行主线

```text
Circuit
   │  (Planner)
   ▼
ExecutionPlan ────────── 电路切分/调度策略的家（src/planner/）
   │  (Runtime)
   ▼
CompressedState ──┐      压缩块组织与访问（src/state/）
   materialize    │      编解码（src/compression/）、内存（src/memory/）、传输（src/communication/）
   ▼              │
WorkingSet ───────┘      临时计算数据，生命周期归 Runtime
   │  (Executor)
   ▼
门计算（src/backend/hip/；GPU-only 生产 + CPU-only 参考，见 ADR 0004）
   │  encode / write back
   ▼
CompressedBlock（更新后的持久压缩态）
```

第二阶段的 demo 验收主线：**给定电路 → 分段 → 工作集物化 → 门计算 → 编码写回 → 结果验证**。
其余未实现执行入口（`simulate` / `planner::plan` / `runtime::run` /
`compression::encode|decode`）调用即抛 `std::logic_error` 明确说明尚未实现，
不返回空结果或伪造成功；门计算边界已由 ADR 0004 的稠密 GPU 执行器契约替换
（`prepare_gates` + HIP `apply_gates`，无生产级 CPU 执行路径）。

## 模块与职责

| 目录 | 职责 | 第一阶段内容 | 扩展方向 |
|---|---|---|---|
| `include/compqsim/` | 公开接口 | Circuit/GateOp/barrier/readout、CircuitBuilder（17 门）、validate_circuit、QASM 读取器、Options、SimulationResult 壳、simulate 声明 | 随第二阶段补全 Result 查询 |
| `src/core/` | 共享类型（不依赖 HIP/MPI/压缩库） | types/block/working_set、Options::validate | 位映射与局部索引规则第二阶段在此定 |
| `src/frontend/` | 产出统一 Circuit 的薄前端 | CircuitBuilder、QASM2 子集读取器（qasm_parser）、共享追加/门目录/校验/dump 辅助 | 随真实输入需求扩展子集 |
| `src/state/` | 压缩态组织与访问边界 | CompressedState 壳 | 初始化与块存取（第二阶段） |
| `src/planner/` | Circuit → ExecutionPlan | plan() 入口 + Segment 初步形态 | 分段/融合/调度策略 |
| `src/runtime/` | 执行流程与生命周期协调 | run() 入口、simulate() 占位 | 物化—计算—写回流程 |
| `src/compression/` | 编解码边界 | encode/decode 声明 | codec 表示与选择策略（首个 "raw"） |
| `src/memory/` | 内存资源与放置 | 职责说明占位 | arena/pool、块驻留与迁移策略 |
| `src/communication/` | 压缩块传输 | 职责说明占位 | host↔device 搬运；多卡/MPI 后续 |
| `src/backend/` | 数值计算与设备能力 | prepare_gates 门预处理契约、backend_info 接口、HIP 门计算 kernel（GPU-only 生产；数值参考在 tests/support 独立解释器，见 ADR 0004） | M3 后按规模/位位置的分派与候选变体收编 |

## 依赖方向（由 scripts/check_deps.sh 守卫）

- `core` 只定义共享类型，不依赖 HIP、MPI 或压缩库。
- `frontend` 只产出 `Circuit`，不知道执行细节。
- `planner` 生成计划，不做分配/编解码/通信；`runtime` 组织流程，算法放回各模块。
- **HIP 头文件只出现在 `src/backend/hip/` 与 `tests/hip/`**；对外的设备信息经
  `src/backend/backend_info.hpp` 的无 HIP 类型接口（`DeviceInfo` / `query_devices()`），
  编译期是否编入 HIP（`hip_support_compiled()`）与运行期可用设备是两个独立事实。
- 第三方依赖封装在实现内部，不出现在公开 API 与核心数据模型中。

## 关键类型关系

- `Circuit`（公开）= 前端统一输出：`num_qubits + GateOp 序列`，附 `num_clbits`、
  `global_phase`、`barriers`（按门序列位置 + 规范化作用位）与 `readout`
  （有序赋值序列）；Builder 与 QASM 读取器都产出它，语义契约见
  `docs/decisions/0001-frontend-circuit-contract.md`。
- `CompressedBlock` = 块身份（BlockId）+ 编码标记（CodecTag）+ 载荷字节。
- `CompressedState` = 压缩块组成的持久态（访问边界已声明）。
- `WorkingSet` = 临时物化的稠密振幅 + 参与块身份，与持久压缩态分离。
- `ExecutionPlan` / `Segment` = Planner 输出 / Runtime 输入（形态第二阶段允许修订）。

## 第二阶段接入位置

| 第二阶段工作 | 落点 |
|---|---|
| RawCodec 与编码语义 | `src/compression/` |
| 朴素分段策略（块内/块间规则） | `src/planner/` |
| 状态初始化与块存取 | `src/state/` |
| 物化—计算—写回流程、内存 arena | `src/runtime/`、`src/memory/` |
| host↔device 搬运 | `src/communication/` |
| GPU 门计算 kernel | `src/backend/hip/`（CPU 仅承担 Host 预处理 `prepare_gates` 与提交调度） |
| Result 概率/期望/振幅/统计 | `include/compqsim/result.hpp` 实现 |
| simulate 入口接入公共校验 | `src/runtime/simulator.cpp` |

第二阶段允许依据真实执行需求修订内部类型与接口；修订须记入 `docs/decisions/`。
