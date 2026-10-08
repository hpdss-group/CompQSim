# ADR 0004：稠密 GPU 门执行器契约（GPU-only Production + CPU-only Reference）

- 日期：2026-10-08
- 状态：Accepted（P1 起生效；M3 选型证据见附录，届时补记）
- 编号说明：0002/0003 文件名已被 development.md 与 stage1 验收文档引用但文件
  不存在（悬空引用），本决策顺延取 0004，不占用上述编号。

## 背景

第二阶段执行层启动，P1 交付稠密门执行组件：FP64、AoS 复振幅、17 门契约
（ADR 0001）、原地更新、q0=LSB 位序。范围不含 `simulate()` 接通、WorkingSet
物化、stage 划分与重压缩闭环。

## 决策

### 1. GPU-only Production + CPU-only Reference

生产执行路径只有 HIP kernel；**删除生产级 CPU Executor**
（`src/backend/cpu/executor.cpp` 与旧 `apply_gates(WorkingSet&, vector<GateOp>)`
签名一并清除，不留兼容路径）。CPU 只承担 Host 职责：门参数预计算、kernel
提交调度、内存管理。数值正确性由独立渠道保证：

- `tests/support/reference_sim.hpp` 独立解释器（自带 switch 与位运算，与
  kernel **不共享索引逻辑**；上限由 8 提至 20 qubit，仅改防护常量）；
- MQT 49 条金值（生成侧独立于 CompQSim）。

### 2. 契约（`src/backend/executor.hpp` + `src/backend/hip/executor.hpp`）

```cpp
struct PreparedGate { GateType type; uint32 q0, q1; uint64 mask0, mask1; double coeff[8]; };
std::vector<PreparedGate> prepare_gates(const std::vector<GateOp>&, uint32 num_local_qubits);
void check_apply_args(const void* amps, size_t dim, const PreparedGate*, size_t count);
// src/backend/hip/executor.hpp（HIP 类型不离开 src/backend/hip/）：
void apply_gates(double2* amps, size_t dim, const PreparedGate* gates, size_t count,
                 hipStream_t stream);
```

- `prepare_gates`：每个 op 先经 `frontend::check_gate_op`（门签名/参数规则的
  唯一来源，后端不另立）；预计算掩码与系数；**I 门剔除**；
  `num_local_qubits >= 64` 拒绝（移位安全前提）。
- `coeff[8]` 布局由具名访问器唯一定义（`coeff_matrix_re/im`、`coeff_half_c/s`、
  `coeff_phase_*`、`coeff_phase_lo/hi_*`），CPU/HIP 禁止裸下标解释；访问器仅
  Host launcher 调用，系数按值传入 kernel，device 侧不依赖 `std::complex`。
- `check_apply_args`（执行前、提交任何 kernel 之前**整段完成**）：
  `count == 0` 直接返回不做 dim/指针校验；否则要求非空指针、dim 为 2 的幂、
  字节数不溢出；逐门只校验该门使用的字段：`q < 64`、`mask == (1<<q)`、
  `mask < dim`（排除 mask==0/多置位/q 与 mask 不一致/q 越界但 mask<dim 的
  伪造）、双位门 `q0 != q1`、含 I 判非法。**非法序列不得导致前段已执行**。
- 执行语义：门按原序提交到同一 stream（依赖由 stream 顺序保证）；无每门
  同步、无每门分配、无状态搬运；`gates` 生命周期到 `apply_gates` 返回；
  设备缓冲与 stream 由调用方持有、须存活到完成且同设备；启动错误在提交边界
  抛 `std::runtime_error`（含 `hipGetErrorString`），异步错误由调用方同步时
  报告；提交/运行失败后状态可能部分更新，无回滚。
- **伙伴封闭性**：传入稠密工作集必须对每个门所需振幅伙伴封闭
  （如 H(local3) 两半同时物化）——未来分块复用的前提，仅改名不构成保证。

### 3. 布局与数值

- AoS：Host `Amplitude = std::complex<double>`（sizeof 16 / alignof 8）、
  设备 `double2`（sizeof 16 / alignof 16）。**不做对齐相等断言**（实测对齐
  不同，字节拷贝不要求源/目标对齐一致）；保留 sizeof 断言、`double2` 字段
  布局检查、字节精确往返测试；公共边界不做指针类型双关。
- 公式（c=cos(θ/2)、s=sin(θ/2)）：RX：a′=c·a−i·s·b，b′=−i·s·a+c·b；
  RY：a′=c·a−s·b，b′=s·a+c·b（无虚数因子）；H：(a±b)/√2；
  S：x+iy→−y+ix；RZ 两分支 e^{∓iθ/2}；**RZ(λ) = e^{−iλ/2}·P(λ)**（相差
  全局相位）。不立正负零契约：数值正确性与位模式验证分开。
- 门 → 工作项/振幅（N=2^n）：

| 路径 | 独立工作项数 | 访问振幅数 |
|---|---:|---:|
| 单比特成对门（U3/H/RX/RY/X/Y/RZ） | N/2 对 | N |
| 相位族（Z/S/SDG/T/TDG/P，只访问目标位=1） | N/2 个 | N/2 |
| CX（控制位=1 的对） | N/4 对 | N/2 |
| CZ（两位均=1） | N/4 个 | N/4 |
| SWAP（01↔10 对） | N/4 对 | N/2 |

- 两比特门索引（M3 修订，证据见附录）：**条件判断骨架**——grid-stride 连续
  遍历全部振幅，命中的线程执行计算/交换；control/target 语义使用
  PreparedGate 的 q0/q1。初版的 `base = insert_zero(insert_zero(k, lo), hi)`
  有效索引枚举在实测中全面落后（8–18%），已从生产删除；相位族 q0==0 与
  CZ 的 {0,1}/{0,2} 类组合另走 select 变体（连续满写）。
- Host 端 switch(GateType) 分派，设备端无 17 门 switch。

### 4. 异步拷贝实测（BW1000 / DTK 26.04，64 MiB H2D，20 次均值）

| Host 内存 | API 返回耗时 | 完成耗时（API 返回之后） | 总计 |
|---|---:|---:|---:|
| pageable（普通 vector） | 5.5–7.7 ms | ~0.03 ms | ~5.6–7.8 ms |
| pinned（hipHostMalloc） | ~0.004 ms | ~2.25 ms | ~2.25 ms |

结论：**当前 DTK 上非 pinned Host 内存的 `hipMemcpyAsync` 同步退化**
（API 调用阻塞至拷贝完成）；pinned 才是真异步，且总带宽更高（~28 GiB/s）。
接口签名不变（upload/download 接调用方缓冲）；测试用 pageable 向量并在
拷贝后显式同步，行为正确但接受阻塞；**未来 memory pool 应提供 pinned
staging**（P1 不实现）。传输耗时在基准中单列。

### 5. 验证策略

- 数值：HIP executor vs 独立解释器（n≤8 全量逐振幅、n≤20 交叉），MQT 金值
  走 HIP 路径；容差 atol=1e-12/rtol=1e-10，无相位对齐。
- 位模式（与数值分开）：X/CX/SWAP 对测试内直接索引置换构造的期望做字节
  比较；其余门数值比较（正负零差异不判错）。
- 长电路预设验收容差（实现前固定，超界保留失败并定位，禁止为过测放宽）：
  ≤500 门、n≤8，atol=1e-10/rtol=1e-8，范数漂移 ≤1e-10。
- 无逐门同步/分配的证据：主证据为代码审查；profiler/API trace 为辅；
  Host 计时与 HIP event 不称"设备时间线"。

## 后果

- 数值测试全部位于 HIP 测试目标（dtk-hip 预设跑）；cpu preset 只跑契约
  （prepare/check）测试。
- `Options.backend` 字段保留但 P1 不接通 `simulate()`。
- 设备缓冲支撑（RAII + upload/download）位于 `tests/hip/support/`，为测试
  与基准工具，不是未来生产内存接口。
- M3 附录将补记：kernel 变体选型证据（pair/条件判断/insert-zero、线程配置、
  规模 × 位置分派表）。

## 附录：M3 选型证据（2026-10-08，BW1000 / 80 CU / wave64 / DTK 26.04）

测量协议见 `benchmark/gate_kernel/README.md`：连续序列模式（hipEvent 包 20 次连续提交取
均值）、初态构造/采样/范数自检在计时区间外、候选与基线交替运行；数据文件
`build/dense_bench_p1.csv`（首轮 801 配置）与 B/B2 复测（本机 build/ 下）。

**实验 A（生产基线，insert-zero 时代，n=28）**：成对门有效带宽（读写合计
口径）约 1.10–1.23 TB/s，与位置基本无关；相位族高位置约 2.3–2.4 TB/s、
CZ 约 4.6–4.8 TB/s；D2D 参照 1.32 TB/s（读写合计，仅量级参照）。低位
（q0=0）相位门与含 bit0 的稀疏两比特门出现 2–3× 有效带宽损失（奇 16B 槽
跨 32B sector 的错对齐）。

**实验 B（索引策略）**：条件判断（顺序合并访存 + 分支命中计算）对照
insert-zero 有效索引枚举，在 X/P（1Q）与 CX/CZ/SWAP（2Q，覆盖控制位
低位/高位、相邻/非相邻）的全部测试组合稳定胜出，比值 0.82–0.98（典型
0.88–0.96），远超 20 次重复的噪声带。**结论：生产全门类采纳条件骨架，
删除 insert-zero 生产 kernel**（对照 kernel 留存于 benchmark/ 作协议文档）。

**实验 B2（select 变体，n=28）**：
- 相位族 select（连续满写、按位选因子）：q0=0 时 11.61→6.77 ms（0.585）；
  q0=1 持平、高位稀疏优 → **采纳规则 q0==0 走 select**。未命中振幅乘 (1,0)
  为按位精确恒等，不破坏位模式。
- CZ select：mask0|mask1=3（{0,1}）0.635、=5（{0,2}）0.736 胜出；=6
  （{1,2}）1.180、=9（{0,3}）1.032、含高位 >1.16 → **采纳规则
  mask0|mask1 ≤ 5**。
- H 条件对 0.89–0.94：佐证算术型成对门同样受益于条件骨架。

**实验 D（线程配置）**：块 128/256 × 每线程 1/2/4 工作项，代表性 kernel
差异 ≤5%（噪声带内）→ 保留块 256、grid-stride 单工作项循环，不做模板
组合展开。

**实验 C（wave/shuffle）：关闭。** 条件骨架下成对门无低位惩罚（X@q0
6.77 ms ≈ 最高位 7.03 ms）；剩余低位控制（bit0）CX/SWAP 的病理
（11.2 ms vs 最优 3.3 ms）源于需触及 N 个奇 16B 振幅的错对齐访问，需数据
搬运重构（非 wave 内交换）才能解决，记为后续工作，不预设实现。
（后续：实验 C2 已完成该重构并采纳，见下。）

**实验 C2（bit0 病理修复，2026-10-08，BW1000 / DTK 26.04）**

定位（独立 repro `build/opt-bit0/`，hipprof PMC 默认组 + read/write 组 +
clang -S ISA；dccobjdump 不支持 gfx936 反汇编，按工程构建配置保留汇编）：

- 新鲜基线（n=28）：CX@控制0 11.18 ms、SWAP@含0 11.26 ms（对高位 3.3–3.6 ms
  的 3.2–3.4×）；次级异常 CX/SWAP@bit1 ≈5.99 ms（1.7×）。
- **速度档定律（约 20 个变体消融 + PMC 汇总）**：lane 需同时触及 ≥2 个分离
  访存区域 → ~680 GiB/s 上限；64B 行 1/4 利用（散布 16B 槽）→ ~363 GiB/s；
  每 lane 单 32B sector 自包含读+写（X@0 形状）→ ~1145 GiB/s（DRAM 流上限
  档，D2D 参照 1316）。旁观者满写（chunk/整行/32B 向量化/grid 缩放/伙伴距离
  64B–2GiB 扫描）全部无法逃离 680 档；PMC 显示同逻辑流量下 L2 miss 2×、
  命中率 49.6% 对 80%（x_ref 参照）。ISA 确认 double2 为单条 dwordx4 访问，
  无指令拆分问题。
- **store 数据路径陷阱**：store 值上的三元选择（v_cndmask 数据选择）使同等
  流量吞吐减半（探针对照 11.9 对 6.7 ms）；分支 store 与位混合不受影响。
  编译器对跨 barrier 存活的寄存器值会改用重复全局加载（观察到第三条
  global_load 实例），自值应从 LDS 回读。

修复（与 qsim `ApplyGateL` 同思路——其分派规则控制位 <5 即走 LDS 交换
路线，`Ref/qsim/lib/simulator_cuda_kernels.h`）：`cx_lx_kernel`/`swap_lx_kernel`
——每 lane 单个 32B sector 读+写自包含，伙伴值经 block 级 shared memory
（512 振幅 span）交换；SWAP 用互补条件分支 store（无数据选择）。**采纳
规则：CX 控制 q0==0 且 q1 ≤ 8；SWAP 含 0 操作数且另一操作数 ≤ 8**（伙伴
XOR 距离 < 512 振幅；CXL 桥接远伙伴属已知 2 区域上限）。

复测（同协议，n=28）：CX@0 11.18→6.94 ms（0.621）、SWAP@0 11.26→7.00 ms
（0.621），n=24 同为 0.62；其余 61 项配置 0.997–1.004（一次 P@0/P@1 偏离
复跑证实为设备噪声）。控制=bit1 / SWAP lo=1 类：lx 实测 6.19/6.22 ms 不及
条件骨架 5.89（半行利用的 ~680 档为硬件类上限），**不采纳**。正确性：四
预设全绿（cpu 72/72×2、hip 74/74×2，含位模式字节级置换、n≤8 全量解释器
交叉、n≤20 交叉、49 条 MQT 金值）；lx 的 (0,8) 边界与部分块路径在独立
repro 值编码抽样覆盖（n=4..28）。数据文件：本机 `build/opt-bit0/`
（baseline/after CSV、repro 源与 hipprof PMC 产物）。

**采纳后复测（n=28，63 个门×位置配置）**：61 项改善、2 项噪声内
（1.005/1.052）；代表值：P@0 0.585、CZ@4 0.834、CX@4 0.865、SWAP@4
0.861、成对门 0.87–0.97。正确性门槛：采纳路径通过全部 P1 回归
（108,879 断言，含 49 条 MQT 金值实际执行）与四预设全绿。
