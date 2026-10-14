# 测试覆盖台账（轻量）

只记三样：权威覆盖映射（哪个风险由哪条测试承担）、真实缺陷回归清单、删除-替代关系。
标签/设备/档位由 CMake 承载；缺陷说明写在测试文件头注释附近；不复制逐测试四维元数据。

## 结构性发现

### 窗口准入"部分缩窗"不可达（2026-10-15，1b 实证）

`admit_window` 的 `w`（实际准入组数）在当前运行时**只能等于 candidate 或 0**，
`0 < w < candidate` 的部分缩窗分支实际不可达：

- **瞬态路径**：单组瞬态足印 ≈ 2×bpg×(block_bytes+envelope)，随 (b,g) 按 2 的幂量化；
  预算粒度为 1 MiB（`window_host_budget_mb` 整数 MiB）。部分缩窗需要单 rank 的两组
  累计足印落在 (fp1, fp1×堆叠比] ∩ (预算内]，堆叠比 ≤1.5（executor 轮转 g mod R，
  同 rank 永不连执两组，只能叠加发送侧），而量化步长 ×2 —— 收口窗口内不存在可达值。
  超预算时直接 w=0（`UniformConfigError`，如 b=15/预算 1 MiB）。
- **持久路径**：`persistent_admissible` 只在容量集中（executor 发布使状态集中于少数
  rank，现有 "persistent concentration" 用例，np≥4）触发整窗拒绝（w=0），从不部分收缩。
- **实证**：经 `COMPQSIM_RUNTIME_TRACE` 的 ADMIT 观察（window_driver.cpp 观察点），
  np∈{1,2,4}、b∈[10,15]、g∈[b,b+2]、窗口预算 1/2/4 MiB、host 预算 1–24 MiB 网格，
  admitted 恒等于 candidate（共 ~20 组配置，无一缩窗；b=15/win=1 为合法硬拒绝）。

影响与处置：三条曾名为 "shrunken windows" 的用例改名为"预算启用等价性"
（runtime_raw_tests / hipsz_runtime_tests / dist_exec_tests），只声称验证预算路径
启用且结果不变。若未来需要真缩窗覆盖，需先做生产变更（如字节级窗口预算粒度），
届时用 ADMIT 观察点可直接验证 `0<admitted<candidate`——该决定需维护者批准。

### D4 Outer 条件分支的激活构造（2026-10-15，1a）

Outer 条件分支只在控制位携带非零 |1⟩ 分量时才真正生效；从 |0…0⟩ 出发且 Outer 位
只吃对角门则恒为 |0⟩（门可被整体忽略而通过）。激活构造：前一 Stage 用 h/x 把控制位
拉进 Inner 制备，容量切分后于后续 Stage 以 select 身份条件执行（d4_executor_tests
文件头注释有完整说明）。目标位需加 T 相位避免 X 本征态（|+⟩）下施加/跳过不可区分。

## 真实缺陷回归清单（必须保留）

- `memory_device_tests.cpp:152` 显存溢出后的 staging 正确性；`:178` 多 Result 共存；
  `:195` 拒绝后清理/旧结果可用/下一次成功。
- `runtime_raw_tests.cpp` "failing execution leaves committed state intact"（已提交
  输出不被失败回滚破坏；注：其对照电路控制位恒 0，强度有限，数值判据靠全零态一致性）。
- 已发布输出不被后续编码覆盖（runtime_raw / hipsz_runtime 的 budget-activation 用例，
  原"shrunken windows"两腿）。
- 跨 stage 重新物化、混合 codec 元数据解码、空 shard、通信域隔离、协同失败与 Abort。
- `dist_exec_tests` "amplitude fetch is bit-exact across np"（-0.0 位模式回归）。

## 删除-替代关系表

| 删除/改名内容 | 时间 | 替代证据 |
|---|---|---|
| d4 "working set shrinks versus all-touched planning"（混合闭包包含性断言） | 1a | 闭包包含性是 greedy 策略实现形状非契约；数值腿由压力用例覆盖 |
| d4 stage 数/inner 列表钉板断言（11 条） | 1a | 逐条三分类：算法承诺→planner CPU 测试既有；路径触发→select 断言；实现形状→删除 |
| "shrunken windows" 三条用例名 | 1b | 改名"预算启用等价性"+ 不可达性结论（见上） |
