# ADR 0001：前端电路语义契约

日期：2026-10-08。状态：已接受。背景与审核过程见 dev-doc/2026-10-08-frontend-implementation-plan.md。

## 契约

- **门集（17）**：X Y Z H S T RX RY RZ CX CZ SWAP I SDG TDG P U3。
  SWAP 为语义门，分解或映射属后续 lowering。
- **相位**（与 Qiskit 标准门解释对齐）：

```text
P(λ)  = diag(1, e^{iλ})
RZ(θ) = diag(e^{-iθ/2}, e^{iθ/2})
U3(θ,φ,λ) = [[cos(θ/2), -e^{iλ} sin(θ/2)], [e^{iφ} sin(θ/2), e^{i(φ+λ)} cos(θ/2)]]
RX/RY = exp(-iθX/2)、exp(-iθY/2)
```

- **QASM 名映射**：`u1(λ)→P`、`u2(φ,λ)→U3(π/2,φ,λ)`、`u3`/`U→U3`、`cx`/`CX→CX`；`p` 等额外拼写不接受。
- **Builder 方法名**：与枚举同名小写，除 `CX=cnot`、`I=id`。
- **位序**：`i = Σ q_k·2^k`，q0 为最低有效位。
- **Barrier**：`{before_op_index ∈ [0, ops.size()], qubits 严格递增}`，按索引非递减排列；只限制重排，不触发物化或压缩。
- **Readout**：有序赋值序列 `{qubit, clbit}`；`num_clbits` 取 creg 声明总和，不由测量次数推断；首次 measure 后仅允许 measure/barrier。

## 实现规则

- **唯一路径**：门签名与单操作检查只在 `src/frontend/gate_catalog.hpp`；门入列、末尾测量限制（readout 非空即拒门）、barrier 规范化、readout 追加只在 `src/frontend/circuit_append.hpp`，Builder 与 parser 共用；`validate_circuit` 只在最终边界运行（build/解析完成/未来 simulate 入口）。
- **整数边界**：数量、寄存器长度、累计偏移用 size_t 累加且 ≤ 2^32；位编号 uint32_t，转换前检查溢出。
- **后续 pass 铁律**：① 改变 ops 数量或顺序的转换必须同步维护 `barriers.before_op_index`；② `readout` 不得排序或去重，同一经典位可被后续赋值覆盖。
