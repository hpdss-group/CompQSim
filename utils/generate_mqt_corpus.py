#!/usr/bin/env python3
"""MQT Bench 主语料生成（由 utils/generate_mqt_corpus.sh 调用）。

流水线（离线、一次性，产物写入顶层 corpus/mqtbench/，不入库）：
  MQT 算法层电路（固定规模与种子、确定性参数绑定）
    -> transpile 到 17 门支持集（Qiskit 名），optimization_level=0，无耦合路由
  QASM 2 文件 + 元数据（版本/种子/规模/门计数/global_phase/参考态向量）
    -> 对最终导出文本做门名白名单断言，写 MANIFEST

七族（已对官方列表核对，最小规模均为 2）：
  ghz / wstate / qft / qftentangled / qaoa / vqe_su2 / randomcircuit
正确性实例取每族 2..8 qubit（与生成期参考态向量做全振幅对照），
每族另取一个 16 qubit 结构档（仅解析 + 校验 + 门计数对照）。
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import qasm2, transpile
from qiskit.quantum_info import Statevector

# 17 门支持集的 Qiskit 名称（内部规范名 GateType::P/U3 与之分层对应）。
BASIS_GATES = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
               "rx", "ry", "rz", "u1", "u3", "cx", "cz", "swap"]
ALLOWED_HEADS = set(BASIS_GATES) | {"barrier", "measure", "qreg", "creg",
                                    "OPENQASM", "include"}
FAMILIES = ["ghz", "wstate", "qft", "qftentangled", "qaoa", "vqe_su2",
            "randomcircuit"]
CORRECTNESS_SIZES = range(2, 9)   # 2..8：带参考态向量
STRUCTURAL_SIZE = 16               # 仅结构档
SEED = 20261008


def build_family_circuit(family: str, size: int):
    """生成算法层电路并做确定性参数绑定（可复现）。"""
    try:
        qc = get_benchmark(benchmark=family, level=BenchmarkLevel.ALG,
                           circuit_size=size, random_parameters=False, seed=SEED)
    except TypeError:  # 仅部分族接受 seed
        qc = get_benchmark(benchmark=family, level=BenchmarkLevel.ALG,
                           circuit_size=size, random_parameters=False)
    if qc.num_parameters > 0:
        qc = qc.assign_parameters([0.1 + 0.037 * i for i in range(qc.num_parameters)])
    return qc


def assert_subset(text: str, family: str, size: int) -> None:
    """对最终导出的 QASM 文本做子集断言（不止依赖 count_ops 白名单）。"""
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        head = stripped.split("(", 1)[0].split()[0]
        if head not in ALLOWED_HEADS or stripped.startswith(("gate ", "opaque")):
            msg = f"{family}({size}):qasm:{lineno}: 语句不在支持子集内: {stripped}"
            raise SystemExit(msg)


def main() -> None:
    dst = Path(sys.argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    manifest_lines = []
    for family in FAMILIES:
        sizes = list(CORRECTNESS_SIZES) + [STRUCTURAL_SIZE]
        for size in sizes:
            qc = build_family_circuit(family, size)
            qc = qc.remove_final_measurements(inplace=False)
            tqc = transpile(qc, basis_gates=BASIS_GATES, optimization_level=0,
                            seed_transpiler=SEED)
            text = qasm2.dumps(tqc)
            assert_subset(text, family, size)

            stem = f"{family}_{size}q"
            (dst / f"{stem}.qasm").write_text(text)

            counts = {name: int(n) for name, n in tqc.count_ops().items()}
            meta = [f"family: {family}", f"qubits: {tqc.num_qubits}",
                    f"clbits: {tqc.num_clbits}",
                    f"global_phase: {tqc.global_phase!r}",
                    f"gate_total: {sum(counts.values())}"]
            meta += [f"count.{name}: {n}" for name, n in sorted(counts.items())]
            (dst / f"{stem}.meta").write_text("\n".join(meta) + "\n")

            state_name = "-"
            if size <= max(CORRECTNESS_SIZES):
                state_name = f"{stem}.state"
                sv = Statevector(tqc)  # 末尾测量前的态；位序 q0=LSB
                lines = [f"{amp.real:.17g} {amp.imag:.17g}" for amp in sv.data]
                (dst / state_name).write_text("\n".join(lines) + "\n")
            manifest_lines.append(f"{stem}.qasm {stem}.meta {state_name}")
            print(f"generated {stem}: ops={sum(counts.values())} gp={tqc.global_phase!r}")

    (dst / "MANIFEST.txt").write_text("\n".join(manifest_lines) + "\n")

    provenance = [
        "# MQT Bench 主语料来源记录", "",
        "- 生成日期: " + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "- 依赖: mqt.bench==2.3.0, qiskit==2.5.2 (python>=3.11)",
        "- 种子: SEED=%d (get_benchmark seed/seed_transpiler), 参数绑定 p_i=0.1+0.037*i" % SEED,
        "- 层级: alg（目标无关，无耦合路由）；transpile basis=%s" % ",".join(BASIS_GATES),
        "- 约定: 位序 q0=LSB（与 Qiskit Statevector 一致）；.state 为末尾测量前",
        "  的完整复振幅（每行 re im，%.17g）；global_phase 为 QASM 2 无法表达、",
        "  由电路对象读出的全局相位，全振幅对照时先乘 exp(i*global_phase)。",
        "- 许可: MQT Bench 为 MIT 许可；本目录为再生成的冻结产物。",
        "- 再生成: 唯一入口 utils/generate_mqt_corpus.sh（勿手改本目录）。",
        "",
    ]
    (dst / "PROVENANCE.md").write_text("\n".join(provenance))

    sha_lines = []
    for path in sorted(dst.iterdir()):
        if path.name in ("MANIFEST.sha256",):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sha_lines.append(f"{digest}  {path.name}")
    (dst / "MANIFEST.sha256").write_text("\n".join(sha_lines) + "\n")
    print(f"wrote {len(manifest_lines)} instances + manifest to {dst}")


if __name__ == "__main__":
    main()
