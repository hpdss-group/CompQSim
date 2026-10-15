#!/usr/bin/env python3
"""MQT Bench 性能语料生成(由 utils/mqt_corpus/generate.sh 调用;需求 R1)。

与正确性金值档(correctness.py)的关系:
  - 共享 common.py 的 17 门 basis、QASM 白名单断言、默认种子与版本探测;
  - 产物写入独立目录(默认 corpus/mqtbench-performance/,不入库),
    绝不触碰 tests/data/qasm/corpus/mqt24/ 与现有金值;
  - 不生成参考态向量(大规模只保存电路与元数据);ghz/wstate 的大规模
    fidelity 验证走 compqsim_circuit_bench --verify analytic:ghz|w。

首批 8 族 + 第二批 QPE 两族(共 10):
  ghz, wstate, graphstate, qft, qftentangled, qaoa, vqe_su2, randomcircuit,
  qpeexact, qpeinexact
实例命名:<family>[_p<r>|_r<reps>[_<ent>]][_s<seed>]_<n>q
  qaoa 非默认 p / vqe 非默认 reps 或 entanglement / 多实例种子 时加后缀,
  同族不同配置不互相覆盖。

族特定生成参数(经 get_benchmark 显式传递;拒绝静默丢弃):
  qaoa: repetitions(--qaoa-reps,主档 2)
  vqe_su2: reps(--vqe-reps,主档 3)、entanglement(--vqe-entanglement,
           默认不传 = MQT 默认;扩展档 full)
  randomcircuit: 不接受 seed(官方内部 seed=10)—— 显式记录
           seed_applied=false,不得宣称多实例

参数绑定(--param-mode):
  deterministic: p_i = 0.1 + 0.037*i(与正确性档同约定)
  random: 显式 RNG(default_rng(--param-seed))采样并保存全部实际值,
          绝不写"随机绑定"而不落值

每个实例的 meta(key: value 文本)记录:来源/版本/真实生效种子与 kwargs/
丢弃的 kwargs/参数值/逻辑与分解深度/门统计/global_phase/位序/排列/
生成命令/QASM SHA256,供 runner 透传进 JSONL。

用法示例:
  utils/mqt_corpus/generate.sh performance --sizes 24,28,32,40
  utils/mqt_corpus/generate.sh performance --families qaoa --qaoa-reps 4 \
      --sizes 24,28   # 深度扩展档(qaoa_p4_*)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import (  # noqa: E402  (同目录脚本式 import)
    BASIS_GATES,
    DEFAULT_SEED,
    assert_subset,
    pkg_version,
)

from mqt.bench import BenchmarkLevel, get_benchmark  # noqa: E402
from qiskit import qasm2, transpile  # noqa: E402

FAMILIES = ["ghz", "wstate", "graphstate", "qft", "qftentangled", "qaoa",
            "vqe_su2", "randomcircuit", "qpeexact", "qpeinexact"]
DEFAULT_SIZES = [24, 28, 32, 40]
DEFAULT_QAOA_REPS = 2
DEFAULT_VQE_REPS = 3
# 中途测量/reset/流控:性能语料只接受可静态执行的纯量子电路。
FORBIDDEN_MID_CIRCUIT = {"measure", "reset", "delay", "if_else", "while_loop",
                         "for_loop", "store", "switch_case"}


def family_kwargs(family: str, args) -> dict:
    """族特定生成参数(仅显式已验证可被 get_benchmark 接受的项)。"""
    if family == "qaoa" and args.qaoa_reps != DEFAULT_QAOA_REPS:
        return {"repetitions": args.qaoa_reps}
    if family == "vqe_su2":
        kw = {}
        if args.vqe_reps != DEFAULT_VQE_REPS:
            kw["reps"] = args.vqe_reps
        if args.vqe_entanglement:
            kw["entanglement"] = args.vqe_entanglement
        return kw
    return {}


def call_get_benchmark(family: str, size: int, seed, extras: dict):
    """显式 kwargs 调用;TypeError 只按报错点名丢弃对应参数并如实记录,
    绝不盲目丢弃全部参数重试(需求 §3.3)。"""
    kwargs = {"benchmark": family, "level": BenchmarkLevel.ALG,
              "circuit_size": size, "random_parameters": False}
    if seed is not None:
        kwargs["seed"] = seed
    kwargs.update(extras)
    dropped = []
    while True:
        try:
            return get_benchmark(**kwargs), dropped
        except TypeError as e:
            msg = str(e)
            named = [k for k in kwargs
                     if k not in ("benchmark", "level") and f"'{k}'" in msg]
            if not named:
                raise SystemExit(
                    f"{family}({size}): get_benchmark rejected kwargs "
                    f"(no named parameter to drop): {msg}") from e
            for k in named:
                kwargs.pop(k)
                dropped.append(k)


def alg_two_qubit_pairs(qc) -> list:
    """graphstate 等结构族的 ALG 层两比特作用对(边集的最好近似;
    显式标注为 derived,不冒充生成器内部图)。"""
    pairs = set()
    bit_index = {bit: i for i, bit in enumerate(qc.qubits)}
    for inst in qc.data:
        if len(inst.qubits) == 2 and inst.operation.name not in ("barrier",):
            a, b = sorted((bit_index[inst.qubits[0]], bit_index[inst.qubits[1]]))
            pairs.add((a, b))
    return sorted(pairs)


def bind_parameters(qc, args):
    """确定性或显式 RNG 绑定;返回 (电路, 绑定值列表)。"""
    if qc.num_parameters == 0:
        return qc, []
    count = qc.num_parameters
    if args.param_mode == "deterministic":
        values = [0.1 + 0.037 * i for i in range(count)]
    else:
        import numpy as np
        rng = np.random.default_rng(args.param_seed)
        values = [float(v) for v in rng.uniform(0.0, 2.0 * 3.141592653589793, count)]
    ordered = sorted(qc.parameters, key=lambda p: p.name)
    if len(ordered) != count:
        raise SystemExit("parameter set changed during ordering")
    qc = qc.assign_parameters(dict(zip(ordered, values)), inplace=False)
    if qc.num_parameters != 0:
        raise SystemExit(f"unbound parameters remain: {qc.num_parameters}")
    return qc, values


def instance_stem(family: str, size: int, args, seed, seed_applied: bool) -> str:
    parts = [family]
    if family == "qaoa" and args.qaoa_reps != DEFAULT_QAOA_REPS:
        parts.append(f"p{args.qaoa_reps}")
    if family == "vqe_su2":
        if args.vqe_reps != DEFAULT_VQE_REPS:
            parts.append(f"r{args.vqe_reps}")
        if args.vqe_entanglement:
            parts.append(args.vqe_entanglement)
    if seed_applied and len(args.seeds) > 1:
        parts.append(f"s{seed}")
    parts.append(f"{size}q")
    return "_".join(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="MQT Bench 性能语料生成(独立于正确性金值;需求 R1)",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="corpus/mqtbench-performance",
                    help="输出目录(默认 corpus/mqtbench-performance;不入库)")
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help="逗号分隔族列表(默认全部 10 族)")
    ap.add_argument("--sizes", default=",".join(str(s) for s in DEFAULT_SIZES),
                    help="逗号分隔规模列表(默认 24,28,32,40;含辅助位的实际总数)")
    ap.add_argument("--qaoa-reps", type=int, default=DEFAULT_QAOA_REPS)
    ap.add_argument("--vqe-reps", type=int, default=DEFAULT_VQE_REPS)
    ap.add_argument("--vqe-entanglement", default=None,
                    help="vqe_su2 纠缠结构(如 full;默认不传 = MQT 默认)")
    ap.add_argument("--seeds", default=str(DEFAULT_SEED),
                    help="逗号分隔实例种子(默认 %d;仅对接受 seed 的族生效,"
                         "多值时文件名加 _s<seed> 后缀)" % DEFAULT_SEED)
    ap.add_argument("--param-mode", choices=["deterministic", "random"],
                    default="deterministic")
    ap.add_argument("--param-seed", type=int, default=7,
                    help="param-mode=random 的显式 RNG 种子")
    return ap


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)

    dst = Path(args.out)
    if dst.resolve() == (Path(__file__).resolve().parents[2] /
                         "tests/data/qasm/corpus/mqt24").resolve():
        raise SystemExit("refusing to write performance corpus into the "
                         "correctness digest dir (tests/data/qasm/corpus/mqt24)")
    dst.mkdir(parents=True, exist_ok=True)
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        raise SystemExit(f"unknown families {unknown}; supported: {FAMILIES}")
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    args.seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    mqt_ver, qiskit_ver = pkg_version("mqt.bench"), pkg_version("qiskit")
    command = "utils/mqt_corpus/generate.sh performance " + " ".join(
        sys.argv[1:] if argv is None else argv)
    manifest_lines = []
    for family in families:
        for size in sizes:
            for seed in args.seeds:
                extras = family_kwargs(family, args)
                qc, dropped = call_get_benchmark(family, size, seed, extras)
                seed_applied = seed is not None and "seed" not in dropped

                # 移除末尾测量;中途测量/reset/流控 → 显式失败(不静默)。
                qc = qc.remove_final_measurements(inplace=False)
                bad = [inst.operation.name for inst in qc.data
                       if inst.operation.name in FORBIDDEN_MID_CIRCUIT]
                if bad:
                    raise SystemExit(f"{family}({size}): mid-circuit ops {sorted(set(bad))} "
                                     "are outside the static performance corpus scope")

                qc, param_values = bind_parameters(qc, args)
                logical_depth = int(qc.depth())
                edges = alg_two_qubit_pairs(qc) if family in ("graphstate",) else []

                tqc = transpile(qc, basis_gates=BASIS_GATES,
                                optimization_level=0, seed_transpiler=DEFAULT_SEED)
                if tqc.num_qubits != size:
                    raise SystemExit(
                        f"{family}({size}): actual qubits {tqc.num_qubits} != requested "
                        f"{size}(QPE 等按含辅助位实际总数计;请调整 --sizes)")
                text = qasm2.dumps(tqc)
                assert_subset(text, family, size)
                counts = {name: int(n) for name, n in tqc.count_ops().items()}
                gate_total = sum(n for name, n in counts.items() if name != "barrier")

                stem = instance_stem(family, size, args, seed, seed_applied)
                qasm_path = dst / f"{stem}.qasm"
                qasm_path.write_text(text)
                qasm_sha = hashlib.sha256(text.encode()).hexdigest()

                applied = {"circuit_size": size, "random_parameters": False}
                if seed_applied:
                    applied["seed"] = seed
                for k, v in extras.items():
                    if k not in dropped:
                        applied[k] = v

                meta = [
                    f"family: {family}",
                    f"instance: {stem}",
                    f"requested_size: {size}",
                    f"qubits: {tqc.num_qubits}",
                    f"clbits: {tqc.num_clbits}",
                    f"generator: mqt.bench alg",
                    f"mqt_bench_version: {mqt_ver}",
                    f"qiskit_version: {qiskit_ver}",
                    f"seed: {seed if seed_applied else 'none'}",
                    f"seed_applied: {'true' if seed_applied else 'false'}",
                    f"generator_kwargs: {json.dumps(applied, sort_keys=True)}",
                    f"generator_kwargs_dropped: {','.join(dropped) if dropped else '-'}",
                    f"param_mode: {args.param_mode}",
                    f"param_seed: {args.param_seed if args.param_mode == 'random' else '-'}",
                    f"param_count: {len(param_values)}",
                    f"param_values: {' '.join('%.17g' % v for v in param_values)}",
                    f"param_order: qiskit_parameters_sorted_by_name",
                    f"logical_depth: {logical_depth}",
                    f"decomposed_depth: {int(tqc.depth())}",
                    f"gate_total_excl_barrier: {gate_total}",
                ]
                meta += [f"count.{name}: {n}" for name, n in sorted(counts.items())]
                meta += [
                    f"global_phase: {tqc.global_phase!r}",
                    f"bit_order: q0_lsb",
                    f"qubit_permutation: identity",
                    ("alg_two_qubit_pairs_derived: "
                     + ";".join(f"{a}-{b}" for a, b in edges)) if edges
                    else "alg_two_qubit_pairs_derived: -",
                    f"source: MQT Bench (MIT license), regenerated frozen artifact",
                    f"generated_utc: " + datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"),
                    f"command: {command}",
                    f"qasm_sha256: {qasm_sha}",
                ]
                (dst / f"{stem}.meta").write_text("\n".join(meta) + "\n")
                manifest_lines.append(f"{stem}.qasm {stem}.meta")
                print(f"generated {stem}: ops={gate_total} depth={int(tqc.depth())} "
                      f"params={len(param_values)} seed_applied={seed_applied}"
                      + (f" dropped={dropped}" if dropped else ""))

    (dst / "MANIFEST.txt").write_text("\n".join(manifest_lines) + "\n")
    provenance = [
        "# MQT Bench 性能语料来源记录", "",
        "- 生成日期: " + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        f"- 依赖: mqt.bench=={mqt_ver}, qiskit=={qiskit_ver} (固定版本后离线生成)",
        f"- 层级: alg(无耦合路由);transpile basis={len(BASIS_GATES)} 门, "
        "optimization_level=0, seed_transpiler=%d" % DEFAULT_SEED,
        "- 本目录为性能语料(不入库):只有电路与元数据,无参考态向量;",
        "  正确性金值档(corpus/mqtbench 与 tests/data/qasm/corpus/mqt24)由",
        "  utils/mqt_corpus/generate.sh correctness 独立生成,两者产物互不覆盖。",
        "- 数值验证分层:ghz/wstate 用 runner 的解析参考(analytic),一般电路",
        "  大规模为 light(部分验证),小中规模可用金值档 .state 做 ref 验证。",
        "- randomcircuit 的官方生成器不接受 seed(内部固定);seed_applied=false",
        "  的实例不得作为多实例样本统计。",
        "- 位序 q0=LSB;global_phase 为 QASM 2 无法表达、由电路对象读出的值",
        "  (相位对齐口径见 benchmark/circuit/README.md)。",
        f"- 再生成: {command}", "",
    ]
    (dst / "PROVENANCE.md").write_text("\n".join(provenance))
    sha_lines = []
    for path in sorted(dst.iterdir()):
        if path.name == "MANIFEST.sha256":
            continue
        sha_lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (dst / "MANIFEST.sha256").write_text("\n".join(sha_lines) + "\n")
    print(f"wrote {len(manifest_lines)} instances + manifest to {dst}")


if __name__ == "__main__":
    main()
