#!/usr/bin/env python3
"""MQT 语料生成的共享基础(正确性金值档与性能语料档共同使用)。

只含纯常量与无外部依赖的函数:17 门支持集、QASM 白名单断言、默认种子、
包版本探测。mqt.bench/qiskit 的 import 留在各生成器模块内(仅生成
环境可 import;本模块任何环境可导入)。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

# 17 门支持集的 Qiskit 名称(内部规范名 GateType::P/U3 与之分层对应)。
BASIS_GATES = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
               "rx", "ry", "rz", "u1", "u3", "cx", "cz", "swap"]
ALLOWED_HEADS = set(BASIS_GATES) | {"barrier", "measure", "qreg", "creg",
                                    "OPENQASM", "include"}
# 全部生成档共用的默认种子(get_benchmark seed / seed_transpiler / 参数
# 绑定约定的基准;性能档的多种子实例在其上派生)。
DEFAULT_SEED = 20261008


def deterministic_params(count: int):
    """确定性参数绑定 p_i = 0.1 + 0.037*i(金值档与性能档共用约定)。"""
    return [0.1 + 0.037 * i for i in range(count)]


def assert_subset(text: str, family: str, size: int) -> None:
    """对最终导出的 QASM 文本做子集断言(不止依赖 count_ops 白名单)。"""
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        head = stripped.split("(", 1)[0].split()[0]
        if head not in ALLOWED_HEADS or stripped.startswith(("gate ", "opaque")):
            msg = f"{family}({size}):qasm:{lineno}: 语句不在支持子集内: {stripped}"
            raise SystemExit(msg)


def collect_sha256(directory, suffixes=None):
    """按文件名序收集目录内文件的 (path, sha256)(可选后缀过滤)。"""
    entries = []
    for path in sorted(Path(directory).iterdir()):
        if suffixes is not None and path.suffix not in suffixes:
            continue
        entries.append((path, hashlib.sha256(path.read_bytes()).hexdigest()))
    return entries


def write_sha256_manifest(directory, exclude=("MANIFEST.sha256",)):
    """写 MANIFEST.sha256(sha256sum 格式:'<digest>  <name>' 双空格),返回行列表。"""
    lines = [f"{digest}  {path.name}"
             for path, digest in collect_sha256(directory)
             if path.name not in exclude]
    (Path(directory) / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    return lines


def pkg_version(name: str) -> str:
    """依赖版本探测(写入 PROVENANCE;缺失时 'unknown' 而非崩溃)。"""
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"
