"""Benchmark 脚本共用小工具(sha256_file 与末尾 JSON 记录提取)。

corpus_bench 与 multicard_acceptance 原各自内置一份,现合一于此;
脚本以自身目录入 sys.path 的方式运行/被测导入(test_corpus_bench 已插入)。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def last_json_record(lines, required_keys) -> dict | None:
    """按传入顺序(优先级序)扫描行,以 '{' 开头且可解析、含全部
    required_keys 的首个 dict。调用方负责逆序(末行优先)。"""
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and all(k in record for k in required_keys):
            return record
    return None
