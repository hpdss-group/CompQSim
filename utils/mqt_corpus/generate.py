#!/usr/bin/env python3
"""MQT 语料统一生成入口(子命令分发;推荐经 generate.sh 以钉死版本运行)。

子命令:
  correctness   正确性金值档(correctness.py):2..8q 金值 / 16q 结构 /
                24q digest + 入库副本发布。用法: correctness <dst>
  performance   性能语料档(performance.py):10 族冻结电路 + manifest,
                参数见 performance.py --help。

两档共享 common.py 的门集/白名单/种子约定,但生成流程、产物目录与发布
行为完全独立(需求 R1:性能语料不覆盖正确性金值)。
"""
from __future__ import annotations

import sys

USAGE = """usage: generate.py <subcommand> [args...]

subcommands:
  correctness <dst>            correctness gold corpus (default dst via .sh)
  performance [options...]     performance corpus (see: generate.py performance --help)

recommended entry: utils/mqt_corpus/generate.sh <subcommand> [args...]
(pins mqt.bench==2.3.0 / qiskit==2.5.2 in a temporary venv)
"""

MISSING_DEPS = (
    "generate.py: mqt.bench / qiskit 不可用。请在装有固定版本依赖的环境运行\n"
    "(推荐 utils/mqt_corpus/generate.sh —— 临时 venv 内钉死 "
    "mqt.bench==2.3.0 / qiskit==2.5.2)。"
)


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help"):
        sys.stderr.write(USAGE)
        return 0 if args else 2
    sub, rest = args[0], args[1:]
    try:
        if sub == "correctness":
            from correctness import main as run
        elif sub == "performance":
            from performance import main as run
        else:
            sys.stderr.write(f"generate.py: unknown subcommand '{sub}'\n\n{USAGE}")
            return 2
    except ImportError as e:
        sys.stderr.write(f"{MISSING_DEPS}\n(import error: {e})\n")
        return 2
    run(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
