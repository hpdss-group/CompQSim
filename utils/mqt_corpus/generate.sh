#!/usr/bin/env bash
# MQT Bench 语料统一再生成入口(语料维护操作,与日常验收分离)。
# 需要网络与 python3;在临时 venv 中按固定版本安装依赖后一次性生成,
# 分发到 generate.py 子命令 —— 两条流程的产物目录与发布行为互不覆盖:
#   correctness   -> corpus/mqtbench/ + tests/data/qasm/corpus/mqt24/ 发布
#   performance   -> corpus/mqtbench-performance/(或 --out 指定)
# 默认 C++ 构建与测试不安装 Python、不联网、不依赖这些目录存在。
#
# 固定版本:mqt.bench==2.3.0、qiskit==2.5.2(Python >= 3.11)。
#
# 用法:
#   utils/mqt_corpus/generate.sh correctness [dst]        # dst 默认 corpus/mqtbench
#   utils/mqt_corpus/generate.sh performance [--sizes 24,28,32,40 ...]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
here="$root/utils/mqt_corpus"

case "${1:-}" in
  correctness|performance) ;;
  *)
    sed -n '2,16p' "$0" >&2  # 打印文件头作为用法说明
    exit 2
    ;;
esac

venv_dir="$(mktemp -d)"
trap 'rm -rf "$venv_dir"' EXIT
python3 -m venv "$venv_dir/venv"
"$venv_dir/venv/bin/pip" install --disable-pip-version-check --quiet \
  "mqt.bench==2.3.0" "qiskit==2.5.2"

case "${1:-}" in
  correctness)
    dst="${2:-$root/corpus/mqtbench}"
    "$venv_dir/venv/bin/python" "$here/generate.py" correctness "$dst"
    ;;
  performance)
    shift
    "$venv_dir/venv/bin/python" "$here/generate.py" performance "$@"
    ;;
  *)
    sed -n '2,16p' "$0" >&2  # 打印文件头作为用法说明
    exit 2
    ;;
esac
