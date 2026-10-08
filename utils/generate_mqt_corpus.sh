#!/usr/bin/env bash
# MQT Bench 主语料的唯一再生成入口（语料维护操作，与日常验收分离）。
# 需要网络与 python3；在临时 venv 中按固定版本安装依赖后一次性生成。
# 产物写入仓库顶层 corpus/mqtbench/（本地数据，不入库，见 .gitignore）；
# 语料测试经环境变量 COMPQSIM_MQT_CORPUS_DIR 指向该目录。
# 默认 C++ 构建与测试不安装 Python、不联网、不依赖该目录存在。
#
# 固定版本：mqt.bench==2.3.0、qiskit==2.5.2（Python >= 3.11）。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dst="$root/corpus/mqtbench"

venv_dir="$(mktemp -d)"
trap 'rm -rf "$venv_dir"' EXIT
python3 -m venv "$venv_dir/venv"
"$venv_dir/venv/bin/pip" install --disable-pip-version-check --quiet \
  "mqt.bench==2.3.0" "qiskit==2.5.2"

"$venv_dir/venv/bin/python" "$root/utils/generate_mqt_corpus.py" "$dst"
