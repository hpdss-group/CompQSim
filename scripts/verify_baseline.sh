#!/usr/bin/env bash
# 冻结基线只读复核(工具随仓库交付)。
#
# 与 exp/run_baseline.sh(当初的冻结驱动)不同:本脚本绝不写
# tests/data/baseline/,新结果写入临时目录(用后即删),比对剔除元信息
# (提交/日期注释行),只比固定数值记录:
#   - <build-dir>(Release:统计未采集):case/n/codec/eb/b/g/norm/digest/
#     blocks/rounds/det + REJECT 行 —— 正式路径数值正确性以此为准。
#   - [profiling-build-dir](可选,COMPQSIM_ENABLE_PROFILING=ON):额外比对
#     enc_raw/enc_hipsz/fallbacks 计数。
# 用法: scripts/verify_baseline.sh <release-build-dir> [profiling-build-dir]
# 依赖: build-dir 内已构建 compqsim_baseline_dump(utils/baseline_dump.cpp)。
set -o pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/dtk/env.sh 2>/dev/null || true
export LD_LIBRARY_PATH="/opt/mpi/lib:${LD_LIBRARY_PATH:-}"

rel_build="${1:?usage: verify_baseline.sh <release-build-dir> [profiling-build-dir]}"
prof_build="${2:-}"
out_dir="$(mktemp -d /tmp/compqsim_baseline_verify.XXXXXX)"
trap 'rm -rf "$out_dir"' EXIT

bin_for() {
  local b="$1/compqsim_baseline_dump"
  if [[ ! -x "$b" ]]; then
    echo "verify_baseline: missing $b (build compqsim_baseline_dump there first)" >&2
    exit 2
  fi
  echo "$b"
}
raw_bin="$(bin_for "$rel_build")" || exit 2
prof_bin=""
if [[ -n "$prof_build" ]]; then
  prof_bin="$(bin_for "$prof_build")" || exit 2
fi

mqt_families=(ghz wstate qft qftentangled qaoa vqe_su2 randomcircuit)

# 冻结基线覆盖 MQT 语料;语料缺失 = 本腿无法执行,必需步骤缺失直接失败,
# 不静默缩小比对范围。
for fam in "${mqt_families[@]}"; do
  for sz in 5q 8q; do
    if [[ ! -f "$root/corpus/mqtbench/${fam}_${sz}.qasm" ]]; then
      echo "verify_baseline: missing corpus/mqtbench/${fam}_${sz}.qasm (frozen baseline covers the MQT corpus; regenerate via utils/generate_mqt_corpus.sh)" >&2
      exit 2
    fi
  done
done

run_case() {  # bin out qasm codec eb b g extra...
  local bin="$1" out="$2" qasm="$3" codec="$4" eb="$5" b="$6" g="$7"; shift 7
  "$bin" "$root/$qasm" "$codec" "$eb" "$b" "$g" "$@" >>"$out" 2>/dev/null
  local rc=$?
  if [[ $rc -ne 0 && $rc -ne 3 ]]; then
    echo "RUN_FAIL rc=$rc $qasm $codec $b $g" >>"$out"
  fi
}

# 与冻结清单同构:raw 无 --twice(det=-1);hipSZ 带 --twice(det=1 同进程
# 确定性探针);if_3q 仅 raw(预期 REJECT)。
run_matrix() {  # bin out
  local bin="$1" out="$2"
  for fam in "${mqt_families[@]}"; do
    for sz in 5q 8q; do
      run_case "$bin" "$out" "corpus/mqtbench/${fam}_${sz}.qasm" raw 0 0 0
      run_case "$bin" "$out" "corpus/mqtbench/${fam}_${sz}.qasm" raw 0 4 6
      run_case "$bin" "$out" "corpus/mqtbench/${fam}_${sz}.qasm" hipsz 1e-6 0 0 --twice
      run_case "$bin" "$out" "corpus/mqtbench/${fam}_${sz}.qasm" hipsz 1e-6 4 6 --twice
    done
  done
  # 24q digest 档（入库副本，MQT 生成器发布）：规模档回归，同族延续。
  for fam in "${mqt_families[@]}"; do
    run_case "$bin" "$out" "tests/data/qasm/corpus/mqt24/${fam}_24q.qasm" raw 0 0 0
    run_case "$bin" "$out" "tests/data/qasm/corpus/mqt24/${fam}_24q.qasm" raw 0 14 16
    run_case "$bin" "$out" "tests/data/qasm/corpus/mqt24/${fam}_24q.qasm" hipsz 1e-6 0 0 --twice
    run_case "$bin" "$out" "tests/data/qasm/corpus/mqt24/${fam}_24q.qasm" hipsz 1e-6 14 16 --twice
  done
  run_case "$bin" "$out" "tests/data/qasm/reject/if_3q.qasm" raw 0 0 0
}

run_matrix "$raw_bin" "$out_dir/new_all.txt"
if [[ -n "$prof_bin" ]]; then
  run_matrix "$prof_bin" "$out_dir/prof_all.txt"
fi

python3 - "$root/tests/data/baseline/stage2_r1_raw.txt" \
          "$root/tests/data/baseline/stage2_r1_hipsz.txt" "$out_dir" <<'PY'
import re, sys

OK_FIELDS = ["n", "codec", "eb", "b", "g", "norm", "digest", "blocks", "rounds", "det"]
CNT_FIELDS = ["enc_raw", "enc_hipsz", "fallbacks"]

def load(path, codec_filter):
    ok, rej = {}, {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("RUN_FAIL"):
            continue
        m = re.match(r"OK case=(\S+) (.*)", line)
        if m:
            fields = dict(kv.split("=", 1) for kv in m.group(2).split())
            if fields.get("codec") != codec_filter:
                continue
            ok[(m.group(1), fields["b"], fields["g"])] = fields
            continue
        m = re.match(r"REJECT case=(\S+) kind=(\S+)", line)
        if m:
            rej[m.group(1)] = m.group(2)
    return ok, rej

def compare(tag, frozen, new, fields):
    ok = True
    for k in sorted(set(frozen) | set(new)):
        if k not in frozen:
            print(f"{tag}: extra case {k}"); ok = False
        elif k not in new:
            print(f"{tag}: missing case {k}"); ok = False
        else:
            for f in fields:
                if frozen[k][f] != new[k][f]:
                    print(f"{tag}: case {k} field {f}: frozen={frozen[k][f]} new={new[k][f]}")
                    ok = False
    return ok

fraw, fh, out = sys.argv[1], sys.argv[2], sys.argv[3]
all_ok = True
# REJECT 行无 codec 字段,冻结清单只记录在 raw 侧 —— 仅比对一次。
_, f_rej = load(fraw, "raw")
_, n_rej = load(out + "/new_all.txt", "raw")
for case in sorted(set(f_rej) | set(n_rej)):
    if f_rej.get(case) != n_rej.get(case):
        print(f"REJECT case={case} frozen={f_rej.get(case)} new={n_rej.get(case)}")
        all_ok = False
for codec, frozen_file in (("raw", fraw), ("hipsz", fh)):
    f_ok, _ = load(frozen_file, codec)
    n_ok, _ = load(out + "/new_all.txt", codec)
    # Release 构建:统计字段未采集,只比数值记录。
    all_ok = compare(codec, f_ok, n_ok, OK_FIELDS) and all_ok
    try:
        p_ok, _ = load(out + "/prof_all.txt", codec)
    except FileNotFoundError:
        continue
    # 统计构建:额外比对编码计数。
    all_ok = compare(codec + "+counts", f_ok, p_ok, OK_FIELDS + CNT_FIELDS) and all_ok

print("verify_baseline:", "OK (frozen baseline reproduced)" if all_ok else "MISMATCH")
sys.exit(0 if all_ok else 1)
PY
