#!/usr/bin/env bash
# 冻结基线只读复核(工具随仓库交付)——分片调度版。
#
# 纪律不变:本脚本绝不写 tests/data/baseline/;文末冻结比对器 heredoc 与判据
# 一字不改;矩阵定义只有一份(matrix_cases),分片任务与完整性预期都由它生成。
# 相对旧串行版的行为差异:
#   - 执行改为分片调度:7 族 × 2 构建 = 14 片,动态队列在设备池上补位,
#     每设备同时至多一片,分片经 --device 钉卡(baseline_dump.cpp,同目录)。
#   - 拒绝例 if_3q 挂 ghz 片,release 与 profiling 两遍各执行一次(每遍 85)。
#   - 每例超时 = max(串行锚点实测同类最慢 ×3, 300s),超时按例失败,不静默不重试。
#   - 中断(SIGINT/SIGTERM)只终止本次任务的分片子进程与在跑用例,日志保留,
#     整体以 143 退出。
#   - 输出目录带时间戳保留为验收产物(旧版临时目录用后即删)。
# 完整性检查在冻结比对器之前(同目录 verify_completeness.py,按构建分别核对
# 每遍 85 例:无缺例/无重例/无 RUN_FAIL/shard 退出码干净),通过后比对器才运行。
# 环境变量:
#   COMPQSIM_VERIFY_DEVICES  逗号分隔设备列表;默认 "0"(单设备 = 原默认体验)。
# 用法(独立模式): utils/correctness/verify_baseline.sh <release-build-dir> [profiling-build-dir]
# 用法(ctest 模式):首参传 compqsim_baseline_dump 二进制路径 —— 自动反推
#   release 构建目录、profiling 取其 ../tmp-profiling,并按运行时可见卡数
#   生成设备列表(COMPQSIM_VERIFY_DEVICES 已设时尊重之)。原
#   scripts/ctest_verify_baseline.sh 包装已折入本分支。
# 依赖: build-dir 内已构建 compqsim_baseline_dump 与 compqsim_cli(设备预检)。
set -o pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source /opt/dtk/env.sh 2>/dev/null || true
export LD_LIBRARY_PATH="/opt/mpi/lib:${LD_LIBRARY_PATH:-}"

rel_arg="${1:?usage: verify_baseline.sh <release-build-dir|release-dump-二进制> [profiling-build-dir]}"
if [[ -f "$rel_arg" ]]; then
  # ctest 模式:从 dump 二进制路径反推构建目录,自动发现可见卡。
  rel_build="$(cd "$(dirname "$rel_arg")" && pwd)"
  prof_build="${2:-$rel_build/../tmp-profiling}"
  cli="$rel_build/compqsim_cli"
  if [[ ! -x "$cli" ]]; then
    echo "verify_baseline: missing $cli" >&2
    exit 2
  fi
  if [[ ! -x "$prof_build/compqsim_baseline_dump" ]]; then
    echo "verify_baseline: missing $prof_build/compqsim_baseline_dump (extended 档先备临时 profiling 构建)" >&2
    exit 2
  fi
  if [[ -z "${COMPQSIM_VERIFY_DEVICES:-}" ]]; then
    vis="$("$cli" --check-config | awk '/^devices \(runtime query\):/ {print $NF; exit}')"
    if ! [[ "$vis" =~ ^[0-9]+$ ]] || (( vis < 1 )); then
      echo "verify_baseline: cannot determine visible device count" >&2
      exit 2
    fi
    export COMPQSIM_VERIFY_DEVICES="$(seq -s, 0 $((vis-1)))"
  fi
else
  rel_build="$rel_arg"
  prof_build="${2:-}"
fi
run_dir="/tmp/compqsim_baseline_verify_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir/logs"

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

# ---- 单一矩阵定义:任务分片与完整性预期均由此生成,不维护第二份枚举 ----
# 每行 spec: kind|qasm|codec|eb|b|g|flags  (kind ∈ ok|reject)
matrix_cases() {
  local fam sz
  for fam in "${mqt_families[@]}"; do
    for sz in 5q 8q; do
      echo "ok|corpus/mqtbench/${fam}_${sz}.qasm|raw|0|0|0|"
      echo "ok|corpus/mqtbench/${fam}_${sz}.qasm|raw|0|4|6|"
      echo "ok|corpus/mqtbench/${fam}_${sz}.qasm|hipszp|1e-6|0|0|--twice"
      echo "ok|corpus/mqtbench/${fam}_${sz}.qasm|hipszp|1e-6|4|6|--twice"
    done
  done
  # 24q digest 档(入库副本,MQT 生成器发布):规模档回归,同族延续。
  for fam in "${mqt_families[@]}"; do
    echo "ok|tests/data/qasm/corpus/mqt24/${fam}_24q.qasm|raw|0|0|0|"
    echo "ok|tests/data/qasm/corpus/mqt24/${fam}_24q.qasm|raw|0|14|16|"
    echo "ok|tests/data/qasm/corpus/mqt24/${fam}_24q.qasm|hipszp|1e-6|0|0|--twice"
    echo "ok|tests/data/qasm/corpus/mqt24/${fam}_24q.qasm|hipszp|1e-6|14|16|--twice"
  done
  echo "reject|tests/data/qasm/reject/if_3q.qasm|raw|0|0|0|"
}
matrix_cases >"$run_dir/matrix.txt"

# ---- 每例超时:串行锚点实测同类最慢 ×3,下限 300s(2026-10-14 锚点耗时表) ----
# 依据:24q:hipszp:14 最慢 randomcircuit 408.5s×3≈1226→1230;其余桶最慢 ≤60.7s,
# ×3 均低于下限,取 300。
case_timeout() {  # codec b class(5q/8q→small,24q→24q)
  local codec=$1 b=$2 cls=$3
  case "${cls}:${codec}:${b}" in
    small:*)        echo 300;;
    24q:raw:0)      echo 300;;
    24q:raw:14)     echo 300;;
    24q:hipszp:0)    echo 300;;
    24q:hipszp:14)   echo 1230;;
    *)              echo 600;;
  esac
}

# ---- 设备列表:解析、去重、越界检查、每卡并行探针 ----
IFS=',' read -ra devices <<<"${COMPQSIM_VERIFY_DEVICES:-0}"
if (( ${#devices[@]} == 0 )); then
  echo "verify_baseline: empty COMPQSIM_VERIFY_DEVICES" >&2
  exit 2
fi
declare -A dev_seen=()
for d in "${devices[@]}"; do
  if [[ ! "$d" =~ ^[0-9]+$ ]]; then
    echo "verify_baseline: invalid device id '$d' in COMPQSIM_VERIFY_DEVICES" >&2
    exit 2
  fi
  if [[ -n "${dev_seen[$d]:-}" ]]; then
    echo "verify_baseline: duplicate device id $d in COMPQSIM_VERIFY_DEVICES" >&2
    exit 2
  fi
  dev_seen[$d]=1
done
cli_bin="$rel_build/compqsim_cli"
if [[ ! -x "$cli_bin" ]]; then
  echo "verify_baseline: missing $cli_bin (device preflight needs compqsim_cli)" >&2
  exit 2
fi
visible="$("$cli_bin" --check-config | awk '/^devices \(runtime query\):/ {print $NF; exit}')"
if ! [[ "$visible" =~ ^[0-9]+$ ]] || (( visible < 1 )); then
  echo "verify_baseline: cannot determine visible device count (compqsim_cli --check-config)" >&2
  exit 2
fi
for d in "${devices[@]}"; do
  if (( d >= visible )); then
    echo "verify_baseline: device $d out of range (visible devices: $visible)" >&2
    exit 2
  fi
done
probe_t0=$(date +%s.%N)
for d in "${devices[@]}"; do
  (
    "$raw_bin" "$root/corpus/mqtbench/ghz_5q.qasm" raw 0 0 0 --device "$d" \
      >"$run_dir/probe_dev${d}.txt" 2>/dev/null
    echo $? >"$run_dir/probe_dev${d}.rc"
  ) &
done
wait
probe_fail=0
for d in "${devices[@]}"; do
  prc="$(cat "$run_dir/probe_dev${d}.rc")"
  if [[ "$prc" != 0 ]] || ! grep -q '^OK ' "$run_dir/probe_dev${d}.txt"; then
    echo "verify_baseline: device $d probe failed (rc=$prc, log: $run_dir/probe_dev${d}.txt)" >&2
    probe_fail=1
  fi
done
if (( probe_fail )); then
  exit 2
fi
probe_wall=$(awk -v a="$probe_t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f",b-a}')
echo "verify_baseline: devices=[${devices[*]}] visible=$visible probe_wall_s=$probe_wall"

# ---- 分片:族 × 遍;拒绝例挂 ghz 片;慢族(randomcircuit)两片排队列最前 ----
gen_specs() {  # pass ∈ rel|prof → 生成 spec.<pass>_<fam>.txt
  local pass=$1 fam line kind qasm codec eb b g flags file tf
  for fam in "${mqt_families[@]}"; do
    : >"$run_dir/spec.${pass}_${fam}.txt"
  done
  while IFS='|' read -r kind qasm codec eb b g flags; do
    file="$(basename "$qasm")"; tf="${file%.qasm}"
    fam="${tf%_5q}"; fam="${fam%_8q}"; fam="${fam%_24q}"
    if [[ "$fam" == "$tf" ]]; then fam=ghz; fi  # 拒绝例(if_3q)挂 ghz 片
    echo "${kind}|${qasm}|${codec}|${eb}|${b}|${g}|${flags}" >>"$run_dir/spec.${pass}_${fam}.txt"
  done <"$run_dir/matrix.txt"
}
gen_specs rel
if [[ -n "$prof_bin" ]]; then
  gen_specs prof
fi

run_shard() {  # task bin dev log specfile —— 经 & 作为子 shell 运行
  local task="$1" bin="$2" dev="$3" log="$4" specfile="$5"
  local t0 t1 rc kind qasm codec eb b g flags tmo start ms case_pid= fail=0 n=0 cls expected
  t0=$(date +%s.%N)
  trap '[[ -n "${case_pid:-}" ]] && kill -TERM "$case_pid" 2>/dev/null; exit 143' INT TERM
  while IFS='|' read -r kind qasm codec eb b g flags; do
    [[ -n "$kind" ]] || continue
    cls=small; [[ "$qasm" == *_24q.qasm ]] && cls=24q
    tmo="$(case_timeout "$codec" "$b" "$cls")"
    start=$(date +%s.%N)
    timeout -k 30 "$tmo" "$bin" "$root/$qasm" "$codec" "$eb" "$b" "$g" \
      --device "$dev" $flags >>"$log" 2>/dev/null &
    case_pid=$!
    wait "$case_pid"
    rc=$?
    case_pid=
    ms=$(awk -v a="$start" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f",(b-a)*1000}')
    n=$((n+1))
    expected=0; [[ "$kind" == reject ]] && expected=3
    if (( rc != expected )); then
      echo "RUN_FAIL rc=$rc $qasm $codec $b $g" >>"$log"
      fail=$((fail+1))
    fi
    echo "CASE_MS task=$task dev=$dev case=$(basename "$qasm") codec=$codec b=$b g=$g rc=$rc ms=$ms" >>"$log"
  done <"$specfile"
  t1=$(date +%s.%N)
  echo "SHARD task=$task dev=$dev rc=$(( fail == 0 ? 0 : 1 )) wall_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f",b-a}') cases=$n fail=$fail" >>"$log"
  exit $(( fail == 0 ? 0 : 1 ))
}

# 队列顺序:randomcircuit 两片最前,其余按矩阵族序;串行 = 设备池只有一张卡。
shard_order=(randomcircuit ghz wstate qft qftentangled qaoa vqe_su2)
queue=()
for fam in "${shard_order[@]}"; do queue+=("rel_${fam}"); done
if [[ -n "$prof_bin" ]]; then
  for fam in "${shard_order[@]}"; do queue+=("prof_${fam}"); done
fi

cleanup_and_exit() {
  echo "verify_baseline: interrupted; terminating shard runners (logs preserved in $run_dir)" >&2
  local p
  for p in $(jobs -p); do kill -TERM "$p" 2>/dev/null; done
  wait
  exit 143
}
trap cleanup_and_exit INT TERM

declare -A pid_task pid_dev
free_devices=("${devices[@]}")
sched_t0=$(date +%s.%N)
while (( ${#queue[@]} > 0 || ${#pid_task[@]} > 0 )); do
  while (( ${#queue[@]} > 0 && ${#free_devices[@]} > 0 )); do
    dev="${free_devices[0]}"
    if [[ ! "$dev" =~ ^[0-9]+$ ]]; then
      free_devices=("${free_devices[@]:1}")
      continue  # 防御:池内混入空/脏设备号时不派片,直接丢弃该槽位
    fi
    task="${queue[0]}"; queue=("${queue[@]:1}")
    free_devices=("${free_devices[@]:1}")
    pass="${task%%_*}"; fam="${task#*_}"
    bin="$raw_bin"; [[ "$pass" == prof ]] && bin="$prof_bin"
    run_shard "$task" "$bin" "$dev" "$run_dir/logs/${task}.txt" "$run_dir/spec.${task}.txt" &
    pid_task[$!]="$task"
    pid_dev[$!]="$dev"
    echo "launch task=$task dev=$dev pid=$!" >>"$run_dir/schedule.txt"
  done
  (( ${#pid_task[@]} > 0 )) || continue
  finished=""
  wait -n -p finished || true
  [[ -n "${finished:-}" ]] || continue
  if [[ -z "${pid_task[$finished]:-}" ]]; then
    continue  # 非本调度器启动的残留子进程(wait -n 可能返回外来 pid),跳过
  fi
  wait "$finished"
  rc=$?
  echo "finish task=${pid_task[$finished]} pid=$finished rc=$rc" >>"$run_dir/schedule.txt"
  free_devices+=("${pid_dev[$finished]}")
  unset "pid_task[$finished]" "pid_dev[$finished]"
done
trap - INT TERM
sched_wall=$(awk -v a="$sched_t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f",b-a}')
echo "verify_baseline: scheduler wall_s=$sched_wall (含设备预检 ${probe_wall}s)"
echo "verify_baseline: run artifacts: $run_dir"
grep -h '^SHARD ' "$run_dir/logs/"*.txt | sort

# ---- 完整性检查(位于冻结比对器之前):按构建分别核对每遍 85 例 ----
passes="rel"
[[ -n "$prof_bin" ]] && passes="rel prof"
if ! python3 "$root/utils/correctness/verify_completeness.py" "$run_dir" $passes; then
  exit 1
fi

# ---- 按矩阵族序确定性拼接,只取记录行,喂给原封不动的冻结比对器 ----
: >"$run_dir/new_all.txt"
for fam in ghz wstate qft qftentangled qaoa vqe_su2 randomcircuit; do
  grep -hE '^(OK|REJECT) ' "$run_dir/logs/rel_${fam}.txt" >>"$run_dir/new_all.txt"
done
if [[ -n "$prof_bin" ]]; then
  : >"$run_dir/prof_all.txt"
  for fam in ghz wstate qft qftentangled qaoa vqe_su2 randomcircuit; do
    grep -hE '^(OK|REJECT) ' "$run_dir/logs/prof_${fam}.txt" >>"$run_dir/prof_all.txt"
  done
fi

python3 - "$root/tests/data/baseline/stage2_r1_raw.txt" \
          "$root/tests/data/baseline/stage2_r1_hipszp.txt" "$run_dir" <<'PY'
import re, sys

OK_FIELDS = ["n", "codec", "eb", "b", "g", "norm", "digest", "blocks", "rounds", "det"]
CNT_FIELDS = ["enc_raw", "enc_hipszp", "fallbacks"]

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
for codec, frozen_file in (("raw", fraw), ("hipszp", fh)):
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
exit $?
