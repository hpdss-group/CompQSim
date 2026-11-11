#!/usr/bin/env bash
# 多节点验收(只核查、运行、收集证据;不部署 —— 本集群 /workspace 为
# 同一 NFS 导出,二进制同路径;非共享存储环境的部署属独立运维步骤,
# 不在本仓库脚本内)。用法:
#   scripts/run_dist_multinode.sh [hostfile] [release-build] [debug-build]
# 缺省 build/hip-release 与 build/hip-debug；仍可显式传入旧版构建目录。
# hostfile 条目形如 "10.18.133.80 slots=8"(IP + slots,不含端口);缺省
# hostfile 与 SSH 端点均取自 scripts/cluster.env 唯一真实源(端口经
# COMPQSIM_MPI_SSH_AGENT 传给 PRRTE)。
# 每腿输出 PASS/FAIL/NOT_RUN(原因);绝不静默缩小矩阵 —— 资源不足的
# 目标规模记 NOT_RUN,不冒充全绿。任何 FAIL → 总体非零退出。
# 网络/环境事实:跨节点数据面走默认 UCX(pml ob1 在本系统
# 跨节点 MPI_Init 挂起);节点间共享 NFS(/workspace 同一导出);节点
# 入口/端口见 scripts/cluster.env。
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 网络端点唯一真实源入口(数据在其 source 的 cluster.env)
. "$root/scripts/env.sh" || { echo "run_dist_multinode: 无法 source scripts/env.sh(唯一真实源)" >&2; exit 2; }
hostfile="${1:-${COMPQSIM_HOSTFILE:-}}"
[[ -n "$hostfile" ]] || { echo "usage: run_dist_multinode.sh [hostfile] [release-build] [debug-build](缺省 hostfile 取 cluster.env 的 COMPQSIM_HOSTFILE)" >&2; exit 2; }
rel_build="${2:-$root/build/hip-release}"
debug_build="${3:-$root/build/hip-debug}"
ssh_agent="${COMPQSIM_MPI_SSH_AGENT:-ssh -p ${COMPQSIM_SSH_PORT:-} ${COMPQSIM_SSH_OPTS:-}}"
# 端点缺失守卫(变量化,与 run_mpi.sh 同口径):未显式给 agent 且无端口
# 即视为缺失 —— 组合出 "ssh -p  -o ..." 之类悬空参数的字符串不在此判定。
if [[ -z "${COMPQSIM_MPI_SSH_AGENT}" && -z "${COMPQSIM_SSH_PORT:-}" ]]; then
  echo "run_dist_multinode: SSH 端点缺失(source scripts/env.sh 或设 COMPQSIM_MPI_SSH_AGENT/COMPQSIM_SSH_PORT)" >&2
  exit 2
fi
run_mpi="$root/tests/mpi/run_mpi.sh"
logdir="$(mktemp -d /tmp/compqsim-multinode.XXXXXX)"
verdicts="$logdir/verdicts.txt"
: > "$verdicts"

set +u
source /opt/dtk/env.sh 2>/dev/null || true
set -u
export LD_LIBRARY_PATH="/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export ASAN_OPTIONS=detect_leaks=0

# ---- 解析 hostfile ----
hosts=(); slots=()
while read -r h s; do
  [[ -z "${h:-}" || "$h" == \#* ]] && continue
  hosts+=("$h"); slots+=("${s:-slots=1}")
done < "$hostfile"
if [[ ${#hosts[@]} -lt 2 ]]; then
  echo "run_dist_multinode: hostfile needs >= 2 hosts" >&2
  exit 2
fi
h0="${hosts[0]}"; h1="${hosts[1]}"
s0="${slots[0]#slots=}"; s1="${slots[1]#slots=}"
node0="$(awk '{print $1}' <<<"$h0")"; node1="$(awk '{print $1}' <<<"$h1")"
hf2="$logdir/hostfile-2n"; { echo "$node0 slots=$s0"; echo "$node1 slots=$s1"; } > "$hf2"
# 每节点 1 rank 的拆分 hostfile(协议错误/隔离腿:两 rank 强制分跨节点)
hf_split="$logdir/hostfile-split"; { echo "$node0 slots=1"; echo "$node1 slots=1"; } > "$hf_split"

verdict() {  # verdict <LEG> <PASS|FAIL|NOT_RUN> <detail>
  printf '%s|%s|%s\n' "$1" "$2" "$3" | tee -a "$verdicts"
  [[ "$2" == "FAIL" ]] && failed=1
}
failed=0

remote() {  # remote <host> <cmd...>(端点取自 cluster.env 唯一真实源)
  timeout 20 ssh -p "${COMPQSIM_SSH_PORT}" ${COMPQSIM_SSH_OPTS} "${COMPQSIM_SSH_USER}@$1" "${@:2}" 2>/dev/null
}

leftovers_on() {  # leftovers_on <host> <pattern> → 输出残留进程数
  # 首字符括号化:避免 pgrep -f 匹配到检查命令自身(自引用污染)。
  local pat="$2"
  local guarded="[${pat:0:1}]${pat:1}"
  remote "$1" "pgrep -fc '$guarded' || true"
}

echo "==> preflight (read-only; 节点=${hosts[*]}; 日志=$logdir)"
pf_ok=1
local_mpi_version="$(mpirun --version | head -1)"
for h in "${hosts[@]}"; do
  ip="$(awk '{print $1}' <<<"$h")"
  host_name="$(remote "$ip" hostname || true)"
  mpi_v="$(remote "$ip" /opt/mpi/bin/mpirun --version 2>/dev/null | head -1 || true)"
  dri="$(remote "$ip" 'ls /dev/dri 2>/dev/null | grep -c render' || echo 0)"
  dtk="$(remote "$ip" 'test -d /opt/dtk-26.04 && echo yes || echo no')"
  exe_ok="$(remote "$ip" "test -x '$rel_build/compqsim_dist_tests' && echo yes || echo no")"
  shared="$(remote "$ip" 'grep -c "shared_md0.*workspace\|workspace.*nfs" /proc/mounts' || echo 0)"
  echo "    $ip: host=$host_name mpi=[$mpi_v] cards=$dri dtk=$dtk exe=$exe_ok shared_wk=$shared"
  [[ -z "$host_name" ]] && pf_ok=0
  [[ "$mpi_v" != "$local_mpi_version" ]] && pf_ok=0
  [[ "$dtk" != "yes" ]] && pf_ok=0
  [[ "$exe_ok" != "yes" ]] && pf_ok=0
done
if [[ $pf_ok -ne 1 ]]; then
  verdict preflight FAIL "node checks mismatch (see above)"
  exit 1
fi
verdict preflight PASS "identity/mpi/dtk/exe ok on ${#hosts[@]} nodes"

export COMPQSIM_MPI_SSH_AGENT="$ssh_agent"

# ---- 腿A:拓扑与统一执行路径(np=4:每节点 2,块/交错映射都可判定)----
echo "==> leg A: topology (block + cyclic mapping, np=4)"
np_top=4  # 每节点 2:块/交错都可判定(2 节点 × 2)
{ echo "$node0 slots=2"; echo "$node1 slots=2"; } > "$logdir/hf-top"
export COMPQSIM_MPI_HOSTFILE="$logdir/hf-top"
export COMPQSIM_MPI_MAPBY=""
COMPQSIM_MPI_TIMEOUT=120 bash "$run_mpi" "$np_top" "$rel_build/compqsim_topology_driver" \
  > "$logdir/topo-block.log" 2>&1
rc=$?
block_ok=$(python3 - "$logdir/topo-block.log" 2 <<'PY'
import sys
lines = [l for l in open(sys.argv[1]) if l.startswith("TOPO")]
ok = len(lines) == 4
for l in lines:  # 块映射(slots=2):node_id == rank // 2,local 域大小 2
    r = int(l.split("rank=")[1].split()[0])
    n = int(l.split("node=")[1].split()[0])
    ls = int(l.split("local=")[1].split("/")[1].split()[0])
    ok = ok and n == r // 2 and ls == 2
print("ok" if ok else "bad")
PY
)
if [[ $rc -eq 0 && "$block_ok" == "ok" ]]; then
  verdict topology-block PASS "node_count==2, node_id==rank/2, local_size==2"
else
  verdict topology-block FAIL "rc=$rc block=$block_ok (log: topo-block.log)"
fi
export COMPQSIM_MPI_MAPBY="node"
COMPQSIM_MPI_TIMEOUT=120 bash "$run_mpi" "$np_top" "$rel_build/compqsim_topology_driver" \
  > "$logdir/topo-cyclic.log" 2>&1
rc=$?
cyclic_ok=$(python3 - "$logdir/topo-cyclic.log" <<'PY'
import sys
lines = [l for l in open(sys.argv[1]) if l.startswith("TOPO")]
ok = len(lines) == 4
for l in lines:  # 交错:node_id == rank % 2
    r = int(l.split("rank=")[1].split()[0]); n = int(l.split("node=")[1].split()[0])
    ok = ok and n == r % 2
print("ok" if ok else "bad")
PY
)
export COMPQSIM_MPI_MAPBY=""
if [[ $rc -eq 0 && "$cyclic_ok" == "ok" ]]; then
  verdict topology-cyclic PASS "node_id==rank%2 under --map-by node (无 rank/卡数 隐含假设)"
else
  verdict topology-cyclic FAIL "rc=$rc cyclic=$cyclic_ok (log: topo-cyclic.log)"
fi

# ---- 腿B:数值矩阵 ----
echo "==> leg B: numeric matrix"
export COMPQSIM_MPI_HOSTFILE="$hf2"
np2=$((s0 + s1))
if [[ $s0 -ge 4 && $s1 -ge 4 ]]; then
  COMPQSIM_MPI_TIMEOUT=600 bash "$run_mpi" "$np2" "$rel_build/compqsim_dist_tests" \
    > "$logdir/dist-2node.log" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]]; then
    verdict numeric-2node-"$np2" PASS "dist tests green at np=$np2 (${s0}+${s1})"
  else
    verdict numeric-2node-"$np2" FAIL "rc=$rc (log: dist-2node.log)"
  fi
else
  verdict numeric-2node-"$np2" NOT_RUN "slots<4 per node (${s0}+${s1})"
fi
if [[ $s0 -ge 8 && $s1 -ge 8 ]]; then
  COMPQSIM_MPI_TIMEOUT=600 bash "$run_mpi" 16 "$rel_build/compqsim_dist_tests" \
    > "$logdir/dist-2x8.log" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]]; then
    verdict numeric-2x8 PASS "dist tests green at np=16 (2x8)"
  else
    verdict numeric-2x8 FAIL "rc=$rc (log: dist-2x8.log)"
  fi
else
  verdict numeric-2x8 NOT_RUN "cards<8 per node (${s0}/${s1} slots)"
fi
# np 无关性:同计划 digest,单节点 np=8 vs 双节点 np=8
qasm="$root/tests/data/qasm/corpus/mqt24/ghz_24q.qasm"
if [[ -x "$rel_build/compqsim_baseline_dump" && -r "$qasm" ]]; then
  unset COMPQSIM_MPI_HOSTFILE
  COMPQSIM_MPI_TIMEOUT=300 bash "$run_mpi" 8 "$rel_build/compqsim_baseline_dump" \
    "$qasm" raw 0 16 22 > "$logdir/digest-1n.log" 2>&1
  export COMPQSIM_MPI_HOSTFILE="$hf2"
  COMPQSIM_MPI_TIMEOUT=300 bash "$run_mpi" 8 "$rel_build/compqsim_baseline_dump" \
    "$qasm" raw 0 16 22 > "$logdir/digest-2n.log" 2>&1
  d1="$(grep -oE 'digest=[0-9a-f]+' "$logdir/digest-1n.log" | head -1)"
  d2="$(grep -oE 'digest=[0-9a-f]+' "$logdir/digest-2n.log" | head -1)"
  if [[ -n "$d1" && "$d1" == "$d2" ]]; then
    verdict np-independence PASS "same-plan digest identical across 1-node/2-node np=8 ($d1)"
  else
    verdict np-independence FAIL "digest mismatch: 1n=$d1 2n=$d2"
  fi
else
  verdict np-independence NOT_RUN "baseline_dump or corpus missing"
fi

# ---- 腿C:隔离 / 借用 / 失败路径 / 超时 ----
echo "==> leg C: isolation / borrowed / failure paths / timeout"
export COMPQSIM_MPI_HOSTFILE="$hf_split"
COMPQSIM_MPI_TIMEOUT=120 bash "$run_mpi" 2 "$rel_build/compqsim_comm_isolation_tests" \
  > "$logdir/isolation.log" 2>&1
rc=$?
if [[ $rc -eq 0 ]]; then
  verdict comm-isolation PASS "caller tag-7 WORLD traffic + library exchange intact"
else
  verdict comm-isolation FAIL "rc=$rc (log: isolation.log)"
fi
COMPQSIM_MPI_TIMEOUT=120 bash "$run_mpi" 2 "$rel_build/compqsim_mpi_borrowed_tests" \
  > "$logdir/borrowed.log" 2>&1
rc=$?
if [[ $rc -eq 0 ]]; then
  verdict borrowed-cross-node PASS "library finalize keeps caller WORLD comms usable"
else
  verdict borrowed-cross-node FAIL "rc=$rc (log: borrowed.log)"
fi
# 穿真实交换实现的失败(Release):dst 越界 → 作业级 Abort(非零退出 +
# ABORT-MARKER + 无残留进程;不要求各 rank 相同退出码)。
COMPQSIM_MPI_TIMEOUT=90 bash "$run_mpi" 2 "$rel_build/compqsim_exchange_abort_driver" \
  > "$logdir/abort.log" 2>&1
rc=$?
sleep 5  # MPI_Abort 的级联终止宽限
marker="$(grep -c ABORT-MARKER "$logdir/abort.log" || true)"
left0="$(leftovers_on "$node0" compqsim_exchange_abort_driver)"
left1="$(leftovers_on "$node1" compqsim_exchange_abort_driver)"
if [[ $rc -ne 0 && "$marker" -ge 1 && "$left0" == "0" && "$left1" == "0" ]]; then
  verdict exchange-abort PASS "job nonzero rc=$rc, marker present, no leftover procs"
else
  verdict exchange-abort FAIL "rc=$rc marker=$marker leftovers=$left0/$left1 (log: abort.log)"
fi
# 跨节点协议错误(契约构建):wire fault 两 rank 分跨两节点。
export COMPQSIM_MPI_HOSTFILE="$hf_split"
if [[ -x "$debug_build/compqsim_wire_fault_tests" ]]; then
  COMPQSIM_MPI_TIMEOUT=120 bash "$run_mpi" 2 "$debug_build/compqsim_wire_fault_tests" all \
    > "$logdir/wire-fault.log" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]]; then
    verdict wire-fault-cross-node PASS "all detectable corruptions rejected across nodes"
  else
    verdict wire-fault-cross-node FAIL "rc=$rc (log: wire-fault.log)"
  fi
else
  verdict wire-fault-cross-node NOT_RUN "debug wire_fault binary missing"
fi
# 挂起 + 超时:rc=124 + 超时后远端进程清理。
export COMPQSIM_MPI_HOSTFILE="$hf2"
COMPQSIM_MPI_TIMEOUT=15 bash "$run_mpi" 2 "$rel_build/compqsim_hang_driver" \
  > "$logdir/hang.log" 2>&1
rc=$?
sleep 8  # 给 launcher 清理窗口
hang_left0="$(leftovers_on "$node0" compqsim_hang_driver)"
hang_left1="$(leftovers_on "$node1" compqsim_hang_driver)"
if [[ "$hang_left0" != "0" || "$hang_left1" != "0" ]]; then
  # 安全清理 + 记录环境缺陷(不冒充通过)
  for h in "$node0" "$node1"; do remote "$h" "pkill -9 -f compqsim_hang_driver || true"; done
  verdict timeout-cleanup FAIL "launcher left remote processes (cleaned manually; logs: hang.log)"
elif [[ $rc -eq 124 ]]; then
  verdict timeout-cleanup PASS "rc=124 and no remote leftovers after grace period"
else
  verdict timeout-cleanup FAIL "expected rc=124 got $rc (log: hang.log)"
fi

# ---- 腿D:四节点冒烟(仅当 hostfile ≥4) ----
echo "==> leg D: 4-node smoke"
if [[ ${#hosts[@]} -ge 4 ]]; then
  hf_all="$logdir/hostfile-all"; : > "$hf_all"
  for i in "${!hosts[@]}"; do echo "$(awk '{print $1}' <<<"${hosts[$i]}") slots=1" >> "$hf_all"; done
  export COMPQSIM_MPI_HOSTFILE="$hf_all"
  COMPQSIM_MPI_TIMEOUT=120 bash "$run_mpi" "${#hosts[@]}" "$rel_build/compqsim_topology_driver" \
    > "$logdir/topo-4n.log" 2>&1
  rc=$?
  n_ok=$(python3 - "$logdir/topo-4n.log" "${#hosts[@]}" <<'PY'
import sys
lines = [l for l in open(sys.argv[1]) if l.startswith("TOPO")]
nodes = {l.split("node=")[1].split()[0] for l in lines}
print("ok" if len(lines) == int(sys.argv[2]) and len(nodes) == int(sys.argv[2]) else "bad")
PY
)
  if [[ $rc -eq 0 && "$n_ok" == "ok" ]]; then
    verdict smoke-4node PASS "node_count==${#hosts[@]}, one rank per node"
  else
    verdict smoke-4node FAIL "rc=$rc layout=$n_ok (log: topo-4n.log)"
  fi
else
  verdict smoke-4node NOT_RUN "hostfile has ${#hosts[@]} < 4 nodes"
fi

# ---- 汇总 ----
echo "==> verdicts ($verdicts):"
cat "$verdicts"
pass_n=$(grep -c '|PASS|' "$verdicts" || true)
fail_n=$(grep -c '|FAIL|' "$verdicts" || true)
notrun_n=$(grep -c '|NOT_RUN|' "$verdicts" || true)
echo "run_dist_multinode: PASS=$pass_n FAIL=$fail_n NOT_RUN=$notrun_n (logs: $logdir)"
if [[ "$failed" != "0" ]]; then
  exit 1
fi
exit 0
