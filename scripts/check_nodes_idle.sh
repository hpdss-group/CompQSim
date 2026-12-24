#!/usr/bin/env bash
# 节点空闲硬前置(计划 Step 5):逐节点检查 DCU 利用率与进程负载。
# 任一节点 HCU 利用率超过阈值(COMPQSIM_IDLE_MAX_USE_PCT,默认 5%)或
# 存在非基线高 CPU 进程即拒绝开始性能测量(退出码 1)。
# 证据落 exp/logs/idle-check-<ts>.log(stdout 同步打印结论行)。
#
# 用法:
#   bash scripts/check_nodes_idle.sh [host1 host2 ...]
# 无参数时仅检查本机;参数为远端主机(经 ssh 非交互探测,
# ssh 不可达本身即拒绝)。
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
threshold="${COMPQSIM_IDLE_MAX_USE_PCT:-5}"
ts="$(date +%Y%m%d-%H%M%S)"
logdir="$root/exp/logs"
mkdir -p "$logdir"
log="$logdir/idle-check-$ts.log"

check_one() {  # label, ssh-target-or-empty
  local label="$1" target="$2"
  local probe='
    echo "host=$(hostname)"
    if command -v hy-smi >/dev/null 2>&1; then
      hy-smi --showuse 2>/dev/null | grep -E "HCU\\[[0-9]+\\]" || echo "hy-smi: no HCU lines"
    else
      echo "hy-smi: NOT FOUND"
    fi
    uptime
    ps -eo pcpu,comm --sort=-pcpu | head -6
  '
  echo "== $label ==" | tee -a "$log"
  local out
  if [[ -n "$target" ]]; then
    out="$(timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=8 "$target" "bash -s" <<<"$probe" 2>&1)"
    local rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "$label: ssh probe failed rc=$rc" | tee -a "$log"
      echo "$out" | tee -a "$log"
      return 1
    fi
  else
    out="$(bash -c "$probe" 2>&1)"
  fi
  echo "$out" | tee -a "$log"
  # 利用率超阈值判定(任一卡)。
  local worst
  worst="$(echo "$out" | grep -oE 'HCU use \(%\): [0-9.]+' | grep -oE '[0-9.]+$' | sort -rn | head -1)"
  if [[ -z "$worst" ]]; then
    echo "$label: FAIL (no HCU usage readings)" | tee -a "$log"
    return 1
  fi
  # 浮点比较走 awk。
  if awk -v w="$worst" -v t="$threshold" 'BEGIN{exit !(w > t)}'; then
    echo "$label: FAIL (worst HCU use ${worst}% > ${threshold}%)" | tee -a "$log"
    return 1
  fi
  # 非基线高 CPU 进程:pcpu >= 50 的行(基线自身除外由评审结合日志判断)。
  local hot
  hot="$(echo "$out" | awk 'NR>1 && ($1+0) >= 50 {print}')"
  if [[ -n "$hot" ]]; then
    echo "$label: FAIL (hot processes >=50% CPU:)" | tee -a "$log"
    echo "$hot" | tee -a "$log"
    return 1
  fi
  echo "$label: IDLE (worst HCU ${worst}%, threshold ${threshold}%)" | tee -a "$log"
  return 0
}

fail=0
check_one "local" "" || fail=1
for host in "$@"; do
  check_one "$host" "$host" || fail=1
done

echo "idle-check log: $log" | tee -a "$log"
if [[ $fail -ne 0 ]]; then
  echo "check_nodes_idle: NOT IDLE (threshold ${threshold}%) — refuse performance measurement" | tee -a "$log"
  exit 1
fi
echo "check_nodes_idle: ALL IDLE (threshold ${threshold}%)" | tee -a "$log"
