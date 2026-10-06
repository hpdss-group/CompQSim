#!/usr/bin/env bash
# Local read-only observations; not a remote RDMA/RCCL pass verdict.
set -u
if [[ ${1:-} == --help ]];then echo 'Usage: check_network.sh (local read-only checks; run per-node)';exit 0;fi
probe() {
 local tool=$1;shift
 if command -v "$tool" >/dev/null 2>&1;then
  printf '\n[OBSERVE] %s\n' "$tool"
  "$tool" "$@" || printf '[WARN] %s failed; inspect output\n' "$tool"
 else printf '[SKIP] %s unavailable\n' "$tool";fi
}
probe ip -br link
probe ip -br addr
probe ip route
probe ibstat
probe ibv_devinfo
probe rdma link show
probe ibdev2netdev
probe show_gids
printf '\nNo end-to-end verdict: test peer IP/bootstrap, RDMA and RCCL independently.\n'
