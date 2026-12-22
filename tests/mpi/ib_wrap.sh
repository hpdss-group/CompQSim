#!/usr/bin/env bash
# 跨节点启动垫片(run_mpi.sh 跨节点时插在 mpirun 与真实可执行之间):把 UCX
# 数据面钉在本节点的 IB 设备上,是全仓唯一的跨节点网络路径——不回退
# RoCE/管理网/默认设备枚举,无可用 IB 设备时直接报错退出。
# IB 子网取自唯一真实源 scripts/cluster.env 的 BUS_SUBNET;IB 网卡名与
# HCA 编号各节点不同,故按"带 BUS_SUBNET 地址的网卡 -> ibdev2netdev 的
# Up 映射"逐节点自动判定,最后导出 UCX_NET_DEVICES / NCCL_IB_HCA=<hca>:1、
# NCCL_SOCKET_IFNAME=<oob_if> 并抬升 ulimit -n 65536。
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$here/../../scripts/cluster.env"

dev="$(ip -br addr show up 2>/dev/null | awk -v pfx="${BUS_SUBNET}" '{for (i = 3; i <= NF; ++i) if (index($i, pfx) == 1) {print $1; exit}}')"
if [[ -z "$dev" ]]; then
  echo "ib_wrap: 本节点无 ${BUS_SUBNET}x 地址的 IB 网卡,拒绝回退非 IB 路径" >&2
  exit 127
fi
# 对齐 scripts/env.sh 的 unset 语义:清除远端容器可能残留的旧 RCCL/HSA 变量,
# 仅保留启动端显式导出的可选覆写项。
unset NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_RUNTIME_CONNECT \
      NCCL_NET_SHARED_BUFFERS NCCL_BUFFSIZE
[[ "${_COMPQSIM_KEEP_GDR_LEVEL:-}" == "1" ]] || unset NCCL_NET_GDR_LEVEL
[[ "${_COMPQSIM_KEEP_NET_CH:-}" == "1" ]] || unset NCCL_NCHANNELS_PER_NET_PEER
[[ "${_COMPQSIM_KEEP_FINE_GRAIN:-}" == "1" ]] || unset HSA_FORCE_FINE_GRAIN_PCIE
unset _COMPQSIM_KEEP_GDR_LEVEL _COMPQSIM_KEEP_NET_CH _COMPQSIM_KEEP_FINE_GRAIN

# 非交互 ssh 远端 rank 默认继承 ulimit -Sn=1024,32/64 rank 会在 round 7 触发 EMFILE;
# 每 rank 主动抬升软上限至 65536(非 root 时截断到当前硬上限)。
if [[ "$(id -u)" == "0" ]]; then
  ulimit -n 65536 2>/dev/null || true
else
  _ib_hn="$(ulimit -Hn 2>/dev/null || echo 1024)"
  if [[ "$_ib_hn" == "unlimited" ]] || (( _ib_hn >= 65536 )); then
    ulimit -Sn 65536 2>/dev/null || true
  else
    ulimit -Sn "$_ib_hn" 2>/dev/null || true
  fi
fi

hca_port="$(ibdev2netdev 2>/dev/null | awk -v d="$dev" '$5 == d && $6 == "(Up)" {print $1 ":" $3; exit}')"
if [[ -z "$hca_port" ]]; then
  echo "ib_wrap: IB 网卡 $dev 在 ibdev2netdev 无 Up 的 HCA 映射,拒绝回退非 IB 路径" >&2
  exit 127
fi
export UCX_NET_DEVICES="${hca_port}"
# 钉死与业务 IB 同网段的单一活跃 HCA(防止双 IB 节点如 .84 枚举到另一张卡导致 ncclCommInitRank 崩溃)。
export NCCL_IB_HCA="${NCCL_IB_HCA:-${hca_port}}"
# 绑定管理网口(避免选中 docker0 / clashctl 等虚拟接口);未显式指定且无 10.18.133. 时排除虚口与 IB 口。
if [[ -z "${NCCL_SOCKET_IFNAME:-}" ]]; then
  oob_if="$(ip -o -4 addr show 2>/dev/null | awk -v s="${COMPQSIM_OOB_SUBNET:-10.18.133.}" '$4 ~ "^"s {print $2; exit}')"
  if [[ -n "$oob_if" ]]; then
    export NCCL_SOCKET_IFNAME="$oob_if"
  else
    export NCCL_SOCKET_IFNAME="^lo,docker,clashctl,${dev}"
  fi
fi
exec "$@"
