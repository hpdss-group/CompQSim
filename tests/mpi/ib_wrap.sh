#!/usr/bin/env bash
# 跨节点启动垫片(run_mpi.sh 跨节点时插在 mpirun 与真实可执行之间):把 UCX
# 数据面钉在本节点的 IB 设备上,是全仓唯一的跨节点网络路径——不回退
# RoCE/管理网/默认设备枚举,无可用 IB 设备时直接报错退出。
# IB 子网取自唯一真实源 scripts/cluster.env 的 BUS_SUBNET;IB 网卡名与
# HCA 编号各节点不同,故按"带 BUS_SUBNET 地址的网卡 -> ibdev2netdev 的
# Up 映射"逐节点自动判定,最后 exported UCX_NET_DEVICES=<hca>:1。
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$here/../../scripts/cluster.env"

dev="$(ip -br addr show up 2>/dev/null | awk -v pfx="${BUS_SUBNET}" '{for (i = 3; i <= NF; ++i) if (index($i, pfx) == 1) {print $1; exit}}')"
if [[ -z "$dev" ]]; then
  echo "ib_wrap: 本节点无 ${BUS_SUBNET}x 地址的 IB 网卡,拒绝回退非 IB 路径" >&2
  exit 127
fi
hca_port="$(ibdev2netdev 2>/dev/null | awk -v d="$dev" '$5 == d && $6 == "(Up)" {print $1 ":" $3; exit}')"
if [[ -z "$hca_port" ]]; then
  echo "ib_wrap: IB 网卡 $dev 在 ibdev2netdev 无 Up 的 HCA 映射,拒绝回退非 IB 路径" >&2
  exit 127
fi
export UCX_NET_DEVICES="${hca_port}"
exec "$@"
