#!/bin/bash
# 每进程 NUMA 绑定启动器(用法: launch_with_binding.sh <LOCAL_RANK> <命令...>)
# 按 LOCAL_RANK 查 NUMA_MAP 绑定 CPU/内存节点后执行。
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster.env"
IFS=',' read -ra numa_map <<< "${NUMA_MAP}"
_n=$(tr ',' '\n' <<< "${HIP_VISIBLE_DEVICES}" | wc -l)
if [[ ${#numa_map[@]} -ne ${_n} ]]; then
    echo "[binding] WARN: NUMA_MAP(${#numa_map[@]}) != HIP_VISIBLE_DEVICES(${_n})" >&2
fi
export HIP_VISIBLE_DEVICES

# These variables should be modified according to the environment of the machine you are using.
# Please choose one from [local, wz, 508-shca, 508-mlnx, 811-shca].(local = this machine, measured)

# local (this machine: 2x Hygon C86-4G 7495, 8x BW200; card->NUMA measured 2026-09-21: 0->3 1->1 2->1 3->0 4->7 5->5 6->5 7->4)
# = cluster.env 当前值: HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" NUMA_MAP="3,1,1,0,7,5,5,4"

# wz
# HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
# NUMA_MAP="0,1,2,3,4,5,6,7"

# 508-shca
# HIP_VISIBLE_DEVICES="0,1,2,3,5,4,7,6"
# NUMA_MAP="0,1,2,3,5,4,7,6"

# 508-mlnx
# HIP_VISIBLE_DEVICES="0,1,2,3,5,4,7,6"
# corenum=64: NUMA_MAP="0,3,2,1,7,4,5,6"; 其他核数: NUMA_MAP="0,2,3,5,8,6,11,9"

# 811-shca
# HIP_VISIBLE_DEVICES="0,1,5,4,2,3,7,6"
# NUMA_MAP="0,3,7,4,2,1,5,6"

LOCAL_RANK=$1
shift

if [[ -z "${1:-}" ]]; then
    echo "[binding] usage: launch_with_binding.sh <LOCAL_RANK> <命令...>" >&2
    exit 2
fi
if [[ ! "$LOCAL_RANK" =~ ^[0-9]+$ ]]; then
    echo "[binding] LOCAL_RANK must be a non-negative integer, got '${LOCAL_RANK}'" >&2
    exit 2
fi
if (( LOCAL_RANK < 0 || LOCAL_RANK >= ${#numa_map[@]} )); then
    echo "[binding] LOCAL_RANK=${LOCAL_RANK} 超出 NUMA_MAP 范围 [0, ${#numa_map[@]})" >&2
    exit 2
fi

NUMA_ID=${numa_map[$LOCAL_RANK]}
numactl --cpunodebind=${NUMA_ID} --preferred=${NUMA_ID} "$@"
