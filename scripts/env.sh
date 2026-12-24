# ===== 环境数据(唯一需要按环境修改的部分)=====
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster.env"

# 本文件分三段:
#   ① CompQSim 当前实际消费的控制面/运行时与高性能 RCCL 变量(活跃);
#   ② RCCL/网络卫生规则(清除容器与历史调优残留污染,见 §②);
#   ③ 站点专属注释块(文末,选用时取消注释)。
# 注意:本文件会被 source 进交互 shell 与 set -euo pipefail 的脚本,只
# 导出有消费者的变量;尤其**不导出 COMPQSIM_MPI_HOSTFILE** —— 它是
# tests/mpi/run_mpi.sh 的"跨节点开关",一旦进入 shell 环境,所有单节点
# MPI 测试腿会静默切成跨节点(pml 翻 UCX 的 ASan 数据损坏
# 路径)。需要手动跨节点时按需显式设置:
#   COMPQSIM_MPI_HOSTFILE=$COMPQSIM_HOSTFILE bash tests/mpi/run_mpi.sh <np> <exe>

# ===== ① CompQSim 运行时与控制面变量(当前消费;run_mpi.sh 跨节点经 -x 对齐远端)=====
# OMP_NUM_THREADS=1 防止多进程跨 NUMA 过量并发抖动(2N g=27 实测 1253 -> 1053~1077ms);
# UCX_TLS=rc_x,sm,self 锁定跨节点 Mellanox RDMA + 节点内共享内存(4N 834 -> 802~819ms,
# 8N 585.8 -> 513.4ms);HSA_FORCE_FINE_GRAIN_PCIE=1 实测略增延迟与尖刺,不再默认导出。
export OMP_NUM_THREADS=1
export UCX_TLS=rc_x,sm,self
export UCX_WARN_UNUSED_ENV_VARS=n
export NCCL_PXN_DISABLE=0
export RCCL_PXN_GPU_BALANCE=1
export NCCL_P2P_PXN_LEVEL=2
export NCCL_NCHANNELS_PER_PEER=6
export NCCL_MIN_P2P_NCHANNELS=6
export NCCL_MAX_P2P_NCHANNELS=6

# 提高文件描述符软上限至 65536(或当前硬上限):32/64 rank 懒建链需 >1024 FD,
# 默认 1024 会在 round 7 触发 RCCL socketTryAccept EMFILE(ncclSystemError 2)。
if [[ "$(id -u)" == "0" ]]; then
  ulimit -n 65536 2>/dev/null || true
else
  _cq_hn="$(ulimit -Hn 2>/dev/null || echo 1024)"
  if [[ "$_cq_hn" == "unlimited" ]] || (( _cq_hn >= 65536 )); then
    ulimit -Sn 65536 2>/dev/null || true
  else
    ulimit -Sn "$_cq_hn" 2>/dev/null || true
  fi
  unset _cq_hn
fi

# ===== CompQSim 启动 seam(本仓库脚本经环境变量消费,零改动)=====
export COMPQSIM_MPI_SSH_AGENT="ssh -p ${COMPQSIM_SSH_PORT} ${COMPQSIM_SSH_OPTS}"
# COMPQSIM_MPI_HOSTFILE 有意不设(见文件头);COMPQSIM_MPI_PML 也不设:
# run_mpi.sh 按单/跨节点自动选择(单节点 ob1;跨节点仅 IB 的 UCX——每个
# rank 经 tests/mpi/ib_wrap.sh 按 cluster.env 的 BUS_SUBNET 网卡选中本
# 节点 IB 设备与管理网口,无 IB 直接报错退出,不回退默认枚举;ob1 跨节点在
# MPI_Init 挂起)。

# ===== ② RCCL 变量(全 8 节点 2026-12-22 实测最优配置 + 清污染)=====
# .84/.88/.89 所插 Xilinx FPGA 7028 已物理移除并全量复测恢复(64 rank 无掉卡/无 PCIe 报错)。
# 当前 8 节点(.81~.84/.87~.89/.91)统一最优配置说明:
#   1. 启用 PXN2 (NCCL_PXN_DISABLE=0, RCCL_PXN_GPU_BALANCE=1, NCCL_P2P_PXN_LEVEL=2)
#      配合 6 通道(NCCL_*_NCHANNELS=6):cross-NUMA GPU 经 P2P 汇聚到 HCA 同域 GPU
#      直走 NET/IB/0/GDRDMA(0 条 /Shared 代理);相比安全基线,2N 提速 ~12%(1070→950ms)、
#      4N 稳态提速 ~20%(806→647ms,冷启动 70s→37s)、5N rccl_p2p 达 29 GB/s/节点(+81%)、
#      8N qaoa_32q 稳态达 431.1ms(相比非 PXN 513.4ms 再快 16%)、1N 无回退(ch3 会令 1N 慢 ~3%),
#      且消除了单纯 NCCL_NET_GDR_LEVEL=7/SYS 跨 NUMA PCIe 直访带来的 708-723ms / 1029ms 尾延迟抖动。
#   2. 显式覆盖容器默认 NCCL_NCHANNELS_PER_PEER=2,并清除易引起抖动或回归的变量:
#      NCCL_NET_GDR_LEVEL(如用户显式测试可自行传入,ib_wrap.sh 不再拦截)、
#      NCCL_NCHANNELS_PER_NET_PEER、NCCL_NET_SHARED_BUFFERS、NCCL_RUNTIME_CONNECT、
#      NCCL_BUFFSIZE、HSA_FORCE_FINE_GRAIN_PCIE。
#   3. 逐节点 NCCL_IB_HCA/UCX_NET_DEVICES/NCCL_SOCKET_IFNAME 及远端 ulimit -n 65536
#      由 tests/mpi/ib_wrap.sh 在每个 rank 内动态钉死。
unset NCCL_NET_GDR_LEVEL \
      NCCL_NCHANNELS_PER_NET_PEER NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS \
      NCCL_RUNTIME_CONNECT NCCL_NET_SHARED_BUFFERS NCCL_BUFFSIZE \
      HSA_FORCE_FINE_GRAIN_PCIE

# ===== GJ集群(管理口 10.18.133.80~83;业务口 192.168.50.80~83;ssh 实测均 2282)=====
# env.sh 经 NFS 共享、各节点 source 同一份文件, 因此按节点自动探测, 不能写死:
#   - 50 网段业务口: dcu0=ibs75, dcu1/dcu2/dcu3=ibs82 (各节点命名不一致)
#   - 各节点 ACTIVE 的 HCA 集合不同 (dcu0: mlx5_1/2/3/6, dcu1: mlx5_0/3/4/7,
#     dcu2: mlx5_0/2/4/6, dcu3: 全部), 固定编号会踩到 DOWN 口
# 探测目标与兜底值在 cluster.env(BUS_SUBNET / *_EXPLICIT / *_FALLBACK)。
# 探测行以 "|| true" 收尾:消费方(deploy)运行于 set -euo pipefail 之下,
# 工具缺失时管道非零状态会经 set -e 静默终止调用方 —— 探测失败只应
# 触发下方 WARN + 兜底,不应炸掉 source 者。
# BUS_IFNAME=$(ifconfig -a 2>/dev/null | awk -v pfx="inet ${BUS_SUBNET}" '/^[a-zA-Z0-9]+:/{i=$1; sub(/:$/, "", i)} index($0, pfx){print i; exit}') || true
# ACTIVE_HCAS=$(ibdev2netdev 2>/dev/null | awk '$NF=="(Up)"{printf "%s,",$1}' | sed 's/,$//') || true
# if [[ -z "${BUS_IFNAME}" ]]; then
#     echo "[env.sh] WARN: no iface with ${BUS_SUBNET}x found, fallback to ${BUS_IFNAME_FALLBACK}" >&2
# fi
# if [[ -z "${ACTIVE_HCAS}" ]]; then
#     echo "[env.sh] WARN: ibdev2netdev found no ACTIVE HCA, fallback to full list" >&2
# fi
# # 三级合成:显式(cluster.env *_EXPLICIT)> 探测 > 兜底
# IFNAME="${BUS_IFNAME_EXPLICIT:-${BUS_IFNAME:-${BUS_IFNAME_FALLBACK}}}"
# HCAS="${HCA_EXPLICIT:-${ACTIVE_HCAS:-${HCA_FALLBACK}}}"
# export GLOO_SOCKET_IFNAME=${IFNAME}
# export NCCL_SOCKET_IFNAME=${IFNAME}
# export NCCL_IB_HCA=${HCAS}
# export ROCSHMEM_MAX_NUM_CONTEXTS=48
# export ROCSHMEM_ALLOWED_IBV_DEVICES=${HCAS}
# export ROCSHMEM_HEAP_SIZE=10737418240
# # 本机 GPU(BW200) 与 wz 拓扑文件(gfx936/10网卡)不符, 不指定拓扑文件,
# # 由 RCCL 自动探测拓扑(NCCL_TOPO_FILE / ROCSHMEM_TOPO_FILE_FORCE 不设)

# 测试期打开, 用于在日志中确认 RCCL 实际使用的网卡/HCA; 验证通过后可注释掉
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=INIT,NET

# 508-shca
# module load app/rccl/shca_rdma_plugins/v8
# module load app/rccl/tests
# module load app/rccl/topos/default
# module load mpi/openmpi/5.0.3/gcc-8.5.0/shca_ucx-1.15.0
# export NCCL_IB_HCA=shca_0:1,shca_1:1,shca_2:1,shca_3:1
# export NCCL_PXN_DISABLE=0
# export RCCL_PXN_GPU_BALANCE=1
# export RCCL_NET_PLANE="shca_0,shca_3|shca_1,shca_2"
# export NCCL_PLUGIN_P2P=ib
# export NCCL_SOCKET_IFNAME=ib0
# export SHCA_DEBUG_MASK=0
# export SHCA_CMR_LOG_LEVEL=1
# export SHCA_SHUT_UP_FWB=0
# export NCCL_NET_PLUGIN=shca
# export UCX_IB_NUM_PATHS=1

# 508-mlnx
# module load app/rccl/tests
# module load app/rccl/topos/default
# module load mpi/hpcx/2.18.0/gcc-8.5.0/mlnx
# export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
# export NCCL_PXN_DISABLE=0
# export NCCL_NCHANNELS_PER_PEER=32
# export NCCL_MIN_P2P_NCHANNELS=32
# export NCCL_MAX_P2P_NCHANNELS=32
# export RCCL_P2P_XHCL_CHANNEL_NUM=30

# 811-shca
# module unuse /public/software/modules
# module load compiler/dtk/25.04.4
# module load mpi/hpcx/2.18.0/gcc-8.5.0/shca
# # module load app/rccl/dtk-25.04/26.01.1
# module load app/rccl/shca_rdma_plugins/v8
# module load app/rccl/tests
# module load app/miniconda3/25.11.0
# conda activate megatron_train
# export NCCL_IB_HCA=shca_0:1,shca_1:1,shca_2:1,shca_3:1
# export NCCL_PXN_DISABLE=0
# export NCCL_PLUGIN_P2P=ib
# export NCCL_SOCKET_IFNAME=eno1
# export NCCL_NET_PLUGIN=shca
# export RCCL_PXN_GPU_BALANCE=1
# export SHCA_DEBUG_MASK=0
# export SHCA_CMR_LOG_LEVEL=1
# export UCX_IB_NUM_PATHS=1
