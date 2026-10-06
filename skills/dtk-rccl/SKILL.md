---
name: dtk-rccl
description: DCU RCCL communication development, benchmarking, environment validation, diagnosis and optimization. 用于集合与点对点编程、MPI、多节点网络检查和性能调优。
metadata:
  keywords:
  - dtk-rccl
  - 海光
  - RCCL
  - 集合通信
  - 分布式训练
  - XGMI
  - DCU
  - AllReduce
  - 多节点通信
---

# DTK RCCL 集合通信库

## 适用场景

- FAE需协助客户在DCU集群上部署多节点分布式训练，解决集合通信初始化、拓扑感知、性能瓶颈等问题
- 开发者需将NCCL代码迁移至海光DCU平台，确认API兼容性与环境配置
- 运维需排查RCCL通信超时、拓扑探测失败、跨节点RDMA/HFI连通性异常

## 快速开始

### 环境配置

```bash
# 加载DTK环境
source "${DTK_ENV_SH:-/opt/dtk/env.sh}"

# 确认RCCL库可用（注意：librccl 在 /opt/dtk/lib 下，靠 env.sh 的 LD_LIBRARY_PATH 生效，
# ldconfig -p 通常查不到——这不是安装缺失；用下面的方式验证）
ls /opt/dtk/lib/librccl* 2>/dev/null || find "$(dirname "$(command -v hipcc)")/.." -name 'librccl.so*' 2>/dev/null

# 确认DCU可见
hy-smi  # 设备列表选项按当前 --help
```

### 单进程AllReduce验证

原示例只创建 rank 0 却要求 4 个 rank，会卡在初始化。使用完整示例：

- [单进程多卡 AllReduce](examples/allreduce_single.cpp)：`ncclCommInitAll` 创建每张卡的 communicator，主机初始化后拷贝到设备，逐卡验证输出。
- [MPI + RCCL AllReduce](examples/allreduce_mpi.cpp)：用节点本地 communicator 计算 local rank，每个进程一张可见卡，不固定每节点 4 卡。

```bash
# 在当前 Skill 根目录，DTK 环境已加载
hipcc -std=c++17 examples/allreduce_single.cpp -lrccl -o /tmp/rccl_single
/tmp/rccl_single 2
# MPI 头文件/库另需已安装，以下为 OpenMPI wrapper 参数示例
hipcc -std=c++17 examples/allreduce_mpi.cpp $(mpicxx --showme:compile) \
  $(mpicxx --showme:link) -lrccl -o /tmp/rccl_mpi
mpirun --allow-run-as-root -np 2 /tmp/rccl_mpi  # root 容器需要 --allow-run-as-root（OpenMPI 默认拒绝 root）
```

MPI wrapper flags 与 launcher 参数依 MPI 实现而异。`DTK_ENV_SH` 应指向实际安装的脚本；若使用 `set_env.sh`，显式设置该变量。

## 核心概念概览

| 概念 | 说明 | 关键要点 |
|------|------|----------|
| Communicator | 通信域，rank间协作单元 | ncclCommInitRank初始化，ncclUniqueId标识 |
| 通信原语 | AllReduce/AllGather/Broadcast等 | 保留 nccl 前缀；可用 API/类型以当前 DTK 头文件和库为准 |
| XGMI互连 | 海光DCU高速数据通路 | 以实际 DCU 型号、拓扑和 P2P 实测确认链路 |
| 通道(Channel) | 并行通信通道数 | 版本相关，影响带宽与资源；先用自动选择 |
| 拓扑感知 | 自动探测硬件拓扑 | PCIe/Hylink/IB层级，可指定拓扑文件 |
| 组调用 | ncclGroupStart/End批量提交 | 多卡多流场景提升效率 |
| RDMA/HFI | 多节点跨机通信 | 需 IP/bootstrap 与数据链路可达；SSH 是 launcher 的一种方式 |

## 典型工作流

1. 先确认当前头文件/库和 [版本条件](references/version-compatibility.md)，保留默认算法/协议作为基线。
2. 通过上面的完整 AllReduce 示例验证本机编程与正确性。
3. 多节点用 [网络与环境验证](references/communication-environment.md)，逐层检查 IP/bootstrap、IB/RoCE/Ethernet、RDMA 和 rank/device 映射。
4. 用 [RCCL test 构建与 benchmark](references/benchmark.md) 记录 correctness、time、algbw、busbw，再做同条件单变量调优。

## 故障排查速查

| 症状 | 可能原因 | 推查步骤 | 解决方案 |
|------|----------|----------|----------|
| 通信超时 | 节点间网络不通 | `NCCL_DEBUG=INFO`查看连接日志 | 检查 IP/bootstrap 与实际 IB/RoCE/socket 数据链路；SSH 仅在 launcher 使用时检查 |
| 拓扑探测失败 | 驱动缺失或DCU不可见 | `hy-smi`、实际设备可见性映射 | 检查环境加载、设备挂载和可见性，确认驱动问题后再处理 |
| 性能低于预期 | 通道数/协议配置不当 | 对比 `all_reduce_perf`基线 | 按当前版本支持项调通道/协议，见版本条件 |
| 初始化卡住 | rank间ID未同步 | 检查MPI_Bcast是否执行 | 确保ncclUniqueId通过MPI广播 |
| 内存不足 | 通道/缓冲区占用过大 | 用当前 `hy-smi --help` 支持的显存查询 | 按版本减少通道与 buffer，确认实际资源占用 |

## 按需资源

- [API/collective/P2P/group/communicator/MPI](references/api.md)。
- [通信环境与多节点网络](references/communication-environment.md)。
- [测试构建、带宽与延迟](references/benchmark.md)。
- [初始化、网络、拓扑与性能故障排查](references/troubleshooting.md)。
- [算法、协议与版本相关参数](references/version-compatibility.md)。
- 脚本：[环境自检](scripts/check_env.sh)、[本地网络检查](scripts/check_network.sh)、[指定源码构建](scripts/build_rccl_tests.sh)。

先正确性、后网络与性能；环境发现通过不代表通信 end-to-end 已通过。
RCCL 安装库目录不是源码；官方发行资料从 [光源社区](https://developer.sourcefind.cn) 查询。
