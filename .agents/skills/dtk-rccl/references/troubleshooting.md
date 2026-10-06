# RCCL 故障排查指南

## 常见错误码

| 错误码 | 含义 | 常见原因 |
|---|---|---|
| ncclUnhandledCudaError | HIP 设备错误，名称兼容历史 API | 驱动、设备访问、运行时错误 |
| ncclSystemError | 系统调用失败 | 网络、权限、资源 |
| ncclInternalError | RCCL 内部错误 | 版本/拓扑问题，保留复现日志 |
| ncclInvalidArgument / ncclInvalidUsage | 参数或调用方式错误 | count、rank、buffer、调用顺序不匹配 |
| ncclRemoteError | 远端 rank 错误（版本相关） | 对端退出或网络中断 |

## 初始化与日志

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
export NCCL_DEBUG_FILE=/tmp/rccl.%h.%p.log
```

调试选项须被当前库支持；TRACE 可能要求对应构建选项。每个 rank 分开保存日志。
初始化卡住时确认所有 rank 到达、unique ID 已广播、nranks 一致、local rank/可见卡映射正确、没有提前退出的进程。
异常时中止作业并保留首个错误；只对已成功创建的 communicator 调用 `ncclCommAbort`。
`NCCL_COMM_BLOCKING` 不是通信超时设置，不可用它“调整超时”。

## 网络

按 [网络与多节点验证](communication-environment.md) 从 IP/bootstrap、IB/RoCE 端口、RDMA 实测到 RCCL test 分层定位。
SSH 可达不证明 RDMA 可达；有 IB 设备不证明 GDR 可用。
不使用不存在的 `nccl --version` 或未经核实的 `rdma ping -D`。
端口由 launcher/bootstrap/系统配置决定，没有可在所有 RCCL 版本通用放通的 5000:6000 范围。
先只读检查路由与防火墙规则，再依据实际连接日志决定需要的变更。

## 拓扑

检查可见设备、PCIe/NUMA、实际 Hylink/XGMI/P2P 支持及 RCCL 选择路径；使用设备工具 `--help` 中实际可用的拓扑选项。
不要强制绕过禁用的 P2P，不把 NVIDIA NVLink/NVLS 当作 DCU 能力。
拓扑 XML 参数以 [版本说明](version-compatibility.md) 为准，相同硬件不是 API 的普遍要求。

## 性能与资源

先跑 [AllReduce benchmark](benchmark.md)，检查 correctness、time、algbw、busbw。
比较同一消息大小、卡数、节点数和时间口径；区别 IP socket 回退、RDMA、主机 staging 与设备直连。
检查 rank/NIC/NUMA 绑定、PCIe 链路速率、设备负载及网络拥塞。
单变量比较已支持的算法/协议/缓冲区/通道设置；LL128 或增加通道不能视为通用最优方案。
内存不足时测量实际分配、降低消息量/缓冲区及版本支持的通道设置；不使用“通道*缓冲区*rank”作为精确内存公式。
