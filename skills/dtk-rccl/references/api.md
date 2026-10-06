# RCCL API详解与环境变量

## 通讯组创建及管理

### ncclGetUniqueId
```c
ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId);
```
同一通信域由一个指定进程生成 ID，再传给所有 rank；MPI 示例选择 rank 0 调用并 MPI_Bcast，不是 API 强制只能由 rank 0 调用。

### ncclCommInitRank
```c
ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks,
                               ncclUniqueId commId, int rank);
```
创建通信域并初始化。rank范围0到nranks-1，所有rank必须使用同一commId。

### ncclCommInitAll
```c
ncclResult_t ncclCommInitAll(ncclComm_t* comm, int ndev, const int* devlist);
```
单进程便捷初始化多设备通信域，无需MPI。

### ncclCommInitRankConfig
```c
ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks,
                                     ncclUniqueId commId, int rank,
                                     ncclConfig_t* config);
```
带配置初始化；允许的 `ncclConfig_t` 字段依当前 DTK 头文件，协议/算法不是通用 struct 字段。

### ncclCommFinalize
```c
ncclResult_t ncclCommFinalize(ncclComm_t comm);
```
请求完成并清理已提交通信；调用返回不等于已全局完成。按当前配置处理 ncclInProgress，并用 ncclCommGetAsyncError 确认成功状态后再销毁。

### ncclCommDestroy
```c
ncclResult_t ncclCommDestroy(ncclComm_t comm);
```
销毁通信域，释放资源。正常退出时调用。

### ncclCommAbort
```c
ncclResult_t ncclCommAbort(ncclComm_t comm);
```
强制中止通信域，出错时调用，不保证数据完整。

### ncclCommGetAsyncError
```c
ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t* asyncError);
```
检查异步错误状态，可用于健康监测。

### ncclCommCount
```c
ncclResult_t ncclCommCount(const ncclComm_t comm, int* count);
```
获取通信域中rank总数。

### ncclGetVersion
```c
ncclResult_t ncclGetVersion(int* version);
```
获取原始版本编码；现代 2.9+ 通常为 MAJOR*10000 + MINOR*100 + PATCH，旧编码见当前头文件 `NCCL_VERSION`，不能按旧公式解析 22203。

### ncclGetLastError
```c
const char* ncclGetLastError(ncclComm_t comm);
```
获取最后一次错误信息字符串。

---

## 集合通信函数

### ncclAllReduce
```c
ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count,
                           ncclDataType_t datatype, ncclRedOp_t op,
                           ncclComm_t comm, hipStream_t stream);
```
全局规约，所有rank收到相同结果。分布式训练中最常用（梯度汇总）。

| 参数 | 说明 |
|------|------|
| sendbuff | 发送缓冲区（设备内存） |
| recvbuff | 接收缓冲区（设备内存） |
| count | 元素数量 |
| datatype | ncclFloat/ncclFloat16等 |
| op | ncclSum/ncclProd/ncclMin/ncclMax |
| comm | 通信域 |
| stream | HIP流 |

### ncclAllGather
```c
ncclResult_t ncclAllGather(const void* sendbuff, void* recvbuff, size_t count,
                           ncclDataType_t datatype, ncclComm_t comm,
                           hipStream_t stream);
```
全局收集，recvbuff大小为 count*nranks，每个rank收到所有rank数据拼接。

### ncclReduceScatter
```c
ncclResult_t ncclReduceScatter(const void* sendbuff, void* recvbuff, size_t count,
                               ncclDataType_t datatype, ncclRedOp_t op,
                               ncclComm_t comm, hipStream_t stream);
```
规约后散射，count 是每个 rank 的接收元素数；recvbuff 大小为 count，sendbuff 大小为 count*nranks，分布式验证和MoE场景常用。

### ncclBroadcast
```c
ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count,
                           ncclDataType_t datatype, int root,
                           ncclComm_t comm, hipStream_t stream);
```
从root rank广播到所有rank，模型参数初始化分发。

### ncclReduce
```c
ncclResult_t ncclReduce(const void* sendbuff, void* recvbuff, size_t count,
                        ncclDataType_t datatype, ncclRedOp_t op, int root,
                        ncclComm_t comm, hipStream_t stream);
```
规约到root rank，仅root收到结果。

### ncclGather
```c
ncclResult_t ncclGather(const void* sendbuff, void* recvbuff, size_t count,
                       ncclDataType_t datatype, int root,
                       ncclComm_t comm, hipStream_t stream);
```
收集所有rank数据到root rank。

### ncclScatter
```c
ncclResult_t ncclScatter(const void* sendbuff, void* recvbuff, size_t count,
                        ncclDataType_t datatype, int root,
                        ncclComm_t comm, hipStream_t stream);
```
从root rank分发数据到所有rank。

### ncclAllToAll
```c
ncclResult_t ncclAllToAll(const void* sendbuff, void* recvbuff, size_t count,
                          ncclDataType_t datatype, ncclComm_t comm,
                          hipStream_t stream);
```
全交换，流水线并行场景使用。

---

## 点对点通信

### ncclSend
```c
ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype,
                      int peer, ncclComm_t comm, hipStream_t stream);
```

### ncclRecv
```c
ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype,
                      int peer, ncclComm_t comm, hipStream_t stream);
```
Send/Recv必须配对使用，同一通信域内指定peer rank。

---

## 组调用

### ncclGroupStart / ncclGroupEnd
```c
ncclResult_t ncclGroupStart();
ncclResult_t ncclGroupEnd();
```
将多个通信操作批量提交，减少同步开销。下面是提交模式片段；实际工程检查每个 HIP/RCCL 返回码。

```c
ncclGroupStart();
for (int i = 0; i < nGPUs; i++) {
    hipSetDevice(devs[i]);  // 与 comms[i]、streams[i]、缓冲区所属设备一致
    ncclAllReduce(sendbuf[i], recvbuf[i], count, ncclFloat, ncclSum,
                  comms[i], streams[i]);
}
ncclGroupEnd();
```

---

## 数据类型

```c
typedef enum {
    ncclInt8,       // 0: 8位整数（ncclChar 同值）
    ncclChar,       // 字符（别名，=0）
    ncclUint8,      // 1: 无符号8位
    ncclInt32,      // 2: 32位整数（ncclInt 同值）
    ncclInt,        // 整数(别名，=2)
    ncclUint32,     // 3: 无符号32位
    ncclInt64,      // 4: 64位整数
    ncclUint64,     // 5: 无符号64位
    ncclFloat16,    // 6: 半精度浮点（ncclHalf 同值）
    ncclHalf,       // 半精度(别名，=6)
    ncclFloat32,    // 7: 单精度浮点（ncclFloat 同值）
    ncclFloat,      // 浮点(别名，=7)
    ncclFloat64,    // 8: 双精度浮点（ncclDouble 同值）
    ncclDouble,     // 双精度(别名，=8)
    ncclBfloat16    // 9: BF16（训练高频类型；数值顺序以当前安装的 rccl.h 为准）
} ncclDataType_t;
```

## 规约操作符

```c
typedef enum {
    ncclSum,    // 0: 求和
    ncclProd,   // 1: 求积
    ncclMax,    // 2: 最大值（本机 rccl.h 2.22.3 实际顺序 Max=2）
    ncclMin,    // 3: 最小值
    ncclAvg,    // 平均值（依实际头文件/库支持，不能仅由 DTK 包版本推断）
} ncclRedOp_t;
```

---

## 细粒度通信控制

### ncclConfig_t 与海光扩展

```c
ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
// 只设置当前头文件明确存在的字段。
// config.graph 是本次 DTK 安装头文件中的扩展，不是跨版本通用字段。
```

本次目标容器 `/opt/dtk` 指向 DTK-26.04，RCCL 头文件与运行库版本均为 2.22.3。
头文件有 `graph`，没有 `protocol`、`algorithm`、`nchannels` 字段。
已确认的海光函数名称（注意小写 r）为：

```c
ncclResult_t duNcclAllreduce(const void* sendbuff, void* recvbuff, size_t count,
    ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, hipStream_t stream,
    const char* proto, const char* algo, int nChannels);
```

这只证明该安装的声明存在；其他 DTK/RCCL 包先核对头文件、链接符号和实际调用结果。
不可写成通用 NCCL API，也不推断首次引入版本。支持的字符串和值需查该包资料。

## 环境变量与算法/协议选择

见 [版本与 API 条件](version-compatibility.md) 的有效参数表。
先保留自动选择作为基线，再对 Ring/Tree、Simple/LL/LL128 等已确认支持的候选做对照。
不为所有卡型硬编码通道数、GDR 级别、线程数、默认协议或“高带宽最优”组合。

## MPI分布式训练完整示例

见 [完整 MPI + RCCL 示例](../examples/allreduce_mpi.cpp) 和
[构建/benchmark](benchmark.md)。每个 rank 都用同一 unique ID，设备映射依据节点本地 rank，
输入先在主机初始化，再复制到设备；同步后拷回主机检查数值。

## 调用与内存契约

集合通信中各 rank 的顺序、count、datatype、op/root 必须匹配。
AllGather 接收缓冲区至少 `count*nranks`；ReduceScatter 发送至少 `count*nranks`，接收至少 `count`。
点对点 send/recv 的 peer、count 和 datatype 必须匹配；双向交换或有相互依赖的多个操作用 group 提交，避免单线程互等。
GroupEnd 表示批量提交，仍需 HIP stream 同步才能读取结果或释放设备缓冲区。
示例 enum 是名称速查，不应复制来替换真实头文件，也不保证所有 dtype 在所有设备上可用。
