# 版本与 API 条件

通用入口不限定 DTK 25.04.3 或 26.04。原通信工具文档的 25.04.3 和 RCCL 手册的 26.04 是资料范围，不能由此推断支持所有更高版本。
记录 DTK 安装路径、hipcc 完整版本、rccl 头文件、实际加载 librccl 路径及 `ncclGetVersion` 原始编码。
本次核验日期 2026-10-05：目标安装为 `/opt/dtk` → DTK-26.04，库返回 22203，即 2.22.3；编译器报告 dcc 25.10.0-0，不能用编译器号替代 DTK 包号。

## 参数边界

| 项目 | 使用条件 |
|---|---|
| NCCL_DEBUG / NCCL_DEBUG_SUBSYS / NCCL_DEBUG_FILE | 用当前库支持的值；日志模板 `%h.%p` 避免覆盖 |
| NCCL_SOCKET_IFNAME | 指定实际 IP/bootstrap 接口；不要误当 RDMA HCA 名称 |
| NCCL_IB_DISABLE | 0 允许 IB transport；1 用于 socket 对照；含义不是“检测到 InfiniBand” |
| NCCL_IB_HCA | verbs HCA/port；IB 和 RoCE 都可能使用，以 NET 日志确认 |
| NCCL_IB_GID_INDEX | 仅 RoCE 版本/部署需要时使用，核实 GID 类型/网段；不硬编码索引 |
| NCCL_ALGO | 通常候选 Ring/Tree；其他算法由实际版本/插件/硬件决定 |
| NCCL_PROTO | 通常候选 Simple/LL/LL128；是否支持及性能依版本/卡型，先用自动选择 |
| NCCL_BUFFSIZE / NCCL_NTHREADS | 值和有效范围由当前实现决定，不硬编码 16 线程 |
| NCCL_MIN_NCHANNELS / NCCL_MAX_NCHANNELS 或 NCCL_MIN_CTAS / NCCL_MAX_CTAS | 参数随版本演变，只用当前文档支持的一组；不把 NCCL_NCHANNELS 作为通用参数 |
| NCCL_NET_GDR_LEVEL | 有的版本接受距离字符串，有的兼容旧整数；取值按当前包资料，不能通用写成 0–5 |
| NCCL_TOPO_FILE | 上游常见拓扑输入变量；Hygon 扩展 graph/XML 功能另核对，不混用 NCCL_TOPOLOGY_FILE |
| ncclConfig_t.graph / duNccl* | 海光安装扩展；本次 2.22.3 头文件已见声明，首次引入版本未确认 |

`ncclCommInitRankConfig`、Finalize、Gather/Scatter/AllToAll、ncclAvg 与 dtype 的可用性须头文件、链接库、设备运行共同验证。
`config.protocol/config.algorithm/config.nchannels` 不在本次头文件中，已移除错误示例。
NVLink/NVLS 属 NVIDIA；AMD ROCm 新版参数/平台支持不是 Hygon DTK 支持证明。

## 核验来源

- 安装头文件：当前 DTK 的 `include/rccl/rccl.h` 或 `include/rccl.h`。
- [Hygon 官方文档入口](https://developer.sourcefind.cn)：按目标发行包查阅。
- [AMD RCCL 环境变量](https://rocm.docs.amd.com/projects/rccl/en/latest/api-reference/env-variables.html)：上游参考，页面版本不是 Hygon 兼容认证。
- [AMD RCCL 头文件源码](https://github.com/ROCm/rccl/blob/develop/src/nccl.h.in)：比较差异，不能替换目标包头文件。
