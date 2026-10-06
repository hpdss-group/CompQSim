# 通信环境与多节点验证

本页保留原 DCU 通信工具的环境检查、网络诊断和多节点验证能力；API/算法/协议以本 Skill 的 [API](api.md) 和 [版本条件](version-compatibility.md) 为主。

## 每节点软件与设备

```bash
source "${DTK_ENV_SH:-/opt/dtk/env.sh}"
hipcc --version
hy-smi
bash scripts/check_env.sh
bash scripts/check_network.sh
```

从当前 Skill 根目录调用脚本。比较节点的 DTK/RCCL/MPI/插件路径和版本，确保兼容；记录设备可见性及 local rank 映射。
容器需能访问实际 DCU 和所用网络/RDMA 设备；设备节点、用户组、memlock、驱动及插件依据部署文档检查。
自检只报告本节点发现信息，不证明多节点通信成功。

## Ethernet 与多节点 IP/bootstrap

```bash
ip -br link
ip -br addr
ip route get NODE_IP
ping -c 3 NODE_IP
# SSH launcher 时另检查（目标名由用户/hostfile提供）
ssh NODE hostname
```

将 NODE_IP/NODE 换成实际节点；ICMP 受限时 ping 失败不等于业务端口不可达。
用 `ss -tnp` 和 RCCL/MPI 日志确定实际连接、接口和端口，再核对防火墙规则。
`NCCL_SOCKET_IFNAME` 选择 IP 接口，`NCCL_IB_HCA` 选择 RDMA HCA，二者可能名字不同。

## InfiniBand / RoCE / RDMA

```bash
ibv_devinfo
ibstat
rdma link show
# RoCE 需确认 netdev/HCA/port 和 GID 映射（如工具已安装）
ibdev2netdev
show_gids
ethtool INTERFACE
```

InfiniBand 检查端口 Active、速率、LID、Subnet Manager；RoCE 检查 netdev、IP/VLAN/MTU、GID 类型和交换机的拥塞/PFC/ECN 配置。
不要凭“有 mlx5 设备”判定 RDMA 或 DCU direct-RDMA 已通过。

两节点同时运行 perftest 的 server/client（先查看该安装 `--help`）：

```bash
# 服务端：指定实际 HCA 和端口
ib_write_bw -d HCA -i PORT
# 客户端：server IP 应可达
ib_write_bw -d HCA -i PORT SERVER_IP
```

RoCE 只有在该 perftest/驱动版本需要时追加已核验的 GID/RDMA-CM 参数；不通用硬编码 `-x 3`。
该测试默认验证主机 RDMA，不等于设备内存 direct-RDMA；后者需对应 Hygon 驱动、插件、测试支持和 RCCL NET 日志。
非 RDMA Ethernet 用 socket 测试建立对照，不要求安装 IB 工具。

## 多节点验收

按 [benchmark](benchmark.md) 逐步跑单卡/单节点多卡/双节点/目标规模。
要求所有 rank 正确加入、结果校验通过、日志明确网络 transport，记录失败节点和首个错误。
socket 成功而 RDMA 失败时回查 verbs/GID/插件/权限；二者都失败先查 bootstrap/launcher/rank。
