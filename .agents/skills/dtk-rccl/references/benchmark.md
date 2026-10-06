# RCCL test 构建与通信 benchmark

原通信工具 Skill 只记录了 `build.sh`、`env.sh`、`rccl_test_all_reduce` 的外部包用法，没有提供这些文件。
本 Skill 不把它们当作随包资源；改用下面的明确源码目录与构建包装。

## 构建

优先采用与目标 DTK 匹配的厂商 RCCL test 包/源码。
[AMD 旧 rccl-tests 仓库](https://github.com/ROCm/rccl-tests) 已标注迁移到
[rocm-systems 的 rccl-tests](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl-tests)。
新版 AMD tests 不保证兼容 Hygon；选择目标发行包支持的提交，记录 commit 和编译日志。

```bash
# 当前 Skill 根目录；源码已由用户选定并下载
source "${DTK_ENV_SH:-/opt/dtk/env.sh}"
bash scripts/build_rccl_tests.sh --source /path/to/rccl-tests \
  --hip-home /opt/dtk --rccl-home /opt/dtk --mpi-home /path/to/mpi
# 已核实上游 ROCm/rccl-tests master 的 src/Makefile：路径变量是 ROCM_PATH
# （HIPCC、include、lib 均由它派生），HIP_HOME 不存在、传了也会被忽略（无害）。
# 脚本同时传 HIP_HOME 与 ROCM_PATH 以兼容海光 fork；用 fork 时以其 Makefile 为准
# 单节点不需要 MPI build，可省略 --mpi-home
```

脚本只包装 upstream Makefile 并验证 `build/all_reduce_perf` 产物，不克隆不明分支、不安装依赖、不重写 tests。
MPI_HOME 要指 MPI prefix，HIP_HOME/RCCL_HOME 要与实际 include/lib 布局匹配。

## 单节点 AllReduce、带宽与延迟

```bash
TESTS=/path/to/rccl-tests
"$TESTS/build/all_reduce_perf" --help
"$TESTS/build/all_reduce_perf" -b 8 -e 256M -f 2 -g 2 -c 1
```

先依据 `--help` 确认参数：起止消息字节、倍增因子、每进程设备数、correctness。
小消息 time 衡量集合通信延迟，不是网络单向 latency；大消息看 algbw 和 busbw，busbw 含集合算法归一化因子，不能直接当物理链路速率。
记录 in-place/out-of-place、迭代/预热、dtype、设备数及单位；带宽必须同时附正确性结果。

带宽口径公式（`all_reduce_perf` 输出即按此计算）：
`algbw = 消息字节数 / 耗时`；AllReduce 的 `busbw = algbw × 2(n−1)/n`（n 为 rank 数）。
busbw 是算法归一化后的可比指标，不是物理链路速率；其他集合操作的系数不同，勿混用。

## 多节点 benchmark

以下是 OpenMPI、2 节点各 4 个进程、每进程 1 张卡的示例；按实际拓扑修改：

```bash
export NCCL_DEBUG=INFO
mpirun -np 8 --host node1:4,node2:4 \
  -x PATH -x LD_LIBRARY_PATH -x NCCL_DEBUG \
  /path/to/rccl-tests/build/all_reduce_perf -b 8 -e 256M -f 2 -g 1 -c 1
```

tests 必须用 MPI=1 构建，所有节点相同路径可执行、库/插件兼容并加载环境。
若 scheduler 每进程只暴露 1 张卡，程序应选可见索引 0，避免用物理 local rank 当可见索引。
launcher 参数、hostfile 和环境传播依 MPI 实现；不要在未启用 MPI 的 binary 上用 mpirun 冒充一个多节点 communicator。

## 调优对照

先保留默认算法/协议结果，再比较当前版本支持的 Ring/Tree、Simple/LL/LL128、消息大小和 rank/NIC/NUMA 绑定。
同一轮只改一项，验证结果及 transport 不变，重复测量噪声。
跨节点低性能先对照 [环境检查](communication-environment.md) 与 [故障排查](troubleshooting.md)，避免把网络故障误判为 kernel 问题。
