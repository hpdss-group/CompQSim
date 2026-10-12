# ADR 0010:多节点执行基线(会话/归属/调度/交换生命周期 + 启动层)

- 日期:2026-10-10
- 状态:Accepted
- 前置:ADR 0008(分布式 MPI 架构)、ADR 0009(契约检查与统计)
- 范围:多节点首版基线。同步、确定、边界清楚:允许通信较多,但会话、
  归属、调度、传输、计算各自承担完整责任,后续优化可局部替换。局部性
  优化、动态 owner、GPU 缓存、RCCL/设备直达、后台通信线程、双槽流水线、
  通用任务图均不在本期。

## 决策

### 1. 六个职责的边界(Runtime 为协调者)

```text
Circuit → ExecutionPlan     逻辑 Stage 与块组(planner,不变)
ExecutionSession            通信域、节点拓扑、生命周期(提交 1 落地)
BlockPlacement              块归属的唯一规范映射(提交 2 落地)
WindowScheduler             窗口 executor 分配与切分策略(提交 2 落地)
BlockExchange/ExchangeOperation  传输实现与交换生命周期(提交 3 落地)
GroupExecutor(execute_group)     解压→门计算→压缩(不变,不碰 MPI)
CompressedState             本 rank 持久块与提交(不变,内部委托 placement)
Runtime(window_driver)      协调窗口四阶段,不实现分片公式/序列化/设备操作
```

### 2. 会话与拓扑(修订 ADR 0008 §2)

会话内部对象化(`ExecutionSession`,进程级单例,首版单会话):

- **库专用通信域**:`MPI_Comm_dup(MPI_COMM_WORLD)` + set_name。库内全部
  集合/点对点/Abort 仅经它;与调用者上下文隔离(wire tag 7 因此天然
  不串扰,验收含调用者同 tag 并发测试)。
- **节点拓扑**:节点代表 = SHARED 域内最小全局 rank;Allgather 代表后
  升序唯一化编号得 `node_id`/`node_count`。不依赖主机名/IP(本集群克隆
  镜像 machine-id 全网相同,经 NFS clientaddr 与挂载源另行核验身份)。
  会话建立期一次性 2 个集合通信,不在 simulate 路径(不违反 ADR 0009)。
- **初始化失败分类**(不做局部恢复):MPI 启动前/`MPI_Init_thread` 自身
  失败普通抛出(单例未初始化);线程级别不足(MPI 保证各 rank 一致)
  集体 Finalize 后抛出并标记不可重启;通信域复制/拓扑失败可能单 rank
  不对称 → `MPI_Abort(42)`(`MPI_Comm_free` 有集体调用要求,MPI 至多
  init 一次)。
- **关闭契约**:未完成交换轮计数 == 0(submit 开启、complete/放弃关闭,
  违例抛 `std::invalid_argument` 且会话保持活跃)→ free(local_comm) →
  free(comm) → 仅拥有模式 `MPI_Finalize`。**无 Barrier**(Barrier 不能
  替代通信完成,也不建立资源安全条件)。

### 3. 归属与调度(修订 ADR 0008 §4/§6)

- `BlockPlacement` 值类型是归属公式唯一所在地(owner/local_index/
  owned_id/owned_count);`CompressedState` 内部实现与初始化、结果查询
  (norm/z_expectation/amplitude)、回送路由全部委托。分片策略调整只改
  placement 与装配点。**首版策略仍为固定轮转**,动态 owner/迁移后移。
- `WindowScheduler` 纯策略(不调 MPI、不分配设备资源、同输入同输出),
  三条契约:① 窗口 executor 分配为不可变快照;② 准入缩窗 = 候选分配的
  **前缀**(executor 是绝对组号函数,缩窗不重算 → 准入内存估算与实际
  执行一致);③ 每窗口每 executor ≤1 组、连续推进恰执行每组一次。
- 策略显式参数注入:公共 `simulate()` 委托 `detail::simulate_spmd(...,
  ExecutorPolicy)`;测试用 kRoundRobinShifted((group+1) mod R,同为窗口
  内排列)证明计算结果与调度公式解耦(位级一致)。**无进程级全局钩子**。

### 4. 交换生命周期(ExchangeOperation,替换 submit/wait 对)

单槽 + 移动所有权:`begin(vector<OutboundBlocks>) → ExchangeOperation
(move-only) → complete() → vector<CompressedBlock>`。不引入空壳包装
类型(无 ExchangePlan/ReceivedBlocks)。失败语义状态机(完整版见
src/communication/exchange.hpp 头注释):

```text
pending --complete 成功--> done(槽位释放)
pending --就绪确认失败(契约构建、贴出前、全体协同)--> 可清理失败:
        抛出,槽位释放、交换器可复用
pending --保护区任何失败(分配、贴出后异常、MPI 错误、Waitall 非成功)
        --> 经作业级失败入口立即中止:不返回、不带在途请求展开、不先
        释放缓冲(只有 Waitall 成功返回才认定请求全部完成)
pending --Waitall 成功后的解包/计数校验失败--> 可清理失败(请求全清)
pending --异常展开析构--> 本地清理(恒无在途请求:请求只存在于保护区
        内部)+ 交换器毒化(后续 begin 拒绝)+ 契约构建诊断;仅允许随后
        进入作业级失败路径,正常控制流不得丢弃 pending 操作
moved-from --> 无资源;重复 complete = std::invalid_argument
```

- 保护区:接收缓冲与请求数组**先分配后贴出**;贴出后一切异常(含
  bad_alloc)与 MPI 错误先诊断再经注入的作业级失败入口(MPI 实现 =
  session_abort(42);Loopback 注入测试桩)中止。
- 校验承诺与构建开关对齐:`complete()` 返回 = 解析所必需的线格式校验
  通过(magic/version/codec/载荷长度一致,两构建一致);尾随字节等
  防御检查与就绪确认仅契约构建。窗口级集合核对是驱动职责:两构建的
  块数单计数 + 按 id 查找,**契约构建**额外核对期望集合(重复/意外/
  缺失具体化,例:期望 {A,B} 实收 {A,A} 必须报错);**Release 不扩大
  检测承诺**。
- 实现注意(曾出过的缺陷):描述协商必须先于发送缓冲转移 —— 先把包
  move 进操作对象会把协商用的 per_dst 掏空,得到零长度声明。

### 5. 启动层(部署与验收分离)

- **入口**:控制面 = `10.18.133.8x:2282` 免密 ssh(集群 4 节点 dcu0-3);
  PRRTE 参数实测入口为 `--prtemca plm_ssh_agent "ssh -p 2282 ..."`
  (OpenMPI 5.0.3;不使用旧式 OMPI_MCA_plm_rsh_agent 假设)。hostfile
  条目 = IP + slots(`10.18.133.80 slots=8`),**不含端口**;端口属
  launcher 参数。数据网卡为独立启动配置(本集群 IB 多网卡 +
  docker0/clash tun0,若需限定用 `--mca btl_tcp_if_include` 显式指定)。
- **数据面(实测事实)**:跨节点走默认 UCX(RDMA/IB),16 MiB ×8 往返
  校验和一致、单向 32 GB/s;**pml ob1 跨节点在本系统于 MPI_Init 挂起**
  (与 btl 网卡选择无关;单节点 ob1 保留 —— UCX 1.15 ABI 缺陷在 ASan
  进程损坏大消息,ADR 0009 §8)。`tests/mpi/run_mpi.sh` 的
  `COMPQSIM_MPI_PML` 默认:单节点 ob1、跨节点不固定(UCX)。
- **共享存储**:/workspace 为同一 NFS 导出(192.168.50.72,
  proto=rdma),四节点同路径可见 —— 二进制无需部署,远端仍需 `-x` 传播
  LD_LIBRARY_PATH 等环境(非交互 ssh 无 profile)。非共享环境用独立
  部署步骤(scripts/deploy_multinode.sh,带版本目录与清单校验),验收
  脚本绝不兼任部署。
- **验收**(`scripts/run_dist_multinode.sh`):preflight 只读核查(身份/
  MPI 版本/DTK/卡数/二进制);每腿 PASS/FAIL/**NOT_RUN(原因)**,资源
  不足的目标规模(如 2×8 缺卡)记 NOT_RUN 不冒充全绿;Abort 口径 = 作业
  非零结束 + 失败标记 + 无遗留进程(不要求各 rank 相同退出码);超时腿
  额外检查远端进程清理。
- **已验收环境事实**:四节点 × 8 DCU(BW1000/gfx936)、OpenMPI 5.0.3
  全网一致、/opt/dtk-26.04 一致;重构前双节点 np=2 与 2×8=16 的
  compqsim_dist_tests 即全绿(执行模型无需"多节点专用"改动)。
- **[2026-10-11 增]网络环境唯一真实源**:`scripts/cluster.env`(环境数据:启动端点/hostfile/探测目标与兜底(`*_EXPLICIT` > 探测 > `*_FALLBACK`)/NUMA 表)+ `scripts/env.sh`(节点级探测与固定调优,`source scripts/env.sh` 即用;改编自 /workspace/env/env/env.sh,按"环境数据/固定策略"分离,注释块一并迁移;上游文件保持原样独立服务 Megatron 工作流)+ `scripts/launch_with_binding.sh`(每进程 NUMA 绑定)。消费脚本(run_mpi.sh/run_dist_multinode.sh/deploy_multinode.sh)统一 source env.sh 取端点(hostfile 参数缺省化);run_mpi.sh 仅跨节点 source(单节点环境与历史一致),并把 env.sh 引入的运行时变量(HSA_FORCE_FINE_GRAIN_PCIE/OMP_NUM_THREADS)经 -x 对齐到远端 rank;既无环境覆盖又无配置时显式报错。环境值以 cluster.env 为准。
- **[2026-10-12 修订]env.sh 只导出有消费者的变量**:①不再导出
  `COMPQSIM_MPI_HOSTFILE`(run_mpi.sh 的跨节点开关)—— 被 source 进
  shell 后会让全部单节点测试腿静默切跨节点(pml 翻 UCX,ADR 0009 §8
  的 ASan 数据损坏路径);跨节点按需显式
  `COMPQSIM_MPI_HOSTFILE=$COMPQSIM_HOSTFILE`。②RCCL/训练栈导出
  (NCCL_*/GLOO_*/ROCSHMEM_*/探测段等,当前 MPI+UCX 路径无消费者)
  整块注释保留,RCCL 接入(ADR 0008 后移项)时取消注释。

### 6. 性能对照口径

- 基线与对照:同单节点环境、同用例(BMQSim n24 raw/hipSZ,np=8,CLI);
  **每 rank** 峰值 RSS 经 `mpirun --tag-output -np 8 <rss 包装> <exe>`
  逐 rank 采集,报告最大 rank 峰值/中位,不作跨 rank 求和;墙钟 ×3 中位。
- 10% 墙钟 / 5% RSS 为**复查触发线**(检查噪声/深拷贝/分配次数),
  不是架构退化判定。begin/complete 路径 move-only、无载荷深拷贝。

## 后果

- MPI 头仍限于 src/communication(.cpp 与本目录内部头)与 tests/mpi;
  check_deps 守卫不变。
- 通信探针期望表不依赖拓扑(计数只依赖 R),会话建立期的 2 个集合
  通信不进入 simulate 区域,ADR 0009 的 0 诊断通信/simulate 承诺不变。
- 后续优化的落点:局部性/负载均衡 → Scheduler;分片策略 → Placement
  与装配点;稀疏通信/聚合 → 交换实现内部;通信重叠 → 窗口协调与操作
  资源;GPU 缓存/直达 → 缓冲驻留与传输实现;成本感知 Stage → planner。
