## 存储与生命周期重构(四阶段)后的口径

- 池统计复现:临时统计构建(`cmake --preset dtk-hip-release -B build/tmp-profiling
  -DCOMPQSIM_ENABLE_PROFILING=ON`)运行后读 `RunStats`:有效载荷
  (`persistent_payload_bytes`)=Σ payload_len;实际分配
  (`persistent_reserved_bytes`)=已发布编码载荷容量(不含工作集/scratch/
  池空闲保留 —— `pool_idle_retained_bytes` 单列);`device_resident_bytes`
  = Device 驻留载荷;`device_spill_count` = 设备降级次数;验收后清理目录。
- 容量验收为纯实测口径:固定用例记录四个实测数,不与虚构的旧分配模式
  对比;"实际分配 ≈ 有效载荷 + 有界取整"为编码载荷口径的目标线。
- **重构 A/B 实测记录(2026-10-14,dcu0 本机,基线 = 2b93368 worktree,
  blocked_sim n=20 layers=8 seed=20261009,墙钟 ×3 取中位)**:
  - 单进程: dense 207→116ms(-44%)、raw-narrow 894→178ms(-80%)、
    raw-wide 407→66ms(-84%)、hipsz-wide 4025→2842ms(-29%)。
  - np=4(rank0): dense 243→94ms(-61%)、raw-narrow 381→140ms(-63%)、
    raw-wide 197→149ms(-24%)、hipsz-wide 1006→764ms(-24%)。
  - 机制拆解(统计构建,单进程): D2H 全模式归零(基线 16/560/272/25.6
    MiB → 0;产出驻留设备,HipSZ 持久化 D2D);H2D 基本持平(+3%,初始化
    直拷入账);hipSZ host_submit 4057→500ms(库内同步拆除)。
  - 口径:单机单负载、×3 中位;dense 首跑方差大(设备预热),已取中位;
    查询路径与多节点墙钟未在本记录内(blocked_sim 第 4 参数可追加查询
    计时;多节点验收为功能矩阵)。复现:基线 `git worktree` + 上述
    cmake 参数构建 release 基准即可。
- **溢出(GPU 显存不够 → 降级 Host)工况实测(2026-10-14,n=26、1 GiB 态、
  设备预算 256 MiB、blocked_sim 同负载;经 COMPQSIM_BENCH_DEVICE_MB/
  MODES 注入)**:
  - raw-wide:基线 ~78s → **~30s(-62%)**;hipSZ:基线 ~445s → **~314s
    (-29%)**;hipSZ 自动预算(全驻留):~311s(-30%)。
  - 正确性:raw norm=1.000000;hipSZ 溢出与全驻留 norm 逐位一致
    (0.982656,31 轮有损累积误差的合法值)。
  - 该工况曾暴露两个真实缺陷并已修复(均有回归测试/门禁覆盖):
    ①staging 上传/延迟下载共用槽位,未消费的 D2H 被 H2D 覆写 → 结果
    错误(norm≈0.01)——上传/下载槽分离,下载槽以票据制在被消费或强制
    排干前不得复用;②层级核算逐槽扫描 O(n),分配热路径上 O(n²)
    (n=26 hipSZ 自动预算 2291s)——增量计数 O(1)+ hipMemGetInfo 1s
    时间缓存;③溢出失败路径的回收曾清空 Host 空闲表 → 每块 new+清零
    churn,改为仅回收设备空闲。
- 多节点验收:`scripts/run_dist_multinode.sh`(PASS/FAIL/NOT_RUN 口径);
  ③④里程碑各跑一轮,结果记录在本节(最近:12/12 PASS)。
- 预算语义:`device_memory_budget_mb` 为会话内该设备总占用上界
  (设备池+工作集+scratch+预约+查询设备资源;0=自动 = 当前占用 +
  max(0, 空闲 − 安全余量),增量判定;空闲保留按与租出同一选槽规则
  判兼容,不兼容空闲不抵扣新增需求,准入失败时先回收再判)。自动预算
  的空闲读数 1s 时间缓存 + 池自身物理净增校正;外部登记
  (`note_external_device_usage`)值变化即失效缓存强制重采样。设备
  物理申请 OOM(DeviceOOMError,容量类)恢复:失效缓存→回收该设备
  空闲→重新准入→最多重试一次→仍失败降级 Host;普通错误不进恢复。
  设备层槽位匹配为受限 best-fit:复用容量 ∈ [需求, 2×需求] 的空闲槽
  (lower_bound 天然优先精确命中),超出转物理分配;准入与租出共用同一
  选槽规则,核算/回收按实际槽容量。RunStats 池统计另含
  `oom_events/oom_recovered/oom_spilled` 与 `device_reuse_hits`(采集
  时点进程累计,跨 rank 求和;oom_events=进入恢复流程的请求数,普通
  错误异常逃出路径不闭合恒等式)及 `device_pool_peak_bytes`(池保留
  水位,跨 rank 取最大 rank——各 rank 峰值之和不代表同时刻全局峰值)。
  `host_memory_budget_mb` 约束 Host 层占用(超限先回收池空闲);
  `window_host_budget_mb` 约束单窗口瞬态。
- 基准每 rank 诊断:`compqsim_circuit_bench --out X` 时每个 rank 追加
  一行本地计量到 `X.rank<r>`(单次 simulate 前后快照差值:oom/spill/
  物理申请/复用命中/保留水位),与 rank0 主记录的全局归约值分工;
  MPI 验收以该文件确认每 rank 压力,不把各 rank 峰值之和当全局峰值。

- **S3 执行器 M1 实测记录(2026-10-27,HCU1 单机,ABBA×4 区块 + A/A 校准,
  A=新 P0、B=新 P3 同底座、C=旧生产 f5f867c;全进程墙钟;判据与逐样本
  数据见会话外档 criteria2/results2)**:
  - 主信号(qaoa/rc hipSZp):B/A +9.0%/+18.0%,B/C +18.8%/+31.4%;
    组间分离远超各自 A/A 带(3.5%/0.2%);新底座在压缩重载上本身快于
    旧生产(A 也赢 C 约 10–14%)。
  - 分段(profiling 构建):收益集中于 execute 段(qaoa 891→710ms、
    rc 6096→4827ms);norm 查询固定 ~110–220ms/次;init ~62ms(hipszp)。
  - 跨实现一致性:四场景全部 run 三个执行的 norm 值逐位一致(12 位)。
  - 跟踪项(未收敛):轻载 raw 场景(qft raw)新底座对旧生产全进程回退
    ~5–6%(execute 段 P3≈P0,差异在固定开销;量级小于该场景自身噪声带
    5.9%)—— 待诊断项,不影响主信号;机制疑点:多流/票据/账本固定成本。
  - 过程缺陷修复:票据事件回收把 hipErrorNotReady 误判为失败(release
    触发,已修);已入常驻回归覆盖路径。

- **S3 执行器 M2/M3 记录(2026-10-27)**:
  - M2 完整单 rank:实验室冻结四 28q 电路(qft/qftentangled @ b16g22,
    rc/graphstate @ b16g26)× raw/hipszp —— 新引擎 vs 旧生产 f5f867c 的
    全编码块表(4096 块/例)逐位一致,采样振幅哈希与 norm 全同;hipSZp
    超出"≤1e-3"容差要求达到逐位一致(编解码路径未改 + 确定性)。
    比对工具为会话外档(双树各编译),不入仓库。
  - M3 两 rank:双组受控批次(任意 rank 数恒 ≤2 活跃组;组对跨相邻
    窗口,预取交替推进);窗口共同准入的打包 MIN 改为对 (w, pf) 分量
    归约(打包字典序会掩盖预取拒绝;两次标量归约,集合次序不变)。
    np1/np2/np4 矩阵绿;np8 环境受阻(4 卡可见,每 rank 一卡)。
  - np=2 收益(探索性 ×2 重复,vs 旧生产):qaoa hipszp ~1.75s vs ~1.90s
    (约 -8%)、rc hipszp ~4.77s vs ~5.67s(约 -16%)。
  - **勘误(2026-10-27 审阅发现)**:M3 的两项代码改动从未进入本仓库 ——
    补丁在 worktree 清理事故中丢失(见下方"工作区清理"条),193a543
    仅含本文档。仓库内 R>1 一直运行过渡期单组(resolve_max_active=
    ranks>1?1:2),打包 MIN 及其掩蔽缺陷一直在(因 pf 位恒真而潜伏);
    上方 np=2 数字对应的治疗组二进制无法由仓库源码重建。已在同日
    重落(见下方"M3 重落"条),测量需以重落后代码复跑。

- **M3 重落与执行器修缮(2026-10-27,代码审阅驱动)**:
  - M3 功能重落:max_active = 2 对任意 rank 数(组对跨相邻窗口,交换
    完成即门输入;引擎与测试沿用 R=1 已验证的同一机制)。
  - 窗口准入取更简修复:删除恒真的 pf 预取位与 coexistence_bytes 参数
    (自引入起恒传 0 → pf 恒真,为死位),单标量 MIN;掩蔽缺陷随之不
    存在,零集体快速路径保持。
  - 缺陷修复:GroupStream ② 的 persist_room 原为整轮预读,多通道同轮
    相继提交可突破 kMaxPersistTasks(8)达 9;改为逐通道现读。
  - 简化:删除 raw 回退的"借通道"机制(kTaskWaitRaw/try_submit_raw_
    persist/slot_persist_owns_lane/⑤ 第二重扫描)——raw 与压缩成功者
    同等保留通道至 persist 余量出现(kMaxPersistTasks 8 ≫ 通道 2,
    饱和罕见,吞吐代价可忽略)。
  - 预算口径统一:budget_admits 增加设备空闲可复用抵扣(新
    MemoryManager::device_idle_reusable_bytes,与租出同一受限 best-fit
    选槽规则的字节版),消除与 device_admits 的双公式分歧;保守口径
    只计能完整吸收一笔 capacity_bound 需求的空闲槽。
  - 看门狗补齐:StallGuard 统一墙钟口径,覆盖主循环/交换等待/
    drain_stream/退休排干(原仅主循环有 120s 上限,交换等待可无限挂)。
  - 其余:persist_task_waits/degraded_admissions 按 result.hpp 声明的
    "与统计开关无关"语义解除 kProfiling 门控;删除 TicketPool::
    recycle_all_completed(无调用者)、submit_next_inputs 不可达防御
    分支;设备分配意外失败降级 Host 的注释改为如实描述(下一安全点
    check_host_budget 失败,执行类)。
  - 重落验证(同日,4×BW150):premerge 档位两树 190/190 全绿(np1/np2
    分布执行含新双组路径);extended 193/195 —— np8 为既记环境限制
    (4 卡对 8 rank,无卡 rank 无可见设备),debug 树 verify 腿 raw
    randomcircuit_24q b14g16 超 300s 逐例预算系 ASan 构建 4.65× 开销
    贴边(预算按 release 63s 标定),非代码回归;release 树 verify
    裁定 "frozen baseline reproduced"(85 例 × release/profiling 两遍
    606.9s)。A/B 同卡独占定时:旧/新代码 randomcircuit_24q raw 14/16
    62.4/62.6s、hipszp 14/16 124.5/124.4s —— 无性能回归。

- **冻结基线复核补跑(2026-10-27 追记,工具与数据已于 2026-12-14 删除)**:
  S3 引擎接入后冻结基线复核完整通过(85 例 × release/profiling 两遍,
  3 卡分片 739s,"frozen baseline reproduced")。此前"外部语料不可得"结论有误 —— 实验室
  worktree 存有同管线语料副本(corpus/mqtbench 为仓库根相对路径,
  /corpus/ 已 gitignore,副本接入即跑,无需 mqt.bench 再生成)。
  该副本已置于本仓库 corpus/mqtbench 供后续复用。

- **工作区清理与来源修正(2026-10-27 追记)**:删除三个实验/参照
  worktree(async-lab、lifecycle-probes、f5f867c 参照),只保留主仓库;
  exp/* 分支与其提交数据保留在库内。清理时发现并修正一处来源事故:
  M3 的分量归约补丁曾因工作目录残留误入参照树,随后一次失败的
  premerge 使参照 release 二进制被污染源码重编;M1 两轮测量的
  old_binary 哈希记录(38f86e38)证实未受影响,参照树还原后可复现
  构建(同哈希),np=2 探索性对比已用纯净参照复测,结论不变
  (qaoa ~−8.7%、rc ~−15.6%)。实验流二进制(1.5 GiB,未入 git)移存
  会话外档 lab-streams/;语料 qasm 已在 exp 分支与主仓库 corpus/ 各有一份。

</details>
