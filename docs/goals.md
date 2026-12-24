# CompQSim 开发目标

## 愿景：Compressed-State-Native 量子模拟器

CompQSim 的核心是构建一个 **Compressed-State-Native Quantum Simulator**：不再将压缩视为传统状态向量模拟器上的附加内存优化，而是把**压缩态块（Compressed State Block）作为量子态的一级数据表示**，未压缩状态仅作为短生命周期的执行工作集。

整个模拟器围绕"**尽量少物化、少搬运、少通信未压缩数据**"设计：通过块级自适应压缩、生命周期感知的解压–计算–重压缩执行、压缩感知的电路划分与层次化内存管理，使计算、存储和通信统一围绕压缩数据组织；在多节点环境中直接传输可变长度的压缩块；最终由编译器联合优化 qubit mapping、stage、block、codec、placement 与 communication schedule。

> **本质目标：以压缩态为核心系统抽象，最小化量子模拟全过程中的 Data Amplification。**

## 四个核心优化方向

### 1. 优化压缩｜Compressed State

把压缩态作为核心存储形式，而不是附加优化。

- 分析量子态的数据分布与演化特征（振幅结构、相位集中性、块间 / 块内差异）；
- 设计更适合量子态的压缩表示，如 Cartesian / Polar / cuSZp3；
- 支持 block-level adaptive compression：按块选择表示与编码参数。

*现状基础：持久块由 CompQSim 原生编解码器管理。窗口内按误差额度选包，超额时可使用精确包，阶段汇总质量并更新账本。*

### 2. 优化电路切分｜Compression-Aware Execution

面向解压、重压缩与数据访问代价优化执行组织。

- 以解压 / 重压缩 / 访问代价为成本模型，优化 circuit partition、gate scheduling 与 fusion；
- 尽量让一次解压后的 working set 执行更多 gate；
- 减少解压次数，延长数据驻留与复用时间。

*现状基础：mixing 驱动的两遍规划与条件位优化已减少重复物化，有界组窗口约束工作集规模；单层执行定价 Planner 已引入通信、压缩与工作区联合成本评估（`plan_candidates` / `schedule_cost_native`），进一步与块级自适应编码和门融合的深度联合优化仍待演进。*

### 3. 优化内存调度｜Hierarchical Compressed Memory

构建统一的 CPU–GPU 压缩内存池。

- 以 compressed block 为管理单位；
- 根据访问热度、复用距离、压缩率、解压代价与下一次访问时间动态决定 GPU / CPU 放置；
- 与电路划分联合优化。

*现状基础：设备侧工作集物化与 Host 侧预算约束（窗口缓冲预算、新旧载荷共存峰值）已有；统一压缩内存池与热度驱动放置未实现。*

### 4. 优化通信｜Compressed Communication

多节点间直接传输压缩块，减少网络字节数。

- 针对细粒度、变长、不规则通信进行 block aggregation 与通信合并；
- accelerator-direct RDMA / GDR 优化，避免不必要的 host staging 与解压。

*现状基础：持久块格式已演进至 `v5`，跨 rank 通信已切换为 `RCL1` 目录协商 + RCCL 双 arena GPU-direct 数据面；进一步的计算–通信微窗口重叠与细粒度通信合并仍在持续优化。*

## 与当前架构的关系

四个方向在现有架构中均已预留接缝（模块职责与依赖方向见 [architecture.md](architecture.md)）：分片模块封装 owner 与本地索引（支撑放置策略演进）、执行组织与 owner-commit 四段分离（支撑流水线与重叠）、通信层只依赖块传输描述（支撑 RDMA / RCCL 替换）。本文档回答"为什么与往哪去"，架构文档回答"是什么与怎么接"。
