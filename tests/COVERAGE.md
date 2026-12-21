# 当前测试覆盖

日常检查沿用 scripts/run_tests.sh 的 fast、premerge、extended 档，按需要用 CTest 过滤。

| 当前契约 | 入口 |
| --- | --- |
| H 预算、两种控制策略、精确回退（含证书包络不可构造时的精确阶段）、增益与阶段接受/拒绝判定 | compqsim_tests |
| FP32 SoA 门与缓冲边界 | hip_executor_kernel |
| 组质量绑定与结算、标量路径、内存准入、结果与阶段增益 | compression_matrix_np1 / np2 |
| MPI 一致失败、消息所有权与格式、公共结果查询 | 现有 mpi / dist / runtime 测试 |
| 多节点执行（拓扑块/交错映射、np16 数值矩阵、通信隔离/借用会话、RCCL 故障、GHZ/别名跨节点解析与存储闭合） | `multinode_*` ctest 腿（`COMPQSIM_MULTINODE_HOSTS` 注入端点，未配置时 SKIP）与 `scripts/run_dist_multinode.sh` 完整验收矩阵 |
| Raw 阶段全局存储字节(无统计归约)、查询 Host 预算准入与租约释放、真实峰值不误拒(批量/有序/稀疏分组/缓存复用/空分片) | dist_exec_np* / compression_matrix_np* / mpi_query_budget_abort / mpi_query_budget_device_raw / mpi_query_budget_native / mpi_query_batch_budget / mpi_query_budget_reuse / mpi_query_empty_shard_norm / mpi_window_admission_boundary |
| 独立参考态身份、原始 H、完整包与阶段压缩率 | `circuit_bench_helpers` / `reference_large` / `corpus_bench_helpers` |
| AoS-only v5 载荷、b>16 子包目录、b<16/SoA 与 b>16 多子包端到端、编码预览与重载位等价 | `rccl_directory_tests`、`bulk_wave_plan_tests`、`hip_codec_operators`、`hip_runtime_core`、`dist_exec_np*`、`rccl_exchange_np*` |
| 数值界与阶段 `Bmax` 矩阵、20/30/40 MiB 内存单调性 | `numeric_bound_tests`、`memory_device_tests` |
| 启动失败全体一致可达 + 会话复用、Raw/Native 混用、预算/准入参与不一致 | `dist_exec_np2` 的 startup 负例、`collective_probe_tests` |
| 范数审计（gate/codec 分解恒等式） | `hip_runtime_core` 的 norm-audit 用例 |
| 电路先验 Product 传播（17 门/随机电路 FP64 核对）与单项拟合/有损准入/残差直测、驻留模板异步重载 | `product_prior_tests`、`hip_codec_operators`（structure/product 用例）、`dist_exec_np*` 的 phase 电路用例 |
| >28q 解析参考（GHZ/Clifford 与均匀态） | `dist_exec_np1` 的 30q analytic 用例 |
| 同卡配对 Alias（任意块宽/布局，np1/2/4，精确复用+解码后 GPU 实测+整组信用、全局表与远程 owner 退休/复用）与远端 owner 查询 | `dist_exec_np1` / `dist_exec_np2` / `dist_exec_np4` alias 用例、`source_retirement` 用例、`orbit_alias_trial` 设备用例 |
| 20q 多卡验收流程（synth b16/g18、np1/2/4、两种策略、30 次） | `benchmark/circuit/scripts/multicard_acceptance.py` |
| 逐 stage 逐块包字节/codec/参数/增益的字节级回归（黄金基线，确定性 dither 重放） | `dist_golden_np1` / `dist_golden_np2`（extended）、`tests/data/golden/` |

## 多卡压缩分支（feat/multicard-compression）

- 风险→测试：AoS-only v5/子包目录 → `tests/unit/wire_format_tests.cpp` 的
  b>16 目录/边界拒绝与 `tests/hip/planar_codec_tests.cpp` 的 b<16、SoA、
  b>16 多子包往返；几何能力矩阵与启动拒绝 → `dist_exec_np2` startup 负例；
  数值界/阶段上界 → `tests/unit/numeric_bound_tests.cpp`（含 >25,000 组合）；
  设备内存估算一致性/单调性 → `tests/hip/memory_device_tests.cpp`；
  范数分解 → `simulate_public_tests.cpp` norm-audit；同卡配对 Alias 查询 →
  `dist_exec_tests.cpp` alias 用例；20q 验收 → 脚本产物。
- 说明：跨组 Alias 由 StageSchedule 分块访问序同卡配对执行（代表组窗后紧跟
  配对组窗，缩窗不跨相位边界），资格不成立时普通调度且不建跨组 Alias。
  Trial 在配对组逐点比较：精确相等复用 Owner 质量矩，非精确解码最终 Owner
  包后于设备端实测并整组重认证；组内 Alias 同路径仅替换 mate 槽。下一阶段
  开始执行全阶段 alias→owner 表收集（allreduce 计数 + allgatherv 形态；
  空表同样执行集合），Owner 包定向取包去重并登记，普通窗口输入命中登记
  时直接引用缓存副本（内存仍按阶段起始增量计价）。全局 alias 表同时驱动
  owner 延迟退休：本地读由 SourceRetirement 门限，远程读由阶段起始传输
  discharged。创建恒同卡，`aliases_cross_rank_committed` 已删除。
  Alias 按实际块几何运行（本地试探覆盖 b=12–18 × AoS/SoA）。
- 删除/替代：平面 `PlanarParams`/`PayloadLayout` 及其 47 B 信封被 v3
  AoS 载荷替代；Raw/Zero 语义不变。

下方归档记录对应 develop@b9188d8 的原版测试覆盖，仅供历史追溯。

<details>
<summary>develop@b9188d8 的原版测试覆盖记录</summary>

# 测试覆盖台账（轻量）

## 三档实测时长（2026-10-15 第 4 轮去重后复测，8×BW2000）

- fast ≈ 16 s（Release 构建，仅必要目标 + 138 项；第 4 轮净 -2 删重
  /+5 补 backend_info/errors 覆盖）
- premerge 两构建全绿（Release 421 / Debug 423 项注册；RCCL 迁移后
  注册数以 run_tests.sh 注册数核验行/fixture 日志为准，np5 注册已删）
- extended 全档 160 项注册（其中 legacy 冻结基线腿单独复跑 522.9 s 全绿。
  首轮 extended 中基线 release 遍 3 例超时 rc=124——三分法"资源类"失败：
  当时 release 分片慢 ~10×（系统态 37%）而 profiling 分片正常、单例直跑正常，
  属机器瞬态争用；复跑即绿，数值比对从未失败）。

只记三样：权威覆盖映射（哪个风险由哪条测试承担）、真实缺陷回归清单、删除-替代关系。

## S3 执行器生产化覆盖(2026-10-27)

- **风险→测试映射**:
  - 完成交错不变量(槽代写前于读/通道单占用/persist 通道所有权/等待票据
    必已记录/drain 零残留)与输出字节无关性 → `tests/unit/group_stream_engine_tests.cpp`
    (MockExecutionContext:流序 + 脚本化完成序 fifo/lane-first/random/stalled,
    W1/W2/W4/W6 检测;P0(组末)≡P3、零证书轮转、Pending 上传不吞源、
    预算增量恰好容纳/紧预算拒绝、范围票据代身份拒绝陈旧事件)。
  - 真机多代交接(qft_24q b10/g18 实计划 256 槽段 × 非零执行组≥3,轨迹
    断言)、全块表确定性(重复运行逐字节)、未记录票据硬拒、设备驻留输入
    D2D+租约退休 → `tests/hip/s3_engine_lifecycle_tests.cpp`。
  - 内存语义变更(publish/install 替换返回旧载荷所有权,由调用方挂完成
    条件退休) → `tests/unit/state_tests.cpp`、`tests/unit/memory_pool_tests.cpp`
    随新语义改写;驱动侧退休回收由真机回归覆盖。
- **真实缺陷回归**:票据事件回池双条件(事件完成 且 引用者退出)中
  hipErrorNotReady 被误判为失败(release 腿触发;修复 334fc5a)—— 由
  P3 路径全部真机测试承担(范围票据在事件未完成时销毁的路径)。
- **删除-替代**:P0 路径与 COMPQSIM_EXEC_MODE 开关随 M1 收官删除
  (归因测量完成,底座留档于会话外档);原 P0/P3 差分用例改为 P3 重复
  运行确定性回归(同一比对机制)。
- **2026-10-27 审阅修缮后的映射更新**:
  - raw 回退"借通道"机制整体删除(kTaskWaitRaw/try_submit_raw_persist/
    slot_persist_owns_lane;raw 与压缩成功者同等保留通道至 persist 余量
    出现)——mock 交错测试的字节无关性断言天然覆盖新路径(通道保持
    单占用 + persist 源绑定产出通道);`memory_device_tests` 裸驱动用例
    随之简化(恒 persist_room=true,kWaitPersistTask 不再出现)。
  - GroupStream ② persist_room 改逐通道现读(修复同轮多通道提交突破
    kMaxPersistTasks 的缺陷)——由引擎单测的"输出字节无关于完成序"
    承担行为面;上限不变式由代码结构保证(单点递增/递减配对)。
  - M3 重落(max_active=2 任意 R):R=1 的 mock/真机多代交接测试
    (同一引擎机制)承担;R>1 需真机 np 矩阵复跑(dev 记录见
    development.md M3 勘误条)。
标签/设备/档位由 CMake 承载；缺陷说明写在测试文件头注释附近；不复制逐测试四维元数据。

## 结构性发现

### 窗口准入"部分缩窗"不可达（2026-10-15，1b 实证）

`admit_window` 的 `w`（实际准入组数）在当前运行时**只能等于 candidate 或 0**，
`0 < w < candidate` 的部分缩窗分支实际不可达：

- **瞬态路径**：单组瞬态足印 ≈ 2×bpg×(block_bytes+envelope)，随 (b,g) 按 2 的幂量化；
  预算粒度为 1 MiB（`window_host_budget_mb` 整数 MiB）。部分缩窗需要单 rank 的两组
  累计足印落在 (fp1, fp1×堆叠比] ∩ (预算内]，堆叠比 ≤1.5（executor 轮转 g mod R，
  同 rank 永不连执两组，只能叠加发送侧），而量化步长 ×2 —— 收口窗口内不存在可达值。
  超预算时直接 w=0（`UniformConfigError`，如 b=15/预算 1 MiB）。
- **持久路径**：`persistent_admissible` 只在容量集中（executor 发布使状态集中于少数
  rank，现有 "persistent concentration" 用例，np≥4）触发整窗拒绝（w=0），从不部分收缩。
- **实证**：经 `COMPQSIM_RUNTIME_TRACE` 的 ADMIT 观察（window_driver.cpp 观察点），
  np∈{1,2,4}、b∈[10,15]、g∈[b,b+2]、窗口预算 1/2/4 MiB、host 预算 1–24 MiB 网格，
  admitted 恒等于 candidate（共 ~20 组配置，无一缩窗；b=15/win=1 为合法硬拒绝）。

影响与处置：三条曾名为 "shrunken windows" 的用例改名为"预算启用等价性"
（runtime_raw_tests / hipszp_runtime_tests / dist_exec_tests），只声称验证预算路径
启用且结果不变。若未来需要真缩窗覆盖，需先做生产变更（如字节级窗口预算粒度），
届时用 ADMIT 观察点可直接验证 `0<admitted<candidate`——该决定需维护者批准。

### D4 Outer 条件分支的激活构造（2026-10-15，1a）

Outer 条件分支只在控制位携带非零 |1⟩ 分量时才真正生效；从 |0…0⟩ 出发且 Outer 位
只吃对角门则恒为 |0⟩（门可被整体忽略而通过）。激活构造：前一 Stage 用 h/x 把控制位
拉进 Inner 制备，容量切分后于后续 Stage 以 select 身份条件执行（d4_executor_tests
文件头注释有完整说明）。目标位需加 T 相位避免 X 本征态（|+⟩）下施加/跳过不可区分。

### hipSZ 契约测试改为适配器直测（2026-10-15，1c）

旧套件经 tests/hip/support/hipsz_probe.hpp 复刻守卫/容量/清零逻辑（头注释自认
"逻辑同源"），生产异步适配器（compress_async/poll/scratch 复用/事件）零直接覆盖。
重写为直测 src/backend/hip/hipsz_codec：往返严格界（跨分支元组替代 84 全积）、
异步完成协议（不要求首次 poll 为 false；未就绪不写长度哨兵）、同一 scratch 串行
复用与全新 scratch 字节一致（半零块跨轮 A/B/A）、零/非零交替、生产守护边界、
MaxAbsScanner 协议与 NaN 标志、交错分量。装配层（memset 0、Raw 回退判定、元数据）
仍由 hipsz_runtime_tests 经 simulate 覆盖，未在适配器层复刻。
诚实记录：mutation 抽查"禁用每轮 scratch memset"当前套件未抓住（内核覆写其读取
的全部桶，memset 为防御性冗余）——复用测试守护的是 ensure/规模回归与显性状态
泄漏，非该 memset。

### 零跳过（Zero 状态 + 全零组快速路径，2026-10-21 产品化）

- **语义**：Zero 为规范块状态（`BlockMeta.is_zero` + `payload_len=0` + 空载荷）；
  `is_zero=false` 仅表示无零证书，不保证数值非零（保守漏判是契约内行为——量化归零的
  近零块不产生证书，跳过数可低于内容级普查数）。
- **证书来源**（可信三源）：初始化零块、hipSZ 编码守护（max_abs==0 严格零）、
  全零组快速路径输出。证书按当前组判定、随发布更新——不存在"永久免算"注册表；
  阶段重组使零块与非零伙伴同组时自然回到常规路径（zero_skip revival 用例钉死）。
- **风险→测试映射**：错误跳过非零组 → 相位敏感守护用例（t/rz/s 使跳过必然偏离
  1e-12 级参考）；路径未取用 → ZSKIP trace + PROFILING 计数（每个"期望跳过"用例
  断言跳过确实发生）；混合组零输入物化 → memset 位型契约（+0.0，与解码零载荷一致，
  适配器"解码前 memset 0"契约 + 查询位型用例）；跨 rank 对称 → wire v2 零信封
  （到达计数协议不变）+ dist np 无关性。
- **统计口径修订**：`blocks_materialized` 重定义为"写入稠密工作集的输入槽位"
  （零证书输入经 memset 物化仍计入——物化发生了，只是无上传/解码）；新增
  `blocks_decoded`（实际解码）、`blocks_zero_from_skip/guard`、`zero_input_memsets`、
  `groups_zero_skipped`。守恒恒等式：物化 + 跳过输出块 == 每段块数；
  实际编码 + 守护零证书 == 物化。
- **冻结基线拆分验收**：数值行（digest/norm/REJECT/det/rounds/blocks）原样保护
  （前置位型探针 56/56 腿证实现行路径零值振幅均为 +0.0，证据
  exp/zeroskip-probe-20261021/results/probe.tsv）；enc_raw/enc_hipsz/fallbacks
  计数列按新路径独立期望一次性更新（修订记录见基线文件头），不让物理计数虚报
  未执行的编码。
- **前提被合法推翻的用例重构**：init 期设备溢出/Host 预算拒绝两用例——零证书使
  init 不再为零块分配载荷，溢出语义移至执行期发布路径（触发点更新，语义等价）；
  窗口预算协调拒绝阈值改由 executor 侧上界项主导（发送侧足印如实归零）。

## 补缺口(第 4 步落地)

- plan_fingerprint 纯函数单测(unit/plan_digest_tests.cpp):同输入稳定;
  语义字段变化必改指纹(电路内容/global_phase/codec+eb/布局);rank 本地
  与性能参数(device_id/聚合阈值/窗口与 host 预算)必不改。不钉哈希常量,
  不声称无碰撞。Debug MPI 计划不一致场景仍由契约构建的 MIN==MAX 校验承载。
- CLI --simulate 主路径(cli_tests.sh):bell 电路 raw/hipszp 两腿,退出码 0
  + 范数行(此前 CLI 只测解析与报错路径)。
- Result 边界(dist_exec_tests "result batch and z-expectation boundaries",
  普通构建可见):空批次=空结果、重复索引按输入序返回、跨块批量与逐点一致、
  z_expectation 越界/重复抛 invalid_argument、空 Z 串期望恒 1。
- stats() root 本地读取契约(统计专项,profiling 断言):读取走归约缓存,
  退化为集体则在 np≥2 挂起/超时即失败;collective_probe 精确计数单列
  extended(“正式构建无诊断通信”仍按明示承诺保留验证;仅双关皆关的
  正式构建构建并运行探针,Debug/统计构建不含探针目标)。

## 真实缺陷回归清单（必须保留）

- **设备内存准入/缓存/OOM 三缺陷(2026-10-19 探索轮定位,生产化落地)**:
  R1 空间(不兼容空闲当可用容量;R1e 准入按取整后容量计价)、R2 时间
  (缓存窗口重复使用已耗额度)、R3 失败(容量类 OOM 未进恢复)由
  `unit/memory_admission_contract_tests.cpp`
  17 用例承载(FakeAllocator 注入,反例输入沿自探索轮;计数恒等式仅约束
  正常返回路径);两级 best-fit(一线 ≤2× 恒借、余量不足时二级复用已入账
  大槽)契约由同文件 B1-B6 与"tight device budget"回归承载(恰好 2× 可借、
  常规路径超 2× 不借、紧预算兑现 Raw 准入槽、精确优先、跨设备不借、
  准入-租出一致、变尺寸连续生命周期配额不变量),RCCL staging 峰值/读租约与
  工作区扩容峰值由同文件 scratch 回归承载,真机窗口定向审计(b17 2MiB 槽借 b16 1MiB 输出 + 旧 Result
  共存,双向断言不超卖/不误拒)由 `memory_device_tests.cpp` "best-fit
  borrow across block sizes" 承载。真机边界由 `memory_device_tests.cpp` "incompatible idle
  under tight user budget"(配额不被物理突破)与 "external registration
  growth"(登记入账+缓存失效)承载。测试隔离 = 每用例挂载自持状态的
  FakeAllocator + 句柄 RAII 归还,无全局状态 reset。
- `memory_device_tests.cpp:152` 显存溢出后的 staging 正确性；`:178` 多 Result 共存；
  `:195` 拒绝后清理/旧结果可用/下一次成功。
  （注:`forced device spill` 在 `--order lex` 下对既有代码即顺序敏感
  （5 MiB 预算是否溢出受前序用例常驻影响）,与 2026-10-19 改动无关;
  ctest 声明序恒绿。）
- `runtime_raw_tests.cpp` "failing execution leaves committed state intact"（已提交
  输出不被失败回滚破坏；注：其对照电路控制位恒 0，强度有限，数值判据靠全零态一致性）。
- 已发布输出不被后续编码覆盖（runtime_raw / hipszp_runtime 的 budget-activation 用例，
  原"shrunken windows"两腿）。
- 跨 stage 重新物化、混合 codec 元数据解码、空 shard、通信域隔离、协同失败与 Abort。
- `dist_exec_tests` "amplitude fetch is bit-exact across np"（-0.0 位模式回归）。

## 删除-替代关系表

| 删除/改名内容 | 时间 | 替代证据 |
|---|---|---|
| dense_hip ×2 具名副本 + 全索引 ×3 具名/内联 | 3e | tests/hip/support/hip_diff_helpers.hpp 与 tests/support/index_helpers.hpp 唯一定义(依赖方向守卫允许区拆分:纯索引无 HIP 头,dense 差分在 tests/hip);run_dist/run_blocked 两份驱动保留各自文件(合并即万能 harness,不做) |

| 删除/改名内容 | 时间 | 替代证据 |
|---|---|---|
| unit simulate 的 Bell/identity-barrier 用例（真实 simulate 调用） | 3b | Bell 为 simulate_public 纯重复（吸收 real/imag 拆分断言后删除）;identity/barrier 迁入 simulate_public（E2E 档）;CPU-only stub 负例保留原位 |
| RCL1 目录恶意输入（截断/坏魔数/版本/条数/重复/乱序/长度和/尾随） | Step1 | `tests/unit/rccl_directory_tests.cpp` 逐前缀与变异回归;生产交换协同失败由 `mpi_rccl_bad-directory` 故障驱动覆盖（准备失败一致清理+复用） |
| RCCL 故障矩阵（staging 预算耗尽、异步提交错误、提交后放弃、占用中重建） | Step4 | `mpi_rccl_staging-budget` / `mpi_rccl_async-error` / `mpi_rccl_abandon` / `mpi_rccl_rebuild`（tests/mpi/rccl_fault_driver.cpp） |
| 大块溢出边界（256MiB 组件级、2GiB 驱动级） | Step2/4 | `rccl_exchange_np2` 256MiB 用例、`mpi_rccl_large_2gib`（extended） |

| 删除/改名内容 | 时间 | 替代证据 |
|---|---|---|
| executor_corpus_hip.cpp 完整 dense 语料重跑(49 金值 ×3 份样板之一) | 3a | kernel 数学由 executor_hip_tests 基矢/全门矩阵覆盖;生产路径金值由 hip_runtime_corpus(simulate)承担;加载样板并入 support/mqt_corpus.hpp |
| simulate_corpus 逐例 probability 求和循环 | 3a | 全振幅已对照金值;probability 契约由 dist/collective 查询测试集中覆盖 |

| 删除/改名内容 | 时间 | 替代证据 |
|---|---|---|
| 恒真断言 6 条（wall_ms×3、init_wall_ms、abs()>=0、probability()>=0） | 3c | 无（恒真无检出能力）;probability 侧改为显式 NaN 检查保留其唯一可拦错误 |
| 'session info throws when not applicable' 用例名 | 3c | 改名对齐实际断言（活跃路径可用）;会话外错误分支本就在 finalize 生命周期测试 |
| options 默认值逐字段 pin（8→4） | 3c | 保留文档承诺语义（device_id auto/codec raw/eb 0/validate 通过）;调参默认由使用方测试覆盖 |
| memory_pool 槽位编号 pin | 3c | 改内容隔离 + 释放同伴存活不变（别名安全性不变量,不依赖实现布局） |
| hip_executor_transfer_roundtrip | 3c | 删除:零生产代码（测试自带 buffer 的 hipMemcpy 往返）;kernel 数学由同文件 basis/gates 矩阵覆盖 |
| reference 20q 上限的 20q 实跑 | 3c | 保留 21q 拒绝路径;上限内实跑由日常 ≤16q 全态对照覆盖 |

| 删除/改名内容 | 时间 | 替代证据 |
|---|---|---|
| d4 "working set shrinks versus all-touched planning"（混合闭包包含性断言） | 1a | 闭包包含性是 greedy 策略实现形状非契约；数值腿由压力用例覆盖 |
| d4 stage 数/inner 列表钉板断言（11 条） | 1a | 逐条三分类：算法承诺→planner CPU 测试既有；路径触发→select 断言；实现形状→删除 |
| "shrunken windows" 三条用例名 | 1b | 改名"预算启用等价性"+ 不可达性结论（见上） |
| tests/hip/support/hipsz_probe.hpp（整体删除） | 1c | 适配器直测（守卫=生产纯函数、期望独立推导）；装配层契约在 hipsz_runtime_tests |
| hipsz ":198 cost" 计时用例 | 1c | 删除（性能内容不进正确性套件；benchmark 无 ctest 注册，无需迁移） |
| hipsz 84 长度×误差×类型全积 | 1c | 跨实际分支元组（小块/非 2 幂/rate 桶切换/大规模/小振幅/强 弱界） |

## 删除-替代关系表（第 4 轮：跨层去重 + 钉板放松，2026-10-15）

| 删除/改名内容 | 时间 | 替代证据 |
|---|---|---|
| loopback 逐 shard 逐 id 复钉 owner=b mod R 公式 | 4a | distribution_tests 权威承载公式；loopback 改为跨 shard 精确划分性质（每块恰属一个 shard，无重无漏） |
| distribution shifted (g+1)%R 公式复钉 | 4a | window_scheduler_tests 权威承载公式；此处改为与 WindowScheduler 逐组跨模块一致性断言 |
| runtime_raw/hipsz_runtime 预算用例逐字同电路+同比较循环 | 4b | support/window_budget_case.hpp 单一定义（raw/hipSZ 两腿注册保留，诊断互不掩盖）；dist 腿限 np≥2 只留集体准入增量（np=1 等价性即 runtime 两腿） |
| dist hipsz engage 的 np=1 腿 + kBoundFp/L2 判据双份定义 | 4b | np=1 engage 语义由 hipsz_runtime_tests 承载；kBoundFp/encode_error_l2_bound 统一进 support/amplitude_checks.hpp；dist 留 np≥2 跨 rank 误差归约腿（用例名标注 np>=2） |
| simulate_public "blocked options produce identical raw results across splits" | 4c | runtime_raw "different splits agree"（4 配置全向量对独立参考）+ dist 强制分片（public simulate 对参考）；两次运行相等本身是更弱 oracle |
| qasm [semantic] 的 P/RZ 约定与 CX 方向两节 | 4c | builder_tests 同期望向量权威承载（同一参考解释器，无 oracle 增量）；u1/rz/cx 名字→门映射由 "all supported gate names mapped" + qasm==builder 等价用例承载；GHZ-3/u2/barrier 留（解析器特有） |
| mpi_tests np=5 注册 | 4c | np=3 已覆盖奇数/非 2 幂 rank 数；更大规模属 dist 矩阵（np 4/8） |
| tests/data/qasm/unsupported_if.qasm | 4c | reject/if_3q.qasm（sha256 溯源）统一承载 CLI/dist/baseline 三处拒绝路径；PROVENANCE 已记 CLI 消费 |
| wire 上界测试手抄 hipSZ 129+1024 常数 | 4c | 经 cf::max_encoded_bytes() API 取值（生产同源）；codec 公式钉板权威在 state_tests；wire 层只手推封套/回退公式 |
| planner 主用例 stage 边界/inner 集合/位置下标钉板 | 4d | 改契约性质：容量 b+|inner|≤g、区间连续、恰一次覆盖、barrier 唯一归属、模板按 orig_index 定位（Inner 重映射从所在段实际 inner 推导）；黄金分裂形状独占保留于 "mixing growth forces stage splits" |
| runtime_raw PROFILING 物化次数/H2D 字节精确公式、multi-stage stages==2 | 4d | 改下界 + 整块对齐断言；精确计数随驻留策略（跨段缓存/持久化/直拷）属实现形状；stages 改 ≥2（分裂必然性由容量推出） |
| memory_device 5 MiB 预算魔数 | 4d | 前提推导入注释（池=预算−上下文常驻）；溢出是否发生由 device_spill_count() 断言自证——常驻变化时调预算、不改断言 |

第 4 轮新增（补缺口）：tests/unit/backend_info_tests.cpp —— backend_info
（编译旗标一致性、设备条目良构、CPU 回退单条、查询不抛）与
UniformConfigError 分类学（invalid_argument 通道、compqsim: 前缀、
resolve_plan_config/resolve_device_id 封闭站点具体类型），两模块此前
零直接覆盖。脚手架收敛：support/runtime_options.hpp（Options 工厂，
消除三份工厂的 device_id 漂移）、support/group_harness.hpp
（GroupOperation 样板 ×3 归一）、support/hip_context.hpp（stream RAII，
hipsz_contract 六处样板归一）。同轮入口事实修复：run_dist_checks.sh
幽灵引用 ×5、语料生成器路径、development.md 标签词汇对齐、
untrack Testing/、删除 baseline/ 占位与空占位 skill。

架构收敛轮新增（88fe71e 后）：tests/unit/distribution_tests.cpp 增质量
直索引等价扫掠（单卡 XOR 独立逆置换 oracle、多卡物理序、生产
executor_rank/local_ordinal 对照）；tests/unit/group_operation_tests.cpp
异步写回故障注入（Bank 配对，修复前红）；tests/unit/alias_selection_tests.cpp
整组认证原子性、非法零修改、reserve 重认证与跨组余额双向区分；
tests/hip/group_quality_tests.cpp 组绑定契约（exact 漏写、空 rank、零写
重复/偏移、关 alias 两组配对、缺快照拒绝）；tests/dist golden 采集用例
（env 门控，阶段提交后逐包 SHA-256，real_projection 因基线 dither
非确定性掩码 plen/digest）。脚手架：group_harness 与 result_gain 的手工
GroupOperation 驱动补 end_group 配对。

</details>
