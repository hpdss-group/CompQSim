# ADR 0009:契约检查/性能统计双编译期开关与两固定构建制度

- 日期:2026-10-10
- 状态:Accepted
- 前置:ADR 0008(分布式 MPI 架构);本 ADR 取代 0008 §9 的查询 digest
  校验承诺与 §10 的相应错误分类措辞(0008 其余部分继续有效)
- 范围:M4 防御机制重构(查询 digest、计划指纹、物理唯一性、交换就绪确认、
  wire 头部验证、接收端重复检测、逐字段统计归约)。wire v1 格式与解析
  流程、pack_blocks 打包算法、载荷拷贝链、codec 内部枚举化、元数据协商
  简化均不在本轮范围(待性能证据,0008 后移清单维持)。

## 决策

### 1. 对外契约(取代 0008 §9 相应承诺)

> CompQSim 面向可信的 SPMD 调用。调用者负责各 rank 的电路、配置、调用
> 顺序、结果对象及查询参数一致,并提供合法参数与正确设备映射。正式构建
> 不验证这些内部契约;违反前提后的结果和终止行为不作保证。调试构建提供
> 辅助诊断,不保证发现所有错误或避免所有挂起。

- 同一次 MPI 作业必须使用一致构建(调用前提,不做运行期检查)。
- **各 rank 的 options 全字段一致**(含纯性能参数:窗口/聚合阈值)是调用
  前提 —— 正式构建 budget==0 跳过准入 MIN,窗口预算不一致会使集体调用
  序错位;计划指纹(契约构建)亦不覆盖纯性能参数,不存在兜底校验。
- 位翻转静默损坏仍不在声称范围(无校验和,0008 后移项)。
- `RunStats::encode_round_error_bounds` 为**约定误差界**(每编码轮次
  options.abs_error_bound,Raw 轮为 0),不是实测值;与统计开关无关,
  恒记录(D3 数值契约)。

参考依据(具体路径证据,不代表这些项目整体"没有防御"):QuEST
`validation.cpp` 支持关闭验证且普通参数检查不寻求跨节点共识、
`comm_routines.cpp::exchangeArrays()` 正常交换用 `MPI_STATUSES_IGNORE`;
Qiskit Aer chunk 收发按已知尺寸完成等待;NWQ-Sim 多处用普通 assert 做
开发期断言。

### 2. 两个编译期开关与两固定构建

| 构建 | 用途 | 契约检查 | 性能统计 | 其他 |
|---|---|---:|---:|---|
| HIP Debug(`dtk-hip-debug`) | 开发、排障、故障注入 | ON(随 Debug 构建类型) | OFF | 宿主 C++ ASan/UBSan |
| HIP Release(`dtk-hip-release`) | 正式运行、性能验收 | OFF | OFF | 统计=验收时临时构建目录 |

- `COMPQSIM_ENABLE_CONTRACT_CHECKS` 默认 = Debug 构建类型(可显式覆盖);
  `COMPQSIM_ENABLE_PROFILING` 默认 OFF。CMake 默认值不随 preset 变化,
  外部消费者默认得到"正式路径"。
- 两固定构建均 `COMPQSIM_WITH_MPI=ON`、`COMPQSIM_WITH_HIPSZ=ON`:raw 与
  hipSZ 为运行时选择(同一二进制双 codec 验收);CMake 默认仍 OFF。
- "只有两个固定构建"限制**常驻配置**数量,不限制临时目录:统计验收使用
  `cmake --preset dtk-hip-release -B build/tmp-profiling
  -DCOMPQSIM_ENABLE_PROFILING=ON` 临时目录,验收后清理;**绝不原地翻转
  Release 目录**(恢复配置 ≠ 恢复二进制,退出期重建也可能失败)。
- CPU 专用 preset 与仓库 CMakePresets 的 cpu-* 基座删除;CPU 单元测试
  (解析器/规划器/消息格式等)保留,统一在两个 HIP 构建中运行。
- **MPI=OFF stub 路径无常驻构建覆盖**,降级为外部消费者面:仅经公开头
  编译目标间接编译,不再进入日常验收(需要时临时配置验证)。
- 配置单源:INTERFACE 目标 `compqsim_build_config` 传入
  `COMPQSIM_CONTRACT_CHECKS`/`COMPQSIM_PROFILING` 定义 + 内部头
  `src/build_config.hpp`(`inline constexpr bool kContractChecks/kProfiling`);
  库与测试链接同一目标、读同一头,不存在第二套开关宏。

### 3. 门控机制与语义

- 所有门控 `if constexpr(kContractChecks / kProfiling)`:两分支始终同编译、
  类型同检;**关闭的承诺口径 = 不执行对应的计算、分配与通信**(不承诺
  辅助符号从产物中消失——静态归档按成员抽取,死代码字节可能保留)。
- 不保留旧默认行为与运行时兼容开关(每个机制只有一条编译期单路径)。

### 4. 机制处置表

| 机制 | 正式构建 | 契约开启 |
|---|---|---|
| 查询 digest(类型+run_id+参数,MIN==MAX) | 移除(每查询 −2 Allreduce) | 现状 |
| 批量 amplitudes 参数遍历 | 去 digest 遍;越界校验并入分组合并单遍(两构建同改) | 同 |
| 计划指纹 MIN/MAX | 移除 | 保留 |
| GPU 物理唯一性 AND+Allgather | 移除(调用者负责正确映射) | 保留 |
| 每交换就绪确认 allreduce_and 与 submit 延迟错误机制 | 移除(每窗口 −2;本地失败即时 Abort,不假设各 rank 同点失败) | 现状 |
| MPI_Get_count + 专用 status 数组 | `MPI_STATUSES_IGNORE` | 保留 |
| message_bound / 接收预算检查遍历 | 移除(协商与 Irecv 骨架保留) | 保留 |
| wire magic/version/消息类型/payload_len 一致/尾随字节五项验证 | 移除(字段读取保留推进解析) | 保留 |
| budget==0 时的 footprints+准入 MIN | 跳过,w=cand_size(计划确定性保证候选一致) | 保留 MIN(验证该内部契约) |
| 有限预算准入 MIN、w==0 安全点报错 | 保留(功能本体;MIN 后全体一致) | 保留 |
| arrival/commit 重复计数容器与二次遍历 | 由**到达/回送块数单计数核对**取代(两构建一致,见 §5) | 同 |
| 尾部逐字段统计归约(14 次) | 移除;统计构建打包为 3 次(SUM-u64[8]/MAX-u64[2]/MAX-f64[4]) | — |
| HIP 计时 event(device_start/end) | 移除(流同步保留) | — |
| staging 生命周期 event(PinnedStaging::Slot::done) | 恒保留 | 恒保留 |

净效果(budget==0、统计关,Release):每查询 −2、每窗口 −3、每 simulate
尾部 −14、启动期 −5 次集体调用(实测见验收:402→0 次 Allreduce/次
simulate,128 窗口,np=2)。

> **[2026-10-10 评审修订]** ①查询取块由"owner 贡献求和 Allreduce×2"改为
> **owner 解码 + 振幅 Bcast×2**(0008 §9 原文设计):位精确,消除 -0.0
> 分量的 np 依赖,通信更便宜;集体通信探针相应增加 Bcast 拦截。②窗口
> 驱动增加到达/回送块数单计数核对与提交点 host 预算复查(§5)。

### 5. 保留的轻量本地守卫(封闭清单)

`Reader::need`(兼载荷拷贝越界读防线)、`require_session`/`require_active`、
结果 complete/null 守卫、R==1 dst 检查、double-submit/wait-without-submit、
submit 侧 dst 范围分支、接收端缺失输入/容量/raw 长度单比较分支(owner
单比较已归并至 `CompressedState::replace_block` 容器不变式,见下方
2026-10-11 修订)、runtime.cpp 的 inputs/preparation/编码长度单分支守卫、
2^31 MPI 计数限制检查。守卫有成本,保留是设计选择而非"便宜即可加":
错误字符串仅在失败路径构造。**后续新增守卫在评审中说明必要性与成本;
仅当改变架构边界或对外契约时才更新本 ADR。**

[2026-10-10 评审新增,两构建一致]:
- **窗口到达/回送块数单计数核对**(各一次计数累计 + 一次比较):以计数
  不符同时捕获缺失、多余与重复,取代原仅契约构建的重复计数容器 —— 后者
  查无害方向的冗余却不查有害方向的缺失(owner 静默保留旧载荷),不对称;
  计数核对成本同类(单加法/块)。缺失具体块仍由 executor 侧按 id 查找指出。
- **窗口提交点 host 预算复查**(`check_host_budget(state, options, 0, 0)`,
  每窗口一次):恢复执行中持久载荷增长(如 hipSZ→Raw 回退)的预算执法,
  安全点失败归执行类 Abort。

[2026-10-10 多节点基线新增,两构建一致]:
- **finalize 未完成交换轮守卫**(单计数比较):submit 开启、wait/交换器
  析构关闭的交换轮计数非零时 finalize 抛 `std::invalid_argument`,会话
  资源不动、保持活跃(调用者完成该轮后可重新关闭);防"关闭会话时仍有
  本库交换在途"的误用。

[2026-10-10 交换操作对象(ADR 0010)修订,仅契约构建]:
- **窗口期望集合核对**(输入/输出各一次 set 构建 + 遍历比对):在两构建
  的块数单计数之上,把缺失/重复/意外块具体化(计数核对对 {A,A} vs
  {A,B} 类替换不敏感)。Release 维持既定轻量守卫,不扩大检测承诺。

[2026-10-11 发送路径与统计精简修订,两构建一致]:
- **发送意图改非拥有指针**(`OutboundBlocks::blocks` =
  `vector<const CompressedBlock*>`):begin() 在返回前完成打包(载荷
  拷入操作对象所有的线格式消息),此后与调用者存储无别名 —— 指针仅须
  存活至 begin() 返回。发送侧由此消除两次载荷拷贝(驱动层 read_block
  中间拷贝与 pack_blocks 的批暂存拷贝),唯一拷贝是线格式成帧;
  encode_message/pack_blocks 签名随之改指针。快照契约由
  exchange_tests/loopback 测试锁定(begin 后修改源块不影响传输)。
- **接收端 owner 单比较去重**:commit_window 层删除,归属拦截唯一存在
  于 `CompressedState::replace_block` 的容器不变式(非 owned id 的
  local_index 是合法下标,无守卫将静默覆盖他块槽位 —— 表示安全,非
  数据通路验证;§5 封闭清单中"owner"一项归并至此,负例由 state_tests
  覆盖)。
- **峰值统计维护门控**(`kContractChecks || kProfiling`):commit_window
  的 pending 累计与 note_transient、initialize_state 的 note_transient、
  replace_block 的峰值更新,仅在契约/统计构建执行;正式构建不维护无
  消费者统计(§7 统计契约不变)。

### 6. 统一异常边界(两构建一致)

- **守卫/配置类失败普通抛出;正确调用下无法保证各 rank 同时发生的执行
  类失败一律本 rank 诊断 + `MPI_Abort(comm, 42)`。** 只复用现有终止机制,
  不加同步/恢复框架。
- `UniformConfigError : std::invalid_argument`(src/runtime/errors.hpp)仅用于
  可证全体一致的封闭站点:设备解析失败(resolve_device_id)、规划配置失败
  (resolve_plan_config)、窗口准入 w==0(MIN 之后)、诊断构建启动期协调失败。
  CLI rc=2 经 invalid_argument 基类保持。
- **`check_host_budget` 持久预算不属于 UniformConfigError**:其判定基于本
  rank 分片的 payload_bytes/block_count,不保证各 rank 同时失败 → 执行类,
  Abort。
- `simulate()` 捕获范围覆盖**设备解析→规划→context 创建→初始化→执行→
  统计归约→结果构造**全程;catch:`UniformConfigError`→重抛,其余→Abort。
  `options.validate`/`validate_circuit` 在执行区之外普通抛出。context 创建
  失败:契约构建经 AND 协调后一致报错;正式构建本地失败即时 Abort。
- 查询路径同一规则:参数/生命周期守卫普通抛出;解码、取块归约、分配、
  HIP/MPI 执行失败 Abort。

### 7. 统计契约

- `RunStats.performance_collected`:仅统计构建为 true;false = 计数/时间
  未采集(**不以全零冒充有效结果,不把本 rank 局部值当全局值**)。
  `stats()` 恒为本地读取;CLI 未采集时明确打印不可用。
- 统计构建在 simulate() 集合区内完成 3 次打包归约并缓存;基准程序
  (blocked_sim)自行测端到端墙钟,多 rank 在计时区间外归约报告最慢
  rank,不得以统计构建数字冒充 Release 性能。

### 8. Debug 宿主净化器(一次性兼容性验证结论)

- 纯 C++ 目标(compqsim/comm/dist、测试、CLI,g++ 编译)开启
  `-fsanitize=address,undefined -fno-omit-frame-pointer`;`.hip` TU(含
  compqsim_hip 宿主代码)保持 `-O0 -g`(经 `CMAKE_CXX_FLAGS_DEBUG` 与
  `CMAKE_HIP_FLAGS_DEBUG` 的自然分界)。
- 2026-10-10 验证:两构建全部测试通过(Debug 130 项,含 raw/hipSZ、
  singleton、np 矩阵、故障注入)。三处显式环境调整(均有根因定位):
  ① Debug testPreset 的 `LD_LIBRARY_PATH` 加入 `/opt/dtk-26.04/lib` 与
  `/opt/dtk-26.04/.hyhal/hydm/lib`(净化器二进制下 DTK 运行库惰性
  dlopen libamd_comgr/libhydmi 的搜索路径);
  ② `ASAN_OPTIONS=detect_leaks=0`(LeakSanitizer 报告的泄漏栈帧全部位于
  libhsa-runtime64/libgalaxyhip —— 厂商运行库退出时不释放的内部结构,
  非本库缺陷;ASan 内存错误检测与 UBSan 保持全开);
  ③ MPI 测试启动固定 `--mca pml ob1`(run_mpi.sh,绕开 UCX;BTL 保持默认):
  本机 OpenMPI 5.0.3 与 UCX 1.15 ABI 不匹配,UCX 路径在 ASan 进程的
  大消息(b=16,1MiB 块)传输中损坏数据("wire: bad magic 0x0";45e60d0
  旧代码同等复现,预存环境缺陷,由 bmqsim 用例修复后真正执行而暴露);
  Release 未净化二进制凭布局侥幸未触发,测试通道不依赖侥幸。
- 验证失败不自动降级:报错可能是真实缺陷,任何净化器/传输配置变更必须
  先定位根因并记录。

### 9. 验收分层(取代 0008 §11 相应口径)

- `scripts/run_checks.sh`(无参数,日常):两固定 preset 的
  configure/build/ctest。Release ctest 含集体通信探针(精确计数);
  Debug ctest 含全部契约负例与故障注入。
- `scripts/run_dist_checks.sh`(完整验收,四腿):①Release dist 数值矩阵
  np∈{1,2,4,8}(raw+hipSZ 同二进制)+ MQT 金值 singleton + 探针;
  ②Debug np∈{1,2} 负例与代表性正例 + 线路故障注入;③统计腿(临时
  profiling 目录)np∈{1,2} + singleton 统计断言;④冻结基线只读比对
  (Release 比数值字段:digest/norm/blocks/rounds;统计构建补比计数
  字段)。负例本质 2-rank、打包归约与 np 无关,np=4 不入辅助腿。
- 全部 MPI 负例经 `run_mpi.sh` 超时(默认 120s)防护。
- 测试裁剪与行为修改同一步落地(同一提交内,门控宏同源);负例与统计
  断言随所属构建编译,不集中补救。

## 验证

- 2026-10-10:两固定构建全量测试通过;Release 集体通信探针精确计数
  断言通过(见 tests/mpi/collective_probe/,期望值独立推导自固定场景
  与调用清单,不以实测反填);冻结基线只读比对通过(scripts/verify_baseline.sh)。
