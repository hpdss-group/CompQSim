# 四个固定配置的电路基准

compqsim_circuit_bench 只运行 triangle-aos、triangle-soa、rss-aos、rss-soa。
四者均可选 --codec pfpl_raw、pfpl_xor 或 pcodec；默认 triangle-aos 与 pfpl_raw。Raw/Zero 仅为内部精确存储、回退与参考基础。
corpus_bench.py 当前只组织四 profile 的默认 pfpl_raw 队列，不是三后端十二组合的通用运行／汇总入口。
原来的其他算法、mode、固定 ABS、裸 RMS、proposal、predictor、独立 H 参数入口均报退役错误。

## 单实例

    mpirun -np 1 build/dtk-hip-release/compqsim_circuit_bench \
      --qasm circuit.qasm --meta circuit.meta \
      --codec pfpl_raw --fidelity-profile rss-soa --abs-budget .001 \
      --verify ref-h --state-file reference.f64 --state-format binary-fp64 \
      --warmup 1 --repeats 2 --out results.jsonl

profile 前缀选择角度直接累加或经验 RSS；后缀同时选择门工作区及压缩包的
AoS 交错流或 SoA 双平面表示。策略各自的动态提案、接受顺序、重试与末段行为保持已验收语义，
不提供独立研究开关。电路分组、分块、分片、MPI 调度与查询接口不变。

--abs-budget 是唯一压缩误差参数。原始 double 原样传给 Options::fidelity_error_budget，
H 目标由 fidelity_target() = 1-budget 导出，独立 ref-h 验收使用同一目标。
初始物理 ABS seed 保持 budget * exp2(-.5 * double(n))；单阶段首包优化仍由控制器执行。
不从舍入后的 H 反推预算，也不提供第二个可调物理误差界。
CLI 与公共 Options 的预算均在 [0,1)；零预算要求 H=1并进入既有精确回退。
非零预算若小到 H 舍入为1，CLI仍按原边界拒绝。

## 计划与资源参数

--block-qubits、--group-qubits 的零值继续使用生产 planner 默认值，
通常为 min(n,16)、min(n,22)。显式值须满足 b<=g<=n，非法配置报错。
--device、--device-budget-mb、--host-budget-mb、--window-budget-mb、
--aggregate-blocks、--aggregate-bytes 保留原有资源与通信含义。
该基准不提供 dense-raw、blocked-raw、blocked-hipsz 等退役模式。
历史 sweep 清单属于档案；不能给新 runner 传入退役参数。

## 计时与独立验收

MPI session、输入读取/广播/解析单独计时。每轮从新鲜初态运行 simulate()；
前后由各 rank 同步，wall_ms 取最慢 rank，包含原生初始化、执行与内部检查。
上轮结果在下一轮计时之外析构。默认 warmup=1、repeats=5，保存所有正式样本与
median/IQR/min/max。查询与独立参考态验证均在 simulate 计时之外。

--verify none 只计时；正式速度结论必须有同二进制、同电路的独立 H 验收。
--verify ref-h 使用完整参考态，保留原始范数与重叠，唯一判据是 H>=1-budget。
--verify ref 同时报告归一 F、相位对齐 L2 与范数；analytic:ghz / analytic:w 使用解析参考。
ref/analytic 的可选 --fidelity-min、--norm-tol 只影响离线诊断，不进入压缩控制器；
ref-h 不使用这两个阈值。light 不测 H，已从本 runner 移除。

binary-fp64 是无头小端实虚双精度数据；单 rank 可流式读取 <=32q，
超过24q须使用该格式和单 rank。文本参考 <=24q。参考 SHA 与电路 SHA 保留在结果中。

## 结果口径

JSONL 保留 profile、实际 codec、实际布局、原始预算、派生 H 目标、所有正式时间样本、
实际 FP32 encode_round_error_bounds、候选接受轨迹、gain、完整包字节、阶段与末态 CR、独立 H/F。
退役模式的 config 字段不再输出，也不新增同义参数字段。

阶段主指标为完成阶段 CR 的等权调和平均；末态 CR 使用 FP32 Raw 字节数除以
最终完整包字节，包含块信封、载荷与全局状态元数据，排除消息 framing 和预留容量。
保留失败与 CR<1，不以只选成功点掩盖回退。

统计构建才提供 host_submit/device 时间和额外计数；不可用时为 null。
GPU kernel duration 的和不等于端到端 wall；profiler 数据与正式计时分开保存。
退出码0成功、2配置/输入错误、3验收失败；执行错误经 MPI_Abort(42)保留外层日志。

详细策略与实现用途见 docs/fidelity-profiles.md。历史格式与旧实验用归档程序重放，
不通过当前入口恢复旧算法分支。

Pcodec 沿用原生16KiB标量流粒度；不足或非整倍数时精确回退，不通过padding、更改电路分组来适配。AoS是一条2N交错流，SoA为两条N标量平面；两种门工作集均原生执行。
