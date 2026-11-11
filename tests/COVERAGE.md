# 当前测试覆盖

历史测试台账随四版收口归档。下表对应当前四策略/布局×三native codecs实现；测试注册和资源标签由 CMakeLists.txt 承载，实际通过范围由本次验收日志证明。

| 风险 | 主要覆盖 |
| --- | --- |
| 四配置、单预算、退役参数报错、H=1 边界 | options_tests、circuit_bench_helpers_tests、cli_tests.sh |
| 累加/RSS 角度账本、接受/拒绝不耗预算、精确回退 | error_control、linear_angle、rss_control、fidelity_prediction |
| 两条响应模型、动态 λ、候选选择、拒绝重试 | dynamic_lambda、compensated_response、response_selection、budget_search |
| 范数增益、FP32 舍入、稳定残差、末段选包 | norm_gain、compensated_response_path、terminal_gain_target、stage_norm |
| Raw/Zero/AoS/SoA 包、长度边界、字节上界、非法输入 | state、wire_format、planar_codec、soa_codec_view |
| 原生工作集与真实门运算 | soa_gate_view、executor_hip、soa_workspace、d4_executor |
| 整阶段事务、拒绝重放、gain 下阶段消费、无效候选恢复 | compression_transaction、stage_norm_runtime、result_gain、fidelity_aos |
| 多阶段四版对独立 FP64 参考、H、完整字节、生命周期 | compression_integration、simulate_public、dist_exec |
| 内存预算、OOM/溢出、复用、失败清理 | memory_admission_contract、memory_device、runtime_raw |
| MPI 交换、集体结果、协议错误与多 rank | exchange、loopback、mpi、collective_probe、dist_exec |
| 公开头文件与依赖隔离 | compqsim_public_headers、deps_guard |

内部 Raw/Zero 基础测试验证精确持久化与调度，不构成额外公开压缩配置。已删除旧 hipSZ 适配器测试、裸 RMS/fixed ABS/旧 predictor 对照；有效的事务、数值和边界覆盖迁移到四版，未用旧算法维持兼容层。

数值 oracle 使用独立 FP64 解释器或冻结金值。重构对照额外核对实际 FP32 容差、gain、接受轨迹、原生调用与完整包字节，不只检查 H 通过。FP32 门舍入不包含在压缩证书中。

日常按 qsim-test skill 选择最小充分范围；大规模全量和多节点只在明确需要时运行，不用全量代替定向诊断。

三后端新增接口覆盖包括12种CLI/profile组合、wire codec身份及Pcodec64B目录/guard、SDK单一真源的device/host预算接入。三后端AoS/SoA dyadic往返及Pcodec小平面精确回退由设备fixture覆盖；CPU检查和HIP编译不替代GPU数值验收，实际通过范围以对应提交的验收记录为准。
