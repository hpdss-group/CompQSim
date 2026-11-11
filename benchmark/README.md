# benchmark/

性能基准按类别分子目录，每类一个可执行目标与自身的协议说明；
类别目录自包含（代码 + 配置清单 + 驱动脚本 + 协议文档），跨类别的
共享工具等出现第二个消费者时再上提：

| 目录 | 类别 | 状态 |
|---|---|---|
| `gate_kernel/` | 门 kernel（单门：索引策略/线程配置/位置与规模扫描、bit0 病理消融） | P1 已交付 |
| `circuit/` | **统一电路级端到端**（冻结 MQT 电路 + 结构化 JSONL + 预热/重复计时 + 分层数值验证；含 `configs/` 四档作业清单与 `scripts/` sweep/汇总驱动） | P0 已交付 |

性能基准目标需要 HIP，电路端到端基准还需要 MPI。`compqsim_reference_export` 可在 CPU 构建中生成。基准程序不作为 CTest 测试注册。
测量协议与选型规则见 `gate_kernel/README.md`（后续类别沿用同一协议：
连续序列声明、计时区间外恢复/采样/自检、交替运行估噪声带、结论记
ADR）。电路输入不入库，由顶层 `corpus/`（本地生成）或显式路径提供。

## 电路级基准（生产入口）

- 语料生成（离线、一次性，钉版本入口）：`utils/mqt_corpus/generate.sh performance`
  → `corpus/mqtbench-performance/`（10 族 × 规模档，含 SHA-256 冻结
  manifest；与正确性金值档 `corpus/mqtbench/` 完全独立）。
- 原版运行（配套 develop 基准程序）：`compqsim_circuit_bench`（单实例，直接可复现）+
  `benchmark/circuit/scripts/sweep.py`（矩阵：失败分类、容量链边界、
  超时杀进程组、run_manifest 运行清单）+ `summarize.py`（CSV/Markdown
  汇总，缺失值留空）；作业清单在 `benchmark/circuit/configs/`
  （smoke / standard / capacity / profile 四档）。
- 当前 20q 四配置、固定 pcodec、仅末态的专用队列由 benchmark/circuit/scripts/corpus_bench.py 驱动。
- 对照与计时协议、验证分层、JSONL schema、profiling 导出：见
  `circuit/README.md`。
- 结论口径：任何一个性能数字可追溯到同一份冻结电路、明确精度状态、
  真实资源预算与可复现命令；任何一个最大 qubit 结果带完整电路完成
  证据与验证等级。

## blocked_sim 迁移(已完成,2026-10-15)

旧 `blocked_sim/`(内置分层电路四组对照入口)已删除:四组对照在新
runner 的表达、查询档覆盖与数值验证条件全部满足,等价性复核数据与
语义差异说明留档于 `circuit/MIGRATION.md`。旧口径历史结果在各构建
目录的既有日志中,不与新口径混表;`docs/development.md` 中对其的历史
测量记录按当时口径保留,不回溯改写。
