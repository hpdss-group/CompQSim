---
name: qsim-test
description: >
  构建、运行并验证 BMQSim 量子模拟器用例的正确性：环境预检、单用例冒烟、
  全量 88 用例回归、自定义 QASM 电路。用于改动后的编译与结果验证、
  两卡环境可用性确认、排查用例 failed 状态。性能数据采集交给 qsim-benchmark。
---

# BMQSim 用例构建与正确性验证

在模拟器代码库 `../BMQSim`（相对本仓库根，下同）执行。通过判定只有一个来源：
该轮输出目录 `summary.json` 中用例 `status == "passed"`（进程退出码 0 且日志输出了模拟时间）。
不要把"命令没有报错"当作通过。

## 流程

1. **环境预检**（每次会话先做一次）：设置 `CUDA_HOME`、`NVCOMP_ROOT`、
   `CUDA_VISIBLE_DEVICES`（两张卡），然后运行 `run_benchmark.py --check-only`。
   失败对照[环境清单](references/env-checklist.md)与 BMQSim README §10。
2. **最小冒烟**：每类算法各挑 n24 跑一次（`--jobs 1 --profile off`），确认全部 passed。
3. **目标范围回归**：按改动影响面选算法与 qubit 范围（24–34）。改动执行开关时，
   `baseline` 与 `optimized` 两种预设都要通过；涉及符号表示时 1bit/2bit/byte 三种形态各验一轮。
4. **自定义电路**（可选）：`qasm_to_c.py → compile.py → 直接运行二进制`，
   步骤见 BMQSim README §4。注意测量、reset、经典条件反馈未实现完整语义，
   带这些操作的 QASM 不能作为正确性依据。

## 规则

- 每轮使用独立 `--output-dir`；任何对照运行的 GPU 选择、用例范围、重复次数必须一致。
- 预检、编译（`build/<case>.log`）、运行失败先转 qsim-debug 定位，修复后从失败的步骤重跑。
- 通过标准与输出文件含义见 BMQSim README §8；报告结果时用 `simulation_ms`，
  不要用 `wall_seconds` 冒充模拟时间。
