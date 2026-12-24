# 黄金包基线

`multicard_np{1,2}.txt` 是 `[golden]` 用例（`tests/dist/dist_exec_tests.cpp`）
逐 stage 逐块采集的编码结果：每块一行，含 codec、载荷长度、参数
（误差界 / 别名 owner/parity/xor/phase）与载荷全文 SHA-256；另有每
stage 增益、每 stage trial 统计与全局计数。排序后与文件逐字节比对。

- 场景与选项固定在用例内：`tests/data/qasm/corpus/multicard/` 的
  h（别名，含精确 Constant 模板包）、real（实值）与种子 777 的 13q
  随机电路（通用包），各跑 triangle 与 rss，预算 0.001。phase+hints
  场景已移出采集：精确准入下 FP32 门产物不再是逐位 Phase 模板，
  其 Generic 包的 dither 走内核熵源、逐次编码不确定（见用例内注释）。
- 采集钉住有效压缩配置：unset 全部现行开关后置位
  `COMPQSIM_GOLDEN_CAPTURE=1` 与 `COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY=1`
  （确定性 dither 序列，消除 Real 路径的熵源非确定性；见
  `scripts/golden_check.sh`）。基线按 np 分文件，不跨 np 混比。
- 初次生成于提交 `5be99dd`（`dtk-hip-release`，gfx936）；DTK/编译器
  大版本或设备变化后应复采并审 diff（trial 统计量保持同量级、
  仅 digest 变化时先查浮点路径差异，不要无审更新）。

比对（extended 档 `dist_golden_np1/np2` 或手工）：

```bash
bash scripts/golden_check.sh <np> <compqsim_dist_tests> tests/data/golden/multicard_np<np>.txt
```

有意改动编码后复采并把基线与代码同提交，提交信息说明字节级变化的
原因（路由选择/包长/参数/增益）：

```bash
bash scripts/golden_check.sh <np> <compqsim_dist_tests> tests/data/golden/multicard_np<np>.txt --update
git diff tests/data/golden/
```
