# benchmark/gate_kernel/

门 kernel 基准（P1，稠密工作集上的单门执行）。程序：`gate_bench.hip`（目标
`compqsim_gate_bench`，仅 `COMPQSIM_BUILD_HIP=ON` 构建；**独立可执行，不注册
ctest**）。

## 用法

```bash
LD_LIBRARY_PATH=/opt/dtk-26.04/hip/lib \
  ./build/dtk-hip-release/compqsim_gate_bench \
    --reps 20 --exp all --out build/gate_bench_p1.csv   # A|B|B2|D|G|all
```

参数：`--reps`（≥5，默认 20）、`--exp`（默认 all）、`--n 8,12,...`（默认
8/12/16/20/24/28）、`--out FILE.csv`。CSV 同时打印到 stdout。

## 测量协议

- **连续序列模式**：hipEvent 包住 ≥20 次连续提交，取均值；报告中如实标注。
  初态构造/恢复、采样、范数检查一律在计时区间外；态内容与计时无关
  （kernel 无数据依赖控制流）。
- 指标：设备侧单门时间（连续批均值）、Host 单次提交开销（墙钟入队均值）、
  空_kernel 提交开销、D2D 拷贝参照带宽（**读写合计 2×bytes 口径，仅作量级
  参照，不作为原地门带宽上限结论**）。表头记录设备名/CU/wave。
- **内置自检**：每配置计时后独立执行——范数约减（设备端）+ 置换类门
  （X/CX/SWAP）值编码索引映射抽样（n≤20；n≥24 仅范数）。自检失败非零退出，
  该配置数据不可信。
- 内核级证据：hipEvent + Host 计时；无 profiler 参与时不声称设备时间线或
  瓶颈归因（hipprof 可用性届时另行核验）。

## 实验

| 实验 | 内容 | 变体 |
|---|---|---|
| A | 生产路径基线（`apply_gates` 真实路径，256×2）：门类 {H,RX,RZ,P,U3,X,CX,CZ,SWAP} × n{8..28} × 位置 {0,1,4,5,6,7,n−1} | production |
| B | 两比特门索引策略：insert-zero（生产）vs 条件判断（本文件对照 kernel），覆盖控制位低位/高位、相邻/非相邻 | insert-zero / conditional |
| B2 | 候选变体：H 条件对、P select、CZ select（本文件变体 kernel） | h-conditional / select |
| G | PreparedGateGroup 路径：X/Scale/CX 组提交（生产 group 路径基线） | prepared-group |
| C | 低位 wave/shuffle 候选：**仅当 A/B 显示低位(t<6)明确瓶颈差距时另行触发**，本程序不预置 | — |
| C2 | 实验 C 的后续（bit0 病理定位与修复）：消融用独立 repro（本机 `build/opt-bit0/`：`repro_2q.hip`/`lx.hip`/`sweep.hip`/`vec3.hip` + hipprof PMC 产物），采纳后以实验 A 生产路径复测 | chunk/line/vec/grid/伙伴距离扫描 + lx（LDS 交换） |
| D | 线程配置：代表性 kernel（X/P/CX）× 块 {128,256} × 每线程工作项 {1,2,4} × 位置 {0,n−1} | template |

## 选型规则

- 规模进入决策维度（门类 × 位置段 × 规模档）；
- 候选与基线交替运行估计噪声带，晋级要求收益超出噪声带且各代表场景无回退；
- 保留有明确适用范围的少量赢家，删除无价值变体与实验开关。
