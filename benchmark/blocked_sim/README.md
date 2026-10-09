# blocked_sim:块组执行端到端四组对照

`compqsim_blocked_bench`(独立可执行,**不注册为 ctest**,无绝对值断言)。

## 用法

```bash
./build/dtk-hip-release/compqsim_blocked_bench [n] [layers] [seed]   # 默认 20 8 20261009
```

## 四组对照

| 组 | b | g | codec | 目的 |
|---|---|---|---|---|
| dense | n | n | raw | 完整稠密单块基线 |
| raw-narrow | 12 | 13 | raw | 窄工作集:频繁分段、逐段重编码 |
| raw-wide | 12 | 16 | raw | 宽工作集:段合并、少调度 |
| hipsz-wide | 12 | 16 | hipsz(1e-6) | 同 raw-wide 的压缩路径 |

电路:分层 H + 种子化长程 CX/CZ/RZ/T(每层 n/2 个双比特门)。

## 报告口径

- **三时间**:端到端墙钟(`simulate` 调用)、Host 提交累计(`host_submit_ms`)、
  设备事件区间(`device_ms`)。hipSZ 压缩内部同步,局部耗时**不可相加**,
  三者并列报告。
- 字节:H2D/D2H 实际传输量、raw 全态字节数、Raw 回退块数。
- `norm` 为全量查询自检(应≈1,hipSZ 组在误差预算内)。

## 记录

结果直接随运行输出(墙钟/设备时间/字节/回退数);对比时固定 seed。基准经 mpirun 启动(调用 simulate() 集体入口,单进程 = singleton)。
