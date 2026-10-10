# blocked_sim:块组执行端到端四组对照

`compqsim_blocked_bench`(独立可执行,**不注册为 ctest**,无绝对值断言)。

## 用法

```bash
./build/dtk-hip-release/compqsim_blocked_bench [n] [layers] [seed] [queries]   # 默认 20 8 20261009 0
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
- 查询计时(可选第 4 参数 `<queries>` > 0 时追加,多 rank 报最慢值):
  - `cold`:**单次**冷查询 —— simulate 后的首个单块查询(`norm()` 为流式
    解码、不经单块缓存,必为冷),含解码与取块归约;
  - `warm`:同块热循环 —— 计时前显式预热目标块,K 次全部缓存命中;
  - `batch`:K 个索引一次 `amplitudes()` 调用(按块合并,每块一次取块归约)。

  dense 模式只有单块,冷/热/批量均落在同一块上;旧版"冷查询循环"数字是
  一次冷查询加大量缓存命中,不可解释为单次冷查询延迟。

## 记录

结果直接随运行输出(墙钟/设备时间/字节/回退数);对比时固定 seed。基准经 mpirun 启动(调用 simulate() 集体入口,单进程 = singleton)。
