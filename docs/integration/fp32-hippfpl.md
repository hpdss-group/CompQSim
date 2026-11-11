# FP32 与 hipPFPL 接入

`develop@b9188d8` 使用 hipSZp。`dev_ztx` 接入固定的 hipPFPL，并让量子态和门计算使用 FP32。AoS 使用实虚交错，SoA 使用实虚双平面，两者均为每个复振幅 8 字节。公开角度、查询结果和质量归约使用 FP64。

## 构建与编解码

- 构建固定到 hipPFPL `69747ea2b44abcbef19ddd1b3e369e6d91655228`。CMake 核对依赖提交和源码状态，在 CompQSim 构建树内链接 `hippfpl::fp32`。获取与构建命令见[开发指南](../development.md)。
- `pfpl_raw`、`pfpl_xor` 和 `pcodec` 共用门执行与保真度控制。标量和批处理调用 hipPFPL 的 FP32 接口。AoS 和 SoA 的门工作区直接对应各自的压缩布局。
- 有损候选真实解码后检查逐分量 ABS 界，超界的块精确回退。阶段候选在各 rank 汇总质量后才提交，失败则从保留的阶段输入重试。

## 合入后的边界

块元数据和 MPI wire v2 记录 FP32 精度及布局。同一 MPI 作业使用同一版本二进制。旧 hipSZp 数据按对应版本复核。当前选项及验收限制见[压缩配置](../fidelity-profiles.md)，阶段调度见[S3 交接](s3-develop-handoff.md)。

`76bbc38` 的 CPU 测试 198 项通过，HIP 构建通过。后续交接文档提交沿用该生产代码。
