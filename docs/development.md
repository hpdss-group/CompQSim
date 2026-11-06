# 开发指南

## 构建

需要 CMake 3.25+、C++17、Ninja；设备构建还需要 DTK 和 MPI。CPU 构建不加载 DTK。Catch2 固定 v3.5.2，可通过 COMPQSIM_CATCH2_SOURCE 使用离线源码。

```bash
cmake --preset cpu-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
cmake --build --preset cpu-release -j8
ctest --preset cpu-release --output-on-failure
```

设备构建只使用 cmake/hippfpl.cmake 中固定的 hipPFPL 三后端候选提交；当前容器目录为 /workspace/hipPFPL-three-codecs。GPU 验收通过后再推进本地 main/develop 并切换到主线工作树。构建校验 HEAD 与源码状态，通过 add_subdirectory(EXCLUDE_FROM_ALL) 在 CompQSim 构建树内连接 hippfpl::fp32，不写依赖目录，也不编译旧统一接口或未用算法。后端使用 hippfpl::Codec<float> 与 Raw/XOR/Pcodec 三个 CodecKind，不引入运行时精度或其他算法。Raw/XOR 在默认流完成，Pcodec 保持原生私有 nonblocking 流；调用前完成输入 producer，返回时操作已完成，并保持每设备串行。SDK estimate 是 packet、device workspace、pinned host workspace 的唯一来源，Host 预算与 external ledger 实际计入后一项。

```bash
source /opt/dtk-26.04/env.sh
cmake --preset hip-release \
    -DCMAKE_HIP_COMPILER=/opt/dtk-26.04/llvm/bin/clang++ \
    -DCMAKE_HIP_ARCHITECTURES=gfx936 -DCOMPQSIM_WITH_MPI=ON \
    -DCOMPQSIM_HIPPFPL_SOURCE_DIR=/workspace/hipPFPL-three-codecs \
    -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
cmake --build --preset hip-release -j8
export LD_LIBRARY_PATH=/opt/dtk-26.04/hip/lib:/opt/dtk-26.04/lib:/opt/dtk-26.04/.hyhal/hydm/lib:/opt/mpi/lib
ctest --preset hip-release -R '^(planar_codec_contract|compression_matrix_np[12])$' --output-on-failure
```

hip-debug 与 hip-release 采用同一设备配置；Debug 的宿主代码启用 ASan/UBSan，设备 TU 保持调试编译。固定原生 TU 仍用 -O3 -ffp-contract=off。COMPQSIM_ENABLE_CONTRACT_CHECKS 默认随 Debug，COMPQSIM_ENABLE_PROFILING 默认关闭。时间字段必须连同 performance_collected 解释。

CPU-only 构建可以验证控制器、格式、参数和公开头文件；它不提供模拟器的 CPU 执行替代，实际 simulate 需要 HIP+MPI。HIP 预设默认启用唯一的 hipPFPL 依赖；COMPQSIM_WITH_HIPPFPL=OFF 仅供内部精确路径测试，不增加一个可选压缩版本。

## 参数和格式

四种策略/布局、三种原生压缩器与一个预算的完整契约见[配置说明](fidelity-profiles.md)，CLI 帮助列出实际支持的参数。旧选择器显式报错。Options 内部的 raw 用于精确基础设施与参考验证，不是公开第五种有损配置。

FP32 状态的工作集大小为 8×2^group_qubits 字节。AoS 直接编码交错标量流；SoA 直接编码两个平面。实际解码输出按请求的可表示 FP32 ABS 界校验，候选由 H 控制器整阶段验收后提交。本轮明确回退原生量化边界和细网格两项修复，恢复原始 PFPL 量化与网格；若实际解码越过 ABS 界，仍按既有规则精确回退，不增加容差或补偿机制。存储字节包含块封套、有效载荷与一次全局 gain 元数据；scratch、allocator capacity、MPI framing 不计入压缩率。

当前 wire v2 的编码号保持 raw=0、pfpl_raw=3、pfpl_xor=4、pcodec=5、zero=6；历史算法、dither 和 PQG1/PQG2 包由归档旧程序读取，Raw/XOR 解码只接受原生正常 16 字节头格式，FP32 头末四字节为 padding，不是量化网格。Pcodec 保留独立 64 字节头、目录和末尾 guard。Pcodec 要求每个原生标量流为16KiB整倍数；不满足时用既有精确回退，不 padding、不改变分组。累加/RSS、gain、重试及末段行为不得通过任意研究开关拼接。

## 测试

统一入口为 scripts/run_tests.sh fast|premerge|extended，支持 -- 后透传 CTest 参数。先配置相应构建；定向检查优先直接构建受影响目标并按 -R 过滤。fast 采用独立 CPU Release；premerge 增加 HIP Debug/Release 的小规模设备与单/双 rank；extended 包含更大 rank 和语料，不默认启动。

只运行有必要的最小范围。103 例 n28 属于独立实验验收，不在日常 CTest 中自动启动。用户已停止三后端五臂全量及后台等待验收；本轮只做 CPU 测试和真实 HIP 编译链接，GPU 结果为 NOT_RUN。旧 hipSZ 固定 ABS 冻结复现工具已归档，不再作为当前四版测试入口。历史原始结果和四版封存不被当前测试覆盖。

每次记录实际源码身份、配置、命令、有效用例/断言、失败和日志。未执行、零收集、全跳过不能算通过。验证风险与测试映射见 [COVERAGE](../tests/COVERAGE.md)。

## 多节点与资源

执行保持一卡一 rank；单节点测试入口为 tests/mpi/run_mpi.sh。跨节点显式设置 COMPQSIM_MPI_HOSTFILE；不要把它常驻导出，避免单节点测试静默变为多节点。SSH 控制面可用 COMPQSIM_MPI_SSH_AGENT，数据面由 COMPQSIM_MPI_PML 和 COMPQSIM_MPI_MCA_EXTRA 配置。环境传播和 NUMA 绑定沿用 scripts/env.sh、scripts/cluster.env、scripts/launch_with_binding.sh。

当前验收范围以实际日志为准；单节点单/双 rank 通过不能外推多节点。运行 GPU 前使用项目共享锁和既定空闲门槛，不停止其他任务。

## 工程约定

- 变更在本项目独立分支/worktree；保护 dev_ztx、主线、上游和远程引用。先封存，再清理。
- C++17；依赖和编译参数按 CMake 目标声明。第三方类型不进入公开头文件或 core。
- runtime 不实现门索引或原生编码算法，planner 不分配显存。scripts/check_deps.sh 校验头文件边界。
- 已协调配置错误普通返回；未协调执行错误由本 rank 诊断并 MPI_Abort(42)。
- 不改电路分组/分片来改善测量，不降低数值门槛，不覆盖失败。格式参照 .clang-format。
