# CompQSim 开发指南

## 环境要求

- **CPU 构建**：CMake ≥ 3.25、Ninja、GCC（≥ 11，C++17）。不需要任何 DTK/HIP 组件。
- **HIP 构建**（可选）：Hygon DTK（本机验证基于 DTK 26.04 / HIP 6.3.26113 / Clang 17）。
- 测试依赖 Catch2 v3 由 CMake FetchContent 获取（固定 tag `v3.5.2`，浅克隆）。

## 构建预设

| 预设 | 内容 |
|---|---|
| `cpu-debug` | Debug + ASan/UBSan（**项目库与测试一并插桩**） |
| `cpu-release` | Release |
| `hip-debug` / `hip-release` | 可选 HIP 后端；工具链经本地 `CMakeUserPresets.json` 注入 |

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

## HIP（DTK）本地配置

提交版预设不含机器路径。在仓库根目录创建本地 `CMakeUserPresets.json`
（已被 .gitignore 忽略），从下面模板复制后按机器调整路径：

```json
{
  "version": 6,
  "cmakeMinimumRequired": { "major": 3, "minor": 25, "patch": 0 },
  "configurePresets": [
    {
      "name": "dtk-hip-debug",
      "displayName": "DTK 26.04 native HIP debug (local, not committed)",
      "inherits": "hip-debug",
      "environment": {
        "ROCM_PATH": "/opt/dtk-26.04",
        "HIP_PATH": "/opt/dtk-26.04/hip",
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib"
      },
      "cacheVariables": {
        "CMAKE_HIP_COMPILER": "/opt/dtk-26.04/llvm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES": "gfx936",
        "CMAKE_HIP_PLATFORM": "amd"
      }
    },
    {
      "name": "dtk-hip-release",
      "displayName": "DTK 26.04 native HIP release (local, not committed)",
      "inherits": "hip-release",
      "environment": {
        "ROCM_PATH": "/opt/dtk-26.04",
        "HIP_PATH": "/opt/dtk-26.04/hip",
        "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib"
      },
      "cacheVariables": {
        "CMAKE_HIP_COMPILER": "/opt/dtk-26.04/llvm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES": "gfx936",
        "CMAKE_HIP_PLATFORM": "amd"
      }
    }
  ],
  "buildPresets": [
    { "name": "dtk-hip-debug", "configurePreset": "dtk-hip-debug" },
    { "name": "dtk-hip-release", "configurePreset": "dtk-hip-release" }
  ],
  "testPresets": [
    {
      "name": "dtk-hip-debug",
      "configurePreset": "dtk-hip-debug",
      "environment": { "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib" },
      "output": { "outputOnFailure": true }
    },
    {
      "name": "dtk-hip-release",
      "configurePreset": "dtk-hip-release",
      "environment": { "LD_LIBRARY_PATH": "/opt/dtk-26.04/hip/lib" },
      "output": { "outputOnFailure": true }
    }
  ]
}
```

要点：

- `CMAKE_HIP_COMPILER` 指向 **DTK 底层 Clang**（如 `/opt/dtk-26.04/llvm/bin/clang++`）。
  CMake 3.29 原生 HIP 模式不使用 `hipcc` wrapper；主机 CXX 仍用 GCC。
- `CMAKE_HIP_ARCHITECTURES`：本机 BW1000（KFD 拓扑名 `beimeizhou`，即伯温 a0）为 `gfx936`。
- 环境变量 `ROCM_PATH=/opt/dtk-26.04`、`HIP_PATH=/opt/dtk-26.04/hip` **必须在配置期存在**
  （DTK 的 hip-lang CMake 包依赖 ROCM_PATH 展开运行库路径）。
- 运行 HIP 程序需要 `LD_LIBRARY_PATH` 含 `/opt/dtk-26.04/hip/lib`（测试预设已带）。

（早期"构建与可选 HIP"探针的编号 0002/0003 从未成文——悬空引用；相关
事实已并入本节与 [decisions/0004-dense-gpu-executor-contract.md](decisions/0004-dense-gpu-executor-contract.md)。）

## 一键检查

```bash
scripts/run_checks.sh cpu   # 任意环境：依赖守卫 + cpu-debug/cpu-release 配置构建测试
scripts/run_checks.sh hip   # DTK 环境：三轮 —— dtk-hip-debug / dtk-hip-release
                            # （COMPQSIM_WITH_HIPSZ=OFF，可选依赖隔离证明）
                            # + dtk-hip-release-hipsz（ON：hipSZ 适配与契约测试），
                            # 均含设备烟雾测试，必须通过
```

hipSZ preset（`dtk-hip-release-hipsz`，本地 `CMakeUserPresets.json`，不提交）
设 `COMPQSIM_WITH_HIPSZ=ON`；选项默认 OFF，绝不做目录探测自动开启，
可用 `-DHIPSZ_ROOT=` 覆盖 vendored 安装路径（默认
`third-party/hipSZ/install`）。

依赖方向守卫（HIP 头只允许出现在 `src/backend/hip` 与 `tests/hip`；
hipSZ 头只允许出现在 `src/backend/hip` 与 `tests/hip`）：

```bash
scripts/check_deps.sh
```

目录约定（沿用 cuda-quantum 风格）：`scripts/` 放不参与编译的工程驱动脚本
（run_checks、check_deps）；具体工具放 `utils/`——语料生成工具
（generate_mqt_corpus）已在此，将来的编译型辅助程序（如 QASM 检查器）
作为 CMake 目标也放入 `utils/`，不与脚本混放。

## 工程检查清单（第二阶段）

- 公开头文件独立包含：构建期目标 `compqsim_public_headers`。
- 单元测试（Catch2）：Builder/QASM/校验、Options、布局与计划、门语义、
  两层验证、状态容器与编码格式。
- HIP：烟雾、稠密执行器矩阵、块组 Runtime（Raw/hipSZ、D4 条件执行）、
  公共头 simulate 端到端（链接验收）、MQT 49 金值（`COMPQSIM_MQT_CORPUS_DIR`）、
  hipSZ 契约测试（仅 WITH_HIPSZ=ON）。
- 基准：`benchmark/gate_kernel`（单门）与 `benchmark/blocked_sim`
  （四组对照 + 三时间；均为独立可执行，不注册 ctest）。

### 第一阶段遗留项（已被上面取代）

- 公开头文件独立包含：构建期目标 `compqsim_public_headers`（每个公开头一个 TU，构建即验证）。
- 单元测试（Catch2）：Builder 记录与校验、Options 正反用例、`simulate` 未实现报错。
- 示例 `examples/cpp/bell|ghz` 编译链接并运行（ctest 以退出码 0 判定）。
- HIP 烟雾：`tests/hip/hip_smoke_test.cpp` → kernel 写入 + 回读校验。

## Catch2 离线获取

网络不可达时，将 Catch2 源码树放本地并传入：

```bash
cmake --preset cpu-release -DCOMPQSIM_CATCH2_SOURCE=/path/to/Catch2-v3.5.2
```

或改用 `-DCOMPQSIM_CATCH2_TAG=<其他已发布 tag>`。

## 约定

- C++17 基线；依赖（含编译选项、第三方库）一律按 CMake 目标声明，不全局注入。
- 未实现的执行入口必须抛 `std::logic_error` 且消息含 "not implemented"；
  禁止空实现或伪造结果。
- 第三方类型（HIP 等）不出现在公开头文件与 core 数据模型。
- 代码格式基线见 `.clang-format`（LLVM 风格、列宽 100；本机未装 clang-format，暂不强制）。
