# HIP backend

- `gate/` — 稠密门执行器与融合门 program（`executor.hip` 及 6 个 `*_program.hpp`、`tile_cost.hpp`）。
- `codec/` — planar/native 压缩路径；`codec/engine/` 为自包含的原生压缩引擎（独立 CMake 目标与 BSD-3 许可）。
- `session/` — 设备执行上下文、工作集 bank、pinned staging 与后端工厂。

跨门/压缩共享的视图与错误类型（`complex_view.hpp`、`hip_error.hpp`）留在本目录顶层。
