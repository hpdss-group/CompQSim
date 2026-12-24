# `src/` 全部 22 处 `catch(...)` 分类审计清单（Task 3）

基线：`dev_lzx`（Task 3 审计时共 22 处）。结论：**全部 22 处均符合既有资源回滚、MPI 集体错误协调或析构不抛异常契约，无普通业务逻辑静默吞异常或无依据自动重试，均予保留。**

| # | 文件与行号 | 分类 | 处置 | 说明 |
|---:|---|---|---|---|
| 1 | `src/backend/hip/comm/rccl_transport.hip:72` | 部分初始化失败回滚并重抛 | 保留 | 构造期分配失败时 `abort_in_flight(); release_resources(); throw;` |
| 2 | `src/backend/hip/comm/rccl_transport.hip:277` | 清理后重抛 | 保留 | 标记 `comm_unhealthy_ = true` 并配对结束 `ncclGroupEnd()` 后重抛 |
| 3 | `src/backend/hip/comm/rccl_transport.hip:451` | 清理后重抛 | 保留 | staging 账本回调抛非标准异常时标记不健康并转为 `std::runtime_error` 重抛 |
| 4 | `src/backend/hip/comm/rccl_transport.hip:609` | 析构/清理不可传播异常契约 | 保留 | `release_resources()` 清理阶段通知 `on_staging_changed(0)` 不传播异常 |
| 5 | `src/backend/hip/codec/planar_native_reload.hpp:156` | 批量收尾后重抛 | 保留 | 捕获首个异常并继续完成其余已提交 slot 的 `finish_decompression`，循环结束后重抛 |
| 6 | `src/backend/hip/session/pinned_staging.hpp:29` | 部分初始化失败回滚并重抛 | 保留 | `release_slots(); throw;` |
| 7 | `src/backend/hip/session/execution_context_lifecycle.inc:120` | 部分初始化失败回滚并重抛 | 保留 | `release_resources(); throw;` |
| 8 | `src/backend/hip/session/workspace_banks.hpp:107` | 部分初始化失败回滚并重抛 | 保留 | `release(); throw;` |
| 9 | `src/backend/hip/session/execution_context_internals.inc:117` | 部分初始化失败回滚并重抛 | 保留 | `codecs_.release(); report_ledger(); throw;` |
| 10 | `src/backend/hip/session/execution_context_quality.inc:125` | 清理后重抛 | 保留 | `quality_state_.clear_group_binding(); throw;` |
| 11 | `src/communication/mpi_internal.hpp:90` | MPI 集体错误协调 | 保留 | NBX 接收回调非标准异常转入 `on_fail(...)` 参与集体失败协调 |
| 12 | `src/communication/rccl_exchange.cpp:415` | MPI 集体错误协调 | 保留 | poll 阶段非标准异常转入 `fail_job(...)` 协调中止 |
| 13 | `src/communication/rccl_exchange.cpp:645` | 清理后重抛 | 保留 | 入队异常后先同步排空本 rank 拷贝流，再重抛 |
| 14 | `src/communication/rccl_exchange.cpp:649` | MPI 集体错误协调 | 保留 | 排空拷贝流自身失败时转入 `fail_job(...)` |
| 15 | `src/communication/rccl_exchange.cpp:1078` | MPI 集体错误协调 | 保留 | 协议提交边界（`op->committed`）后失败触发 `fail_job`，否则清理后重抛 |
| 16 | `src/memory/memory_manager.cpp:574` | 强异常安全回滚并重抛 | 保留 | 撤销新建 bin 节点后重抛 |
| 17 | `src/memory/memory_manager.cpp:1247` | 强异常安全回滚并重抛 | 保留 | D2H 拷贝失败归还 Host 租约后重抛 |
| 18 | `src/runtime/group_operation.cpp:236` | 析构不可传播异常契约 | 保留 | 析构期同步设备以保护 pinned staging 缓冲不悬垂 |
| 19 | `src/runtime/distributed_result.cpp:406` | 析构不可传播异常契约 | 保留 | `CacheLedgerGuard` 析构更新外部缓存账本不传播异常 |
| 20 | `src/runtime/memory_payload_port.cpp:102` | 强异常安全回滚并重抛 | 保留 | 批量获取读租约失败时回滚 `[0, acquired)` 租约后重抛 |
| 21 | `src/runtime/transport_setup.cpp:249` | MPI 集体错误协调 | 保留 | 记录 `uid_ok = false` 参与全体 `allreduce` 协调失败 |
| 22 | `src/runtime/transport_setup.cpp:289` | MPI 集体错误协调 | 保留 | 记录 `create_error` 参与全体 `allreduce` 协调失败 |
