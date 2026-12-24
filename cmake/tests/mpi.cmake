# MPI session, fault-injection, query-budget, and collective-probe tests.
# MPI 进程测试(COMPQSIM_WITH_MPI=ON;一可执行一集体场景,经 wrapper 以
# np∈{1,2,3} 注册 —— 1=self fast path,2=偶数,3=奇数/非 2 幂已覆盖,
# 更大规模属 dist 矩阵(np 4/8);超时/root 授权/退出码聚合见
# tests/mpi/run_mpi.sh)。
if(COMPQSIM_WITH_MPI)
  # MPI 进程测试的统一环境(单节点、无 hostfile 注入);12s 版供 CLI 输入测试。
  set(_compqsim_mpi_test_env20
    "COMPQSIM_MPI_TIMEOUT=20;OMP_NUM_THREADS=1;COMPQSIM_MPI_HOSTFILE=;COMPQSIM_MPI_HOSTS=")
  set(_compqsim_mpi_test_env12
    "COMPQSIM_MPI_TIMEOUT=12;OMP_NUM_THREADS=1;COMPQSIM_MPI_HOSTFILE=;COMPQSIM_MPI_HOSTS=")
  # 单文件 MPI 驱动/探针的统一注册：compqsim_dist + build_config 为公共链接，
  # 附加库经 ARGN 传入（顺序即链接序）；多源目标不走此helper。
  function(compqsim_add_dist_driver target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE compqsim_dist compqsim_build_config ${ARGN})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  endfunction()
  add_test(NAME cli_mpi_input_tests
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/mpi_input_tests.sh
            $<TARGET_FILE:compqsim_cli> ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh)
  set_tests_properties(cli_mpi_input_tests PROPERTIES
    LABELS "premerge;cpu;mpi;cli" PROCESSORS 2 TIMEOUT 60
    ENVIRONMENT "${_compqsim_mpi_test_env12}")
  # 无预设覆盖 NOT-HIP+MPI+contract 组合(cpu 预设关 MPI、hip 预设开 HIP):
  # 手动: cmake --preset cpu-debug -DCOMPQSIM_WITH_MPI=ON 后构建
  # compqsim_device_binding_contract_tests 并定向运行本测试。
  if(NOT COMPQSIM_BUILD_HIP AND COMPQSIM_ENABLE_CONTRACT_CHECKS)
    add_executable(compqsim_device_binding_contract_tests
      tests/mpi/main.cpp tests/mpi/device_binding_contract_tests.cpp)
    target_link_libraries(compqsim_device_binding_contract_tests
      PRIVATE compqsim_dist Catch2::Catch2 compqsim_build_config)
    target_include_directories(compqsim_device_binding_contract_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME mpi_device_binding_contract_np3
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 3
              $<TARGET_FILE:compqsim_device_binding_contract_tests>)
    set_tests_properties(mpi_device_binding_contract_np3 PROPERTIES
      LABELS "premerge;cpu;mpi" PROCESSORS 3 TIMEOUT 30
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
  endif()
  add_executable(compqsim_mpi_tests
    tests/mpi/main.cpp
    tests/mpi/session_contract_tests.cpp)
  target_link_libraries(compqsim_mpi_tests
    PRIVATE compqsim_dist Catch2::Catch2 compqsim_build_config)
  target_include_directories(compqsim_mpi_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  foreach(np 1 2 3)
    add_test(NAME mpi_tests_np${np}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
              $<TARGET_FILE:compqsim_mpi_tests>)
    set_tests_properties(mpi_tests_np${np} PROPERTIES LABELS "premerge;mpi;session"
      RESOURCE_LOCK "compqsim_gpu")
  endforeach()

  # 会话生命周期契约(独立可执行:owned 重入拒绝 / borrowed 不碰 MPI)。
  compqsim_add_dist_driver(compqsim_mpi_finalize_tests
    tests/mpi/finalize_lifecycle_tests.cpp)
  add_test(NAME mpi_finalize_lifecycle_tests
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
            $<TARGET_FILE:compqsim_mpi_finalize_tests>)
  set_tests_properties(mpi_finalize_lifecycle_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
  compqsim_add_dist_driver(compqsim_mpi_borrowed_tests
    tests/mpi/borrowed_session_tests.cpp)
  add_test(NAME mpi_borrowed_session_tests
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
            $<TARGET_FILE:compqsim_mpi_borrowed_tests>)
  set_tests_properties(mpi_borrowed_session_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
  # finalize 前置守卫:未完成交换轮 → 抛错且会话可恢复。np=1 走
  # self fast path;np=2 使 Release 构建也经真实线传输完成该轮(拒绝
  # finalize 后通信域确未释放的 MPI 层证据不再仅限契约构建)。
  compqsim_add_dist_driver(compqsim_mpi_open_round_tests
    tests/mpi/finalize_open_round_tests.cpp)
  add_test(NAME mpi_finalize_open_round_tests
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
            $<TARGET_FILE:compqsim_mpi_open_round_tests>)
  set_tests_properties(mpi_finalize_open_round_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
  add_test(NAME mpi_finalize_open_round_tests_np2
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_mpi_open_round_tests>)
  set_tests_properties(mpi_finalize_open_round_tests_np2 PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")

  # 多节点验收驱动:拓扑/挂起/中止路径由
  # scripts/run_dist_multinode.sh 按腿调用,不注册 ctest(挂起驱动靠
  # wrapper 超时收尾);通信域隔离注册 np=2(单节点亦可运行)。
  compqsim_add_dist_driver(compqsim_topology_driver tests/mpi/topology_driver.cpp)
  compqsim_add_dist_driver(compqsim_hang_driver tests/mpi/hang_driver.cpp)
  # 查询 Host 预算拒绝:独立的失败路径驱动 + 反相验收脚本(必须 Abort,
  # 不能成功返回)。缓存分配前拒绝,不引入新的跨 rank 协调通信。
  # RCCL 故障矩阵(计划 Step 4):坏目录/预留一致清理、异步错误与放弃走作业级中止。
  # RCCL 大块(2GiB,b=28)extended 腿:窄溢出边界全长校验。
  compqsim_add_dist_driver(compqsim_rccl_large_driver
    tests/mpi/rccl_large_driver.cpp)
  add_test(NAME mpi_rccl_large_2gib
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_rccl_large_driver>)
  set_tests_properties(mpi_rccl_large_2gib PROPERTIES
    LABELS "extended;mpi;rccl;large" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 900
    SKIP_RETURN_CODE 77
    ENVIRONMENT "COMPQSIM_MPI_TIMEOUT=300;OMP_NUM_THREADS=1;COMPQSIM_MPI_HOSTFILE=;COMPQSIM_MPI_HOSTS=")
  compqsim_add_dist_driver(compqsim_rccl_fault_driver
    tests/mpi/rccl_fault_driver.cpp)
  foreach(_fault_ok bad-directory staging-budget uid-failure staging-alloc-fail overlap partial-rebuild-query self-only staging-recovery rebuild-asym h2d-partial hetero-budget hetero-zero budget-rebuild-reclaim)
    add_test(NAME mpi_rccl_${_fault_ok}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_rccl_fault_driver> ${_fault_ok})
    set_tests_properties(mpi_rccl_${_fault_ok} PROPERTIES
      LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 120
      SKIP_RETURN_CODE 77 ENVIRONMENT "${_compqsim_mpi_test_env20}")
  endforeach()
  foreach(_fault_abort async-error async-error-late abandon abandon-gather-pause)
    add_test(NAME mpi_rccl_${_fault_abort}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 2
              $<TARGET_FILE:compqsim_rccl_fault_driver> ${_fault_abort} --
              "did not abort" "rccl exchange")
    set_tests_properties(mpi_rccl_${_fault_abort} PROPERTIES
      LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
  endforeach()
  add_test(NAME mpi_rccl_rebuild
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_rccl_fault_driver> rebuild)
  set_tests_properties(mpi_rccl_rebuild PROPERTIES
    LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 120
    SKIP_RETURN_CODE 77 ENVIRONMENT "${_compqsim_mpi_test_env20}")
  add_test(NAME mpi_rccl_single-drain
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
            $<TARGET_FILE:compqsim_rccl_fault_driver> single-drain)
  set_tests_properties(mpi_rccl_single-drain PROPERTIES
    LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "${_compqsim_mpi_test_env20}")
  add_test(NAME mpi_rccl_single-drain-fail
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
            $<TARGET_FILE:compqsim_rccl_fault_driver> single-drain-fail --
            "did not abort" "single-rank copy drain failed")
  set_tests_properties(mpi_rccl_single-drain-fail PROPERTIES
    LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
    ENVIRONMENT "${_compqsim_mpi_test_env20}")
  foreach(_fault_release release-fail-reclaim release-fail-reset ledger-fail)
    add_test(NAME mpi_rccl_${_fault_release}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 2
              $<TARGET_FILE:compqsim_rccl_fault_driver> ${_fault_release} --
              "did not abort" "failed")
    set_tests_properties(mpi_rccl_${_fault_release} PROPERTIES
      LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
  endforeach()
  compqsim_add_dist_driver(compqsim_mpi_rc_driver
    tests/mpi/mpi_rc_abort_driver.cpp)
  add_test(NAME mpi_rc_abort
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 2
            $<TARGET_FILE:compqsim_mpi_rc_driver> --
            "rc swallowed" "MPI call failed")
  set_tests_properties(mpi_rc_abort PROPERTIES
    LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
    ENVIRONMENT "${_compqsim_mpi_test_env20}")
  compqsim_add_dist_driver(compqsim_query_budget_driver
    tests/mpi/query_budget_driver.cpp)
  add_test(NAME mpi_query_budget_abort
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
            $<TARGET_FILE:compqsim_query_budget_driver> --
            "query unexpectedly returned"
            "unrecoverable query failure in amplitude: .*host memory budget exceeded")
  set_tests_properties(mpi_query_budget_abort PROPERTIES
    LABELS "premerge;mpi;budget" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
    ENVIRONMENT "${_compqsim_mpi_test_env20}")
  # Query-budget boundary cases: the true peak fits, so the query must return,
  # except for batch-over-budget where the old unaccounted grouping exceeded
  # it. batch = sorted positions, cache-reuse = non-holder retained capacity,
  # empty-rank = no local decode in norm()/z_expectation().
  compqsim_add_dist_driver(compqsim_query_budget_success_driver
    tests/mpi/query_budget_success_driver.cpp)
  add_test(NAME mpi_query_batch_budget
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
            $<TARGET_FILE:compqsim_query_budget_success_driver> batch)
  add_test(NAME mpi_query_batch_over_budget
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
            $<TARGET_FILE:compqsim_query_budget_success_driver> batch-over-budget --
            "query unexpectedly returned"
            "unrecoverable query failure in amplitudes: .*host memory budget exceeded")
  add_test(NAME mpi_query_budget_reuse
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_query_budget_success_driver> cache-reuse)
  add_test(NAME mpi_query_empty_shard_norm
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_query_budget_success_driver> empty-rank)
  add_test(NAME mpi_query_alias_index
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_query_budget_success_driver> alias-index)
  add_test(NAME mpi_query_alias_index_np1
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
            $<TARGET_FILE:compqsim_query_budget_success_driver> alias-index)
  add_test(NAME mpi_query_alias_index_over_budget
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_query_budget_success_driver> alias-index-over-budget)
  add_test(NAME mpi_query_staging_pollution
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_query_budget_success_driver> staging-pollution)
  add_test(NAME mpi_query_cache_pollution
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_query_budget_success_driver> cache-pollution)
  set_tests_properties(mpi_query_batch_budget mpi_query_batch_over_budget
                       mpi_query_budget_reuse mpi_query_empty_shard_norm
                       mpi_query_alias_index mpi_query_alias_index_np1
                       mpi_query_alias_index_over_budget mpi_query_staging_pollution
                       mpi_query_cache_pollution PROPERTIES
    LABELS "premerge;mpi;budget" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
    ENVIRONMENT "${_compqsim_mpi_test_env20}")
  # Window persistent-admission boundary: the retired publish-order vector
  # must not consume budget. Links compqsim_dist for admit_window().
  compqsim_add_dist_driver(compqsim_window_admission_probe
    tests/mpi/window_admission_probe.cpp)
  target_include_directories(compqsim_window_admission_probe
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  add_test(NAME mpi_window_admission_boundary
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
            $<TARGET_FILE:compqsim_window_admission_probe>)
  set_tests_properties(mpi_window_admission_boundary PROPERTIES
    LABELS "premerge;mpi;admission" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
    ENVIRONMENT "${_compqsim_mpi_test_env20}")
  if(COMPQSIM_BUILD_HIP)
    # Device Raw and native block query-budget rejection (same abort boundary
    # as the host Raw driver, but with non-Host block payloads).
    compqsim_add_dist_driver(compqsim_query_budget_gpu_driver
      tests/mpi/query_budget_gpu_driver.cpp compqsim_hip compqsim::hip_codec_ops)
    add_test(NAME mpi_query_budget_device_raw
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
              $<TARGET_FILE:compqsim_query_budget_gpu_driver> device-raw --
              "query unexpectedly returned"
              "QUERY-BUDGET-GPU-DRIVER mode=device-raw"
              "unrecoverable query failure in amplitude: .*host memory budget exceeded")
    set_tests_properties(mpi_query_budget_device_raw PROPERTIES
      LABELS "premerge;mpi;budget;hip" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
    add_test(NAME mpi_query_budget_native
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
              $<TARGET_FILE:compqsim_query_budget_gpu_driver> native --
              "query unexpectedly returned"
              "QUERY-BUDGET-GPU-DRIVER mode=native"
              "unrecoverable query failure in amplitude: .*host memory budget exceeded")
    set_tests_properties(mpi_query_budget_native PROPERTIES
      LABELS "premerge;mpi;budget;hip" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
  endif()
  compqsim_add_dist_driver(compqsim_comm_isolation_tests
    tests/mpi/comm_isolation_tests.cpp)
  add_test(NAME mpi_comm_isolation_tests
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
            $<TARGET_FILE:compqsim_comm_isolation_tests>)
  set_tests_properties(mpi_comm_isolation_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")

  # 集体通信探针(固定场景逐区间精确计数,验证正式构建
  # 未引入诊断通信)。驱动经链接序(拦截库先于 libmpi)把 MPI 集体符号
  # 解析到拦截库,拦截库直转 PMPI_*;仅双关皆关的正式构建构建并注册为
  # ctest(run_tests.sh 的 extended 档 Release 腿执行)。
  if(NOT COMPQSIM_ENABLE_CONTRACT_CHECKS AND NOT COMPQSIM_ENABLE_PROFILING)
  add_library(compqsim_collective_probe SHARED
    tests/mpi/collective_probe/probe_interposer.cpp)
  target_link_libraries(compqsim_collective_probe PRIVATE MPI::MPI_CXX)
  add_executable(compqsim_collective_probe_tests
    tests/mpi/collective_probe/probe_driver.cpp)
  target_link_libraries(compqsim_collective_probe_tests
    PRIVATE compqsim_collective_probe compqsim_dist compqsim_build_config)
  if(COMPQSIM_BUILD_HIP)
    # HIP 构建下补链具体执行工厂(stub 已编入核心库,HIP-less MPI
    # 配置只链 compqsim_dist —— 与 topology/hang 等驱动同口径)。
    target_link_libraries(compqsim_collective_probe_tests PRIVATE compqsim_hip)
  endif()
  target_include_directories(compqsim_collective_probe_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  # The native exact-fallback scenario requires HIP. The Raw count contract is unconditional.
  target_compile_definitions(compqsim_collective_probe_tests
    PRIVATE COMPQSIM_TESTS_WITH_NATIVE_CODEC=$<BOOL:${COMPQSIM_BUILD_HIP}>)
  # 断言口径 = 正式路径(契约检查关、统计关;统计构建会合法增加三次
  # 统计归约,契约构建另有诊断集体):仅双关皆关的正式构建构建并注册
  # 探针(extended 档的 Release 腿执行);Debug/统计构建不构建探针——
  # 其期望计数为正式路径专用,跨配置强行复用期望表只会误报。
  add_test(NAME collective_probe_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_collective_probe_tests> assert)
  set_tests_properties(collective_probe_tests PROPERTIES LABELS "extended;mpi;probe" RESOURCE_LOCK "compqsim_gpu")
  endif()
endif()
