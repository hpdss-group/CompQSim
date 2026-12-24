# Distributed execution, RCCL exchange, golden, and multinode tests.
# 分布式执行正确性矩阵(需要 HIP+MPI:一卡一 rank,np∈{1,2,4,8})。
if(COMPQSIM_WITH_MPI AND COMPQSIM_BUILD_HIP)
  add_executable(compqsim_dist_tests
    tests/dist/main.cpp
    tests/dist/dist_exec_core_tests.cpp
    tests/dist/dist_exec_budget_window_tests.cpp
    tests/dist/dist_exec_alias_geometry_tests.cpp
    tests/dist/dist_exec_corpus_prefetch_tests.cpp)
  target_link_libraries(compqsim_dist_tests
    PRIVATE compqsim_dist compqsim_hip Catch2::Catch2 compqsim_build_config)
  target_include_directories(compqsim_dist_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(compqsim_dist_tests
    PRIVATE
      COMPQSIM_TESTS_WITH_NATIVE_CODEC=$<BOOL:${COMPQSIM_BUILD_HIP}>
      COMPQSIM_TESTS_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  # 收集粒度:np1/2 的非语料用例进 premerge(~[mqt24],24q 档归
  # extended);np4/8 全量进 extended(规模/rank 专有风险)。
  foreach(np 1 2)
    add_test(NAME dist_exec_np${np}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
              $<TARGET_FILE:compqsim_dist_tests> "~[mqt24]")
    set_tests_properties(dist_exec_np${np} PROPERTIES LABELS "premerge;dist;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu")
  endforeach()

  # RCCL 设备组件(np2 进 premerge,np3/4/8 进 extended;真机 1N×2/3/4/8)。
  add_executable(compqsim_rccl_exchange_tests
    tests/dist/main.cpp
    tests/dist/rccl_exchange_tests.cpp
    tests/support/hip_sync_wrap.cpp)
  target_link_libraries(compqsim_rccl_exchange_tests
    PRIVATE compqsim_dist compqsim_hip Catch2::Catch2 compqsim_build_config)
  # HIP 同步计数包装(poll 内零同步断言):仅本测试可执行文件生效。
  target_link_options(compqsim_rccl_exchange_tests PRIVATE
    -Wl,--wrap=hipEventSynchronize -Wl,--wrap=hipStreamSynchronize)
  target_include_directories(compqsim_rccl_exchange_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  foreach(np 1 2)
    add_test(NAME rccl_exchange_np${np}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
              $<TARGET_FILE:compqsim_rccl_exchange_tests>)
    set_tests_properties(rccl_exchange_np${np} PROPERTIES LABELS "premerge;dist;hip;mpi;rccl"
      RESOURCE_LOCK "compqsim_gpu")
  endforeach()
  foreach(np 3 4 8)
    add_test(NAME rccl_exchange_np${np}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
              $<TARGET_FILE:compqsim_rccl_exchange_tests>)
    set_tests_properties(rccl_exchange_np${np} PROPERTIES LABELS "extended;dist;hip;mpi;rccl"
      RESOURCE_LOCK "compqsim_gpu")
  endforeach()
  foreach(np 4 8)
    add_test(NAME dist_exec_np${np}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
              $<TARGET_FILE:compqsim_dist_tests>)
    set_tests_properties(dist_exec_np${np} PROPERTIES LABELS "extended;dist;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu")
  endforeach()

  # 黄金包基线:逐 stage 逐块包字节/参数的字节级回归(embed 见脚本头注释);
  # --update 复采流程见 tests/data/golden/README.md。
  foreach(np 1 2)
    add_test(NAME dist_golden_np${np}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/golden_check.sh ${np}
              $<TARGET_FILE:compqsim_dist_tests>
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/golden/multicard_np${np}.txt)
    set_tests_properties(dist_golden_np${np} PROPERTIES LABELS "extended;dist;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu" TIMEOUT 1200)
  endforeach()

  # 多节点腿:端点经 COMPQSIM_MULTINODE_HOSTS 注入(空格分隔裸 IP,>=2),
  # 槽数/映射按腿在 ENVIRONMENT 钉死;未配置时包装以 77 跳过(见
  # tests/mpi/run_multinode.sh),已配置时经 IB/UCX 跨节点真跑。
  # 拓扑腿每节点 2 槽(np=4,块/交错映射可判定),拆分腿每节点 1 槽
  # (np=2,两 rank 强制分跨节点),数值腿每节点 8 槽(np=16)。
  foreach(_mn_spec
      "multinode_topology_block_np4|4|compqsim_topology_driver|2|"
      "multinode_topology_cyclic_np4|4|compqsim_topology_driver|2|node"
      "multinode_comm_isolation_np2|2|compqsim_comm_isolation_tests|1|"
      "multinode_borrowed_np2|2|compqsim_mpi_borrowed_tests|1|")
    string(REPLACE "|" ";" _mn_fields "${_mn_spec}")
    list(GET _mn_fields 0 _mn_name)
    list(GET _mn_fields 1 _mn_np)
    list(GET _mn_fields 2 _mn_target)
    list(GET _mn_fields 3 _mn_slots)
    list(GET _mn_fields 4 _mn_mapby)
    add_test(NAME ${_mn_name}
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_multinode.sh ${_mn_np}
              $<TARGET_FILE:${_mn_target}>)
    set_tests_properties(${_mn_name} PROPERTIES
      LABELS "extended;multinode;mpi" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 600
      SKIP_RETURN_CODE 77
      ENVIRONMENT "COMPQSIM_MULTINODE_SLOTS=${_mn_slots};COMPQSIM_MPI_MAPBY=${_mn_mapby}")
  endforeach()
  add_test(NAME multinode_dist_np16
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_multinode.sh 16
            $<TARGET_FILE:compqsim_dist_tests>)
  set_tests_properties(multinode_dist_np16 PROPERTIES
    LABELS "extended;multinode;mpi" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 1200
    SKIP_RETURN_CODE 77 ENVIRONMENT "COMPQSIM_MULTINODE_SLOTS=8")
  # 完整多节点验收矩阵(拓扑/数值/隔离/借用/中止/线协议故障/超时清理/
  # 多节点冒烟逐腿裁定):COMPQSIM_RUN_MULTINODE=1 时委托
  # scripts/run_dist_multinode.sh(自带 hostfile 与端点解析)。
  add_test(NAME multinode_acceptance
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_multinode.sh --acceptance)
  set_tests_properties(multinode_acceptance PROPERTIES
    LABELS "extended;multinode;mpi" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 1800
    SKIP_RETURN_CODE 77)


  # Dedicated 2-node Release cross-stage prefetch empirical test (NOT_APPLICABLE under Contract).
  if(NOT COMPQSIM_ENABLE_CONTRACT_CHECKS)
    add_test(NAME dist_stage_prefetch_2node
      COMMAND bash -c "if [ -z \"$COMPQSIM_MPI_HOSTS\" ]; then echo 'SKIP: set COMPQSIM_MPI_HOSTS with 2 homogeneous nodes'; exit 77; fi; exec bash \"${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh\" 4 \"$<TARGET_FILE:compqsim_dist_tests>\" \"[stage-prefetch]\""
    )
    set_tests_properties(dist_stage_prefetch_2node PROPERTIES
      LABELS "multinode;dist;hip;mpi"
      SKIP_RETURN_CODE 77
      RESOURCE_LOCK "compqsim_gpu")
  endif()
endif()
