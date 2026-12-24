# HIP device smoke, kernel/codec/workspace, runtime, and compression tests.
if(COMPQSIM_BUILD_HIP)
  # Device smoke test: minimal kernel launch + readback verification.
  add_executable(compqsim_hip_smoke_test tests/hip/hip_smoke_test.cpp
                 src/backend/hip/session/hip_smoke.hip)
  target_link_libraries(compqsim_hip_smoke_test
    PRIVATE compqsim_hip compqsim_build_config)
  add_test(NAME hip_smoke COMMAND compqsim_hip_smoke_test)
  set_tests_properties(hip_smoke PROPERTIES LABELS "premerge;component;hip" RESOURCE_LOCK "compqsim_gpu")

  # Link the numerical tests directly to each device operator archive.
  add_executable(compqsim_hip_executor_tests
    tests/hip/executor_hip_tests.cpp
    tests/hip/soa_gate_view_tests.cpp)
  target_link_libraries(compqsim_hip_executor_tests PRIVATE compqsim::hip_gate_ops)
  add_executable(compqsim_hip_codec_tests
    tests/hip/planar_codec_geometry_tests.cpp
    tests/hip/planar_codec_masked_preview_tests.cpp
    tests/hip/planar_codec_split_dither_tests.cpp
    tests/hip/structure_candidate_tests.cpp)
  target_link_libraries(compqsim_hip_codec_tests PRIVATE compqsim::hip_codec_ops)
  add_executable(compqsim_hip_workspace_tests tests/hip/soa_workspace_tests.cpp)
  target_link_libraries(compqsim_hip_workspace_tests PRIVATE compqsim_hip)
  foreach(test_target IN ITEMS compqsim_hip_executor_tests compqsim_hip_codec_tests compqsim_hip_workspace_tests)
    target_link_libraries(${test_target} PRIVATE Catch2::Catch2WithMain compqsim_build_config)
    target_include_directories(${test_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  endforeach()
  add_test(NAME hip_executor_kernel COMMAND compqsim_hip_executor_tests)
  add_test(NAME hip_codec_operators COMMAND compqsim_hip_codec_tests)
  add_test(NAME hip_workspace COMMAND compqsim_hip_workspace_tests)
  set_tests_properties(hip_executor_kernel hip_codec_operators hip_workspace
    PROPERTIES LABELS "premerge;component;hip" RESOURCE_LOCK "compqsim_gpu")

  # Blocked-runtime tests: manual plans + public simulate() + MQT gold values
  # through the production blocked path。simulate() 为 SPMD 集体
  # —— 这些测试只在 HIP+MPI 构建注册,经 session main 以 singleton 运行。
  if(COMPQSIM_WITH_MPI)
    set(COMPQSIM_RUNTIME_TEST_SOURCES
      tests/hip/mpi/runtime_tests_main.cpp
      tests/hip/d4_executor_tests.cpp
      tests/hip/memory_device_tests.cpp
      tests/hip/runtime_raw_tests.cpp
      tests/hip/simulate_corpus_hip.cpp
      tests/hip/simulate_public_tests.cpp)

    add_executable(compqsim_hip_runtime_tests ${COMPQSIM_RUNTIME_TEST_SOURCES})
    target_link_libraries(compqsim_hip_runtime_tests
      PRIVATE compqsim_hip compqsim_dist compqsim::group_ops compqsim::hip_gate_ops
              Catch2::Catch2 compqsim_build_config)
    target_include_directories(compqsim_hip_runtime_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_definitions(compqsim_hip_runtime_tests
      PRIVATE COMPQSIM_TESTS_WITH_NATIVE_CODEC=$<BOOL:${COMPQSIM_BUILD_HIP}>)
    add_test(NAME hip_runtime_core
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_hip_runtime_tests> "~[corpus]")
    set_tests_properties(hip_runtime_core PROPERTIES LABELS "premerge;e2e;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu")
    add_test(NAME hip_runtime_corpus
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_hip_runtime_tests> "[corpus]")
    set_tests_properties(hip_runtime_corpus PROPERTIES LABELS "extended;corpus;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu")
  endif()

  if(COMPQSIM_WITH_MPI)
    add_executable(compqsim_compression_tests
      tests/dist/main.cpp
      tests/hip/group_quality_tests.cpp
      tests/hip/orbit_alias_trial_tests.cpp
      tests/hip/result_gain_tests.cpp)
    target_link_libraries(compqsim_compression_tests
      PRIVATE compqsim_hip compqsim_dist compqsim::group_ops compqsim::hip_codec_ops
              Catch2::Catch2 compqsim_build_config)
    target_include_directories(compqsim_compression_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    foreach(np 1 2)
      # The direct stage-gain fixture requires a singleton session.
      set(_compression_matrix_filter)
      if(np GREATER 1)
        set(_compression_matrix_filter "~[stage-norm]")
      endif()
      add_test(NAME compression_matrix_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                $<TARGET_FILE:compqsim_compression_tests> ${_compression_matrix_filter})
      set_tests_properties(compression_matrix_np${np} PROPERTIES LABELS "premerge;hip;mpi;compression" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 600)
    endforeach()
  endif()

  # 旧 compqsim_blocked_bench 已删除(2026-10-15):四组对照/查询档由顶层
  # compqsim_circuit_bench 统一承担。
endif()
