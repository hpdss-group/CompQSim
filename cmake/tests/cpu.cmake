# CPU / frontend / benchmark-helper / architecture-guard tests.
# ---------------------------------------------------------------------------
# Build-time check: every public header compiles standalone (one TU each).
add_library(compqsim_public_headers STATIC
  tests/headers/circuit.tu.cpp
  tests/headers/circuit_builder.tu.cpp
  tests/headers/circuit_validation.tu.cpp
  tests/headers/execution_session.tu.cpp
  tests/headers/options.tu.cpp
  tests/headers/qasm.tu.cpp
  tests/headers/result.tu.cpp
  tests/headers/simulator.tu.cpp
  tests/headers/version.tu.cpp)
target_link_libraries(compqsim_public_headers PUBLIC compqsim::compqsim)


if(COMPQSIM_BUILD_BENCHMARKS)
  add_executable(compqsim_reference_large_tests tests/benchmark/reference_large_tests.cpp)
  target_link_libraries(compqsim_reference_large_tests
    PRIVATE compqsim::compqsim Catch2::Catch2WithMain OpenMP::OpenMP_CXX)
  add_test(NAME reference_large COMMAND compqsim_reference_large_tests)
  set_tests_properties(reference_large PROPERTIES LABELS "fast;cpu;benchmark")
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME corpus_bench_helpers
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/circuit/scripts/test_corpus_bench.py)
  set_tests_properties(corpus_bench_helpers PROPERTIES LABELS "fast;cpu;benchmark")
  add_test(NAME multicard_acceptance_helpers
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/circuit/scripts/test_multicard_acceptance.py)
  set_tests_properties(multicard_acceptance_helpers PROPERTIES LABELS "fast;cpu;benchmark")
  if(COMPQSIM_BUILD_HIP AND COMPQSIM_WITH_MPI)
    add_executable(compqsim_circuit_bench_helpers_tests
      tests/benchmark/circuit_bench_helpers_tests.cpp)
    target_link_libraries(compqsim_circuit_bench_helpers_tests
      PRIVATE compqsim_hip compqsim_dist compqsim_build_config Catch2::Catch2WithMain)
    target_include_directories(compqsim_circuit_bench_helpers_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME circuit_bench_helpers COMMAND compqsim_circuit_bench_helpers_tests)
    set_tests_properties(circuit_bench_helpers PROPERTIES LABELS "fast;cpu;benchmark")
  endif()
endif()

# 依赖方向守卫(HIP/native-codec/MPI 头文件边界)挂进 ctest:原先仅靠手动
# 调用 check_deps.sh,漏跑不设防(脚本自身只读)。
add_test(NAME deps_guard
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_deps.sh)
  set_tests_properties(deps_guard PROPERTIES LABELS "fast;cpu;guard")
add_test(NAME deps_guard_selftest
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_check_deps.sh)
set_tests_properties(deps_guard_selftest PROPERTIES LABELS "fast;cpu;guard")
add_test(NAME env_gdr_test
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/env_gdr_test.sh)
  set_tests_properties(env_gdr_test PROPERTIES LABELS "fast;cpu;guard")

# Test-only loopback transport (no production consumer): kept out of
# compqsim_comm so shipped libraries carry no test scaffolding.
add_library(compqsim_loopback_support STATIC
  src/communication/loopback_exchange.cpp)
target_link_libraries(compqsim_loopback_support
  PUBLIC compqsim_comm
  PRIVATE compqsim_build_config)

add_executable(compqsim_tests
  tests/unit/alias_selection_tests.cpp
  tests/unit/backend_info_tests.cpp
  tests/unit/builder_tests.cpp
  tests/unit/circuit_validation_tests.cpp
  tests/unit/circuit_simplifier_tests.cpp
  tests/unit/compression_env_tests.cpp
  tests/unit/device_binding_tests.cpp
  tests/unit/distribution_tests.cpp
  tests/unit/executor_prepare_tests.cpp
  tests/unit/error_control_tests.cpp
  tests/unit/group_operation_tests.cpp
  tests/unit/layout_tests.cpp
  tests/unit/memory_admission_contract_tests.cpp
  tests/unit/memory_pool_tests.cpp
  tests/unit/norm_gain_tests.cpp
  tests/unit/numeric_bound_tests.cpp
  tests/unit/options_tests.cpp
  tests/unit/plan_digest_tests.cpp
  tests/unit/planner_core_tests.cpp
  tests/unit/planner_schedule_cost_tests.cpp
  tests/unit/planner_traffic_topology_tests.cpp
  tests/unit/planner_search_parity_tests.cpp
  tests/unit/product_prior_tests.cpp
  tests/unit/layer_schedule_tests.cpp
  tests/unit/beam_tests.cpp
  tests/unit/stage_route_tests.cpp
  tests/unit/window_forecast_tests.cpp
  tests/unit/qasm_tests.cpp
  tests/unit/simulate_tests.cpp
  tests/unit/source_retirement_tests.cpp
  tests/unit/stage_fidelity_tests.cpp
  tests/unit/stage_quality_state_tests.cpp
  tests/unit/state_tests.cpp
  tests/unit/window_admission_tests.cpp
  tests/unit/window_costs_tests.cpp
  tests/unit/window_encoder_tests.cpp
  tests/unit/window_scheduler_tests.cpp
  tests/unit/scratch_peak_math_tests.cpp
  tests/unit/batch_width_selection_tests.cpp
  tests/unit/gate_program_tests.cpp
  tests/unit/pitch_nomination_tests.cpp
  tests/unit/bulk_wave_plan_tests.cpp
  tests/unit/rccl_directory_tests.cpp
  tests/unit/rccl_async_wait_tests.cpp
  tests/unit/read_lease_tests.cpp
  tests/unit/loopback_e2e_tests.cpp)
target_link_libraries(compqsim_tests
  PRIVATE compqsim::compqsim compqsim_comm compqsim_loopback_support compqsim_payload_port
          Catch2::Catch2WithMain
          compqsim::gate_ops compqsim::fidelity_ops compqsim::group_ops compqsim_build_config)
if(COMPQSIM_BUILD_HIP)
  # 执行工厂强符号:HIP 构建下单元测试同样链接 compqsim_hip。
  target_link_libraries(compqsim_tests PRIVATE compqsim_hip)
  target_compile_definitions(compqsim_tests PRIVATE COMPQSIM_TESTS_HAS_HIP=1)
endif()
if(COMPQSIM_WITH_MPI)
  target_compile_definitions(compqsim_tests PRIVATE COMPQSIM_TESTS_HAS_MPI=1)
  target_link_libraries(compqsim_tests PRIVATE compqsim_dist)
endif()
target_include_directories(compqsim_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_definitions(compqsim_tests PRIVATE
  COMPQSIM_TESTS_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
# 单词标签:Catch2 发现宏的 PROPERTIES 传递会拆散分号列表,
# 逐用例只挂档位标签(类型/运行域维度由具名注册承载)。
catch_discover_tests(compqsim_tests PROPERTIES LABELS fast)

set(_compqsim_cli_test_mode "")
if(NOT COMPQSIM_BUILD_HIP OR NOT COMPQSIM_WITH_MPI)
  set(_compqsim_cli_test_mode cpu-only)
endif()
add_test(NAME cli_frontend_tests
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/cli_tests.sh
          $<TARGET_FILE:compqsim_cli> ${CMAKE_CURRENT_SOURCE_DIR}/tests/data ${_compqsim_cli_test_mode})
if(_compqsim_cli_test_mode)
  set_tests_properties(cli_frontend_tests PROPERTIES LABELS "fast;cpu;cli")
else()
  set_tests_properties(cli_frontend_tests PROPERTIES
    LABELS "premerge;hip;cli" RESOURCE_LOCK "compqsim_gpu")
endif()


# 语料测试：与普通单元测试同样无条件注册；必需语料缺失时明确失败。
# (24q digest 档的入库副本在 tests/data/qasm/corpus/mqt24/，由生成器
# 发布；dist 端到端与冻结基线消费该副本，前端结构校验随 MQT 清单走。)
add_executable(compqsim_corpus_tests
  tests/corpus/frontend_corpus_mqt.cpp)
target_link_libraries(compqsim_corpus_tests
  PRIVATE compqsim::compqsim Catch2::Catch2WithMain compqsim_build_config)
target_include_directories(compqsim_corpus_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_definitions(compqsim_corpus_tests PRIVATE
  COMPQSIM_TESTS_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
# frontend_corpus_mqt 在 COMPQSIM_MQT_CORPUS_DIR 未设置时 SKIP；Catch2 对
# "全部跳过"默认返回退出码 4，此处放行为成功（仅限本目标；主测试目标
# 仍保持零收集/未匹配即失败）。测试收集数量由 ctest -N 核对。
catch_discover_tests(compqsim_corpus_tests EXTRA_ARGS --allow-running-no-tests PROPERTIES LABELS extended)

